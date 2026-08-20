"""FastBot × FastMind GOAI 评测策略适配器（XPolicyLab ModelTemplate）。

让 **FastBot / FastMind 双环架构** 成为评测主体（v3：快慢环双向协同）：
    LLM 慢环（planner / supervisor agent，DeepSeek 真实 LLM）
        ↔ State Blackboard（goal / scene / vla 反馈）
            → VLA 快环（InternVLA-A1.5，读黑板 + 观测，输出 14 维动作，回写状态）
                → Action Channel（left_arm / right_arm）

双环协同：
    [慢→快] planner 写 goal/sub_goals/mode；supervisor 按反馈切 retry/progress/done
    [快→慢] dual_arm_vla 每次推理后回写 action_mag / status / last_action，
            supervisor 据此决策（卡住 → retry 重规划；持续推进 → 推进子目标）

实现 XPolicyLab ModelTemplate 接口：
    update_obs / update_obs_batch / get_action / get_action_batch / reset / prepare_case

环境变量（不写入代码）：
    LLM_API_KEY / LLM_API_URL / LLM_MODEL_NAME   慢环 DeepSeek LLM
    INTERNVLA_CKPT_PATH                          快环 InternVLA-A1.5 checkpoint
    INTERNVLA_VLM_PATH                           Qwen3.5-2B VLM 骨干（大陆离线推荐）
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from fastmind import Event
from fastmind.core.engine import Engine
from fastmind.core.state import State

from .fastmind_app import build_goai_app
from .bimanual_vla import BimanualVLA, encode_obs, _extract_instruction

logger = logging.getLogger("fastbot.goai.model")
_CUR_DIR = Path(__file__).resolve().parent


class Model(ModelTemplate):
    """FastBot / FastMind 双环双臂策略（评测主体 = FastMind 框架）。"""

    def __init__(self, model_cfg):
        self.model_cfg = dict(model_cfg)
        self.task_name = self.model_cfg.get("task_name", "default_task")
        self.action_type = self.model_cfg.get("action_type", "joint")
        if self.action_type != "joint":
            raise ValueError("FastBot_GOAI supports only action_type='joint'.")

        env_cfg = self.model_cfg.get("env_cfg") or self.model_cfg.get("env_cfg_type") or "arx_x5"
        self.robot_action_dim_info = self._load_robot_action_dim_info(env_cfg)
        self.action_dim = int(model_cfg.get("action_dim") or (
            sum(self.robot_action_dim_info["arm_dim"]) + sum(self.robot_action_dim_info["ee_dim"])
        ))
        self.infer_horizon = int(model_cfg.get("infer_horizon", 20))

        # ---- 快环：InternVLA-A1.5（真实 VLA，懒加载）----
        self._policy = BimanualVLA(self.model_cfg, action_dim=self.action_dim)

        # ---- 构建 FastMind 双环应用 ----
        vla_cfg = dict(model_cfg.get("fastmind", {}) or {})
        self._app = build_goai_app(self._policy, vla_cfg)
        self._engine = Engine(self._app)
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._engine.start())
        self._session = self._engine.get_or_create_session("eval_session")

        self._state: State = self._session.state
        self._state["llm"] = {}
        self._state["scene"] = {}
        self._state["vla"] = {}
        self._signal_bus = self._session.signal_bus

        self._latest_obs_by_env: dict[int, dict] = {}
        self._latest_env_idx_list = [0]
        self._current_task = None
        self._plan_epoch = 0.0

        # 评测开始时预热一次（真实 LLM 规划 + VLA 推理）
        if model_cfg.get("warmup", True):
            self._warmup()

        print(
            f"[FastBot_GOAI] Initialized | action_dim={self.action_dim} | "
            f"backend={self._policy.name} | task={self.task_name}",
            flush=True,
        )
        self.model = self._app

    # ------------------------------------------------------------------
    # 基础设施
    # ------------------------------------------------------------------

    def _load_robot_action_dim_info(self, env_cfg):
        try:
            return get_robot_action_dim_info(env_cfg)
        except (FileNotFoundError, KeyError, OSError):
            import json
            candidates = [
                _CUR_DIR.parents[1] / "utils" / "robot" / "_robot_info.json",
                _CUR_DIR.parents[2] / "XPolicyLab" / "utils" / "robot" / "_robot_info.json",
            ]
            for p in candidates:
                if p.exists():
                    info = json.loads(p.read_text(encoding="utf-8"))
                    if env_cfg in info:
                        return info[env_cfg]
            raise

    def _warmup(self):
        """预热：慢环规划 + 快环推理一次（验证双环链路 + 触发模型加载）。"""
        try:
            task = self.task_name or "bimanual_task"
            self._run_planner(task, "")
            encoded = {
                "images": {
                    "cam_high": np.zeros((224, 224, 3), dtype=np.uint8),
                    "cam_left_wrist": np.zeros((224, 224, 3), dtype=np.uint8),
                    "cam_right_wrist": np.zeros((224, 224, 3), dtype=np.uint8),
                },
                "state": [0.0] * 14,
                "prompt": self._state.get("llm", {}).get("goal", ""),
            }
            self._policy.ensure_loaded()
            self._policy.predict(encoded, encoded["prompt"])
            logger.info("[FastBot_GOAI] warmup done (LLM plan + VLA infer)")
        except Exception as e:  # noqa: BLE001
            logger.warning("[FastBot_GOAI] warmup skipped: %s", e)

    # ------------------------------------------------------------------
    # 评测接口（XPolicyLab ModelTemplate）
    # ------------------------------------------------------------------

    def reset(self):
        self._state["llm"] = {}
        self._state["scene"] = {}
        self._state["vla"] = {}
        self._latest_obs_by_env = {}
        self._latest_env_idx_list = [0]
        self._current_task = None
        self._plan_epoch = 0.0
        print("[FastBot_GOAI] Reset", flush=True)

    def prepare_case(self, case_meta=None):
        case_meta = case_meta or {}
        task = case_meta.get("task_name") or case_meta.get("task") or self.task_name
        instruction = case_meta.get("instruction", "")
        self._run_planner(task, instruction)
        self._current_task = task
        print(f"[FastBot_GOAI] prepare_case task={task}", flush=True)

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self._latest_env_idx_list = [obs.get("env_idx", index) for index, obs in enumerate(obs_list)]
        for obs in obs_list:
            env_idx = obs.get("env_idx", 0)
            encoded = encode_obs(obs)
            self._latest_obs_by_env[env_idx] = encoded

        latest = self._latest_obs_by_env[self._latest_env_idx_list[0]]
        self._signal_bus.write("images", latest["images"])
        self._signal_bus.write("state", latest["state"])

        self._state.setdefault("scene", {})
        self._state["scene"]["observed"] = latest.get("prompt", "")

        task = self._infer_task(obs)
        if task != self._current_task:
            self._current_task = task
            instruction = _extract_instruction(obs)
            self._run_planner(task, instruction)

    def get_action(self):
        actions = self.get_action_batch(env_idx_list=[self._latest_env_idx_list[0]])
        return actions[0]

    def get_action_batch(self, env_idx_list=None, **kwargs):
        env_idx_list = env_idx_list or self._latest_env_idx_list
        out = []
        for env_idx in env_idx_list:
            encoded = self._latest_obs_by_env.get(env_idx)
            if encoded is None:
                raise RuntimeError(f"No observation buffered for env_idx={env_idx}. Call update_obs first.")

            self._signal_bus.write("images", encoded["images"])
            self._signal_bus.write("state", encoded["state"])

            # ---- 快环：dual_arm_vla（读黑板 goal/mode → 推理 → 回写状态反馈）----
            vla = self._app.get_vla("dual_arm_vla")
            try:
                self._loop.run_until_complete(vla.func(self._state, self._signal_bus))
            except Exception as e:  # noqa: BLE001
                print(f"[FastBot_GOAI] dual_arm_vla error: {e}", flush=True)

            # ---- 慢环监督：消费快环反馈，决策 retry/progress/done，更新黑板 ----
            self._run_supervisor()

            # 用最新黑板 goal 再推理一次，取完整动作 chunk（20 步）
            llm = self._state.get("llm") or {}
            goal = llm.get("goal", "") or self.task_name or "complete the task"
            mode = llm.get("mode", "execute")

            actions = self._policy.predict(encoded, goal)
            actions = np.asarray(actions, dtype=np.float32).reshape(-1, self.action_dim)

            # 回写快环状态（vla 反馈，供 supervisor 下一轮消费）
            if actions.shape[0] > 0:
                step = actions[0]
                mag = float(np.mean(np.abs(step)))
                vla_state = self._state.setdefault("vla", {})
                vla_state["last_action"] = [float(v) for v in step]
                hist = list(vla_state.get("mag_history", []))[-5:]
                hist.append(mag)
                vla_state["mag_history"] = hist
                vla_state["action_mag"] = mag
                vla_state["status"] = "stuck" if len(hist) >= 3 and float(np.mean(hist[-3:])) < 0.005 else "executing"

            action_steps = []
            for step_action in actions[: self.infer_horizon]:
                action_steps.append(self._unpack_action(step_action))
            out.append(action_steps)

            print(
                f"[FastBot_GOAI][step] mode={mode} vla_status={(self._state.get('vla') or {}).get('status')} "
                f"goal={goal!r}",
                flush=True,
            )
        return out

    # ------------------------------------------------------------------
    # FastMind 双环辅助
    # ------------------------------------------------------------------

    def _run_planner(self, task_name: str, instruction: str):
        """事件驱动慢环：推送任务指令给 planner agent，更新黑板 goal。

        通过 FastMind 事件系统触发 planner agent（异步），并在同一 event loop
        中等待 agent 完成（以黑板 updated_at 时间戳确认写入）。
        """
        try:
            # 1) 走 FastMind 事件队列触发慢环
            event = Event(
                type="task_instruction",
                payload={"text": instruction, "task_name": task_name, "instruction": instruction},
                session_id=self._session.session_id,
            )

            async def _push_and_wait():
                await self._engine.push_event(self._session.session_id, event)
                # 等待 agent 处理（检查黑板更新时间推进）
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    updated = (self._state.get("llm") or {}).get("updated_at", 0)
                    if updated and updated >= self._plan_epoch:
                        return True
                    await asyncio.sleep(0.05)
                return False

            self._plan_epoch = time.time()
            self._loop.run_until_complete(_push_and_wait())

            # 2) 兜底：若黑板未更新（agent 未及时执行），同步调用 planner 保证 goal 就绪
            if not (self._state.get("llm") or {}).get("goal"):
                self._loop.run_until_complete(self._run_planner_sync(task_name, instruction))

            _llm = self._state.get("llm") or {}
            print(
                f"[FastBot_GOAI][slow-loop] planner={_llm.get('planner')} "
                f"goal={_llm.get('goal')!r}",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            print(f"[FastBot_GOAI] planner event failed: {e}", flush=True)

    async def _run_planner_sync(self, task_name: str, instruction: str):
        """同步调用 planner agent（兜底），确保黑板 goal 就绪。"""
        from .planner import planner_agent
        await planner_agent(self._state, Event(
            type="task_instruction",
            payload={"text": instruction, "task_name": task_name, "instruction": instruction},
            session_id=self._session.session_id,
        ))

    def _run_supervisor(self):
        """慢环监督：消费快环反馈（state['vla']），决策 retry/progress/done。

        卡住（action_mag 持续偏低）→ 触发 supervisor_agent（真实 LLM / 规则）重新表述目标；
        持续推进 → 由 supervisor 判断是否推进到下一子目标。
        """
        if not (self._state.get("llm") or {}).get("goal"):
            return
        try:
            async def _supervise():
                from .planner import supervisor_agent
                await supervisor_agent(self._state, Event(
                    type="supervise",
                    payload={"reason": "vla feedback"},
                    session_id=self._session.session_id,
                ))
            self._loop.run_until_complete(_supervise())
        except Exception as e:  # noqa: BLE001
            print(f"[FastBot_GOAI] supervisor error: {e}", flush=True)

    def _infer_task(self, obs) -> str:
        for key in ("task_name", "task", "instruction"):
            v = obs.get(key)
            if v is not None:
                return str(v[0]) if isinstance(v, (list, tuple)) and v else str(v)
        return self.task_name or ""

    def _unpack_action(self, step_action) -> dict:
        arr = np.asarray(step_action, dtype=np.float32).reshape(-1)
        arm_dim = self.robot_action_dim_info["arm_dim"]
        ee_dim = self.robot_action_dim_info["ee_dim"]
        idx = 0
        result = {}
        result["left_arm_joint_state"] = arr[idx : idx + arm_dim[0]].tolist(); idx += arm_dim[0]
        result["left_ee_joint_state"] = arr[idx : idx + ee_dim[0]].tolist(); idx += ee_dim[0]
        result["right_arm_joint_state"] = arr[idx : idx + arm_dim[1]].tolist(); idx += arm_dim[1]
        result["right_ee_joint_state"] = arr[idx : idx + ee_dim[1]].tolist(); idx += ee_dim[1]
        return result
