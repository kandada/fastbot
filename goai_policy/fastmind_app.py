"""FastMind 双臂双环应用组装（v3：快慢环双向协同）。

设计：
    ┌────────────────────── LLM 慢环（事件驱动）─────────────────────┐
    │  planner_agent（规划）→ 写入黑板 goal/sub_goals/mode            │
    │  supervisor_agent（监督）→ 消费快环反馈，决策 retry/progress/done│
    └───────────┬──────────────────────────────┬────────────────────┘
                ▼ 写                          ▲ 读
    ┌─────────── State Blackboard（共享黑板） ─┐
    │  state["llm"]  慢环决策（goal/mode/...）  │
    │  state["vla"]  快环反馈（status/动作幅值）│
    │  state["scene"] 观测场景摘要              │
    └───────────┬──────────────────────────────┘
                ▼ 读                          ▲ 写
    ┌────────────────── VLA 快环（10Hz）───────────────────────────┐
    │  dual_arm_vla：InternVLA-A1.5 双臂推理                       │
    │  · 读黑板 goal/mode → 生成动作 → 回写状态到黑板                │
    └──────────────────────┬─────────────────────────────────────┘
                           ▼
    Action Channel（left_arm / right_arm）→ 评测端
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from fastmind import FastMind, Graph, Agent, VLAActionNode
from fastmind.core.vla import ActionSpace, VLAConfig
from fastmind.core.node import AgentNode
from fastmind.core.state import State

from .planner import planner_agent, supervisor_agent
from .bimanual_vla import BimanualVLA

logger = logging.getLogger("fastbot.goai.fastmind_app")

# 卡住判定：近 N 步动作幅值均值低于该阈值视为 stuck
_STUCK_MAG_THRESHOLD = 0.005
_STUCK_WINDOW = 5


def build_goai_app(policy: Optional[BimanualVLA] = None, config: Optional[dict] = None) -> FastMind:
    """构建 FastMind 双臂操作应用（v3：双环双向协同）。

    Args:
        policy: 快环 VLA 策略（默认 InternVLA-A1.5）
        config: 应用配置（vla_frequency / stuck_threshold 等）

    Returns:
        FastMind 应用实例
    """
    config = config or {}
    vla_freq = float(config.get("vla_frequency", 10.0))
    stuck_threshold = float(config.get("stuck_threshold", _STUCK_MAG_THRESHOLD))
    policy = policy or BimanualVLA()

    app = FastMind()

    # ---- 慢环：planner + supervisor（真实 LLM / 规则兜底，事件驱动）----
    app.register_agent("planner", Agent(name="planner", func=planner_agent))
    app.register_agent("supervisor", Agent(name="supervisor", func=supervisor_agent))
    graph = Graph()
    graph.add_node("planner", AgentNode(app.get_agent("planner")))
    graph.add_node("supervisor", AgentNode(app.get_agent("supervisor")))
    graph.set_entry_point("planner")
    graph.add_edge("planner", "__end__")
    graph.add_edge("supervisor", "__end__")
    app.register_graph("main", graph)

    # ---- 快环：dual_arm_vla（InternVLA-A1.5，按频率调度）----
    async def dual_arm_vla(state: State, signal_bus) -> dict[str, list[float]]:
        llm = state.get("llm") or {}
        goal = llm.get("goal", "") or ""
        mode = llm.get("mode", "execute")

        images = signal_bus.read("images") or {}
        state_vec = signal_bus.read("state")
        if state_vec is None:
            state_vec = [0.0] * 14
        elif not isinstance(state_vec, list):
            state_vec = list(np.asarray(state_vec).reshape(-1))

        # 慢环 pause / done 指令 → 停止执行
        if mode in ("pause", "done"):
            zero = [0.0] * 14
            state.setdefault("vla", {})
            state["vla"]["status"] = "paused"
            state["vla"]["last_action"] = zero
            state["vla"]["updated_at"] = time.time()
            return {"left_arm": zero[:7], "right_arm": zero[7:]}

        # 观测未就绪（warmup 前）→ 输出零动作
        if not images or "cam_high" not in images:
            zero = [0.0] * 14
            return {"left_arm": zero[:7], "right_arm": zero[7:]}

        # 慢环模式调节 prompt（retry 时强调更小心）
        if mode == "retry":
            goal = f"{goal} (be very careful and precise, re-attempt steadily)"
        elif mode == "execute":
            goal = goal

        prompt = goal
        scene = state.get("scene") or {}
        if scene.get("observed"):
            prompt = f"{goal}. Scene: {scene.get('observed')}"

        encoded = {"images": images, "state": state_vec, "prompt": prompt}
        actions = policy.predict(encoded, prompt)
        actions = np.asarray(actions, dtype=np.float32).reshape(-1, policy.action_dim)
        if actions.shape[0] == 0:
            actions = np.zeros((1, policy.action_dim), dtype=np.float32)

        step = actions[0]
        left = [float(v) for v in step[:7]]
        right = [float(v) for v in step[7:14]]

        # ---- 快环 → 慢环 反馈（双向协同核心）----
        state.setdefault("vla", {})
        vla = state["vla"]
        vla["last_action"] = [float(v) for v in step]
        vla["updated_at"] = time.time()
        vla["mode"] = mode
        # 动作幅值（卡住检测）
        mag = float(np.mean(np.abs(step)))
        hist = list(vla.get("mag_history", []))[-_STUCK_WINDOW:]
        hist.append(mag)
        vla["mag_history"] = hist
        vla["action_mag"] = mag
        # 卡住判定（供 supervisor 消费）
        if len(hist) >= 3:
            vla["status"] = "stuck" if np.mean(hist[-3:]) < stuck_threshold else "executing"
        else:
            vla["status"] = "executing"

        return {"left_arm": left, "right_arm": right}

    app.register_vla("dual_arm_vla", VLAConfig(
        name="dual_arm_vla",
        func=dual_arm_vla,
        frequency=vla_freq,
        input_signals=["images", "state"],
    ))

    # ---- Action Channel：左臂 / 右臂 ----
    app.register_vla_action("left_arm", VLAActionNode(
        name="left_arm",
        func=lambda action: action,
        action_space=ActionSpace(7, low=[-3.14] * 6 + [-1.0], high=[3.14] * 6 + [1.0]),
    ))
    app.register_vla_action("right_arm", VLAActionNode(
        name="right_arm",
        func=lambda action: action,
        action_space=ActionSpace(7, low=[-3.14] * 6 + [-1.0], high=[3.14] * 6 + [1.0]),
    ))

    return app
