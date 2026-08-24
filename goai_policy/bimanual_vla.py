"""Bimanual VLA Fast Loop: InternVLA-A1.5 双臂操作推理（真实 VLA）。

作为 FastMind 双环架构的快环，从 State Blackboard 读 goal、从 signal_bus 读观测，
输出 14 维双臂关节动作（左臂 6 + 夹爪 1 + 右臂 6 + 夹爪 1）。

模型通过环境变量懒加载：
    INTERNVLA_CKPT_PATH    InternVLA-A1.5 checkpoint 目录（model.safetensors/config.json/stats.json）
    INTERNVLA_VLM_PATH     Qwen3.5-2B VLM 骨干本地目录（可选，大陆离线推荐）
    FASTMIND_BIMANUAL_MODEL  可替换为其他双臂 VLA 后端（热替换）
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("fastbot.goai.bimanual_vla")

# ---- 模型懒加载（首次调用时才加载，避免无 GPU 环境下 import 失败）----
_internvla_backend: Any = None
_internvla_lock = threading.Lock()


def _resolve_backend_source() -> Path:
    """返回 InternVLA-A1.5 后端 model.py 所在目录。

    优先级：
    1. FASTMIND_BIMANUAL_BACKEND 环境变量
    2. INTERNVLA_A15_DIR 环境变量
    3. 当前工作目录相对搜索（RoboDojo/XPolicyLab/policy/InternVLA_A1_5）
    """
    for env_key in ("FASTMIND_BIMANUAL_BACKEND", "INTERNVLA_A15_DIR"):
        override = os.environ.get(env_key)
        if override:
            p = Path(override)
            if (p / "model.py").is_file():
                return p
            raise FileNotFoundError(f"{env_key} model.py not found: {p}")

    # 相对当前工作目录（评测方通常在 RoboDojo 工作区根运行）
    for base in (Path.cwd(), Path.cwd().parent):
        cands = [
            base / "XPolicyLab" / "policy" / "InternVLA_A1_5",
            base / "RoboDojo" / "XPolicyLab" / "policy" / "InternVLA_A1_5",
        ]
        for cand in cands:
            if (cand / "model.py").is_file():
                return cand
    raise FileNotFoundError(
        "InternVLA-A1.5 backend not found. Set FASTMIND_BIMANUAL_BACKEND to the "
        "policy/InternVLA_A1_5 directory (containing model.py)."
    )


def _load_backend(model_cfg: Optional[dict] = None) -> Any:
    """加载 InternVLA-A1.5 Model 实例（进程内单例）。"""
    global _internvla_backend
    with _internvla_lock:
        if _internvla_backend is not None:
            return _internvla_backend

        backend_dir = _resolve_backend_source()
        model_py = backend_dir / "model.py"
        spec = importlib.util.spec_from_file_location("fastbot_goai_internvla15", model_py)
        module = importlib.util.module_from_spec(spec)
        if str(backend_dir) not in __import__("sys").path:
            __import__("sys").path.insert(0, str(backend_dir))
        spec.loader.exec_module(module)

        cfg = dict(model_cfg or {})
        cfg.setdefault("policy_name", "InternVLA_A1_5")
        cfg.setdefault("action_type", "joint")
        cfg.setdefault("stats_key", "unified_robot")
        cfg.setdefault("device", "cuda")
        cfg.setdefault("dtype", "float32")
        cfg.setdefault("inference_backend", "standard")
        cfg.setdefault("resize_size", 224)
        cfg.setdefault("infer_horizon", 20)
        cfg.setdefault("action_horizon_size", 50)
        cfg.setdefault("action_mode", "delta")
        cfg.setdefault("tokenize_state", True)
        cfg.setdefault("max_state_dim", 32)
        cfg.setdefault("max_action_dim", 32)
        cfg.setdefault("task_name", "bimanual_task")

        # checkpoint 路径解析
        ckpt = (
            os.environ.get("INTERNVLA_CKPT_PATH")
            or model_cfg.get("ckpt_path")
        )
        if not ckpt:
            raise ValueError(
                "INTERNVLA_CKPT_PATH env var or ckpt_path config is required "
                "for the InternVLA-A1.5 bimanual VLA."
            )
        cfg["ckpt_path"] = str(ckpt)

        logger.info("[bimanual_vla] loading InternVLA-A1.5 from %s", backend_dir)
        _internvla_backend = module.Model(cfg)
        logger.info("[bimanual_vla] InternVLA-A1.5 loaded")
        return _internvla_backend


def _extract_image(vision: dict, candidate_names):
    for name in candidate_names:
        cam = vision.get(name)
        if cam is None:
            continue
        if isinstance(cam, dict):
            img = cam.get("color", cam.get("rgb"))
        else:
            img = cam
        if img is None:
            continue
        img = np.asarray(img)
        if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
            img = np.transpose(img, (1, 2, 0))
        if img.ndim == 3 and img.shape[-1] == 3:
            return img.astype(np.uint8)
    return None


def _pack_state(state: dict, action_dim: int = 14) -> list:
    """评测观测 state → 14 维向量（左臂6+夹爪1+右臂6+夹爪1）。"""
    arm = 6
    ee = 1
    left_arm = np.asarray(state.get("left_arm_joint_state", np.zeros(arm)), dtype=np.float32)
    left_ee = np.asarray(state.get("left_ee_joint_state", np.zeros(ee)), dtype=np.float32)
    right_arm = np.asarray(state.get("right_arm_joint_state", np.zeros(arm)), dtype=np.float32)
    right_ee = np.asarray(state.get("right_ee_joint_state", np.zeros(ee)), dtype=np.float32)
    return np.concatenate([left_arm, left_ee, right_arm, right_ee]).astype(np.float32).tolist()


def _extract_instruction(obs: dict) -> str:
    for key in ("instruction", "instructions", "prompt", "task"):
        v = obs.get(key)
        if isinstance(v, (list, tuple)):
            v = v[0] if v else None
        if v:
            return str(v)
    return ""


def encode_obs(obs: dict) -> dict:
    """评测观测 → InternVLA-A1.5 后端输入结构。"""
    vision = obs.get("vision", {})
    images = {}
    for cam, cands in (
        ("cam_high", ("cam_high", "cam_head", "head_camera", "top_camera")),
        ("cam_left_wrist", ("cam_left_wrist", "left_camera", "left_wrist", "wrist_left")),
        ("cam_right_wrist", ("cam_right_wrist", "right_camera", "right_wrist", "wrist_right")),
    ):
        img = _extract_image(vision, cands)
        if img is not None:
            images[cam] = img
    if not images:
        raise ValueError("bimanual_vla requires camera images in observation['vision'].")
    state = _pack_state(obs.get("state", {}))
    prompt = _extract_instruction(obs)
    return {"images": images, "state": state, "prompt": prompt}


class BimanualVLA:
    """双臂操作 VLA 快环（真实 InternVLA-A1.5 推理）。"""

    def __init__(self, model_cfg: Optional[dict] = None, action_dim: int = 14):
        self._cfg = dict(model_cfg or {})
        self.action_dim = action_dim
        self._backend = None

    def ensure_loaded(self) -> Any:
        if self._backend is None:
            self._backend = _load_backend(self._cfg)
        return self._backend

    def predict(self, encoded_obs: dict, prompt: str = "") -> np.ndarray:
        """推理一个动作 chunk（[chunk, 14]）。"""
        backend = self.ensure_loaded()
        obs = dict(encoded_obs)
        if prompt:
            obs["prompt"] = prompt
        backend.update_obs(obs)
        raw = backend.infer()
        actions = np.asarray(raw, dtype=np.float32).reshape(-1, self.action_dim)
        return actions

    def reset(self) -> None:
        if self._backend is not None:
            self._backend.reset()

    @property
    def name(self) -> str:
        return "InternVLA-A1.5"
