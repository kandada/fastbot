"""LLM Slow Loop: DeepSeek 双臂任务规划器 + 执行监督（真实 LLM）。

从环境变量读取 API 配置（不写入代码）：
    LLM_API_KEY      DeepSeek API key
    LLM_API_URL      API base url（默认 https://api.deepseek.com/v1）
    LLM_MODEL_NAME   模型名（默认 deepseek-chat）

双环协同设计（v3）：
    [慢环 → 快环] planner 把任务解析为结构化规划写入 State Blackboard：
        state["llm"]["goal"]        当前目标（VLA 拼进 prompt）
        state["llm"]["sub_goals"]   子目标序列
        state["llm"]["mode"]        execute / retry / pause / done
        state["llm"]["speed"]       速度 / 力度调节
        state["llm"]["urgency"]     紧急度
        state["llm"]["progress"]    子目标进度索引
    [快环 → 慢环] VLA 把执行状态写回黑板：
        state["vla"]["status"]      executing / stuck
        state["vla"]["action_mag"]  近 N 步动作幅值（检测卡住）
        慢环 supervisor 消费这些反馈：卡住 → 切 retry 并重规划；子目标完成 → 推进进度。
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Optional

logger = logging.getLogger("fastbot.goai.planner")

_API_KEY = os.getenv("LLM_API_KEY", "").strip()
_API_URL = os.getenv("LLM_API_URL", "https://api.deepseek.com/v1").strip()
_MODEL = os.getenv("LLM_MODEL_NAME", "deepseek-chat").strip()

# 无 API key 时的规则兜底（评测环境不保证有外网）
_MOCK_MODE = not (_API_KEY.startswith("sk-"))

# RoboDojo Generalization 任务提示词（LLM 无法联网时兜底）
_TASK_GOAL_HINTS: dict[str, str] = {
    "stack_bowls": "stack the bowls into a tower",
    "push_T": "push the T-shaped object to the target position",
    "pack_objects_into_box": "pack the scattered objects into the box",
    "fold_clothes": "fold the clothes neatly",
    "hang_mugs": "hang the mugs on the rack",
    "sweep_blocks": "sweep the blocks to the target area",
    "pour_liquid_into_cup": "pour liquid from the bottle into the cup",
    "make_toast": "make toast following the recipe",
    "arrange_largest_number": "arrange the number blocks in descending order",
    "sort_nesting_dolls_by_size": "sort the nesting dolls by size and stack them",
    "store_laptop_and_headphones": "store the laptop and headphones into their places",
    "stack_blocks": "stack the blocks into a tower",
}

_PLANNER_SYSTEM_PROMPT = (
    "You are the slow-loop planner of a bimanual robot manipulation system. "
    "Given a task instruction, produce a JSON plan with keys: "
    '"goal" (one concise sentence the VLA should follow), '
    '"sub_goals" (list of 2-4 ordered sub-steps), '
    '"mode" ("execute"|"retry"|"wait"), '
    '"speed" (0.2-1.0), "urgency" (1-3). '
    "Output ONLY valid JSON, no extra text."
)

# 慢环监督：根据快环反馈调整（卡住时切换策略）
_SUPERVISOR_SYSTEM_PROMPT = (
    "You are the supervisor of a bimanual robot manipulation system. "
    "The VLA fast loop reports its execution status. Decide whether to: "
    '"continue" (keep current goal), "retry" (re-attempt with adjusted goal, '
    'give a more careful/rephrased instruction), "progress" (advance to the '
    'next sub-goal), or "done" (task appears complete). '
    'Output ONLY valid JSON with keys: {"decision":"continue|retry|progress|done", '
    '"goal":"<adjusted instruction if retry, else current goal>", "note":"<short reason>"}. '
    "If stuck and the action is barely moving, choose retry."
)


def _fallback_plan(task_name: str, instruction: str) -> dict:
    hint = _TASK_GOAL_HINTS.get(task_name, "")
    goal = instruction.strip() or hint or (task_name or "complete the manipulation task")
    return {
        "goal": goal,
        "sub_goals": [goal],
        "mode": "execute",
        "speed": 0.6,
        "urgency": 1,
    }


async def planner_agent(state: dict, event=None) -> dict:
    """FastMind Agent 慢环：解析指令 → 写入黑板。"""
    state.setdefault("llm", {})

    text = ""
    task_name = ""
    if event and event.payload:
        text = event.payload.get("text", "") or event.payload.get("instruction", "")
        task_name = event.payload.get("task_name", "")

    plan = await _call_llm(task_name, text)
    state["llm"]["goal"] = plan.get("goal", "")
    state["llm"]["sub_goals"] = plan.get("sub_goals", [])
    state["llm"]["mode"] = plan.get("mode", "execute")
    state["llm"]["speed"] = float(plan.get("speed", 0.6))
    state["llm"]["urgency"] = int(plan.get("urgency", 1))
    state["llm"]["task_name"] = task_name
    state["llm"]["planner"] = "deepseek" if not _MOCK_MODE else "rule-fallback"
    state["llm"]["progress"] = 0
    state["llm"]["updated_at"] = time.time()

    logger.info("[planner] mode=%s planner=%s goal=%s", state["llm"]["mode"], state["llm"]["planner"], state["llm"]["goal"])
    return {"messages": [{"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)}]}


async def supervisor_agent(state: dict, event=None) -> dict:
    """慢环监督：消费快环反馈，决定是否重规划 / 调整 / 推进。"""
    state.setdefault("llm", {})
    llm = state["llm"]
    vla = state.get("vla") or {}

    # 未初始化 → 保持
    if not llm.get("goal"):
        return {"messages": [{"role": "assistant", "content": '{"decision":"continue"}'}]}

    task_name = llm.get("task_name", "")
    sub_goals = llm.get("sub_goals", []) or []
    progress = int(llm.get("progress", 0))
    status = vla.get("status", "executing")
    action_mag = float(vla.get("action_mag", 0.0))
    last_action = vla.get("last_action", [0.0] * 14)

    decision = "continue"
    note = "normal execution"
    new_goal = llm.get("goal", "")
    should_call_llm = False

    # 规则判定 + LLM 精调（卡住/异常时让 LLM 重新表述）
    if status == "stuck" or (action_mag < 0.01 and llm.get("mode") == "execute"):
        decision = "retry"
        note = "VLA reports stuck / action magnitude too small"
        should_call_llm = True
        llm["mode"] = "retry"
    elif progress < len(sub_goals) - 1 and action_mag > 0.05:
        # 当前子目标持续有动作 → 可能接近完成，尝试推进（由 LLM 判断）
        should_call_llm = True

    if should_call_llm and not _MOCK_MODE:
        adj = await _supervise_llm(task_name, new_goal, decision, note)
        if adj:
            decision = adj.get("decision", decision)
            new_goal = adj.get("goal", new_goal)
            note = adj.get("note", note)

    # 依据 decision 更新黑板
    if decision == "retry":
        llm["goal"] = new_goal or llm.get("goal", "")
        llm["mode"] = "retry"
    elif decision == "progress":
        next_idx = min(progress + 1, len(sub_goals) - 1)
        llm["progress"] = next_idx
        if sub_goals:
            llm["goal"] = sub_goals[next_idx]
        llm["mode"] = "execute"
    elif decision == "done":
        llm["mode"] = "done"
        llm["goal"] = f"{llm.get('goal', '')}. Task may be complete."
    else:  # continue
        llm["mode"] = "execute"

    llm["supervisor"] = "deepseek" if (should_call_llm and not _MOCK_MODE) else "rule"
    llm["supervisor_note"] = note
    llm["updated_at"] = time.time()

    logger.info("[supervisor] decision=%s note=%s goal=%s", decision, note, llm.get("goal"))
    return {"messages": [{"role": "assistant", "content": json.dumps({"decision": decision, "note": note})}]}


async def _supervise_llm(task_name: str, goal: str, decision: str, note: str) -> Optional[dict]:
    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=_API_KEY, base_url=_API_URL)
        resp = await client.chat.completions.create(
            model=_MODEL,
            messages=[
                {"role": "system", "content": _SUPERVISOR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Task: {task_name}\nCurrent goal: {goal}\n"
                        f"Proposed decision: {decision} ({note}). "
                        "If retry, rephrase the goal into a clearer, more careful instruction."
                    ),
                },
            ],
            temperature=0.2,
            max_tokens=600,
        )
        content = (resp.choices[0].message.content or "").strip()
        if not content:
            return None
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        return json.loads(content)
    except Exception as e:  # noqa: BLE001
        logger.warning("[supervisor] LLM call failed (%s); using rule decision", e)
        return None


async def _call_llm(task_name: str, instruction: str) -> dict:
    if _MOCK_MODE:
        return _fallback_plan(task_name, instruction)

    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=_API_KEY, base_url=_API_URL)
        resp = await client.chat.completions.create(
            model=_MODEL,
            messages=[
                {"role": "system", "content": _PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": f"Task name: {task_name}\nInstruction: {instruction or task_name}"},
            ],
            temperature=0.2,
            max_tokens=800,
        )
        content = resp.choices[0].message.content or ""
        content = content.strip()
        if not content:
            raise ValueError("LLM returned empty content")
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:]
        plan = json.loads(content)
        return {
            "goal": str(plan.get("goal", "")),
            "sub_goals": [str(s) for s in plan.get("sub_goals", [])],
            "mode": str(plan.get("mode", "execute")),
            "speed": float(plan.get("speed", 0.6)),
            "urgency": int(plan.get("urgency", 1)),
        }
    except Exception as e:  # noqa: BLE001
        logger.warning("[planner] LLM call failed (%s); using rule fallback", e)
        return _fallback_plan(task_name, instruction)
