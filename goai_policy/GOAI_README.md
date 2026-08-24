# FastBot × FastMind GOAI 评测说明（v3：快慢双环双向协同）

> 参赛队伍：fastmind | 联系人：谢福金

本目录（`fastbot/goai_policy/`）是 **FastBot 的 GOAI 双臂赛题评测策略模块**，
以 **FastMind 双环架构**为评测主体，实现 **LLM 慢环 与 VLA 快环的双向协同**，
对接官方 RoboDojo + XPolicyLab 评测体系。

---

## 一、架构：快慢双环如何双向协同

### 1. 整体结构

```
┌─────────────────────────── LLM 慢环（事件驱动）──────────────────────────┐
│  planner_agent（规划）：                                                   │
│  · 解析任务指令 → 结构化规划（goal / sub_goals / mode / speed / urgency）  │
│  supervisor_agent（监督）：                                               │
│  · 消费快环反馈 → 决策 continue / retry / progress / done                  │
└──────────────┬───────────────────────────────┬──────────────────────────┘
               ▼ 写                          ▲ 读
┌────────────── State Blackboard（共享黑板） ──┐
│  state["llm"]  慢环决策（goal / sub_goals /  │
│                 mode / progress / speed）    │
│  state["vla"]  快环反馈（status / action_mag │
│                 / last_action / mag_history）│
│  state["scene"] 观测场景摘要                  │
└──────────────┬──────────────────────────────┘
               ▼ 读                          ▲ 写
┌───────────────────── VLA 快环（10Hz）─────────────────────────────────┐
│  dual_arm_vla（InternVLA-A1.5 真实 VLA）                               │
│  · 读黑板 goal/mode + signal_bus 观测 → 14 维双臂关节动作               │
│  · 每次推理后回写状态到黑板（快环 → 慢环反馈）                           │
└──────────────┬──────────────────────────────────────────────────────┘
               ▼ 路由
┌─────────────────────── Action Channel ───────────────────────────────┐
│  left_arm（7 维：6关节+夹爪） → 评测端执行                              │
│  right_arm（7 维：6关节+夹爪）                                         │
└──────────────────────────────────────────────────────────────────────┘
```

### 2. 双向协同机制（v3 核心增强）

| 方向 | 路径 | 说明 |
|---|---|---|
| **慢环 → 快环** | 黑板 `state["llm"]` | planner 写 goal/sub_goals/mode；supervisor 按反馈切换 retry/progress/done，更新黑板 goal |
| **快环 → 慢环** | 黑板 `state["vla"]` | dual_arm_vla 每次推理后回写 `action_mag`（动作幅值）、`status`（stuck/executing）、`last_action`、`mag_history`（卡住检测窗口） |
| **闭环** | supervisor 消费 `state["vla"]` | 卡住（动作幅值持续 < 0.005）→ 触发 LLM 重新表述更精确的目标（retry）；持续推进 → LLM 判断是否推进下一子目标 |

### 3. 协同示例（实测）

```
# 正常执行
[FastBot_GOAI][step] mode=execute vla_status=executing goal='Stack the bowls neatly on top of each other'

# 卡住 → 慢环重规划（LLM 重新表述目标）
supervisor decision=retry note='Previous attempt was stuck...'
goal → 'Carefully lift the top bowl and align its base directly over the center of the bottom bowl,
        then lower it slowly until it is fully seated and stable.'
```

---

## 二、文件说明

| 文件 | 作用 |
|---|---|
| `model.py` | XPolicyLab 评测适配器（ModelTemplate：update_obs / get_action / prepare_case / reset），评测入口 |
| `fastmind_app.py` | FastMind 双环应用组装（planner + supervisor 慢环 + dual_arm_vla 快环 + Action Channel） |
| `planner.py` | LLM 慢环：planner_agent（DeepSeek 规划）+ supervisor_agent（DeepSeek 监督），规则兜底 |
| `bimanual_vla.py` | VLA 快环：InternVLA-A1.5 双臂推理（懒加载，环境变量指定 checkpoint） |
| `deploy.yml` | 运行时配置（action_type=joint, eval_batch=true, vla_frequency=10） |
| `install.sh` | 环境安装（Python 3.11 + torch + fastmind + fastbot + InternVLA-A1.5） |
| `deploy.sh` / `eval.sh` | 单机启动 / 单任务评测 |
| `setup_eval_policy_server.sh` / `setup_eval_env_client.sh` | 评测端 server / client 启动 |
| `download_checkpoints.sh` | ModelScope 下载 + SHA-256 校验 |

## 三、环境变量（不写入代码）

| 变量 | 用途 |
|---|---|
| `LLM_API_KEY` | DeepSeek API key（慢环规划 + 监督，真实 LLM） |
| `LLM_API_URL` | DeepSeek API base url（默认 https://api.deepseek.com/v1） |
| `LLM_MODEL_NAME` | 模型名（默认 deepseek-chat；deepseek-v4-flash 已实测可用，planner max_tokens=800） |
| `INTERNVLA_CKPT_PATH` | InternVLA-A1.5 checkpoint 目录（快环 VLA） |
| `INTERNVLA_VLM_PATH` | Qwen3.5-2B VLM 骨干本地目录（大陆离线推荐） |
| `FASTMIND_BIMANUAL_BACKEND` | InternVLA-A1.5 后端 model.py 所在目录 |

## 四、Checkpoint（ModelScope 下载，国内可达）

| 模型 | 下载地址（ModelScope） | 文件 | SHA-256 |
|---|---|---|---|
| InternVLA-A1.5-RoboDojo（VLA 快环） | `https://modelscope.cn/models/InternRobotics/InternVLA-A1.5-RoboDojo` | `model.safetensors`（5,385,900,721 字节 ≈ 5.4GB） | `88bac507e4e184698d0e5dd5a3d09b565626b197917cf671dcfb83e30cc8db46` |
| Qwen3.5-2B（VLM 骨干） | `https://modelscope.cn/models/Qwen/Qwen3.5-2B` | `model.safetensors-00001-of-00001.safetensors`（4,548,221,488 字节 ≈ 4.5GB） | `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1` |

**一键下载（自动校验 SHA-256）：**

```bash
bash download_checkpoints.sh    # 下载到 ./checkpoints 并校验
```

**权重放置路径（部署时）：**

```text
<RoboDojo 工作区根>/XPolicyLab/policy/FastBot_GOAI/
└── checkpoints/
    ├── internvla_a15_robodojo_60k/   # InternVLA-A1.5（model.safetensors / config.json / stats.json）
    └── Qwen3.5-2B/               # Qwen3.5-2B VLM 骨干
```

> 部署时通过 `INTERNVLA_CKPT_PATH` / `INTERNVLA_VLM_PATH` 环境变量指定实际路径（可用任意路径，不必在 checkpoints/ 下）。

### 模型选型演进（探索过程）

模型选型经历了**有依据的两阶段探索**：

- **第一阶段（v2/v3，RoboTwin checkpoint，stats_key=aloha）**：RoboTwin 2.0 是双臂操作
  主流公开基准，`InternVLA-A1.5-RoboTwin` 为其官方双臂 SFT 权重（14 维动作，与评测机器人
  维度一致），且 ModelScope 国内可下载——选它先验证 FastMind 双环链路端到端可用。
- **第二阶段（v4，RoboDojo checkpoint，stats_key=unified_robot）**：GOAI 评测环境为
  RoboDojo / arx_x5，XPolicyLab 官方适配器即以 `hxma/internvla_a15_robodojo_60k`
  （RoboDojo 原生训练）为评测示例——按官方配置切换，使快环与评测环境完全匹配。

两次迭代中框架/适配代码零改动，仅更换 checkpoint + stats_key —— 既验证了 FastMind
"模型热替换、零重训"能力，也符合"先验框架、后配评测环境"的合理选型路径。

## 五、部署与评测

```bash
# 1. 安装环境
cd fastbot/goai_policy
bash install.sh

# 2. 下载 checkpoint（ModelScope）
bash download_checkpoints.sh

# 3. 设置环境变量
export LLM_API_KEY="sk-..."
export LLM_API_URL="https://api.deepseek.com/v1"
export LLM_MODEL_NAME="deepseek-v4-flash"
export INTERNVLA_CKPT_PATH=".../internvla_a15_robodojo_60k"
export INTERNVLA_VLM_PATH=".../Qwen3.5-2B"
export FASTMIND_BIMANUAL_BACKEND=".../XPolicyLab/policy/InternVLA_A1_5"

# 4. 本地冒烟（EVAL_ENV_TYPE=debug，不连仿真）
export EVAL_ENV_TYPE=debug
bash eval.sh RoboDojo stack_bowls fastbot_goai arx_x5 joint 0 0 0 <policy_env> <eval_env>

# 5. 评测（RoboDojo 工作区，24 个配置）
cd <RoboDojo 工作区>
bash scripts/robodojo.sh smoke \
  --dimension generalization \
  --policy-dir <本包>/fastbot/goai_policy \
  --ckpt fastbot_goai \
  --policy-env fastbot_goai \
  --eval-env RoboDojo \
  --action-type joint \
  --eval-num 1
```

## 六、本机实测结果（RTX 4090 24GB）

| 项目 | 结果 |
|---|---|
| 慢环规划 | DeepSeek 真实规划（planner=deepseek，goal/sub_goals 结构化输出） |
| 慢环监督 | DeepSeek 真实监督（supervisor=deepseek，stuck→retry 重新表述目标，实测通过） |
| 快环 VLA | InternVLA-A1.5 推理 0.78s / chunk，[20,14] 输出，14 维双臂动作 |
| 双环协同 | 快环回写 action_mag/status → 慢环消费 → 更新黑板 goal，闭环验证通过 |
| websocket 评测链路 | XPolicyLab debug client 多 episode 通过（batch 模式） |
| 环境 | Python 3.11 / PyTorch 2.10.0 (CUDA 12.8) / transformers 5.2.0 / fastmind 0.2.6 |

> 完整运行日志见根目录 `RUN_LOG.md`。
