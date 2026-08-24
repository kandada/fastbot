# FastBot goai_policy — 双臂操作评测策略模块（FastMind 双环）

`goai_policy/` 是 FastBot 的一个独立子模块，演示如何用 **FastMind 双环架构**搭建一个
**双臂机器人操作策略**，并接入机器人评测/仿真体系。

它是 FastBot 里"从人形导航扩展到大臂操作"的示例：同一套 FastMind 框架，
换 VLA 模型、换机器人本体即可复用。

---

## 一、这个模块是什么

一个以 **FastMind 框架为编排核心**的双臂操作策略：

```
LLM 慢环（规划 + 监督）  ⇄  State Blackboard  ⇄  VLA 快环（双臂推理）
        │                                              │
        │     共享黑板（goal / 反馈 / 进度）             │
        └──────────────────────────────────────────────┘
                              │
                        Action Channel（左臂 / 右臂）
```

- **慢环**（`planner.py`）：用 LLM（默认 DeepSeek）把任务指令解析成结构化规划
  （goal / sub_goals / mode），并**监督**快环执行 —— 快环卡住时重新表述目标（retry），
  持续推进时推进子目标。
- **快环**（`bimanual_vla.py`）：加载一个真实 VLA 模型（默认 InternVLA-A1.5），
  根据黑板上的目标和实时观测，输出 14 维双臂关节动作（左臂 6 + 夹爪 1 + 右臂 6 + 夹爪 1）。
- **双环协同**：快环每次推理后把动作幅值、是否卡住回写黑板；慢环监督器消费这些反馈，
  动态调整目标与执行模式 —— 这是 FastMind 论文所述"快慢循环通过共享状态相互影响、
  共同逼近真实目标"的完整实现。

## 二、文件结构

| 文件 | 作用 |
|---|---|
| `model.py` | 评测适配器：实现 XPolicyLab `ModelTemplate` 接口（`update_obs` / `get_action` / `prepare_case` / `reset`），是外部评测/仿真的入口 |
| `fastmind_app.py` | 用 FastMind 组装双环应用（注册 planner + supervisor 慢环、dual_arm_vla 快环、Action Channel） |
| `planner.py` | LLM 慢环：`planner_agent`（规划）+ `supervisor_agent`（监督），无 API key 时规则兜底 |
| `bimanual_vla.py` | VLA 快环：InternVLA-A1.5 双臂推理（懒加载），通过环境变量指定模型路径 |
| `deploy.yml` | 运行时配置（动作类型、频率、batch 等） |
| `install.sh` | 环境安装（Python 3.11 + torch + transformers + fastmind + fastbot） |
| `eval.sh` / `deploy.sh` / `setup_eval_*.sh` | 评测启动脚本 |
| `download_checkpoints.sh` | 下载模型权重（InternVLA-A1.5-RoboDojo 走 hf-mirror，Qwen3.5-2B 走 ModelScope）+ SHA-256 校验 |
| `GOAI_README.md` | GOAI 2026 赛事评测的详细说明 |

## 三、快速上手

### 1. 安装

```bash
cd fastbot/goai_policy
bash install.sh          # 创建 Python 3.11 环境并安装依赖
```

### 2. 配置环境变量（不写入代码）

```bash
# 慢环 LLM（DeepSeek）
export LLM_API_KEY="sk-..."
export LLM_API_URL="https://api.deepseek.com/v1"
export LLM_MODEL_NAME="deepseek-chat"        # 或 deepseek-v4-flash

# 快环 VLA（InternVLA-A1.5-RoboDojo，RoboDojo 原生训练）
export INTERNVLA_CKPT_PATH="/abs/path/.../internvla_a15_robodojo_60k"   # 模型权重
export INTERNVLA_VLM_PATH="/abs/path/.../Qwen3.5-2B"               # VLM 骨干
export FASTMIND_BIMANUAL_BACKEND="/abs/path/.../InternVLA_A1_5"     # 后端代码目录
```

### 3. 下载模型

```bash
bash download_checkpoints.sh
```

### 4. 启动评测 / 仿真

```bash
# 冒烟测试（不连仿真，验证双环链路）
export EVAL_ENV_TYPE=debug
bash eval.sh RoboDojo stack_bowls fastbot_goai arx_x5 joint 0 0 0 <policy_env> <eval_env>

# 完整评测（RoboDojo 24 个双臂任务）
cd <RoboDojo 工作区>
bash scripts/robodojo.sh smoke --dimension generalization \
  --policy-dir <本包>/fastbot/goai_policy --ckpt fastbot_goai \
  --policy-env fastbot_goai --eval-env RoboDojo --action-type joint --eval-num 1
```

## 四、如何替换 VLA 模型 / 适配其他机器人

FastMind 的"模型热替换"优势在本模块直接体现：

**替换 VLA 模型**：改写 `bimanual_vla.py` 中的 `BimanualVLA.predict()`，
加载你自己的 VLA，输入 `(images, state, prompt)`，输出 `[chunk, 14]` 动作即可。
慢环、黑板、Action Channel、评测接口都不用改。

**适配其他双臂机器人**：
- 动作维度改 `model.py` 中 `robot_action_dim_info`（如 `arm_dim=[6,6], ee_dim=[1,1]` → 14 维）
- 相机名称改 `bimanual_vla.py` 的 `encode_obs()` 候选列表
- 动作通道在 `fastmind_app.py` 的 `ActionSpace` 调整

### 实测案例：RoboTwin → RoboDojo 一键切换（模型热替换）

本项目真实经历了两次 VLA checkpoint 迭代，完整验证了 FastMind 的"模型热替换"能力：

| 版本 | VLA checkpoint | stats_key | 说明 |
|---|---|---|---|
| v2/v3 | InternVLA-A1.5-RoboTwin | `aloha` | RoboTwin 2.0 官方双臂 SFT，验证双环链路 |
| v4 | InternVLA-A1.5-RoboDojo | `unified_robot` | RoboDojo 原生训练，对接评测环境 |

**切换成本：只改 2 个配置项，代码零改动。**

```bash
# 仅这两处变化：
# 1) deploy.yml:  stats_key: aloha → unified_robot
# 2) 环境变量:     INTERNVLA_CKPT_PATH 指向新 checkpoint
```

**为什么这样迭代是合理的**：两个 checkpoint 同为 InternVLA-A1.5 架构、同为 14 维双臂动作，
维度完全兼容，故切换零代码成本。RoboTwin 版用于先验证框架链路（ModelScope 国内可下载、
便于快速跑通）；RoboDojo 版为评测环境（RoboDojo/arx_x5）同源训练，用于最大化任务成功率。
这是"先验框架、后配评测环境"的合理路径，也顺带实证了 FastMind 换模型不换框架的工程能力。

LLM 慢环（DeepSeek 规划 + 监督）、VLA 快环调度、State Blackboard、Action Channel、
XPolicyLab 评测接口全部不变 —— 这就是 FastMind"换模型不换框架"的工程化证明。

## 五、依赖

- [FastMind](https://github.com/kandada/fastmind) ≥ 0.2.6（双环架构框架，本模块的编排核心）
- Python 3.11 / PyTorch 2.10.0 (CUDA 12.8) / transformers 5.2.0
- InternVLA-A1.5（默认快环 VLA）与 Qwen3.5-2B（VLM 骨干）
- XPolicyLab（评测接口，RoboDojo 评测体系）

## 六、实测表现

在 RTX 4090（24GB）上：慢环规划/监督用真实 DeepSeek LLM；快环 InternVLA-A1.5
推理 0.78s/动作 chunk（20 步）；双环闭环（卡住→重新表述目标→重试）验证通过；
XPolicyLab websocket 评测链路多 episode 通过（batch 模式）。详见 `GOAI_README.md`。
