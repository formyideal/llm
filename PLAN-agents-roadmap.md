# AI Agents 学习路线：Zero to Hero 之后（先 B 后 A）

> **B = Agent 工程**（能造出、能评测、能上线 agent）
> **A = 模型训练**（能训、能后训练、能针对 agent 做 RL）
> 前置：Karpathy *Neural Networks: Zero to Hero* 已完成
> 总周期：**20 周**（按每周 10–12 小时业余投入估算；全职可压缩到 10–12 周）
> 主线教材：CMU **11-768 AI Agents (Fall 2026)** — <https://www.cmu-agents.com/>

---

## 0. 本地已就绪的仓库

```
D:/git/myproject/llm/
├── PLAN-agents-roadmap.md      ← 本文件
├── slides/
│   └── 11-768/                 全部课件 PDF（14 份 / 830 页 / 63 MB）+ README 索引
└── repos/
    ├── assignment-1/           CMU 11-768 A1 · 手写 Agent Harness（ReAct）  ~876K  ✅ 含 chess_app 子模块
    ├── assignment-2/           CMU 11-768 A2 · 评测体系（数据可视化 agent）  ~33M
    ├── assignment-3/           CMU 11-768 A3 · scottyrl：Agent RL 训练框架  ~11M
    └── nanochat/               Karpathy · 端到端 LLM 训练（GPT-2 2 小时 $48）~1.7M
```

均为 `--depth 1` 浅克隆。需要完整历史或拉更新时：

```bash
cd D:/git/myproject/llm/repos/<repo>
git fetch --unshallow          # 补全历史
git pull                        # 或拉最新
```

---

## 1. 里程碑总表（先看这张）

| 周 | 阶段 | 周末交付物（可验证） | 对应作业/资源 |
|:--:|---|---|---|
| 1 | B | `Agent.build_prompt` + CodeAgent 提示词跑通 | A1 Part 1.1 |
| 2 | B | ReAct 循环 + 工具分发 + skill 加载，`make test` 基本全绿 | A1 Part 1.2–1.4 |
| 3 | B | **agent 能自己修好 SWE-bench 的 bug 并交出 patch** + 上下文压缩 | A1 Part 1.5 + Part 2 |
| 4 | B | ChessAgent 三套工具 + 观测 A/B 实验报告 → **A1 完成** | A1 Part 3 |
| 5 | B | validator v1：无参考答案下判 4 类错误 | A2 Part 1–2 |
| 6 | B | validator 泛化 + 端到端部署到 Modal | A2 Part 2 |
| 7 | B | ≥5 个自造任务 + Harbor 打包 + 报告 → **A2 完成** | A2 Part 3–4 |
| 8 | B | 自己的 agent 仓库（harness + eval + trace + A/B 实验记录） | B 阶段收官 |
| 9 | A | **nanochat 全流程跑通，能跟自己的 GPT-2 聊天** | nanochat `speedrun.sh` |
| 10 | A | 阶段拆解 + scaling 实验结论（val_bpb / CORE / MFU） | nanochat `--depth=12` |
| 11–13 | A | CS336 前三个作业测试全绿 | CS336 |
| 14–15 | A | 分布式训练跑通 + 最小 RLHF/DPO 实现 | CS336 后段 |
| 16 | A | `datagen.py` 轨迹→掩码 token 序列跑通 | A3 Part 1 |
| 17 | A | REINFORCE + GRPO 同步训练器，reward 上升 | A3 Part 2 |
| 18 | A | 异步 GRPO producer-consumer 训练器 | A3 Part 3 |
| 19 | A | 三组消融结论（group size / 同步vs异步 / importance weighting） | A3 Part 4 |
| 20 | A | TextCraft hero run + HF 导出 → **A3 完成，闭环形成** | A3 Part 5 |

**时间不够时的裁剪版**（最小可行路径，约 10 周）：
`W1–W4 (A1) → W5–W7 精简 (A2 只做 Part 1–2) → W9–W10 (nanochat) → W16–W18 (A3 Part 1–3)`

---

## 2. 资料索引：视频 / slides / 论文

### 2.1 视频（B 站中配，本计划主用）

**主链接**：<https://www.bilibili.com/video/BV1a6Yx62EH4/>
**语法**：`https://www.bilibili.com/video/BV1a6Yx62EH4/?p=<集数>`

- **p1–p11 = 中文配音版**（本课程已发布的全部 11 讲）
- **p12–p22 = 英文原声字幕版**（与 p1–p11 内容一一对应，术语更准）

| 集数（中配） | 英文原声 | 标题 | 官方 lecture | 本计划周次 |
|:--:|:--:|---|:--:|:--:|
| [p1](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=1) | p12 | 01｜什么是智能体？它们如何工作？ | 1a | W1 |
| [p2](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=2) | p13 | 02｜语言模型智能体的工具使用 | 1b | W1 |
| [p3](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=3) | p14 | 03｜智能体的长上下文建模 | 2a | W3 |
| [p4](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=4) | p15 | 04｜智能体的记忆与技能 | 2b | W3 |
| [p5](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=5) | p16 | 05｜规划、任务分解与多 agent 协作 | 3a | W4 |
| [p6](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=6) | p17 | 06｜面向编程与软件开发的 agent | 3b | W2 |
| [p7](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=7) | p18 | 07｜操作电脑的 agent | 4a | W6 |
| [p8](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=8) | p19 | 08｜监督微调 | 4b | W9 |
| [p9](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=9) | p20 | 09｜强化学习基础 | 5a | W16 |
| [**p10**](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=10) | p21 | **10｜深度研究** | 5b | **W5（必看）** |
| [p11](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=11) | p22 | 11｜高级强化学习算法 | 6a | W17 |

> ⚠️ 本课只更新到第 11 讲（前半学期）。**后半（RL Systems / Safety / OpenHands / LangGraph / Human-Agent Interaction / Tree Search）尚未发布**，跟进看官网或 YouTube。

### 2.2 官方 slides + YouTube 原版（全部 22 讲）

**📁 前 14 讲的课件已下载到本地：`D:/git/myproject/llm/slides/11-768/`**（索引见该目录的 `README.md`）。
下表的 `slides` 链接为官网原始地址，离线看用本地文件即可。

来源：<https://www.cmu-agents.com/> · 播放列表：<https://www.youtube.com/playlist?list=PLSN0qpDfUvTM>

| lecture | 日期 | 标题 | slides | YouTube |
|:--:|---|---|---|---|
| 1a | Aug 25 | Course Overview: What Is an Agent? |[pdf](https://www.cmu-agents.com/slides/lecture-01-agents.pdf)|[link](https://www.youtube.com/watch?v=UwfjzyLnvMg)|
| 1b | Aug 27 | Agent Capabilities 1: Tool Use |[pdf](https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf)|[link](https://www.youtube.com/watch?v=jXChFB4JSyw)|
| 2a | Sep 1 | Agent Capabilities 2: Context Management for Long-Context Agents |[pdf](https://www.cmu-agents.com/slides/lecture-03-long-context.pdf)|[link](https://www.youtube.com/watch?v=AiwCCvFW1uE)|
| 2b | Sep 3 | Agent Capabilities 3: Skills and Memory |[pdf](https://www.cmu-agents.com/slides/lecture-04-memory-and-skills.pdf)|[link](https://www.youtube.com/watch?v=6zigF2a-2Pw)|
| 3a | Sep 8 | Agent Capabilities 4: Planning, Task Decomposition, and Multi-Agent Coordination |[pdf](https://www.cmu-agents.com/slides/lecture-05-planning.pdf)|[link](https://www.youtube.com/watch?v=S8v-dR4s29M)|
| 3b | Sep 10 | Domains 1: Coding Agents |[pdf](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf)|[link](https://www.youtube.com/watch?v=1BWeH1oOM7k)|
| 4a | Sep 15 | Computer Use Agents（JY Koh）|[pdf](https://www.cmu-agents.com/slides/lecture-07-computer-use-agents.pdf)|[link](https://www.youtube.com/watch?v=jwGluLrrqjQ)|
| 4b | Sep 17 | Training 1: Supervised Fine-Tuning (SFT)（Yueqi Song）|[pdf](https://www.cmu-agents.com/slides/lecture-08-sft.pdf)|[link](https://www.youtube.com/watch?v=O3HSU0AoILc)|
| 5a | Sep 22 | Training 2: Reinforcement Learning Basics（Akari Asai）|[pdf](https://www.cmu-agents.com/slides/lecture-09-rl-basics.pdf)|[link](https://www.youtube.com/watch?v=paAcPaaYZGM)|
| **5b** | Sep 24 | **Domains 3: Deep Research Agents（Akari Asai，= B 站 p10）** |[pdf](https://www.cmu-agents.com/slides/lecture-10-deep-research-agents.pdf)|—|
| 6a | Sep 29 | Training 3: Advanced RL Algorithms |[pdf](https://www.cmu-agents.com/slides/lecture-11-rl-advanced.pdf)|—|
| 6b | Oct 1 | Training 4: RL Systems（Apurva Gandhi）|[pdf](https://www.cmu-agents.com/slides/lecture-12-rl-systems.pdf)|—|
| 7a | Oct 6 | Safety 1: Agent Safety |[pdf](https://www.cmu-agents.com/slides/lecture-13-agent-safety.pdf)|—|
| 7b | Oct 8 | Frameworks 1: OpenHands（Graham Neubig）|[pdf](https://www.cmu-agents.com/slides/lecture-14-openhands.pdf)|—|
| 9a | Oct 20 | Frameworks 2: LangGraph（Eric Wallace）|—|—|
| 9b | Oct 22 | Safety 2: Observability and Monitoring（Eric Wallace）|—|—|
| 10a | Oct 27 | Agents and the Future of Work（Zora Wang）|—|—|
| 10b | Oct 29 | Interaction 1: Multi-Agent Interaction（Saujas Vaduguru）|—|—|
| 12a | Nov 10 | Interaction 2: Human-Agent Interaction（Valerie Chen）|—|—|
| 12b | Nov 12 | Search 1: Reranking and Critic Models（JY Koh）|—|—|
| 13a | Nov 17 | Search 2: Tree Search（JY Koh）|—|—|
| 13b | Nov 19 | Guest Lecture（Karthik Narasimhan）|—|—|
| 14a | Nov 24 | Guest Lecture（Sasha Rush）|—|—|

### 2.3 核心论文（按需，不用全读）

- **W5（p10 深度研究）**：BrowseComp <https://arxiv.org/abs/2504.12516> · BrowseComp-Plus <https://arxiv.org/abs/2508.06600> · OpenScholar <https://www.nature.com/articles/s41586-025-10072-4> · DR Tulu <https://arxiv.org/abs/2511.19399> · Tongyi DeepResearch <https://arxiv.org/abs/2510.24701> · AgentIR <https://arxiv.org/abs/2603.04384>
- **W16–W18（RL）**：DeepSeekMath/GRPO <https://arxiv.org/abs/2402.03300> · ReST <https://arxiv.org/abs/2308.08998> · DrGRPO <https://arxiv.org/abs/2503.20783>
- **W2**：ReAct <https://arxiv.org/abs/2210.03629>

---

## 3. 阶段 B：Agent 工程（W1–W8）

> 阶段目标：**你能从零写出一个 agent，并且能客观判断它变好还是变坏。**
> 阶段铁律：**W1–W4 不允许使用 LangGraph / AutoGen / OpenHands 等框架**，先手写一遍。

### W1 · 消息结构与提示词构建　`A1 Part 1.1`

- [ ] 读 `repos/assignment-1/ASSIGNMENT.md` 的 Setup + Part 1，跑通环境
  ```bash
  cd D:/git/myproject/llm/repos/assignment-1
  make setup          # uv 环境 + chess_app 子模块校验（子模块已 clone）
  cp .env.example .env  # 填 OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL
  make doctor         # 不烧 token 的体检：子模块 / Modal 认证 / 模型端点
  make test           # 先看 TODO 导致的失败清单（离线、不花钱）
  ```
- [ ] 读 ReAct 论文（<https://arxiv.org/abs/2210.03629>）§2，理解 observation/reasoning/action 交替
- [ ] 看视频：[p1 什么是智能体](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=1) + [p2 工具使用](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=2)
- [ ] 实现 `Agent.build_prompt`（`src/assignment/agent/base.py`）：拼接 system → user → assistant → tool 消息序列，**必须是 domain-agnostic 的**
- [ ] 实现 `CodeAgent` 的 system prompt 与 task prompt（system prompt 必须原样包含 `<system_information>` JSON 块）
- [ ] 概念自检：能说清 `role` 的四种取值语义，以及为什么 `assistant` 后面必须跟 `tool` 或 `user`

**周末交付物**：`Agent.build_prompt` + CodeAgent 提示词完成，`make test` 中 Part 1.1 相关用例转绿。

### W2 · ReAct 主循环 + 工具执行 + skills　`A1 Part 1.2–1.4`

- [ ] 看视频：[p6 面向编程与软件开发的 agent](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=6)
- [ ] 实现 `Agent.run`：提示模型 → 解析 tool_calls → 执行 → 追加 observation → 循环；完成时置 `Agent.finished`；超 `step_limit` 抛 `StepLimitError`
- [ ] 实现 `CodeAgent.execute_tool_calls`：支持 `execute` / `send_message`，**一次响应里的多个 tool call 都要处理**；**畸形 JSON 和未知工具必须变成可恢复的 observation，不能抛异常**
- [ ] 实现 skill 加载 + `invoke_skill`（重复/畸形 skill 的处理）
- [ ] 处理 cleanup 与 trajectory 落盘（不要改课程提供的 logging/cleanup 代码）
- [ ] 读 `src/assignment/agent/chess_agent.py` 的接口，为 W4 做准备

**周末交付物**：`make test` 除 Part 2/3 的 TODO 外全绿；用 `make doctor` 确认能真实打通模型端点；能展示一段完整的 agent 轨迹（含一次"工具报错 → 模型自行纠正"）。

### W3 · 修好真实的 bug + 上下文压缩　`A1 Part 1.5 + Part 2`　🔥

- [ ] 看视频：[p3 长上下文建模](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=3) + [p4 记忆与技能](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=4)
- [ ] 让 CodeAgent 在 SWE-bench 实例（`tasks/swebench/django__django-15368/`）上跑出 patch，并**验证 patch 可 apply、FAIL_TO_PASS / PASS_TO_PASS 全过**
- [ ] Part 2：实现**上下文压缩**（compaction）
  - [ ] 触发条件（token 阈值）
  - [ ] **由模型生成摘要**（不是硬编码裁剪）
  - [ ] 压缩后原始 instructions 与最近完整 tool step 仍然有效
  - [ ] 产生可审计的 compaction 事件
- [ ] 写 **context 用量分析报告**：完整上下文 vs 压缩后 的 token 对比

**周末交付物**：`patch` 通过测试（8 分）+ compaction 实现 + token 用量报告（4 分）。
**里程碑**：你有了第一个真的能修 bug 的 agent。

### W4 · ChessAgent 与程序化工具调用　`A1 Part 3`　✅ A1 完成

- [ ] 看视频：[p5 规划、任务分解与多 agent 协作](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=5)
- [ ] 实现 `play_move`（工具 schema + 注册 + 状态更新 + 可恢复错误）
- [ ] 跑 **4 次观测 A/B 实验**（不同 observation 表示方式），收集 4 条轨迹 + 4 个结果
- [ ] 实现 `simulate_move`（无状态）与 `run_python`（沙箱内执行 + 状态刷新 + 错误处理）
- [ ] 加载并使用 chess skill，跑出"skill + 程序化搜索 + 实时落子"三合一的轨迹
- [ ] 看 agent 自己下完一局棋（真的可以旁观）
- [ ] 写 A/B 实验报告

**周末交付物**：A1 全部 100 分对应项完成。**A1 完成（课程权重 10%）**

### W5 · 评测入门：在无参考答案下判定　`A2 Part 1–2`

- [ ] 读 `repos/assignment-2/ASSIGNMENT.md`，明白**你只有"任务 + agent 轨迹 + 输出图"，没有 ground-truth label / 参考图**
- [ ] 环境：
  ```bash
  cd D:/git/myproject/llm/repos/assignment-2
  uv sync
  uv run modal setup
  scripts/deploy_validator_model.sh      # 部署 Qwen/Qwen3-VL-30B-A3B-Instruct-FP8（首次加载 5–10 分钟）
  cp .env.example .env                    # 填 endpoint URL（含 /v1）+ proxy token
  ```
- [ ] 看视频：**🎯 [p10 深度研究](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=10)（必看）**
  - 重点吸收：经典 QA 的 4 个局限 → BrowseComp / BrowseComp-Plus → ScholarQABench 的 rubric 打分 → DeepResearch Bench 的**引用支持检查**
  - 硬记住：**ROUGE/BERTScore/BLEURT 与专家偏好的选择一致率只有 57–62%**（≈丢硬币）；**自动生成的 rubric 有 15% 是空洞/错误/含糊的，rubric 本身也要审计**
- [ ] Part 1：检查 seed agent runs，理解四类错误框架
  - `execution_failure`（没产出有效图）· `wrong_data`（数据不对）· `wrong_chart`（图表类型不对）· `hard_to_read`（图不可读）
- [ ] Part 2：实现 `validator/solution.py` 的 `validate(run)` → 返回 error 列表（空列表 = 通过），每条 error 必须带**基于本 run 的证据**

**周末交付物**：validator v1 在 seed runs 上能给出四类错误 + grounded evidence。

### W6 · validator 泛化 + 端到端

- [ ] 看视频：[p7 操作电脑的 agent](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=7)
- [ ] 反复迭代 validator：**它必须能泛化到未见过的轨迹**，不能依赖某个强 judge 模型（评分时用的是同一个 Qwen3-VL-30B 部署）
- [ ] 对每条 error 家族做 confusion 分析：**假阳/假阴分别在哪**
- [ ] 跑 `output/` 产出 seed + 自造 run 的预测

**周末交付物**：validator 在 seed 集上的错误分类统计表 + 一份"我知道它哪里会判错"的分析。

### W7 · 自己设计评测任务 + 迭代　`A2 Part 3–4`　✅ A2 完成

- [ ] 先识别这个 agent 的**两类弱点**（`task_class`）
- [ ] 造 **≥5 个自造任务**（≥2 个 task_class，每个 class ≥2 个任务），每个任务写 instruction + inputs
- [ ] 每个任务跑 **3 个固定 agent 各一次**（`runs/`）
- [ ] 人工标注 `labels.json`（每个自造 run 一条人工复核标签）
- [ ] 打包成 Harbor 环境（`harbor/tasks/<task_id>/`），含 **两个 mutant**：一个必须得 0 分，一个必须得 1.0
- [ ] 跑结构自检：
  ```bash
  uv run python -m workflow check-submission --skip-harbor-runs   # 迭代期用这个
  uv run python -m workflow check-submission                      # 最终（需 Docker，跑 Harbor）
  ```
- [ ] 写 `report.tex`（用 `report_template.tex`），回答 Part 1–4 全部问题

**周末交付物**：A2 全部提交物通过 `check-submission`。**A2 完成（课程权重 15%）**

### W8 · 落地成你自己的 agent　🔚 B 阶段收官

- [ ] 把 harness（A1）+ eval（A2）抽象成一个独立仓库，用于**你自己的真实场景**（内部工具 / 代码库 / 文档问答 / 客服）
- [ ] 必须有：
  - [ ] 可回放的 trace（jsonl）+ 能 diff 两次 run
  - [ ] 一份 eval 套件（≥20 个任务，含 held-out）
  - [ ] **A/B 实验记录：我试过哪些设计，各自分数多少**（`README.md` 里一张表就够）
  - [ ] 失败模式清单（top 10 失败原因 + 归因）
- [ ] 加可观测性：步骤数、token/成本、工具错误率、超时率
- [ ] （可选）此时再用 **LangGraph / OpenHands** 重写一版做对比，看框架替你做了什么

**周末交付物**：一个能被评测的 agent 仓库。**这份"失败模式清单"就是阶段 A 的 reward 需求文档** —— 它决定了你后面该度量什么。

---

## 4. 阶段 A：模型训练（W9–W20）

> 阶段目标：**从"能写模型"升级到"能训模型、能针对 agent 做 RL"。**

### W9 · nanochat 全流程跑通　🔥

- [ ] 环境：
  ```bash
  cd D:/git/myproject/llm/repos/nanochat
  uv sync --extra gpu --group dev    # CUDA；纯 CPU/MPS 用 --extra cpu
  source .venv/bin/activate
  ```
- [ ] 看视频：[p8 监督微调](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=8)
- [ ] 租一张 8×H100（作者推荐 Lambda），跑完整流程（建议 `screen` 里跑）：
  ```bash
  bash runs/speedrun.sh              # ~1.5–2 小时，约 $48（spot 约 $15）
  python -m scripts.chat_cli         # 跟自己的 GPT-2 级别模型聊天
  ```
  - 显存不足时调小 `--device-batch-size`（32→16→8→4→2→1）；单卡省略 `torchrun` 也能跑（慢 8 倍）
- [ ] 对照理解 nanochat 覆盖的全部阶段：`tok_train` → `base_train` → `chat_sft` → `chat_rl` → `base_eval`/`chat_eval` → `chat_cli`

**周末交付物**：跑完 speedrun，贴一段你模型的对话（包括它的一次幻觉）。

### W10 · 阶段拆解 + scaling 实验

- [ ] 逐个阶段单独跑一遍，记录每阶段的产物、耗时、显存、成本
- [ ] 用 `--depth` 这一个旋钮做实验（12 层约 5 分钟一轮）：
  ```bash
  OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
      --depth=12 --run="d12" --model-tag="d12" \
      --core-metric-every=999999 --sample-every=-1 --save-every=-1
  ```
  - 至少做 3 组（例如 baseline / 改数据 / 改 batch size）
- [ ] 监控并画图：`val_bpb`（bits per byte，词表无关，可跨模型比较）、`core_metric`（DCLM CORE）、`train/mfu`、`train/tok_per_sec`
- [ ] 写结论：**哪个改动有效，为什么**（对比 `dev/LEADERBOARD.md` 的历史优化点）
- [ ] 读 `runs/scaling_laws.sh` / `runs/miniseries.sh`，理解 scaling law 拟合

**周末交付物**：3 组实验的曲线 + 一页结论。

### W11–W13 · CS336《Language Modeling from Scratch》

- [ ] 课程主页：<https://stanford-cs336.github.io/>（作业在 `stanford-cs336` 的 GitHub 组织下）
- [ ] W11：作业 A1 —— **BPE tokenizer**（从零实现，含 Unicode 处理与效率优化）
- [ ] W12：作业 A2 —— **Transformer + 完整训练循环**（含 attention、KV cache、FLOPs 估算、实验记录）
- [ ] W13：作业 A3 —— **优化器**（AdamW 从零、学习率调度、梯度裁剪、混合精度）
- [ ] 每周把"作业里的结论"和 nanochat 的实现对照一遍（同一个东西的两种写法）

**周末交付物**：每周对应作业的测试全绿 + 一份实验记录（CS336 明确要求记录，别跳过）。

### W14–W15 · CS336 后段：数据 / 并行 / 对齐

- [ ] W14：数据与并行 —— 数据过滤/去重/混合配比、DDP/FSDP 与通信原语；理解为什么 **MFU** 是训练的核心指标
- [ ] W15：对齐 —— 最小实现一次 **RLHF/DPO**，亲手体会"reward 从哪来"这个核心难点
- [ ] 复看 [p3 长上下文](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=3)，理解上下文长度对成本的实际影响

**周末交付物**：分布式训练能跑起小规模（2+ GPU）+ 一份对齐训练的最小实现与曲线。

### W16 · scottyrl 上手 + 数据管道　`A3 Part 1`（20 分）

- [ ] 环境：
  ```bash
  cd D:/git/myproject/llm/repos/assignment-3
  uv python install 3.12
  uv sync
  uv run pytest            # 公开测试（离线，不花钱）
  ```
- [ ] **先读 `scottyrl/types.py`**（Task / LLMCall / Trajectory / TokenSequence），再读 `scottyrl/rollout.py`
- [ ] 看视频：[p9 强化学习基础](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=9)
- [ ] 读 `ASSIGNMENT.md` 的 Background：*From an Episode to a Gradient* / *REINFORCE and GRPO* / *Asynchronous Training and Importance Weighting*
- [ ] 实现 `datagen.py` 的 ★ 三个 TODO：**轨迹 → 拼接 + 掩码的 token 序列**（这是最容易被忽略、但最关键的一步）
- [ ] 用 `MockPolicy` 跑通离线 rollout + 观察 `runs/<run_name>.jsonl`

**周末交付物**：`uv run pytest` 通过；`datagen` 正确性测试全绿；能说清"为什么 loss 只算模型自己生成的 token"。

### W17 · 同步 REINFORCE + GRPO　`A3 Part 2`（25 分）

- [ ] 看视频：[p11 高级强化学习算法](https://www.bilibili.com/video/BV1a6Yx62EH4/?p=11)
- [ ] 读 DeepSeekMath（GRPO）：<https://arxiv.org/abs/2402.03300>
- [ ] 实现 `advantages.py` ★（REINFORCE 与 GRPO 的优势估计，含组内归一化）
- [ ] 实现 `train/common.py` ★（group rollouts + batch 组装）与 `train/sync.py` ★（SyncTrainer）
- [ ] 用 `MockPolicy` 做 10 步便宜探测，再接真实后端
- [ ] 跑两个必跑：
  ```bash
  uv run python scripts/train_sync.py --config configs/p2a_number_search_reinforce.yaml
  uv run python scripts/train_sync.py --config configs/p2b_number_search_grpo.yaml
  ```
  （Number Search：**约 $10 / 40 分钟**一次）
- [ ] 理解 Tinker 与自托管两条路：`TinkerPolicy`（真实）vs `CompletionsServerPolicy`（vLLM/SGLang）；自托管见 `skyrl_tinker_modal/README.md`（Modal 上部署 SkyRL）

**周末交付物**：两条 reward 曲线上升；能解释 GRPO 为什么"组内相对优势"能降方差。

### W18 · 异步 GRPO　`A3 Part 3`（25 分）

- [ ] 实现 `train/async_grpo.py` ★ 的 producer-consumer：rollout 完成即入队，攒够 batch 就更新
- [ ] 跑：
  ```bash
  uv run python scripts/train_async.py --config configs/p3_number_search_async.yaml
  ```
- [ ] 分析吞吐：**异步相比同步快多少，代价是什么**（stale 权重）
- [ ] 读 `ASSIGNMENT.md` 的 importance weighting 部分，为 W19 铺垫

**周末交付物**：异步 run 完成 + 同步/异步吞吐对比图。

### W19 · 消融实验　`A3 Part 4`（20 分）

- [ ] 4.1 group size：`configs/p41_number_search_grpo_g2.yaml`
- [ ] 4.2 同步 vs 异步
- [ ] 4.3 高 staleness 下的 importance weighting：`p43_number_search_async_stale4_iw.yaml` vs `p43_number_search_async_stale4_noiw.yaml`
- [ ] 写结论（本周最像"研究"）：每个消融的假设、现象、解释
- [ ] 用 `MetricsLogger` 的输出与 `sanity_warnings` 检查有没有静默失效

**周末交付物**：三组消融的对比表 + 结论段落（可直接进报告）。

### W20 · TextCraft-Synth hero run + 导出　`A3 Part 5`（10 分）　✅ A3 完成

- [ ] ⚠️ **严格按预案**：TextCraft 单次 **约 $100 / 6–8 小时**，只跑一次。**必须先用 Number Search 把训练器端到端调通**
- [ ] 开跑前确认：wandb（可选）或 `runs/` jsonl 正常、诊断图正常、`sanity_warnings` 无异常
  ```bash
  uv run python scripts/train_async.py --config configs/p5_textcraft_grpo.yaml
  ```
- [ ] 中途持续看指标与 transcript，发现坏 run 尽早停掉止损（`modal container list` / `modal container stop <id>`）
- [ ] 评估：
  ```bash
  uv run python scripts/evaluate_checkpoint.py --config configs/p5_textcraft_grpo.yaml --model-path <final_sampler_path> --k 4
  uv run python scripts/evaluate_checkpoint.py --config configs/p5_textcraft_grpo.yaml --model-path <final_sampler_path> --k 4 --tasks data/textcraft_val_hard.jsonl
  ```
  （`<final_sampler_path>` 在 `runs/p5_textcraft_grpo.checkpoints.json`；不加 `--model-path` 评估 base 模型作对照）
- [ ] 导出到公开 HF 仓库（需 `hf auth login`）：
  ```bash
  uv run python scripts/export_checkpoint.py --run p5_textcraft_grpo
  ```
- [ ] 打包：
  ```bash
  uv run python scripts/package_submission.py
  ```

**周末交付物**：7 个必跑 run 全部完成、HF adapter 公开可访问、`submission.zip` 生成。**A3 完成。**
**里程碑**：你亲手完成了 *prompt → harness → eval → SFT → GRPO → 异步 RL → 评估 → 导出* 的完整闭环。

### W21+（可选）· 把闭环接到自己的 agent 上

- [ ] 把 A3 的流程从玩具环境（Number Search / TextCraft）换成 **W8 里自己 agent 的可判定子任务**
- [ ] reward 设计直接来自 W8 的失败模式清单
- [ ] 省钱做法：用 `CompletionsServerPolicy` + vLLM 本地服务 + **LoRA/QLoRA 单卡**替代 Tinker

---

## 5. 预算估算

| 项目 | 费用 | 备注 |
|---|---|---|
| nanochat speedrun | ~$48（spot ~$15） | 8×H100，约 2 小时 |
| nanochat scaling 实验 | ~$20–40 | 12 层 5 分钟级，多轮 |
| A1 模型 API | ~$5–15 | DeepSeek-V4-Flash 级别，便宜 |
| A1/A2 Modal | 课程提供 credit | 无 credit 需自备 |
| A2 Qwen3-VL-30B 部署 | 按 GPU 时长 | 首次加载 5–10 分钟 |
| A3 Number Search | ~$10 × 5 次 ≈ $50 | 40 分钟/次，用于调试与消融 |
| A3 TextCraft hero run | **~$100** | 6–8 小时，**只跑一次** |
| CS336 | 单卡/少量 GPU | 多数作业可分块本地跑 |
| **合计（不含 CS336 GPU）** | **≈ $230–300** | |

---

## 6. 六个必须避开的坑

1. **跳过 eval 直接调 prompt** —— agent 工程最大的时间黑洞。W5–W7 的优先级高于把 harness 写得更花。
2. **W1–W4 就上框架** —— 先用两三百行手写 ReAct，你才知道框架在哪一层替你做了决定（A1 的设计意图就是这个）。
3. **在 SWE-bench 上"看起来跑通了"就收工** —— 必须验证 patch **可 apply** 且 FAIL_TO_PASS / PASS_TO_PASS 全过。这也是 A1 的 8 分项。
4. **拿 TextCraft 做调试** —— 单次 $100/8 小时。**所有调试都在 Number Search 上做**。
5. **忽略 `datagen` 的 token 掩码** —— 掩错了，RL 会"训工具输出"，曲线看起来在涨但模型在学错东西。
6. **只看 loss 不看 entropy / MFU / sanity_warnings** —— 熵塌缩、静默失效、吞吐异常都看不出来。

---

## 7. 术语速查（听中文配音容易失真的词）

| 词 | 含义 | 出现位置 |
|---|---|---|
| harness | 让模型能"观察和行动"的外壳（提示构造 + 循环 + 工具执行） | A1 |
| compaction | 上下文压缩：超过阈值时让模型自己总结历史 | A1 Part 2 |
| trajectory / rollout | 一次完整 episode 的全部步骤 | A1/A3 |
| advantage | 相对优势，GRPO 里 = 组内归一化后的 reward | A3 Part 2 |
| staleness | 异步训练中，用于更新的权重比 rollout 时的权重旧多少 | A3 Part 3–4 |
| importance weighting | 用新旧策略概率比修正 off-policy 偏差 | A3 Part 4.3 |
| rubric | 逐条评分标准；**自动生成的 rubric 本身也要审计** | p10 |
| MFU | Model FLOPs Utilization，实际算力占峰值的比例 | nanochat |
| val_bpb | 验证集 bits per byte，词表无关，可跨模型比较 | nanochat |
