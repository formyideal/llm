# AI 学习资料总索引（D:\git\myproject\llm\）

按「大模型上下游技术栈」分类。✅=本地已有，🔗=需在线看（太大或需注册）。

## 一、基础与从零手搓（学原理）

| 资料 | 位置 | 说明 |
|---|---|---|
| Karpathy Zero to Hero 官方 notebooks | ✅ `karpathy-zero-to-hero/` | micrograd→makemore→GPT，直播课代码 |
| mk2112 逐讲笔记（含习题+答案） | ✅ `nn-zero-to-hero-notes/` | 上者的文字版讲义+习题库，9 集全覆盖 |
| Raschka《Build an LLM from Scratch》配套仓库 | ✅ `resources/01-从零手搓/raschka-LLMs-from-scratch/` | 10.8万★，ch01–ch07 全流程 + appendix A–E + reasoning-from-scratch |
| Annotated Transformer（Sasha Rush） | ✅ `resources/01-从零手搓/annotated-transformer.html` | 论文逐行代码对应 |
| Illustrated 系列可视化博客 | ✅ `resources/03-博客精读/jay-alammar/` | transformer/gpt2/bert/retrieval/word2vec |

## 二、预训练与系统（学造模型）

| 资料 | 位置 | 说明 |
|---|---|---|
| Stanford CS336（讲义+作业） | ✅ `cs336-slides/` | 数据→架构→系统→scaling→对齐，研究生级完整主线 |
| CS2680 Modern AI Systems | ✅ `cs2680-slides/` | Agent 设计 + LLM serving/硬件/GPU 编程 |
| Lilian Weng 精读博客 | ✅ `resources/03-博客精读/lilian-weng/` | prompt-engineering、agent、reward-hacking、幻觉、thinking、harness 等 8 篇 |

## 三、对齐与 Agent（学训练与应用）

| 资料 | 位置 | 说明 |
|---|---|---|
| CMU 11-768 AI Agents | ✅ `11-768-slides/` | 工具/长上下文/记忆/规划/SFT/RL 系统/安全/CUA/深度研究（16/17/19 待官方发布） |
| HF Agents Course（3.5万★） | ✅ `resources/04-应用工程/hf-agents-course/` | 官方 agent 实操课，衔接 11-768 |
| HF Post-training Agents 课 | 🔗 https://huggingface.co/learn/cookbook | SFT/蒸馏/GRPO（B站有中配：BV1a6Yx62EH4 合集） |

## 四、应用工程（学落地）

| 资料 | 位置 | 说明 |
|---|---|---|
| Maxime Labonne《LLM Course》 | ✅ `resources/04-应用工程/labonne-llm-course/` | 8.5万★；**补量化/RAG/微调/agent 全链路**，1–11 章 roadmap 在 README |
| datawhale self-llm 中文教程 | ✅ `resources/04-应用工程/self-llm/` | 3.3万★；国产开源大模型部署/微调中文实操（含 GLM/Qwen/DeepSeek 等全模型分支） |
| Stanford CS146S | ✅ `cs146s-slides/` | LLM 时代的软件工程实践（镜像源，官方有注册墙） |
| OpenAI Cookbook | 🔗 https://cookbook.openai.com | 结构化输出/RAG/evals 官方范式（仓库约 1GB 未拉取） |

## 五、评测 Evals（学度量）

| 资料 | 位置 | 说明 |
|---|---|---|
| Hamel Husain《AI Evals》课官方摘要 + FAQ | ✅ `resources/02-Evals评测/hamel-husain/` | 社区口碑最高的评测方法论课（Maven 付费课的公开精华） |
| Eugene Yan《LLM Patterns》 | ✅ `resources/03-博客精读/eugene-yan/llm-patterns.html` | LLM 应用系统模式全景（含 RAG/评测/护栏） |

## 六、待补 / 在线资源

- 11-768 lecture-16/17/19 slides：官方未发布，过段时间重跑 `11-768-slides` 探测
- 多模态/VLM 专项：暂无本地资料；推荐 HF LLM Course 的 vision 章节与 Stanford CS231N（B站合集内有中配）
- 中文社区教程 datawhale 其余系列（llm-cookbook、so-large-lm 等）：https://github.com/datawhalechina
- 视频类：Karpathy 全系列（YouTube/精中译）、Stanford/MIT 课程中配（B站 BV1a6Yx62EH4 合集）

## 建议学习路线（用现有资料）

1. **打地基**：Jay Alammar 可视化 → Karpathy micrograd/makemore（配 mk2112 笔记做题）→ Annotated Transformer
2. **造模型**：Raschka ch01–07 → CS336 作业 1/2 → CS336 scaling/并行讲义
3. **学对齐**：Lilian Weng RLHF/reward-hacking → CS336 lecture15/16 → 11-768 lecture8–12
4. **做 Agent**：11-768 lecture1–7 + HF Agents Course → 11-768 lecture13–20
5. **落地**：Labonne 量化/RAG 章节 + self-llm 中文实操 → CS146S → Hamel Evals

## 七、Agent 编排课程（新增 · resources/05-agent编排课程/）

| 文件 | 内容 |
|---|---|
| MIT-how2ai_lec5-multi-agent.pdf | MIT How2AI Lecture 5：planning/任务分解/编排器+执行 agent/多模态分工（B站合集有中配） |
| UMD-CMSC848N_W6L1 | Agentic Workflows & Orchestration（workflow patterns/持久化组合/断点恢复） |
| UMD-CMSC848N_W6L2 | Multi-Agent Systems（多 agent 协作/博弈，18.7MB 主讲大课） |
| UMD-CMSC848N_W7L1 | Inside a Coding Agent Harness（pi-herdr-agents 同构物的学术解剖） |
| UMD-CMSC848N_W8L1 | Training Coding Agents（RL 训练 coding agent） |
| UMD-CMSC848N_W8L2 | Optimizing Coding Agent Harnesses |

在线视频：Berkeley CS294/194-196 Agentic AI MOOC F25（Dawn Song）—— Oriol Vinyals《Multi-Agent Systems in Era of LLMs》58min 专场，YouTube 公开（agenticai-learning.org/f25）；Stanford CS224G Week4 orchestration（web.stanford.edu/class/cs224g）。

## 八、工业技术报告精读（实操 · m4-study/）

主线课程给方法，这里给一次实操：精读 MiniMax-M4 技术报告，并用**零 GPU 成本**的算术/CPU 实验判定它。

| 文件 | 内容 |
|---|---|
| `m4-study/README.md` | 入口：核心结论速查表、三档判定（可算 / 需真机 / 判不了）、容易踩的坑 |
| `m4-study/REPORT-NOTES.md` | 报告逐章拆解：MSA2 / 多模态 / MoE / Muon / QAT / 训练基础设施 / 推理栈 / 预训练与中训练 / MSynth + 28 专家 RL + MOPD + Forge / 评测 / 局限 |
| `m4-study/PREDICTIONS.md` | 7 条**预注册**预测（写于实验之前，判据先定死） |
| `m4-study/FINDINGS.md` | 记分卡（5 中 2 不中）+ 每条发现的推导 + 每个 blocked 项的最小可判定配置与租卡价 |
| `m4-study/e1..e5*.py` | 5 个可重跑脚本（numpy only，无 CUDA）+ `results_e*.txt` 原始输出 |

为什么值得看：它演示了一条可迁移的读法——**先算架构交叉点（与硬件无关），再看实现倍数（依赖真机）**，能在一支笔的范围内筛掉技术报告里的大部分噱头。
