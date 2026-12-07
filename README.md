# LLM 学习资料库 · 覆盖度盘点

> 资料总索引见 `resources/99-索引/README.md`。本文件回答一个问题：**这些资料是否覆盖了大模型的整个上下游技术栈？**

## 覆盖度总表

按大模型生命周期逐层对照（✅ 已覆盖 / 🔶 浅尝 / ❌ 缺口）：

| 技术层 | 状态 | 本地资料 |
|---|---|---|
| 反向传播 / autograd 手搓 | ✅ | Karpathy micrograd（+ mk2112 笔记习题） |
| 语言建模基础（bigram→MLP→Transformer） | ✅ | Karpathy makemore / GPT from scratch |
| Tokenization (BPE) | ✅ | Karpathy tokenizer 讲 |
| 架构进阶（MoE、注意力变体） | ✅ | CS336 lecture3/4 + Annotated Transformer + Raschka ch03 |
| 预训练全流程（数据、训练循环） | ✅ | CS336 assignments 1/4 + Raschka ch01–ch07 |
| Scaling Laws 与算力规划 | ✅ | CS336 lecture9/11 + assignment3 + Lilian Weng scaling laws |
| 硬件/GPU/并行/分布式训练 | ✅ | CS336 lecture5/7 + CS2680 |
| 推理服务（serving、speculative decoding） | 🔶 | CS2680 serving 1–3（工程细节需 vLLM/SGLang 文档） |
| RLHF / 对齐 / RLVR / 蒸馏 | ✅ | CS336 lecture15/16 + 11-768 lecture9–12 + Lilian Weng |
| Agent 能力层（工具、长上下文、记忆技能、规划） | ✅ | 11-768 lecture1–5 |
| Agent 垂域（coding / CUA / 深度研究） | ✅ | 11-768 lecture6/7/10 |
| Agent 训练（SFT / RL 系统） | ✅ | 11-768 lecture8/9/11/12 + HF Agents Course |
| Agent 安全 / 可观测 / 评测 | 🔶 | 11-768 lecture13/15（lecture16 待官方发布） |
| 多智能体与人机交互 | 🔶 | 11-768 lecture18（17 待发布） |
| 软件工程实践（LLM 时代开发） | ✅ | CS146S |
| **量化 / 压缩 / 端侧推理** | ✅ | Labonne LLM Course 第 8 章 + Lilian Weng（曾为缺口，已补） |
| **RAG / 检索系统** | ✅ | Labonne + self-llm + HF Agents Course + Eugene Yan《LLM Patterns》（曾为缺口，已补） |
| **Evals 评测实操** | ✅ | Hamel Husain 课摘要 + Eugene Yan + 11-768 Assignment2 思想（曾为缺口，已补） |
| **提示工程 / 结构化输出** | 🔶 | Lilian Weng prompt-engineering + Labonne 第 9 章（深度需 OpenAI Cookbook 在线补充） |
| 数据工程细节（清洗/去重/配比） | 🔶 | CS336 assignment4 涉及，专项需自行读 FineWeb 等技术报告 |
| **多模态 / VLM（训练与 grounding）** | ❌ | 无本地资料；推荐 HF LLM Course vision 章节 / Stanford CS231N（B站合集有中配） |
| **工业技术报告精读 + 可判定性验证** | ✅ | `m4-study/`（MiniMax-M4 报告逐章拆解 + 7 条预注册预测的零成本验证） |

## 结论

- **主线（预训练 → 系统 → 对齐 → Agent）已是社区公认顶配**：CS336 + 11-768 + CS2680 + Karpathy/Raschka 手搓线，相当于一门从第一性原理到前线的研究生完整课程。
- **补齐后**，四大工程缺口（量化、RAG、Evals、提示工程）已由 Labonne / self-llm / Hamel / Lilian Weng 覆盖。
- **仅剩一个系统性缺口：多模态/VLM**。其余 🔶 项属"方向已覆盖、深度靠实战"。

## 目录速览

```
D:\git\myproject\llm\
├── karpathy-zero-to-hero\      基础：官方 notebooks
├── nn-zero-to-hero-notes\      基础：mk2112 笔记+习题
├── cs336-slides\               预训练与系统：Stanford
├── cs2680-slides\              系统：LLM serving/GPU
├── 11-768-slides\              Agent 全线：CMU（16/17/19 待官方发布）
├── cs146s-slides\              软件工程实践
├── m4-study\                  实操：精读一篇工业技术报告并用算术判定它
└── resources\
    ├── 01-从零手搓\            Raschka + Annotated Transformer
    ├── 02-Evals评测\           Hamel Husain
    ├── 03-博客精读\            Lilian Weng / Jay Alammar / Eugene Yan
    ├── 04-应用工程\            Labonne + self-llm + HF Agents
    └── 99-索引\                总索引（含学习路线）
```

## 建议学习路线

1. **打地基**：Jay Alammar 可视化 → Karpathy micrograd/makemore（配 mk2112 笔记做题）→ Annotated Transformer
2. **造模型**：Raschka ch01–07 → CS336 作业 1/2 → CS336 scaling/并行讲义
3. **学对齐**：Lilian Weng RLHF/reward-hacking → CS336 lecture15/16 → 11-768 lecture8–12
4. **做 Agent**：11-768 lecture1–7 + HF Agents Course → 11-768 lecture13–20
5. **落地**：Labonne 量化/RAG 章节 + self-llm 中文实操 → CS146S → Hamel Evals
6. **补缺口**：HF LLM Course vision 章节 / CS231N（多模态）
7. **做一次判定**：`m4-study/` —— 读一份真实工业技术报告，**先算交叉点再看倍数**，10 分钟筛掉一半噱头
