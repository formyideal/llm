# 预注册预测（在任何代码运行之前写下）

写于实验开始前。规则：下面的数字先定死，跑完只允许"命中 / 未命中 / 部分命中"，不允许事后改判据。

规模约束：本机 Windows + Intel Iris Xe，无 CUDA、无 torch，numpy 1.23.5 / Python 3.8。
因此本轮只做 **可用 CPU 判定的** 四类问题。GPU-only 的问题记为 blocked（见 FINDINGS 三档判定）。

---

## P1 — MSA2 的 decode 计算交叉点

预测：单 query、单层的 sparse(decode) 总计算量追上 dense 的最短序列长度
`L*_decode ∈ [1950, 2150] tokens`。

理由：检索预算 S=2048，indexer 每 query 的打分开销 ≈ 1024·L FLOPs，相对 dense 的 131072·L 只有 ~0.8%。
所以交叉点应该几乎正好落在 S 上。

判据：落区间内 = 命中；偏离 >10% = 未命中（并须解释哪一项代价被漏算）。

## P2 — MSA2 的 prefill 交叉点与 key 压缩的贡献

预测：
- 有 4× key 压缩时 `L*_prefill ∈ [3900, 4400]`
- 去掉压缩后交叉点只上移 **< 15%**（即压缩不是决定性的架构选择，只是边际优化）

判据：分别两个数字都落在区间内 = 命中；压缩带来的改善 >25% = 未命中。

## P3 — 单 expert 的半饱和点与 AFD 的必要性

预测：routed expert 的算术强度半饱和点 `b_1/2 ∈ [2100, 2700] tokens/expert`；
在 4K micro-batch、384 expert、top-4 下，per-expert token 数 ≈ 43，
对应算术强度只有渐近值的 **< 3%** → FFN 在任何现实的 per-GPU batch 下都是 memory-bound，
所以 AFD（attention/FFN 解耦）是**必要结构**而不是优化技巧。

判据：b_1/2 落区间且利用率 <3% = 命中。

## P4 — MoE 路由不均衡的量级

预测：
- 无均衡、亲和度偏斜时 `max/mean expert load > 4×`
- bias-only（aux-loss-free，带界符号计数器）能把它压到 `1.1–1.6×`
- 视觉 token 若走 token-choice 会出现 >3× 的热点；block-wise expert-choice 使 max/mean ≈ 1.0（构造性）

判据：三项数量级都对 = 命中。

## P5 — 压缩 indexer 的选择召回上限

预测：top-128 block（=2048 token）的选择对真实注意力质量的覆盖率满足
`coverage ≈ min(1, 2048 / M_true)`，其中 M_true 是真实相关的 token 数。
即：当相关 token 总量 ≤ 2048 时覆盖接近 1，超过后线性下降——这是信息论上限，任何 indexer 都突破不了。

判据：实测曲线与 `min(1, 2048/M)` 的最大偏差 < 0.08 = 命中。

## P6 — "第一个被选中的 block 就是真最大值"（投机式 online softmax 的前提）

预测：当注意力质量集中（有 sink + 少数高分区）时，按 indexer 分数降序的第一个 block
包含真 argmax 的 query 比例 **> 99%**；当质量均匀分散时该比例会掉到 50% 以下。
即：这个 10% 的 kernel 加速不是普适的，只在"集中式注意力"这个经验性质成立时安全。

判据：两个场景都按方向命中 = 命中。

## P7 — 1M 上下文下 KV 容量是硬约束（算术，不需实验）

预测：单条 1M-token 请求的 KV ≈ `1e6 × 68 层 × 256 B ≈ 17.4 GB`（8-bit shared-KV）。
在 950DT（144 GB HBM）上，单卡扣掉权重分片后剩余容量只够个位数请求；
而 M4 权重 FP4 全量 ≈ 1.37 TB，必须跨 ≥10 张卡。→ MFlashKV 的 SSD 卸载不是可选项。

判据：数值对上 = 命中。

---

## 明确记为 blocked 的（本机不可判定）

| 问题 | 为什么 blocked | 最小可判定配置 |
|---|---|---|
| FP8 / FP4 QAT 对 loss 的真实影响 | 需 GPU + `transformer_engine` | 1×A100-80 或 1×L40S，~10 GPU·hour |
| MSA2 kernel 的 TFLOP/s 倍数（3.98×/1.54×/4.48×/8.00×） | 需写 Triton + `ncu` | 1×H100-80，~20 GPU·hour |
| EP / CP 通信重叠收益 | 需 ≥8 卡与 RDMA | 8×A100 或 8×H100，~30 GPU·hour |
| token vs turn 惩罚在真实 agent 任务上的取舍 | 需可验证环境 + RL 循环 | verl + 沙箱，~100 GPU·hour |
| UltraEP 异步权重同步 | 需多节点 | 不可由个人负担 |

每一项的"要花多少钱才能得到结论"在 FINDINGS.md 里按租卡价折算。
