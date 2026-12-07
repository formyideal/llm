# m4-study — MiniMax-M4 技术栈学习与可判定性验证

本目录研究一份 75 页的模型技术报告：**`MiniMax-M4: Scaling Model Intelligence Under Compute Constraints`**（MiniMax，2026）。

做两件事：

1. **读懂并结构化**——报告讲了哪些技术、每项解决什么问题、换掉了什么 → [`REPORT-NOTES.md`](REPORT-NOTES.md)
2. **用零成本实验去判定它**——哪些说法是算术决定的（一支笔可验）、哪些必须真机、哪些根本判不了 → [`PREDICTIONS.md`](PREDICTIONS.md) → [`FINDINGS.md`](FINDINGS.md)

核心方法：**预注册**。先把预测数字写死（PREDICTIONS.md，写于任何代码运行之前），再跑实验，跑完只允许判「命中 / 未命中 / 部分命中」，**不允许事后改判据**。

---

## 一句话结论

M4 报告的工程重心不在"模型更强"，而在 **"HBM 小、算力峰值低、还不能只买 NVIDIA 的情况下，怎么继续把智能往上推"**。所以它 80% 的篇幅是模型-系统-硬件 co-design，真正的"新架构"只有 MSA2 一项。

而**报告里最值得学的部分，不是那些倍数，是那些可以一支笔算出来的结构关系**：

| 结论 | 数字 | 出处 |
|---|---|---|
| MSA2 的稀疏/稠密计算交叉点是**架构常数**，与芯片无关 | decode **2066** token、prefill **4162** token | FINDINGS §1 |
| 所以"from scratch 就用稀疏注意力"在算术上无争议 | 24K 预训练在 prefill 交叉点之上 **5.8×** | FINDINGS §1 |
| 4× key 压缩只是边际优化，不是核心贡献 | 只把 prefill 交叉点挪动 **4.8%** | FINDINGS §1 |
| MSA2 的真实弱项是 **16-token 块粒度**，不是 indexer 精度 | noise=0 时覆盖率 = 块级 oracle，散乱任务掉到 **33–50%** | FINDINGS §2 |
| AFD（attention/FFN 解耦）不是优化，是**必需** | b_half ≈ **2389** token/expert；4K batch 下算术强度仅 **1.8%** | FINDINGS §4 |
| 专家的权重读时间 ∝ 1/EP宽度，且交叉点与宽度无关 | w 在分子分母抵消 | FINDINGS §4 |
| 1M 上下文的 KV 与权重都是硬墙 | KV **17.41 GB**/请求；FP4 权重 **1.37 TB** → ≥10 张 950DT | FINDINGS §6 |
| 投机式 online softmax 安全，但理由不是报告暗示的那个 | 首块含真 argmax 只有 **3–15%**；真正保证是首块最大 logit 与全局的 gap **从不超 11** | FINDINGS §3 |
| MoE 的 bias 均衡必须以 **router logit 为单位** | 用绝对尺度 → 800 步只从 21.5× 降到 20.9×；改 logit 尺度 → **50 步内 18.7×→1.30×，200 个死专家复活** | FINDINGS §5 |
| Muon momentum 0.95→0.80 的论证可纯数值复现 | 100 步纯噪声位移比 **0.515×**（报告预测 0.466×，实测 0.464×） | FINDINGS §5 |

7 条预注册预测：**5 条命中、2 条未命中**，而两条未命中都是**我的操作化定义写错了，不是报告错了** —— 这比全中更有信息量（详见 FINDINGS §0 记分卡）。

---

## 文件

| 文件 | 是什么 | 何时读 |
|---|---|---|
| [`REPORT-NOTES.md`](REPORT-NOTES.md) | 报告逐章拆解：架构 / 训练基础设施 / 推理栈 / 预训练与中训练 / 后训练 / 评测 / 局限。每个技术点回答「是什么 · 为什么 · 换掉了什么」，并在节末标 `→ FINDINGS` 指向验证结论 | 想系统理解 M4 用了哪些技术 |
| [`PREDICTIONS.md`](PREDICTIONS.md) | P1–P7 预注册预测（写于实验之前），含判据与"偏离多少算未命中" | 想核对判据有没有事后改 |
| [`FINDINGS.md`](FINDINGS.md) | 判定表：记分卡 → 每条发现的推导 → 三档判定（实测有效 / 部分判定 / 本机无法判定）+ 每个 blocked 项的最小可判定配置与租卡价 | 想直接拿结论 |
| `e1_roofline.py` | MSA2 的 roofline：dense vs 双分支稀疏，解交叉点（报告 eq.11–13） | |
| `e2_afd.py` | AFD 必要性：expert 算术强度半饱和点、EP 宽度对 stage time 的影响 | |
| `e3_moe_imbalance.py` | MoE 路由不均衡：bias-only 均衡 vs 无均衡、视觉 token-choice vs block-wise expert-choice | |
| `e4_indexer_recall.py` | 压缩 indexer 的选择召回上限：覆盖率 vs `min(1, 2048/M)`、块粒度 vs indexer 精度 | |
| `e5_muon_momentum.py` | Muon 的 momentum 有效记忆长度与纯噪声位移比（E5 占全部 CPU 时间的 80%） | |
| `results_e*.txt` / `results_e1.json` | 各实验原始输出（未经修饰，FINDINGS 里的数字都能在里面找到） | |

运行环境（已验证）：Windows / Python 3.8 / numpy 1.23.5 / **无 CUDA、无 torch**。
总成本：**0 GPU 小时**，CPU 墙钟约 **15 分钟**（E5 占 12 分钟）。

```bash
python e1_roofline.py    # 秒级
python e2_afd.py         # 秒级
python e3_moe_imbalance.py
python e4_indexer_recall.py
python e5_muon_momentum.py   # ~12 min
```

---

## 三档判定：这套技术栈里哪些真的学得会

FINDINGS §6 把整套技术栈按"能不能在本机判定"分成三档，**这个划分直接决定学习计划该怎么排**：

### ✅ 算术/CPU 可判定（已实测，附数字）
MSA2 的 shared-KV + 16-block 交叉点 · 4× 压缩 indexer 的真实贡献 · 投机式 online softmax 的安全性 · MoE bias 均衡 · 视觉 block-wise expert-choice · AFD 的必要性 · EP 宽度对 stage time 的影响 · Muon momentum 论证 · MFlashKV 的容量账 · YaRN 去掉 temperature scaling 的自洽性。

### ⚠️ 部分判定 / 模型不足
- **AFD 的 EP16 最优性**：stage time ∝ 1/w ✓，但**报告的 combine crossover 我没复现** ❌（我的带宽账下 combine 在任何 EP 宽度/batch 都远不是瓶颈；要让 combine 赢，per-rank 有效带宽得低到 0.065 TB/s，比我假设窄 6×）→ 那张图必然含 dispatch、fan-out 与尾延迟，需真机多节点 trace。
- **MSA2 的 kernel 倍数**（3.98×/1.54×/4.48×/8.00×）：只能验方向，倍数需 Triton + ncu。
- **Muon 的 Newton-Schulz 调度**：附录 C Table 3 的系数没从 PDF 里解析出来，无法复现 σ→1 的映射曲线。
- **DSpark + RAR 的 EAL 保持**：需 GPU 上跑真 RL 循环。

### ⛔ 本机无法判定（含最小可判定配置与成本）
| 问题 | 最小配置 | 卡时 | 约 |
|---|---|---|---|
| FP8/FP4 QAT 对 loss 的真实影响 | 1×A100-80 或 L40S | ~20 h | $25–40 |
| MSA2 kernel 的真实倍数 | 1×H100-80 | ~20 h | $45 |
| 128K 上下文下的索引器质量（RULER） | 1×A100-80 | ~10 h | $15 |
| EP/CP 通信重叠、UltraEP 异步同步 | 8×H100 + RDMA | ~30 h | ~$600 |
| token+turn 惩罚在真实 agent 任务上的取舍 | verl + 沙箱 | ~100 h | $250（4090 池） |
| 功耗感知编程（跨算子频率耦合） | 真机 + 功耗计 | — | 不可租 |
| 训练稳定性（MGraph / agent 根因分析） | 千卡级 | — | 不可及 |

---

## 读这份报告容易踩的坑（本次实测踩到的）

1. **报告里的比值要自己重算**。PDF 提取器会吃掉公式里的除号（如 `a = 4H + 2·4I + 2H` 实为 `H/2 + 2·(I/2) + 2H`），照着抄会得出相反的结论。
2. **"用 FLOPs 省了"≠"更快"**。稀疏化省的是有用计算，但执行时间还取决于内存流量、MMA tile 利用率、padding/masking 开销——这正是报告 §3.1 整节在讲的事，也是 e1/e2 在算的事。
3. **倍数和交叉点不是一回事**。倍数（3.98× 等）依赖实现，交叉点依赖架构。**先算交叉点，再看倍数**——交叉点不划算，倍数再高也没意义。
4. **"能跑"和"有信息量"不是一回事**。E5 花 12 分钟只为验证一个 0.415 vs 0.466 的数值关系；而 E1/E2 秒级就给出一整套架构结论。优先做便宜且决定性的实验。
5. **静默失败比报错更常见**。本次两个坑：把 `range(0,801,200)` 当成迭代循环（实际只更新了 4 次 bias，无任何报错）；以及 bias 步长用绝对尺度而非 logit 尺度（看起来在跑，实际完全无效）。

---

## 与仓库其它部分的关系

- 报告原文 PDF 未入库（15 MB 二进制）；本目录只保存**可 diff 的文字结论 + 可重跑的脚本**。
- 学习主线（预训练 → 系统 → 对齐 → Agent）见仓库根 `README.md` 与 `resources/99-索引/README.md`。本目录补的是那条主线里**"读一篇真实工业技术报告并判定它"**这一环——主线课给方法，这里给一次实操。
- 与本目录最相邻的参考资料：`cs336-slides/`（scaling、并行、系统）、`cs2680-slides/`（serving、GPU 编程）、`resources/03-博客精读/lilian-weng/`（scaling laws）。

---

## 下一步（按性价比排序）

1. **把 e1/e2 的推导写成可复用的判据模板**——下次读任何稀疏注意力/MoE 报告，先算交叉点与半饱和点，10 分钟筛掉一半噱头。
2. **补 e4 的第二问**：真实模型是否会学到补偿块粒度的策略（需 1×A100 + RULER，约 $15）。
3. **只有拿到卡才做**：MSA2 kernel 的 Triton 复现（$45）、QAT 的 loss 影响（$25–40）。
4. **明确不做**：多节点 EP/CP 重叠、功耗感知编程、千卡级训练稳定性——这些是组织能力问题，不是个人学习问题。
