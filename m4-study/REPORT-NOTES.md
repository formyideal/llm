# MiniMax-M4 技术报告 · 逐层拆解

> 对象：`MiniMax-M4: Scaling Model Intelligence Under Compute Constraints`（MiniMax，2026，75 页正文 + 附录）
> 读法：按报告的章节顺序，每个技术点回答三件事——**它是什么 / 为什么这么做 / 换掉了什么**。
> 与实验验证的对应关系写在每节末尾的 `→ FINDINGS` 里。

---

## 0. 报告真正的命题

它不是在说"我们做了个更强的模型"，而是在说 **"算力不够、显存不够、还不能只买 NVIDIA，怎么把智能继续往上推"**。

开篇三个硬约束，后文所有技术都是对它们的回应：

| 约束 | 数字（vs GB300） | 后果 | 对应技术 |
|---|---|---|---|
| HBM 容量/带宽小 | 144 vs 288 GB（0.50×）；4 vs 8 TB/s（0.50×） | KV cache 放不下，长程 agent 并发上不去 | MSA2 的 shared-KV、MFlashKV 卸载到 SSD |
| 算力峰值低 | FP8 1 vs 5 PF（0.20×）；FP4 2 vs 15 PF（0.13×） | 稀疏化省了 FLOPs 却不变快 | 面向 roofline 的 kernel 设计 + 功耗感知编程 |
| 异构算力池（含国产芯片） | 振武 M890 / 昇腾 950DT | 训练与推理都要跨多种硬件跑 | UltraEP、MagiSparse、EPD 分离、Checkpoint Service |

算力分配：中训练 = 预训练预算的 **20%**，RL = **21%**。强调全程无 loss spike，且 RL 阶段能力持续上升、**未见饱和**（Fig.2 右：RL 算力 1×→100× 仍单调上升）。

---

## 1. 模型架构（报告 §2）

### 1.1 MSA2 — 全文最核心的自研架构（§2.1）

替换**所有** attention 层。继承上一代 MSA 的**双分支**结构：

- **Index Branch（轻量）**：在 block 粒度给因果上下文打分，选出稀疏 KV 子集；
- **Main Branch（精确）**：只对被选中的 token 做精确 softmax attention。

四个新改进：

**(1) Shared-KV MQA + rotary-free values**
128 个 query head 共享 1 个 KV head（head dim 256）。单 token KV 占用比 MSA 降 **4×**，kernel 算术强度升一个数量级以上，并降低反向 pass 的全局梯度累积流量。

关键巧思：RoPE 只加在 256 维中的 **64** 维，value 只用 **192 维非旋转部分**。
为什么：如果 value 复用整个旋转后的向量，attention 输出会继承绝对位置信息；DeepSeek-V4 用 VO-RoPE（反向旋转输出旋转子空间）抵消，但**这个抵消只在精确算术下成立**——当中间表示以 BF16/FP8 存储时，旋转对中的 outlier 通道会产生不可逆舍入误差，尤其在自注意力位置（q=k）上尾部 token 的 value 梯度相对误差很大。限制在非旋转维就完全不需反向旋转，又保留了完整 256 维 key。

**(2) 细粒度 block-sparse**
block 从 MSA 的 128 token 缩到 **16 token**，仍保持 2048 token 的注意力预算 → 选择粒度细 **8×**。
- 为什么能缩：shared-KV MQA 让计算密度沿 query-head 维就已足够高，不再靠大 block 撑算术强度；
- 为什么不缩到 token 级：16 token 的块能对齐 HBM 和 SSD 的传输粒度，且大幅缩小长上下文 TopK 的候选池与索引位宽。

**(3) 压缩多头 indexer**
16 个 index query head + 1 个 index key head（dim 128），并对 index key 做 **4× 序列压缩**：每 4 个连续 key 用一个可学习的 per-layer query 做加权池化成 1 个代表值 → indexer 计算和 key cache 都省 4×（每个 16-token block 里剩 4 个压缩 key）。Main Branch 仍用未压缩的 key/value。
候选 block 的分数 = index head 与压缩窗口上 scaled dot product 的 max；TopK 之外的**首个 block 与 query 自身的局部 block 恒定入选**。
训练时 Index Branch **从主干 detached**，用 KL loss 对齐到它负责的那 8 个 query head（128/16）的平均注意力分布。推理期打分只用矩阵乘 + max 归约，无 exponential。

**(4) Indexer lookahead（前瞻 2 层）**
第 L 层要用的 block 选择在**第 L−2 层**就算好，tapping 的是第 L−2 层 **pre-MoE 的残差流**。
→ 腾出「2 个 MoE block + 1 个 attention block」的调度窗口，用来重叠 indexer 计算和 KV 异步预取（从 host 内存或 SSD）。
前两层（L < 2）没有 lookahead，用自己的 attention 输入。

**实测倍数**（相对 MSA 的 sparse attention kernel TFLOP/s，只算 attention kernel，不含 indexer 与 TopK）：
BF16 前向 **3.98×**、BF16 反向 **1.54×**、FP8 prefill **4.48×**、FP8 decode **8.00×**。
横向还比了 QSA、GLM DSA、DeepSeek-V4-Pro CSA。

> → FINDINGS §1：decode/prefill 计算交叉点是 **2066 / 4162 token**，且**与硬件无关**（是 FLOPs 比值）。24K 预训练在 prefill 交叉点之上 **5.8×**，所以"from scratch 就用稀疏注意力"在算术上无争议。
> → FINDINGS §2：**真正的瓶颈是 16-token 块粒度，不是 indexer 精度**。noise=0 时 indexer 覆盖率与"块级 oracle"逐位相同 → 损失 100% 来自块粒度。连续结构（文档/代码/检索 chunk）覆盖 98%+，散乱的 needle-in-haystack 掉到 33–50%。

### 1.2 原生多模态视觉通路（§2.2）

- **MiniMax ViT**：~631M 参数，ViT-H 骨架，32 层，GELU FFN，pre-LN，**无绝对位置编码、无 class token**，段内双向注意力。
- **动态分辨率**：高宽对齐到 **28 像素**的倍数（= 14×14 patch × 2×2 merge 窗口）。
- **分段 + 变长注意力**：每张图一段；视频段最多 4 个压缩帧（≤8 采样帧）；段间不跨边界（也不与文本/图像跨边界）；同 batch 内可混合不同分辨率，用变长 attention 处理打包。
- **3D RoPE**：每个 80 维 head 里 **26 维分给 t、26 给 h、26 给 w**，剩 2 维不动，频率 `θ_i = 10000^(-2i/26)`, i=0..12。直接从网格坐标算旋转 → 支持任意分辨率/宽高比，**不用插值学到的位置编码**；时间索引在每个段边界重启，跨段顺序由语言模型序列中的位置体现。
- **时空双重压缩**：
  - 输入端（时间压缩）：连续两帧的 2×14×14 RGB 体积展平后做无 bias 线性投影 ≡ stride 2×14×14 的 3D 卷积 → 一对帧变成一张 patch embedding（"压缩帧"）；
  - 输出端（空间压缩）：按 (t, h_blk, w_blk, h, w) 序列化使 2×2 窗口四输出连续，GELU MLP 投到 LM 宽度后 4 个拼接、再经第二个 GELU MLP 融合。
  - 净效果：相对"每帧每 14×14 patch 一个 token"，图像 **4× 减 token**，视频帧对 **8× 减 token**。

### 1.3 MoE 设计（§2.4.1）

384 routed experts + 1 shared expert，top-4 路由，expert 中间维 **5120**，hidden **7168**，68 层（前 4 层 dense）。

两个路由技术值得单列：

**文本：有状态负载均衡（bias-only）**
per-expert routing bias 加到 affinity 上决定选择，但**权重用 bias-free 分数在选中集合内重归一化**（bias 只影响 who，不影响 how much）。
再加一个**带符号的不平衡计数器**：同方向持续偏差 → 更新步长逐步放大到预设上限；方向反转 → 纠正并清零。

**视觉：block-wise expert-choice**
视觉 token 相似度高、容易挤到同几个 expert 形成热点（长上下文训练尤甚）。
改成在**每个视觉 block**（最大连续视觉 token 区间）内，让**每个 expert 自己挑 top-B token**（expert-choice），天然有界且不引入因果泄漏。
且**只有文本 token 参与负载统计**（驱动 bias 更新和 aux loss），视觉分布不污染文本路由状态。

> → FINDINGS §4：bias-only 把 18.7× 压到 **1.28×**，50 步内收敛，**200 个死专家全部复活**；视觉 EC 让你构造的 96× 热点变成 1.00×。
> 坑：bias 步长必须以 **router logit 为单位**（我的第一版给绝对值 0.02，相对方差下完全无效）。

### 1.4 Muon 优化器（§2.3）

全部训练用 Muon，做了四处适配：

1. **更新缩放**：正交化后的更新乘 `0.2·√max(A,B)`，对齐 AdamW 参数观察到的 ~0.2 更新 RMS，便于复用同一套超参；配 per-head QK-Norm 归一化 q/k 幅度。
2. **参数选择**：Muon 只管二维矩阵，**embedding / LM head / ViT / 非矩阵参数走 AdamW**。ViT 保持 AdamW（换 Muon 掉点）。
3. **语义矩阵边界**：QKV 按 head 拆、MLP fc1 拆 gate/up、MTP 的 embedding-hidden 融合投影拆两半、MSA2 的 index-query 投影按 head 拆；每块用自己的维度独立正交化再拼回。
4. **小奇异值**：Polar Express 10 步在首尾层仍有更新 RMS 远低于 0.2 的问题（小奇异值压不到 1）。自研 **10 步 Newton-Schulz 调度**（附录 C Table 3），把 1e-5 量级的归一化奇异值映射到接近 1，同时保持 1 附近的精度。

> → FINDINGS §5：momentum 0.95→0.80 的论证可纯数值复现，100 步纯噪声位移比 **0.515×**（报告预测 0.466×、实测 0.464×）。

### 1.5 QAT（量化感知训练，§2.4.2）

从 **1M 长上下文 mid-training** 阶段开始，贯穿 SFT 和 RL。**训练前向 / RL rollout / 推理部署共用同一套量化方案**，让模型在整条链路上适应低精度。

| 位置 | 精度 |
|---|---|
| routed expert 的 linear | **block-scaled FP4**，1D block-wise，**不用随机 Hadamard 变换** |
| attention 投影、shared expert | FP8 |
| sparse attention 的 qkv | FP8 E4M3，无 block scaling |
| indexer 的 Q/K | block-scaled FP4（让稀疏选择在训练时就暴露在 index 量化误差下） |

反向：用反量化后的操作数做 BF16 backward GEMM（保持与量化前向一致）；value 梯度靠重算 score + log-sum-exp + 重放 scaling 统计来复现前向的 FP8 舍入（思路类似 Attn-QAT）。FP4 linear 的 per-token scaling 与 FP4 packing 融合，避免中间内存流量。

### 1.6 投机解码草稿模型（§2.4.3）

两段式：先用一个 **MTP 模块**（M2 系列设计）从零联合训练加速主模型收敛；从 1M 阶段起换成 **5 层 dense 的 DSpark**。DSpark 的 loss 梯度**不回传主干**（避免扰动主模型表示）。

> → 后训练阶段 DSpark 还要在线共训，见 §5.4。

### 1.7 位置编码（§2.4.4）

文本与视觉 token 统一 **1D 位置**；RoPE 只加在部分通道；长上下文用 **YaRN** 缩放频率，但**去掉 YaRN 的 attention temperature scaling**——因为 MSA2 选的 token 数不随序列长度增长，温度效应本就不存在。Main / Index 两分支共享同一套缩放频率。

---

## 2. 训练基础设施（报告 §3.1–3.2）

### 2.1 ViT 与 LLM 完全解耦调度

ViT 在**所有 rank 上复制**：先把全局 batch 的所有视觉输入跑完前向，再开始 LLM 的 forward-backward；LLM 调度结束后**重算 ViT 激活**再跑 ViT 反向。ViT 计算与 LLM 的参数 all-gather、梯度归约重叠。

### 2.2 Interleaved combined-1F1B

PP + VPP + EP + CP 组合。用 **selective recomputation 而非 activation offloading**——因为主机-设备传输会和 RDMA 的 MoE dispatch/combine 抢同一条互联和内存带宽。
进一步降峰值内存：MoE 激活、FC1 输出、EP 通信 buffer、permutation 梯度**用完立即释放**；cooldown 阶段限制 host submission lookahead 防止 pending allocation 堆积。

### 2.3 UltraEP 重设计（实时冗余专家，§3.2.1）

原版 UltraEP 把专家复制**放在关键路径上**：dispatch 要等复制权重、下一个 MoE 层前必须归约复制梯度——两者都与 interleaved combined-1F1B 的 overlap 冲突。改造两处：

- **异步权重同步**：复制权重只有 expert GEMM 需要、dispatch 不需要 → 在配对的 attention 前向期间就发出，只在 expert GEMM 前等；用 per-peer release/acquire 协议确认传输完成（dispatch 不再是隐式屏障）。
- **轻计算梯度归约**：复制梯度走 GPU **DMA copy engine** 分块传输，用异步 bulk-copy 驱动本地归约，把算力留给重叠的 attention 反向；归约只在 expert 权重梯度就绪后启动；去掉复制体清 buffer 前的跨 rank 等待（原长尾主因）。

仍兼容 DeepEP（从框架拿 communicator），并消除热点专家所在 rank 的内存不均衡。

### 2.4 视觉编码器三层负载均衡（§3.2.2）

DP 级（按预估 ViT 代价在加载前预分配样本，只交换 per-sample 元数据，可选 step-rotating 跨节点 tie-breaking）→ 图像级（min-heap LPT 调度，代价模型对 patch 数**二次**以反映 attention 计算）→ token 级（**虚拟 CP 组**，每轮评估 token 负载与尾部严重度，只在 max/mean > 1.5 时激活 ViT-CP，只沿 token 切 transformer 块，并按活跃 CP 度缩放复制权重梯度）。三层各自可独立开关。

### 2.5 MagiSparse（长上下文 CP，§3.2.3）

基于 MagiAttention，专为「indexer + sparse + KL」这个模式设计：无 padding 的均衡 CP、通信与计算完全重叠（volume reduction + topology-aware collectives）。

重叠的依据：两个分支各自都有**不依赖远端历史**的计算阶段。
- 前向：`index-K exchange` 与 main-branch 的 Q/K/V 投影重叠；`main-KV exchange` 与 indexer 打分 + block 选择重叠。
- 反向：一个分支的历史交换/梯度归约与另一个分支的反向计算重叠。

**KL backward prefetch**：开启 core-attention recomputation 后，indexer KL 反向只依赖前向张量和保存的统计量，**可以提前到下游 attention 梯度就绪之前执行**。不 prefetch 时 attention 重算和 KL 梯度要等 MoE dispatch-backward，KV 通信窗口很窄。prefetch 把 `/` 交换与 MLP 前向重叠、把 attention 重算与 KL 反向与 MoE dispatch-backward 重叠。

### 2.6 训练稳定性（§3.2.4）

把每次故障的损失拆成 `T_lost = T_detect + T_diagnose + T_restart + T_reload`。

- **三层遥测**：硬件层（故障检查、网络诊断、高精度节点监控，抓 fail-slow）、中间件层（集合通信/EP inspector、py-spy、GPU kernel debugger、PyTorch Flight Recorder）、应用层（结构化日志 + 周期性细粒度 GPU event profiling，全局对齐时钟给每 rank 每个 pipeline 操作计时）。
- **LLM agent 做根因分析**：把专家诊断流程**编码成可复用 skill** + 专门分析工具，自主查指标、看日志、跨层交叉验证。
- **MGraph**（全 rank 依赖图执行分析器）：同步训练里一个降级 GPU 会拖住依赖它的 peer，让等待的 rank 变成**受害者而非根因**。MGraph 把运行时延迟映射到全 rank 执行依赖图（结构相同的 rank 共享图模板以加速全集群分析），用关键路径分析和 **what-if replay**（把可疑操作延迟重置为健康基线，估计可恢复的 step 时间）定位真凶操作和真凶 rank。
- **恢复侧**：预建 C++ 扩展到镜像、共享 Triton kernel 与 autotune 缓存、每节点只取一次数据集索引、初始化时把 checkpoint 预取进 page cache、启动预热跑通信与 JIT kernel。**异步 checkpoint**：只在校验点期间停住把参数和优化器状态拷进 pinned `/dev/shm` buffer，然后把引用交给后台 worker（避开 expandable segment 下昂贵的跨进程 GPU 内存共享）；这些 buffer 同时充当节点本地内存 checkpoint 层，异步刷持久存储。

---

## 3. 推理栈（报告 §3.3）—— 技术密度最高的一章

### 3.1 Kernel / 部署级（振武 M890 + 昇腾 950DT 超节点）

**(1) 投机式 online softmax（≈10% kernel 加速）**
利用两个经验性质：indexer 高分 token 与 main attention 高分 token 高度重合；TopK 按 indexer 分数**降序**吐出 block。所以假设首块已含最大值，直接累积 `w = exp(s − m)`，**跳过每 block 的 max 归约和输出重缩放**（后者在长序列多 block 稀疏场景下尤其贵）。
为什么安全：online softmax 对参考值 m 的选择**代数上完全不变**（分子分母同除 e^{−m}），唯一实际约束是 `exp(s−m)` 不溢出。假设被打破时才回退完整 online softmax。

**(2) 2 层前瞻 indexer 独立部署（≈10% 延迟下降，吞吐损失 <2%）**
在国产超节点上设备间通信太快，重叠收益有限，indexer 反而成了串行瓶颈。于是把它拆到一组独立设备上，用设备配比让 indexer 与主模型前向并行。

**(3) TP GEMM 融合计算与通信（≈8% 延迟下降）**
小 batch 解码时 QK 和 O GEMM 都 memory-bound（权重分片主导流量）。
QK GEMM 按**输出维**切、O GEMM 按**输入维**切；与标准 TP 不同，每设备初始属于不同 DP 组、持有不同输入 token，需要额外的 token 布局变换和输入量化——把这两步与设备间通信重叠。
把 post-GEMM **RMSNorm、RoPE、FP8 量化、KV cache 写入全部融进 QK GEMM**（因为一个 256 维 head 的列分散在各 rank/tile 上，kernel 要等所有 tile 写完才能读对端写的列做 per-head RMSNorm）。
O GEMM 与后续 **reduce-scatter 融合**，消除"先写 HBM 再被独立归约 kernel 读回"的往返。

### 3.2 MFlashKV — KV 卸到 SSD 还不掉延迟（§3.3.2）

HBM 只留：活跃会话的**压缩索引**、pinned 的 sink 与 local block、缓存的历史 KV。完整历史放本地/远端 SSD。

- **提前取数**：用 MSA2 lookahead **已经算出的** block 选择来规划读；每请求每层对 query 位置的选做去重、解 cache hit、为缺失的历史 block 预留 HBM slot；prefill 的选择预热 decode cache。压缩索引常驻 HBM；page 对齐的 KV 布局提供统一的 4 KiB 读写与分配单元。预留 slot 受保护直到 attention 最后一次使用。
- **GPU 驱动的异步 I/O**：一个 **submission kernel** 发出计划好的读就返回（不需要常驻 polling kernel），模型计算继续；一个独立的 **completion kernel** 在消费它的 attention 执行前校验完成、建立 HBM slot 的数据可见性。本地与远端 SSD 都走这条批量化路径，**两端都不需要 per-I/O 的 CPU 处理**。
- **关键对齐**：block size 16 + head dim 256 → 8-bit KV cache 的每个 block 正好等于 **4 KiB SSD page**，消除读放大。
- TopK 也用硬件友好的形式：FP16 选择分数；1M 上下文下 16-token block 给出 65,536 候选（block ID 恰好 16 bit）；把保序的 16-bit 分数编码与 block ID **打包进一个 32-bit key**，用原生 32-bit 比较和 subgroup 归约同时处理分数与 ID。

### 3.3 AFD（Attention-FFN 解耦）+ 四个配套 co-design（§3.3.3）

把 attention 和 MoE 拆成两个 GPU pool，用小 attention micro-batch 喂大 expert batch。

**为什么必须拆（报告自己算的）**：routed expert 的算术强度
`FFN(b) = 6H / (3·4H/b + a)`，其中 `b_half` 是半饱和点。`b ≪ b_half` 时 expert 权重流量主导 → FFN 能处理更多 token 而延迟只微增。

四个配套优化：
- **跨 micro-batch 共享专家融合**：每个 attention rank 上跑的 local shared expert，其输出要到 routed dispatch-FFN-combine 完成后才被消费 → 可以把多个 micro-batch 的 shared-expert 输入融成一个 GEMM。
- **小 batch MSA2 kernel + INT8 combine**：combine 流量相对 16-bit 传输减半。
- **两级均衡**：粗粒度配比 attention 与 FFN 容量；运行时在 FFN 的平坦 memory-bound 区间内调 micro-batch 数量与大小。
- **EP16 FFN 组**：EP8 的权重读时间是 EP16 的 2×；EP32 不增加单 expert 可用 token 上限，却把 combine 交叉时间近乎减半 → EP16 是最优宽度。

> → FINDINGS §4：从报告流量模型推出 `A(b)/A_max = b/(b_half+b)`，**b_half ≈ 2389 token/expert**；4K 全局 batch 下每 expert 仅 42.7 token，算术强度只有渐近值的 **1.8%**。所以 AFD 不是优化，是**不做就废**。
> 但 **combine 瓶颈没能在我的带宽账下复现** ❌（EP16/B=16K 时 ffn 451us vs combine 73us），要让 combine 赢，per-rank 有效带宽得低到 0.065 TB/s（比我假设窄 6×）→ 报告那张图必然包含 dispatch、fan-out 与尾延迟，需真机多节点 trace 才能判定。

### 3.4 功耗感知编程（§3.3.4）—— 全文最有洞察的一节

**观察**：持续 prefill 下，算力密集的 QKV/O 投影**从第一层就跑在受限频率**上，后面的 MSA2 和 MoE grouped GEMM 逐层变慢。
**机理**：硬件两套时标不同的电源管理（快的瞬时功率保护 + 慢的多窗口累积自适应），且**频率状态跨计算资源共享** → 耗电的投影给后续 kernel 留下一个低频率状态。
**多重前向消融**：把投影换成同样时长的低功耗占位计算，下游未改动的算子反而快约 **10%**，超过直接绕过投影的收益。

结论反直觉：**塑造一个 kernel 的功耗比删掉它的工作更划算**——一个 kernel 的 pipeline 成本包含它对后续 kernel 的"功耗外部性"。

三条实践：
1. **接受硬件降频而不是躲避**：`P_dyn ∝ f^α`（α>2）→ `E_op ∝ f^{α−1}`，让硬件自己降频比显式限资源更省电且更保吞吐。限资源/串行化会让被限 kernel 自己慢 **60–150%**。
2. **按能量而非延迟调 kernel**：对功率受限的频率不敏感投影，用 tile 顺序、布局变换、协作式数据复用降低 off-chip 流量与 cache 访问，把节余的功率预算让硬件换成后续 MSA2/MoE 的更高频率。多前向 prefill 延迟降近 **6%**，其中一半以上来自下游算子变快。
3. **pipeline 级功耗预算**：多流计算-通信重叠时，若通信在关键路径上，**故意降低并发计算流的资源利用率**以保留关键路径的频率余量。候选 kernel 一律按**全阶段/端到端**评估、ABBA 交错测（消除热与频率历史漂移）、按实测运行频率解释 profile —— 局部中性甚至略慢的 kernel，只要换来下游频率恢复就采用。

### 3.5 Fast MegaEngine（小 batch 超低延迟解码，§3.3.5）

- **持久化 megakernel**：8 路 TP；每层每 GPU 两个持久 kernel（attention 侧 + MoE 侧），**一个 workgroup per compute unit**；workgroup 按阶段固定角色，再分成 consumer thread group（驱动 MMA）和 producer thread group（用异步 bulk-copy 把权重页和 KV 行流进 barrier ring、搬运跨 rank 记录）。
- **TP 折进 kernel**：output projection 和 MoE output 的 all-reduce 变成对各自所持 slice 的 reduce-scatter / all-gather，方式是往**对端 arena**（每块 GPU 都映射进地址空间的 buffer）推 **16 字节 epoch-tagged 记录**；接收 workgroup 只 poll 自己要的 tag，**data + tag 单次 single-copy-atomic load**。无 grid barrier、无集合通信库、**无 host 同步**。
- **早依赖 launch 链**：68 层一步 **136 个 kernel**（indexer rank 上 137）串成一条链；kernel 的 consumer 线程在**触发后继时**才等前驱 grid（不是 kernel 入口等），早完成的 workgroup 把算力让给下一个 kernel；下一层的 normalization workgroup 从 owner 的 all-gather 记录直接重建输入，不等前驱 grid。整步回放成**两个 captured execution graph**，中间无 host 工作。
- **专用 indexer rank**：8 卡里 1 张专门跑 Index Branch（持有全部 68 层的 index 投影和压缩 index cache），利用 2 层 lookahead 在同一层内算好下一层的 block ID 并推进其他 rank 的 arena；top-128 选择跑在**没有 routed-expert 工作的 MoE workgroup** 上。前两层仍在关键路径上从自身输入选块；第 2 层起，上下文相关的索引选择基本与 Main Branch attention 完全重叠。

---

## 4. 预训练与中训练（报告 §4–§5）

### 4.1 预训练（§4）

- **24K 序列长度，从零就用稀疏 attention**（见 FINDINGS §1：24K 在 prefill 交叉点之上 5.8×）。
- 语料：网页、书、学术文献、PDF、代码、视频、领域视觉数据。**所有文本管线都加图像感知处理**（启发式图像过滤、图像去重、图文相关性评估、模型打分），并构造大规模任务/领域特定视觉数据集（alt-text、captioning、grounding、OCR、视频理解、GUI 交互、视觉编码）。
- **WSD** 学习率调度，峰值 **2e-5**，weight decay **0.1**，zero-centered RMSNorm，QK-Norm 参数加 weight decay。
- **ViT 预训练**：先用 **CoCa** 框架在自有图文数据上联合优化对比 + 自回归描述目标，逐步升分辨率；再把绝对位置编码换成 **3D RoPE**。M4 只迁移 **vision encoder** 权重，**projector 从零初始化**，两者与 LLM 联合训练，**ViT 学习率 = LLM 的 1/10**。

### 4.2 中训练三阶段（§5.2）

YaRN 缩放因子**始终相对原始 24K 计算，不累积**；每阶段开始重置优化器状态；长度分布按目标重调，短样本仍留在混合里。

| 阶段 | 上下文 | 内容 | LR |
|---|---|---|---|
| 1 | 24K→**192K** | 大规模引入轨迹数据；自然数据保持高占比（提供长程依赖 + 防止通用能力遗忘） | warmup 后线性衰减 |
| 2 | →**1M** | 自然/轨迹比例不变，重调长度分布 | 保持阶段 1 末值 |
| 3 | 1M | **SFT**：轨迹为主的 ChatML 数据，为 RL 冷启动 | 短 warmup + cosine |

### 4.3 轨迹数据管线（§5.1）

过滤（敏感/有毒、低质）→ 精确 + 模糊去重 → 对 benchmark 去污染 → **轨迹级与 turn 级修复**（改写低质片段 / mask 掉有问题的 turn，而不是整条丢弃）→ 跨领域/harness/query 分布监控与再平衡。

四个构造目标：长上下文理解（按原子能力构建：信息检索、信息聚合、长输入推理，再用迭代 agentic loop 组合成多文档/多步任务）、能力与环境广度、前沿深度与长程规划（与领域专家共建高保真环境 + 专家级轨迹）、跨 harness 与推理档位的泛化。

覆盖 6 个垂直域：**Coding / Cowork / CUA / Design / RSI / Cyber**；训练时见过几十个外部 harness（Claude Code、Codex、OpenCode、Pi、WorkBuddy 等），另对自研 MiniMax Code 做定向优化；训练 **5 个显式推理档位**（low / medium / high / xhigh / max）。

---

## 5. 后训练（报告 §6）—— 篇幅最大，"scale-out then scale-in" 的三个支柱

### 5.1 MSynth：全自动 RL 任务合成（§6.1）

标准化为 **Harbor 格式的 `(Query, World, Verifier)` 三元组**：
- **Query**：自然、与解法无关的目标陈述；
- **World**：隔离可复现的执行环境（容器镜像 / workspace 快照 / 虚拟桌面 / 多服务网络）；
- **Verifier**：可执行断言、测试套件或细粒度 rubric 评分，rollout 期间**对策略严格隐藏**。

三个组件：

**(1) 标准管线（广度骨干）**：挖真实世界场景 → 起可执行沙箱 → 生成 Harbor 候选。
Coding 实例化的四步：curation（过滤活跃仓与已合并 PR，用**随机化 workspace 路径**建 per-repo 基础镜像，把 PR 在文件级切成 reference code patch 与 candidate test patch）→ 环境与信号验证（多沙箱重复跑过滤 flaky，判定确定性的 **F2P / M2P / P2P** 转移）→ 规范合成（规范 agent 对齐 issue 描述与已验证测试覆盖，写解无关、无泄漏的问题陈述 + 语义保持的多语言/风格增强）→ 反作弊打包（rollout 前清洗 Git 历史，双容器隔离判分防改测试路径）。

**(2) 三条定向管线（补短板）**
- **弱类合成**：按 taxonomy 与生态 profile 策略弱项 → 定向到数据湖找匹配的代码库/历史变更，复用同一套环境供给与信号抽取；
- **在线失败模式挖掘**：把去标识化的外部部署失败抽象成文本 pattern seed，在通过 repo-fit 检查的公开仓上重建完整 Harbor 任务（含 trap 复现该错误）。**目标模型重放不复现该错误的直接丢弃，而不是人为加难**；
- **工作区快照回放**：有合规授权的内部 workspace 直接把快照还原成初始容器镜像（清洗敏感/泄题物），保住复杂本地依赖树、构建配置与工作区状态——这些无法从 trajectory log 忠实重建。

**(3) Mill（统一精炼环）**
固定住**问题陈述和基础镜像**，只允许改 verifier 与"证明物"（alternatives / traps），仅在执行 hook 或 reference patch 与规范矛盾时才允许受控调整。
四阶段 + 严格上下文隔离的三个 agent（Author / Solver / Reviewer）：
1. **需求驱动编写**：Author 只看问题陈述和基础仓，先分解显式与隐含需求、写一个**独立替代解**；然后才打开原测试与 reference patch，细化行为检查、恢复基线回归测试、构造**单需求 trap**。
2. **机械门（无 agent）**：参考解重复通过、no-op 必须失败、每个 trap 必须被拒（压 FP）、每个 alternative 必须通过（压 FN）；任一不符→ 同 attempt 内退回 Author 修复。
3. **盲测 rollout 审查**：多个独立的、**看不到 verifier** 的 Solver rollout；Reviewer **只看任务实际执行形态**（拿不到 traps / alternatives / 作者报告），按结构化缺陷与捷径 taxonomy（不可解规范、泄漏、坏/flaky verifier、过/欠约束、篡改历史或测试）给每次 trial 判 correct / FN / FP。
4. **状态控制迭代**：规则化 Controller 在有界轮次内判 clean（直接交付）/ usable（存为 fallback 继续追求 clean）/ disputed（带审查发现与误判 trial 开新 Author 沙箱）/ unsolvable（拒绝）。

### 5.2 28 个领域专家 RL（scale-out，§6.2）

**为什么分**：不同域轨迹的 horizon、交互协议、reward 结构差异巨大，分开训练避免跨域干扰，且能跨异构集群并行。

7+ 域 / 28 条 track：Coding **9**、Terminal&Agent **6**、Computer Use **4**、Design&Artifacts **2**、Science **2**、Cyber **1**、Finance **2**、其他（法务/咨询/电路工程）**2**。

**算法：CISPO**（Clipped Importance Sampling Policy Optimization）。重要性权重被 clip 且**不参与求导**，防止策略偏移大的 token 主导更新；token 级归一化让不同长度轨迹的 token 等权。**RL 直接用 FP4 训练**（对齐在线推理部署）。

两个 FP4/AdamW 细节（报告写得很好）：
- **AdamW 的 ε 在这里不是小事**：LM head 上未采样 token 的梯度是 softmax 残差 `p(x)·h`，单个可忽略但覆盖大半个词表、会累积成参数漂移。ε 应取在「残差梯度尺度之上、有信息梯度尺度之下」，从而选择性阻尼低幅残差更新，同时保留真实策略更新。
- **FP4 RL 下小更新会在量化中丢失**、传不到 rollout 用的低精度参数。解法：用高精度 SFT master weight 初始化，或同步到 FP4 时用 **stochastic rounding**（按域独立启用）。

**推理档位 + turn 惩罚（这块最有料，§6.2.3）**
- 只惩罚 reasoning token 长度会诱导模型「缩短单轮推理但靠反复工具调用补偿」→ 执行更碎片化、更难迁移。所以加**联合惩罚**：`ℓ/L_norm + λ·τ/τ_norm`（τ = 交互轮数），鼓励在每次交互内做更完整的推理与实现，而不是只把单轮提前结束。
- agent 轨迹长度**重尾**：绝对惩罚会让长轨迹全部顶到 cap、失去梯度信号（平均变短但极长轨迹不变甚至更长）。改成**相对子组下分位的惩罚** `[ℓ−q_p(ℓ)]₊`，延迟饱和、恢复上尾的惩罚差异。
- **保序约束**：要求 `p_max < 正负样本的 reward margin`，保证效率惩罚只在正/负类**内部**重排，**不翻转成功与失败的排序**。
- 实测：总 token 少约 **20%**，轮数大幅下降，每轮 token 增加；DeepSWE v1.1 上（mini-SWE-agent 与 OpenCode）每个档位都用约 80% 输出长度拿到更高 pass rate。

**其它**
- **域特定结果奖励**：编码用测试、cowork 用可执行检查 + 结构化 rubric、CUA 用最终环境状态；kernel/性能任务**先验正确再给 speedup**；cyber 看目标是否达成。
- **行为惩罚**：无效工具调用、重复动作、过宽的文件系统搜索在 completion 或 trajectory 级扣分。
- **上下文管理**：长程编码用轨迹过滤 + horizon 混合；CUA 优先保留最近截图与任务相关视觉状态。超长但无状态沙箱需求的任务，**分段 rollout + 训练**，中间状态存进 prompt pool 以便后续迭代续跑。

### 5.3 MOPD（scale-in，§6.3）

学生 on-policy 采样轨迹 → 对应领域专家对**同样的 token、同样的上下文**（prompt + 历史输出 + 工具返回 + 环境观察）打分 → 取 log-prob gap，clip 后作为 token 级 advantage，直接塞进 CISPO 的目标（任务 advantage 换成蒸馏 advantage）。

**关键工程性质**：专家**不需要 rollout、不需要出全词表 logits**，只需对已完成轨迹做 batched prefill 打分。→ 避免每个专家一套环境集群，也避免传输词表大小的分布。

三个难点各自的技术：

**(1) 专家路由与配比（§6.3.2）**
每个样本只路由到对应域的专家打分。入口权重由**四个信号**决定：专家在自身域的提升、OOD 表现、token 效率、**学生吸收该能力所需的梯度预算**（难吸收的给更多 token；易于迁移的不浪费梯度预算）。
注意采样频率 ≠ 优化影响力（环境失败、打分失败、截断、样本过滤都会减少有效轨迹；token 级聚合下长轨迹域贡献更多有效 token）。

**(2) 稳定性：Muon momentum 0.95 → 0.80（§6.3.3）**
推理链很漂亮：
- Muon 对 Nesterov 调整后的动量矩阵做正交化、把活跃奇异值推向 1，**整体更新尺度每步固定** → 信号体现在**方向结构**而非幅度。
- 梯度可看作 `G_t = g_signal + g_bias + g_noise`。0.95 过度压制各向同性采样噪声，让**弱的系统性 bias 在中性方向上凸显**，再被 Newton-Schulz 放大成连贯漂移。
- 预测：0.95→0.80 的 100 步纯噪声位移比 **0.466×**，实测 64 个 router 层 **0.464×**。
- 第二个原因：大 momentum 放大异步 rollout 的滞后。on-policy 蒸馏里一旦过冲把学生推进退化 rollout 区域或扰动域无关参数，**专家只会给学生新到达的状态打分，别处没有纠错信号**。
- 注意 Muon 的 Nesterov lookahead 让有效记忆本来就很短：`m = −1+(1−μ)u + μg` → 当前梯度线性权重 `1−μ²`；μ=0.80 时已占 36% 线性权重 / 74% 方差能量。再降到 0.50 **无额外收益**（收敛 plateau 相同）。

**(3) 分阶段视界扩展（§6.3.4）**
先在**截断的轨迹前缀**上训练（学生 rollout 与专家打分都截断）。三个理由：
- 长程任务的 log-prob gap **集中在早期步骤**（学生上下文与专家会走的状态对齐、专家预测校准良好），学好前段已能收回大部分性能；
- 轨迹一长，学生动作与环境输出的微小偏差累积，后段对专家**严重 OOD**；专家在这些漂移尾部给出的是**系统性偏差而非零均值噪声**，而 token 级聚合会让这些有偏尾部 token 主导梯度；
- 截断还避开噪声长尾生成、缩短 rollout / 专家 prefill / 优化的序列长度。

实测：前缀阶段用 **10–15% 的 GPU hour 补上 ≥80% 的差距**；全程 **<40% 预算**接近或略超专家上限；而全长训练花 **2.5×** 算力仍在两个 benchmark 上低于专家。

**(4) 自适应多阶段工作流（§6.3.5）**
每阶段重新选学生初始化、活跃专家集、数据、训练视界、域采样权重；训练中监控 benchmark、与专家的 log-prob gap、轨迹保留率、各域有效 token 占比来驱动阶段切换。因为专家只做前向打分，**新训好或升级的专家可以在阶段间直接加入/替换，而不用重启合并**。

### 5.4 Forge：后训练基础设施（§6.4）

**为什么需要新框架**：百万 token 多轮 rollout + 28 个专家 + 2.74T 模型，远超常规同步 RL 循环。三个系统性质：稳定性（故障常态化，但权重每步更新、长轨迹昂贵 → 要细粒度在线容错而非整作业重启）、效率（多轮交互产生重尾轨迹长度与迭代内剧烈负载变化，rollout 与训练共享大量可复用计算）、灵活性（同时支持在线 RL 与 MOPD、任意外部 harness 与沙箱）。

**(1) 架构与调度（§6.4.1）**
- Rollout 与 Trainer **同池共置**，控制面 RL Scheduler 按迭代阶段与实时负载动态把全部或部分节点切换角色。
- rollout 内 **EPD 分离**：Vision Encoder 节点训练/推理共享；Prefill 与 Regular Decode 支持**原地角色热切换**；decode 层另设 **Fast MegaEngine** 层处理长尾。
- OPD 时另有 **Expert Nodes** 池，由 Expert Scheduler 管理，多冻结专家按需换权重、**时分复用**。
- **Checkpoint Service** 作为统一权重与状态平面连接所有部件；配**分布式 Storage Pool**（聚合活跃与 standby 节点的 host DRAM + SSD，承载缓存的视觉 embedding、全局 prefix KV cache、Checkpoint 状态）与 **Standby Node Pool**（平时当可抢占低优先级 rollout 节点，可被高优任务收回或顶替故障节点）。
- **P/D 热切换 5–10 秒，额外开销近乎为零**：两个角色需要的所有运行时状态、执行图、元数据在启动时就捕获在**预留虚拟地址段**里，物理显存按需映射给当前活跃角色 → 被中断的在途请求带着已生成前缀无缝续跑。只剩不可避免的权重通信与不同并行布局的重分片。

**(2) 预测式 rollout 调度（§6.4.1）—— 我认为是全文最漂亮的一处**
在线服务的 autoscaling 是被动的，因为外部到达不可控；但 **RL rollout 是闭系统**：总并发、会话进出由框架界定，每个会话的活跃 turn / 工具调用 / 累积上下文都**被中心跟踪**，工具返回确定性地进入下一轮推理或终止轨迹，连模拟用户 turn 都是瞬时触发。→ **未来推理需求可以提前算出来**。
- 任务侧 AFlow 维护 **Global Session Table** + 模型化的 **Unified Trajectory Predictor**（预测工具调用剩余时长、工具返回 token 长度、剩余交互轮数与未来生成 token），每 **5 秒**（生产值）向 Forge 报标准化状态与预测，屏蔽上层 harness/沙箱细节。
- 控制面 Forge 的全局 RL Scheduler 用在线采集的 prefill/decode profile 表建**前瞻代价模型**（显式计入 HBM KV 容量约束与 P/D 切换本身的开销），每调度间隔解出未来视界内的最优 P/D 拆分，**只有在预计吞吐收益超过净收益阈值时才切换**，短暂尖峰交给请求队列吸收。
- 并行地按预测的剩余生成长度与轮数给会话排序，把 **top-k 长尾轨迹提前路由到 Fast MegaEngine**，削重尾同时保住 Regular Decode 池的高聚合吞吐。
- 效果：对比固定 P/D 拆分 **+51%**、对比反应式滞后切换 **+13%** 的有效 rollout 吞吐。

**(3) 快车道半异步 RL（§6.4.1）**
长尾轨迹跨多次策略更新会累积大量 off-policy staleness；且 Windowed FIFO 下**滞留在窗口头的 straggler 会卡住窗口推进与 prompt 补充**。而 RL 训练的 global batch size 由算法固定，trainer 节点线性扩展时边际收益递减 → 拿一小部分算力加速 straggler 几乎不损训练速度。
- 凑满一个训练 batch 后立刻进入半异步：主 rollout 池切 Trainer 开始更新，一小撮 Fast MegaEngine 节点组成**快车道**吸收剩余在途 straggler——**直接迁移 KV 上下文状态避免 reprefill**，并记录 **per-segment policy 版本与行为 log-prob** 供 off-policy 修正。
- OPD 下残留学生 straggler 则复用轻载的 Expert Nodes 上的 Fast MegaEngine。
- 效果：**P90 / P99 off-policy staleness 降 37% / 68%**，rollout 与训练吞吐都不降。

**(4) Checkpoint Service + delta 专家热切换（§6.4.1）**
问题：一个 MOPD 实验可能同时跑 **40+ 个垂直域专家**，请求量高度倾斜 → 给每个专家独占实例会让大量加速器空转；但每次切换从文件系统加载权重超过 **100 秒**，会吃光复用收益。
解法：权重预加载进分布式池，切换时经 **RDMA** 直取分片 → **3T 模型权重切换 <10 秒**。
再加 **Delta-Based Expert Hot-Switching**：专家都从同一 base 微调，权重差很小 → 预计算并压缩权重 delta 存池里（只占完整 checkpoint 的 **1–10%**），切换时取压缩 delta 并在加速器上直接解压。
Expert Scheduler 两种模式：常规按「队列深度显著超过当前专家」触发；**blocking 模式**在 Windowed FIFO 下当 batch 仅因少量未打分样本而卡住时，**抢先切到卡住窗口头的那个专家**。

**(5) Tree-MSA：前缀共享树训练（§6.4.2）**
agent 轨迹天然是树（上下文压缩、历史重写、子 agent 调用让同一轨迹的多次调用**共享长前缀**）。逐个调用线性展开会在十万 token 级上下文上重算共享前缀。
→ 沿 **MSA2 的 KV block 边界**把同一轨迹的调用合并成一棵前缀树，**共享前缀每 packed sequence 只算一次**；树上 attention 限制每个 token 只能看自己分支的祖先路径，前向输出再按 position mapping 拆回算 per-call loss —— **与独立序列训练在 loss 和梯度上严格等价**。
- **容量感知打包**：单行容量 `M` 不够时把调用分到多行，每行保留所需祖先前缀使前反向可独立执行、不跨 micro-batch 传状态。因为轨迹多是「一条持续延长的主路径 + 若干早先历史重写留下的短分支」，按插入序打包会用早期短分支塞满第一行、逼后续行复制深共享前缀 → 改用 **main-path-first packing**（先装最长主路径及其深分叉，只把浅的近根分支拆出去），最小化跨行前缀复制，并在次要行留下连续空闲容量装别的树。
- **树感知的 MSA2**：Index Branch 也受树 mask 约束，**兄弟分支上不可见的 block 永不被选**；树 mask 下每个 query 的索引扫描量按**可见祖先路径长度**而非物理位置缩放 → CP 按**实际扫描负载**分 rank，按节点粒度合并跨节点历史 KV 传输。

**(6) Rollout-driven EPLB（§6.4.2）**
预训练的 EPLB 只能从历史步外推；RL 直接在刚由 rollout 生成的轨迹上训练、semi-async 滞后有界 → **rollout 期间记录的 per-token 路由决策就是下一步训练的真实路由负载**。
- 跨节点 **Expert Shuffle**（每步前，从聚合的 mini-batch 路由计数出发，把过载节点上的热专家与 peer 上的冷专家互换，参数与优化器状态一起迁移，步内固定）；
- 节点内 **Expert Duplication**（每层把热专家权重经高带宽节点内互联流进 peer 的**per-layer 临时 buffer**，拆分该专家的 token batch、反向归约梯度，buffer 用完即释放，**不增常驻参数或优化器内存**）——因为 trainer 受优化器状态内存与跨节点带宽约束，不能大规模动态复制专家；
- rollout 侧 **Rollout EPLB**（无优化器状态负担，权重同步时直接用上一步路由统计更新跨节点驻留专家映射与冗余副本槽位）。
- 效果：训练效率 **+15%**、rollout decode 吞吐 **+18%**、prefill **+6%**（小 EP 配置）。

**(7) DSpark 在线共训 + Rollout Anchor Replay（§6.4.2）**
RL 持续更新策略会让草稿模型与目标模型分布漂移、**投机接受长度持续衰减**（实测编码 RL 任务前 10 步 4.42 → 末 10 步 4.23）。
→ DSpark 直接复用主干前向的 hidden state、以加权辅助 loss **在线共训**，每步随策略权重同步到推理引擎。
再加 **RAR**：草稿模型最常在目标策略的**高熵 token 位置**被拒，而这些位置又正好是后续投机 block 的起点，真实 anchor 在序列上**分布不均**；均匀采样会把监督浪费在已高接受率的低熵位置上 → **记录 rollout 期间实际发生的 anchor 位置**，训练时直接从这些位置采样。
效果：EAL 稳定在 **4.4–4.6** 窄带内（冻结草稿会掉 0.2；只做均匀共训几乎无改善）。

**(8) 共享 Vision Encoder（§6.4.2）**
RL 时 ViT 与 projector 冻结、且预处理逐位对齐 → 两次前向产生**完全相同**的 embedding，训练可直接复用 rollout 已算好的视觉特征。
借助 EPD 分离把视觉编码拆成**训练/推理共享的节点**：rollout 算的 embedding 直接写进全局 Storage Pool，多轮 prefill 与 trainer 都复用；miss 时把共享 ViT 池当作 **pipeline stage 0 之前的远程 stage**，按 micro-batch 流水线化、经 RDMA 直送 trainer。
额外收益：把原始图像张量与 ViT 激活从 trainer 加速器上清掉、并避免异构 ViT 计算打乱语言模型的 PP 均衡。
效果：多模态 RL 端到端吞吐 **+4.6%**。

**(9) 分层在线容错（§6.4.3）**
- **每迭代异步快照**：每步把模型与优化器状态异步持久化，把丢失进度上界压到一轮；落盘后释放 host 内存副本并挂进 rollout KV cache 池。
- **HBM 常驻快速恢复**：权重同步后推理引擎把加速器权重 handle **按引用**交给本地 holder daemon，进程崩了权重还在；替换实例 **~7 秒**接管（跨节点重建则回落到 Checkpoint Service 的内存平面）；AFlow 沙箱持久化、在途请求带前缀故障转移。
- **分层故障处理**：硬件健康遥测区分瞬时崩溃与机器级故障（ECC / NIC）—— 瞬时原地重启 worker，硬件故障**换 standby 节点而不重启作业**。
- **可抢占 standby 池**：被高优任务抢占时**重路由在途请求而不丢轨迹**，或作为 RL failover 拉取活跃状态加入目标组。

**(10) AFlow：零侵入 agent 执行框架（§6.4.4）**
在模型边界插一个 **OpenAI / Anthropic 兼容的 Inference Gateway**，把进来的请求透明绑定到训练 token、行为 log-prob、轨迹元数据 → 任何能把模型 endpoint 指到 gateway 的 harness 都能直接参与 RL。
- 动态注入采样参数、生成预算、轨迹 ID，**不碰 harness 内部**；
- 把一次 rollout 里的异构模型调用分类成**主对话轮 / 上下文压缩 / 辅助调用**，**选择性 mask 掉不该训的梯度**；
- 在数据面集中裁定轨迹终止与截断。
三层架构：**Task Representation**（任务声明式写成数据：harness recipe、user query、沙箱镜像、reward 逻辑、运行时预算；原生吃 Harbor 与 Uni-Agent 格式）→ **Abstraction**（Agent 原语包装白盒策略或外部 harness；有状态外部依赖如 CPU/加速器沙箱、Redis、复合 reward 评估器封装为可插拔 Service）→ **Runtime**（分布式 worker 并发编排数千个隔离的长程有状态会话，把轨迹/日志/reward 绑定到持久 session ID；支持协作或双 agent 等多 worker 拓扑）。

---

## 6. 评测（§6.5–6.6）

- **5 大能力域、30 个 benchmark**：M4 在 **27 个**上是开放权重第一。默认 temperature 1.0 / top-p 0.95，主表报 **max** 推理档。
- **Agentic Coding**（11 个）：FrontierCode-AA 2.0 **33.0**、SWE-Marathon v1.2 **44.0**、ProgramBench **40.0**（比次优开放权重高 4.8 / 4.8 / 8.5）；Code Arena WebDev **1725**、DesignArena HTML **1440**（接近 Claude Opus 5.5 的 1445）。
- **Research & Systems Eng**（6 个）：FrontierCS 2 **46.6**（+12.6）、RSI-Infra Bench **22.5**（+8.3）、Terminal Bench Science **42.9**、Posttrain Bench v1.2 **38.2**、PMPP-Hard 85.5。
- **General Agent**：Agent Arena **1194**、Vals Index v2.2 **61.7**、OSWorld v2.1 **80.0**（比 Opus 5.5 低 1.8）。
- **Chip Engineering**：Analog Design Bench **88.7**、Razavi-Bench **94.3**。
- **Finance**（7 个全部开放权重第一）：Frontier Finance **64.1**（超过 Opus 5.5 的 57.2 与 GPT-6.2 Sol 的 47.0）、YC-Bench 净值 **$2.9M**。
- **明显短板**：Terminal Bench 4.1 上 56.6 vs Kimi K3.1 Pro 的 68.2。
- **推理档位**：low→max 在 Code++ / OSWorld / Frontier Finance 上分别 +18.3 / +10.6 / +7.4 分，用 1.5× / 1.9× / 5.7× 输出 token，单调可预测。

**真实世界任务（§6.6）**：用真实参照物做可校验的复合设计任务（砌石拱、Jacquard 织机、FPS 游戏集装箱尺寸按公开外廓长度、Mont Blanc 雪道用 IGN lidar + Copernicus 高程、2,002 点高程中位偏差 0.30 m）、自动密码分析（COLM0 伪造、SBCVOLE 单签名提全钥 0.06 s、ARADI 由 5 轮扩到 8 轮、LOCKER 攻击线性系统从 42 PB 压到 58 MB、9 个参数集全部 <2 s 破、TII McEliece 94 个 Track-2 实例 6180×–43400× 加速）、真实仓库审计（556 条 ground truth，单次无引导 Pass@1 定位并修复 **48.2%**，F2 52.4%，Pass@3 **70.9%**）、真实金融交付（116 文件 7,877 页数据房 → 1,078 行 3,846 个活公式的 LBO 模型，零公式错误）、真实芯片设计（用 7 件套国产 EDA 在 ASAP7 7nm 完成 MSA 加速器物理实现，100 MHz 闭合时序，49.2M 测试向量逐位一致）。

---

## 7. 报告自己承认的局限（§7）

1. **预训练**：仍有扩展空间，语料在专门领域覆盖有缺口。
2. **中训练**：数据规模有限，管线内的评测覆盖不完整（缺"处理决策如何影响数据质量与下游能力"的定向评估）。
3. **与前沿闭源仍有差距**，尤其在软件开发上。
4. **effort 分配与 agent 可靠性**：推理投入/输出消耗与任务需求的匹配、对专家任务细粒度要求的可靠控制、产出物与其自我陈述之间的一致性。
5. **实用 computer use 与人机协作**：多轮感知与推理开销让常规任务比人手动更慢；许多桌面 harness（尤其 Windows）仍要跟用户抢输入与窗口焦点。
6. **代码驱动设计的真实感/物理保真/量产级**：人、动物等有机主体在视觉真实感与自然运动上仍难；复杂动力学与多物体交互的物理行为难保；AAA 级游戏质量仍需高保真建模与玩法设计。
7. **科学能力的广度与深度**仍在早期。
8. **Hero Run 与专家合并**：RL 数据与环境复杂度都有很大空间；不同 teacher 在合并时会表现出**相互冲突的行为**，合并后的 M4 并不总能匹配最佳专家的性能与 token 效率。

---

## 8. 读这份报告时的三条判断

1. **架构、系统、数据三层不能混着学**。
   - *算术决定的*（MSA2 交叉点、AFD 的 b_half、EP 的 1/w、KV 容量）—— 一支笔就能判定，且结论与硬件无关，**应先学，因为它决定其余一切是否值得学**；
   - *实现决定的*（kernel 倍数、combine 瓶颈、功耗耦合、异步重叠）—— 只能在真机判定，多数个人租不起；
   - *数据与流程决定的*（28 个专家怎么分、MSynth 的挖掘、Mill 的 FN/FP 收敛）—— 靠工程纪律而非算力，但需要真实验证器与真实用户。

2. **"用了哪些技术"里一半是「借来但改了」**。MSA（前代）、DeepEP、UltraEP、MagiAttention、CISPO、Muon、Polar Express、Harbor、CoCa、YaRN、DSpark 都是外部或前代工作；M4 的贡献集中在**改造与 co-design**：UltraEP 的异步化、Newton-Schulz 小奇异值调度、MSA2 的四项、MOPD 的 momentum 与视界扩展、Forge 的预测式调度、Tree-MSA、RAR、功耗感知编程。

3. **国产芯片是主线不是备选**。主图直接拿昇腾 950DT 的 M4 对比 GB300 上的同行模型：0.50× HBM 容量/带宽、0.13× FP4 峰值，做到 **1589 tps/chip @ 100 tps/user**。整套 MSA2 + MFlashKV 的设计动机就是「HBM 小、带宽低」。

---

## 附：文档可信度备注

报告中的日期、引用的模型（Claude Opus 5.5、GPT-6.2、Gemini 4 Neon、Kimi K3.1、DeepSeek-V4.1、GLM-5.3）和大量 2026 年参考文献都指向一个尚未发生的时点。**如果要把这份文档当作事实依据，这一点值得先确认来源。**
就技术内容的内部一致性与工程细节密度而言，它写得相当扎实（MOPD 的 0.466× 预测对 0.464× 实测、MSA2 的 4 KiB page 对齐、b_half 与 EP 宽度的抵消关系这类细节，不是随手编得出来的）。本目录 `FINDINGS.md` 的 7 条预注册预测里 5 条命中，也从侧面说明其数字并非随意之举。
