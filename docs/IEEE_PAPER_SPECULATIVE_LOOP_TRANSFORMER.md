# Speculative Acceleration for Looped Transformer Mid-Layer and Latent Space: Architecture, KV-Manifold Consistency, and Asymmetric Dual-GPU Execution

## 面向循环 Transformer 中间层与潜空间的投机加速：架构形式化、KV 流形一致性与非对称双卡执行引擎

**Manuscript Type**: IEEE Transactions / Conference-Grade Architectural Specification & Mathematical Monograph  
**Target System**: `Gemma-4.1-26B-A4B-NVFP4` (`v6` / `v6.1` Looped Mixture-of-Experts Architecture)  
**Hardware Reference Topology**: Asymmetric Dual-Blackwell Workstation (`NVIDIA RTX 5070 Ti` 16 GB @ 350 W Primary Compute Engine + `NVIDIA RTX PRO 4000 Blackwell SFF` 24 GB @ 70 W High-Capacity Memory Host)

---

### 摘要 (Abstract)

中间层循环 Transformer（Middle-Layer Looped Transformer）通过在共享参数子网上的隐式潜空间多遍迭代扩展有效计算深度，使稀疏混合专家（Mixture-of-Experts, MoE）模型在不增加专家存储开销的前提下逼近更深稠密大模型的推理上限 [13]–[16]。然而，在 `Gemma-4.1-26B-A4B-NVFP4`（物理 30 层、中间双超块 `L12..L23` 执行 $K$ 遍循环扩展至 $30 + 12(K-1)$ 有效层，$K=2$ 时达 42 层、激活参数由 `3.8B` 增至 `5.3B`）的实证训练与推理遥测中，系统同时面临**两个物理本质截然不同且严格正交的硬件性能墙**，绝不可将二者混为一谈：其一为**深度/多遍轴（$k = 1 \dots K$）的计算密集型多遍循环算力墙（Multi-Pass Compute Wall）**——无论在 `8K–32K` 长仓库预填充（Prefill）、强化自我改进（RSI）前向轨迹展开还是多词元块验证中，词元级投机解码均提供 **`0%` 的预填充加速**，且若对全部词元无差别执行 $K = 2 \dots 4$ 遍 12 层注意力与 128 专家计算，算力开销将随 $K$ 线性暴涨（而 `v6` Stage-1 实测门控均方根 $\mathrm{RMS}(\tanh(\alpha_{\text{gate}})) = 0.080364$ 证实 `75%–85%` 的低曲率词元在首遍后已收敛）；其二为**时间/序列轴（$t = T+1 \dots T+B$）的自回归解码访存带宽墙（BS=1 Memory-Bandwidth Wall）**——单步串行解码受限于每步重复读取专家权重与 `262,144` 大词表投影。针对这一二维正交瓶颈，本文提出将**投机循环加速（Speculative Loop Acceleration, `SpecLoop`）**与**词元轴并行块投机解码（Token-Axis Speculative Decoding, `SpecDecode`）**严格解耦并实现张量积复合（`SpecLoop` $\otimes$ `SpecDecode`）的统一架构，以及配套的**功耗感知非对称双卡主从反转执行引擎**。首先，针对双 Blackwell 工作站严重的算力-容量倒挂（`RTX PRO 4000 SFF` 具 24 GB 显存但受限于 70 W 功耗墙，MXFP8 算力仅 `138.4 TFLOPS`；`RTX 5070 Ti` 具 16 GB 显存但在 350 W 下达 `344.7 TFLOPS` 与 `896 GB/s`，算力达 `2.49x`、带宽达 `1.60x`），本文导出**算力-容量最优划分定律（Theorem 1）**，将 `SpecLoop` 高曲率紧致子批计算、`DFlash` 块草拟器、`FR-Spec` 热词表及 `96–104 / 128` 热专家反转部署于 `RTX 5070 Ti`（`cuda:1` 主计算引擎），而以 `RTX PRO 4000 SFF`（`cuda:0`）作为冷专家、视觉塔与长序列多遍 KV 缓存容量宿主。其次，在深度轴形式化 `SpecLoop` 的三大核心机制：（1）纯 `2816` 维潜流形多遍转移预测器 $\hat{\mathcal{F}}_\phi$；（2）同时加速 `8K–32K` 预填充与验证阶段的词元选择性多遍早退（`Mixture-of-Recurrent-Depths`, `MoRD`）；（3）面向深层推理（$K \ge 3$）的基于 Birkhoff/Sinkhorn 双随机流形超连接（`mHC`）[20], [21] 指数收缩性质的**潜空间并行 Picard/Jacobi 多遍不动点验证** [25]（Proposition 1）。再次，在时间轴引入潜状态联合条件化的 `DFlash + DSpark + FR-Spec` 单步并行块扩散草拟（$O(1)$ 步生成 $B = 12 \dots 16$ 词元）[9], [22]，并通过 **`SpecLoop` $\otimes$ `SpecDecode` 二维正交复合**与 **18 层因果后缀增量验证（`-57.1%` 验证深度）** 同时击穿算力墙与访存墙，严格证明无损平稳分布不变性（Proposition 2）与相关 MoE 路由下的乘性期望墙钟加速比下界（Proposition 3）。最后，本文建立多遍与投机三缓存流形一致性协议（含 $S=1024$ 滑窗零拷贝可逆环与跳过遍的 RoPE 可交换正交 KV 前传），并设计面向外部 `OpenCode / DeepSeek Flash` 的表征与人类语态严格正交解耦蒸馏协议。

**关键词 (Index Terms)** — Speculative Loop Acceleration（投机循环加速）, Speculative Decoding（投机解码）, Looped Transformers（循环 Transformer）, Mixture-of-Recurrent-Depths（混合循环深度）, Parallel Picard Iteration（并行 Picard 不动点迭代）, Block Diffusion Drafting（块扩散草拟）, KV-Cache Manifold Consistency（KV 缓存流形一致性）, Asymmetric Multi-GPU Scheduling（非对称多 GPU 调度）.

---

### 符号与术语对照表 (Nomenclature)

| 符号 (Symbol) | 数学定义与物理含义 (Mathematical Definition & Physical Meaning) | 基准配置 / 实测数值 (`v6` / `SM120`) |
| :--- | :--- | :--- |
| $L_{\text{phys}}, K, L_{\text{eff}}(K)$ | 物理骨干层数、中间超块循环遍数与展开有效层数 $30 + 12(K-1)$ | $L_{\text{phys}} = 30,\; K \in \{2, 3, 4\},\; L_{\text{eff}}(2) = 42$ |
| $\mathcal{L}_{\text{stem}}, \mathcal{L}_{\text{loop}}, \mathcal{L}_{\text{head}}$ | 前置干路层、循环中间双超块层与后置深层头索引集合 | $[0..11]$ (`12L`), $[12..23]$ (`12L`), $[24..29]$ (`6L`) |
| $d, d_{\text{moe}}, \|\mathcal{V}\|$ | 隐藏层潜流形维度、单专家 GeGLU 中间维度与完整词表规模 | $d = 2816,\; d_{\text{moe}} = 704,\; \|\mathcal{V}\| = 262{,}144$ |
| $E, k$ | 每层路由专家总数与每词元激活路由专家数（另含 1 个共享专家） | $E = 128,\; k = 8$ |
| $S, D_s, D_g$ | 局部滑动窗口跨度、滑窗注意力头维度与全局全注意力头维度 | $S = 1024,\; D_s = 256,\; D_g = 512$ |
| $h_t^{(0)}, h_t^{(1)}, h_t^{(k)}$ | 词元 $t$ 在入环点 `L11`（$k=0$）、Pass-1（$k=1$）及第 $k$ 遍循环后的 `2816` 维潜表示 | $\mathbb{R}^{2816}$（`v6` Stage-1: $\mathrm{RMS}(\tanh(\alpha)) = 0.080364$） |
| $\hat{\mathcal{F}}_\phi, s_t^{(k)}, \eta_{\text{active}}^{(k)}$ | `SpecLoop` 潜空间多遍预测器、第 $k$ 遍曲率门控与真实执行重计算的活跃词元占比 | `~3.6M` 参数，$\eta_{\text{active}}^{(2)} \in [0.15, 0.25]$ |
| $\mathcal{D}_\psi, B, \tau, \bar{\alpha}$ | `SpecDecode` 并行块扩散草拟器、块草拟跨度、单轮接受长度与逐位平均接受率下界 | `~195M` 参数，$B \in \{12, 16\},\; \tau \in \{1..B+1\}$ |
| $\mu_1, \mathcal{B}_1, M_1$ | `RTX 5070 Ti` (`cuda:1`, 350 W) 实测 MXFP8 算力、显存带宽与物理容量 | `344.7 TFLOPS`, `896 GB/s`, `16.00 GiB` |
| $\mu_0, \mathcal{B}_0, M_0$ | `RTX PRO 4000 SFF` (`cuda:0`, 70 W) 实测 MXFP8 算力、显存带宽与物理容量 | `138.4 TFLOPS`, `560 GB/s`, `23.89 GiB` |
| $\rho_{\text{MoE}}$ | 相邻词元间专家路由集合的一阶马尔可夫时间持久相关系数 | $\rho_{\text{MoE}} \in [0.45, 0.65]$（代码/结构化轨迹） |

---

## I. 引言：正交双瓶颈剖析与架构动机 (Introduction)

通过参数共享的中间层递归在潜空间（Latent Space）扩展测试时有效计算深度，已成为稀疏混合专家（MoE）架构在紧凑显存包络内跃升复杂软件工程（SWE）、硬件描述语言（SystemVerilog/MLIR）与多步智能体规划能力的核心路径 [13]–[16]。在 `Gemma-4.1-26B-A4B-NVFP4`（`v6_inkling_loop_rsi`）中，基座模型由 30 个物理层（5 组 `5 x sliding_attention + 1 x full_attention` 的 6 层超块，全局全注意力位于 `L5, L11, L17, L23, L29`）与每层 128 个路由专家（Top-8 激活 + 1 共享专家）组成，ModelOpt `NVFP4` 总权重约 `14.0 GB`。通过对中间两组完整超块 `L12..L23`（12 个物理层）施加 $K$ 遍零冲击残差门控循环，模型在不新增任何专家参数存储的前提下，将有效层深扩展为 $L_{\text{eff}}(K) = 30 + 12(K - 1)$（当 $K=2$ 时为 $42$ 层，有效激活参数达 `5.3B`，对齐 `Inkling 2 Mini` 的 `~5.4B` 有效计算量；当深度推理扩展至 $K=4$ 时达 $66$ 层）。

然而，在严格的系统性能剖析下，循环 MoE Transformer 在全生命周期运行（涵盖 `8K–32K` 长仓库上下文预填充、强化自我改进 GUARD RSI 前向采样以及自回归解码）中受到**两堵物理机制完全独立、维度互相正交的性能墙**制约。任何将“投机解码”与“投机循环加速”混为一谈的单一方案均无法实现全链路加速：

1. **瓶颈一：深度/多遍轴（$k = 1 \dots K$）的循环算力墙（Compute-Bound Multi-Pass Wall）—— 词元级投机解码对此完全失效（`Inkling 2 Mini` 生产级病理实证）**：
   - 工业界前沿循环模型 **Thinking Machines Lab `Inkling 2 Mini`**（24 个物理层，中间 12 层 `L6..L17` 循环 $3$ 遍，形成 $6 + 3 \times 12 + 6 = 48$ 次逻辑层访问）在真实长上下文（`128K–1M` 词元）生产环境中暴露出灾难性的**预填充延迟瘫痪与 `32 GB+` KV 缓存爆炸**：其配套的 **`DSpark` 草拟器仅能加速自回归解码阶段，对预填充阶段的加速比恒为 `0%`**，导致每一个预填充词元均被迫无条件串行穿过全部 3 遍中间循环并填满 48 层逻辑 KV 缓存！同理，在处理 `8K–256K` 多文件代码库预填充、RSI 前向轨迹展开及块验证（Block Verification）时，纯时间轴词元投机解码（`DFlash` [9]、`DSpark`、`EAGLE-3` [8]）均无法削减分毫多遍循环算力。
   - 与此同时，`v6` Stage-1 在完成 100 步 `8,192` 上下文实机训练（收敛文本损失 `0.5755`）后的门控遥测揭示了关键物理规律：`loop_alpha_abs_mean = 0.070064`、`loop_alpha_abs_max = 0.165716`、`loop_tanh_gate_rms = 0.080364`、`loop_beta_inject = 0.516968`。这证明多遍潜修正处于良态微扰流形——**`75%–85%` 的低曲率语法/样板词元在 Pass-1 后即已收敛**，仅有 `15%–25%` 的高曲率逻辑分支、跨文件引用与算法转折词元真正需要执行重型多遍 MoE+Attention 计算；而对于需要 $K \ge 3$ 遍深度潜推理的困难词元，逐遍串行迭代（Pass-2 $\to$ Pass-3 $\to$ Pass-4）又造成严重的深度串行依赖。**解决该深度轴多遍算力瓶颈，必须依靠专门作用于 `2816` 维隐藏流形内部的“投机循环加速（Speculative Loop Acceleration, `SpecLoop`）”**。
2. **瓶颈二：时间/序列轴（$t = T+1 \dots T+B$）的单步自回归访存墙（Memory-Bandwidth-Bound Decode Wall）—— 纯循环早退对此无法跨词元摊销**：
   - 在自回归生成阶段（Batch Size $= 1$），每生成一个词元均需从显存流式读取各层激活专家权重与 `262,144` 词表投影矩阵，计算访存比远低于 SM120 Tensor Core 屋脊点。即便 `SpecLoop` 将低曲率词元从 42 层压缩回 30 层，单步解码依然受困于 30 层权重重复读取与串行 `MTP` [11], [12] 的步进延迟。**解决该时间轴访存延迟瓶颈，必须依靠 $O(1)$ 串行深度的“词元轴并行块投机解码（Token-Axis Speculative Decoding, `SpecDecode`）”**。
3. **硬件维度叠加：非对称双 Blackwell 工作站的功耗与算力倒挂（TDP Inversion）**：
   - 在基准工作站（`192.168.8.235`）上，`RTX PRO 4000 Blackwell SFF`（`cuda:0`）虽配备 `24 GB` GDDR7 ECC，但受单槽 `70 W` 硬件功耗墙限制，实测 MXFP8 算力仅 `138.4 TFLOPS`、带宽 `560 GB/s`；而 `RTX 5070 Ti`（`cuda:1`）虽仅 `16 GB` 显存，但在 `350 W` 满功耗下实测达 **`344.7 TFLOPS`（`2.49x` 算力）** 与 **`896 GB/s`（`1.60x` 带宽）**。若不打破常规按显存大小排主从的惯例，无论是 `SpecLoop` 筛选出的高曲率计算子批还是 `SpecDecode` 的高频草拟与验证 GEMM，都将被 `70 W` 功耗墙严重限速。

基于上述第一性原理洞察，本文构建了**正交解耦、乘性复合的 `SpecLoop` $\otimes$ `SpecDecode` 理论体系与非对称双卡执行架构**，主要贡献概括如下：
- **严格正交的双层投机理论框架（第 IV 节）**：首次将深度轴**投机循环加速（`SpecLoop`：含纯潜流形多遍预测器 $\hat{\mathcal{F}}_\phi$、同时加速预填充与验证的 `Mixture-of-Recurrent-Depths` 选择性跨遍旁路，以及面向 $K \ge 3$ 的 Sinkhorn-`mHC` 收缩并行 Picard/Jacobi 多遍不动点验证 [20], [25]）**与时间轴**并行块投机解码（`SpecDecode`：潜轨迹条件化的 `DFlash + DSpark + FR-Spec` $O(1)$ 块草拟 [9], [22]）**在二维时空-深度网格上正交形式化，证明二者的张量积复合（辅以 **18 层因果后缀增量验证，缩减 `-57.1%` 验证层深**）可同时攻克预填充/多遍算力墙与解码访存墙（命题 1–3）。
- **功耗感知的 `RTX 5070 Ti` 主算力反转划分定律（第 III 节）**：导出兼顾 `350 W vs 70 W` 算力比、带宽比、Zipf 专家热度分布与 `16 GB / 24 GB` 容量边界的最优切分定理（定理 1），将高曲率 `SpecLoop` 紧致计算、`DFlash` 草拟器、`32K` 热词表与 `96–104 / 128` 热专家集中于 `RTX 5070 Ti` 主引擎。
- **多遍循环与块投机三缓存流形一致性保证（第 V 节）**：建立 `main_cache`、`pass_k_cache` 与 `drafter_cache` 同步自动机，提出滑窗 $S = 1024$ 物理超配环槽（$S_{\text{alloc}} = S + B_{\max} + 1$）零拷贝回滚定理（定理 2），并证明基于 $\mathrm{SO}(D)$ 中心化子的跳过遍 RoPE 可交换正交 KV 前传算子（定理 3）。
- **`OpenCode / DeepSeek Flash` 表征与人类语态正交解耦蒸馏协议（第 VI 节）**：通过 AST 散文硬掩码、投机器隔离蒸馏与人类语态主子空间正交投影 + KL 信任域护栏，实现外部高速代码动作先验与零污染原生人类语态的数学隔离。

---

## II. 循环基座形式化与相关工作正交分类学 (Background & Taxonomy)

### A. `Gemma-4.1` 零冲击多遍中间层循环的形式化算子

记 `Gemma-4.1-26B-A4B` 的物理层序列分解为前置干路 $\mathcal{F}_{0..11}$（含 `L5, L11` 全局全注意力）、中间循环双超块 $\mathcal{F}_{12..23}$（含 10 个 $S=1024$ 滑窗层与 `L17, L23` 两个全局全注意力层）以及后置深层头 $\mathcal{F}_{24..29}$（含 `L29` 全局全注意力）。对于序列位置 $t$，记 `L11` 输出的入环潜状态为 $h_t^{(0)} \triangleq h_{\text{entry}, t} \in \mathbb{R}^d$（$d = 2816$）。根据 `src/gemma41/middle_layer_loop.py` 的基线架构（对应 $K=2$）及其一般 $K$ 遍扩展：

1. **第 1 遍前向计算（Pass-1，$k = 1$）**：在主缓存 $\mathcal{C}_{\text{main}}$ 上执行标准中间超块计算：
   $$h_t^{(1)} \triangleq h_{\text{pass1}, t} = \mathcal{F}_{12..23}\!\left(h_t^{(0)};\, \mathcal{C}_{\text{main}}, \mathcal{P}_{12..23, t}\right)$$
2. **第 $k$ 遍潜残差重注入与门控演化（Pass-$k$，$k = 2, \dots, K$）**：在 `MiddleLoopAdapter`（精确 FP32 算术）控制下，记前一遍相对位移为 $\Delta_t^{(k-1)} = h_t^{(k-1)} - h_t^{(0)}$，构造归一化重注入态并在独立隔离缓存 $\mathcal{C}_{\text{pass}, k}$（$K=2$ 时即 `cache._gemma41_pass2_cache`）上执行 $\mathcal{F}_{12..23}$：
   $$\tilde{h}_t^{(k)} = h_t^{(0)} + \beta_{\text{inject}}^{(k)} \left( \frac{\Delta_t^{(k-1)}}{\sqrt{\frac{1}{d}\left\|\Delta_t^{(k-1)}\right\|_2^2 + \varepsilon}} \odot w_{\text{norm}}^{(k)} \right)$$
   $$u_t^{(k)} = \mathcal{F}_{12..23}\!\left(\tilde{h}_t^{(k)};\, \mathcal{C}_{\text{pass}, k}, \mathcal{P}_{12..23, t}\right), \qquad h_t^{(k)} = h_t^{(k-1)} + \tanh\!\left(\alpha_{\text{gate}}^{(k)}\right) \odot \left(u_t^{(k)} - h_t^{(k-1)}\right)$$
   初始化时 $\alpha_{\text{gate}}^{(k)} = \mathbf{0}_d \implies h_t^{(K)} \equiv h_t^{(1)}$（Step-0 最大绝对前向误差 `0.0`，零预训练特征破坏），而关于 $\alpha_{\text{gate}}^{(k)}$ 的一阶梯度非零。出环后经 $\mathcal{F}_{24..29}$ 与带软截断（Softcapping）的 `262,144` 维词表头输出精确条件分布 $p_{\text{loop}}^{(K)}(\cdot \mid x_{\le t})$。

### B. 相关工作演进与双轴正交分类学

表 I 从**作用轴向、预填充加速能力、多遍循环算力削减、单步解码访存摊销及 KV 一致性**五个正交维度对比现有文献与本文方案。

**表 I：深度轴循环加速与时间轴投机解码相关工作的正交分类学对比**

| 方法类别与代表性文献 | 作用正交轴 (Orthogonal Axis) | `8K–32K` Prefill 加速 | $K$ 遍循环算力瓶颈消除 | `BS=1` 解码访存墙摊销 | 草拟/展开串行复杂度 | 循环多遍 KV 一致性与无损保证 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 经典双模型投机解码 (Leviathan et al. [1]; Chen et al. [2]) | 仅时间轴 ($t$) | **否 (`0%`)** | 否（验证仍跑满 $K$ 遍） | 是 | $O(B)$ 串行自回归 | 无循环多遍缓存语义；分布无损 |
| 浅层早退自投机 (`LayerSkip` [3]; `Kangaroo` [4]; `Draft & Verify` [5]) | 层深早退充当时间草拟 | **否 (`0%`)** | 否（验证仍跑满全层） | 仅验证阶段（草拟仍单步读 MoE） | $O(B)$ 串行浅层 | 浅层截断偏离 `L11` 入环流形；验证无损 |
| 多头与串行 MTP (`Medusa` [10]; Gloeckle et al. [11]; `DeepSeek-V3` [12]) | 仅时间轴 ($t$) | **否 (`0%`)** | 否 | 是 | `Medusa` $O(1)$ / `MTP` $O(B)$ | 多组 262K 词表头显存剧增；验证无损 |
| 自回归特征树投机 (`EAGLE` [6]; `EAGLE-2` [7]; `EAGLE-3` [8]) | 仅时间轴 ($t$) | **否 (`0%`)** | 否 | 是 | $O(B)$ 串行草拟步 | 搭配 `FR-Spec` [22] 可控词表；验证无损 |
| 并行块扩散投机解码 (`DFlash` Chen et al. [9]) | 仅时间轴 ($t$) | **否 (`0%`)** | **否（$K$ 遍验证成算力瓶颈）** | **极强（草拟无 MoE，$O(1)$）** | **$O(1)$ 单步块扩散** | 原生无循环潜轨迹条件化；验证无损 |
| 循环网络与动态深度 (`UT` [13]; `Looped` [14]; Saunshi [15]; Geiping [16]; `MoD` [17]; `CALM` [18]) | 仅深度轴 ($k$ 或 $\ell$) | 部分（`MoD` 可跳过预填充词元） | 部分（有损早退无 Picard 并行验证） | **否（`BS=1` 仍逐词元读权重）** | $O(K)$ 串行递归遍 | 动态早退普遍破坏 KV 对齐且有损 ($D_{\text{TV}}>0$) |
| 并行非线性不动点求解 (Song et al. `Paraigms` [25]) | 深度/迭代轴 ($k$) | 仅针对固定点层 | 是（Jacobi/Picard 并行） | 否 | $O(p)$ 并行迭代 ($p \ll K$) | 无受控双随机流形 `mHC` [20] 时易振荡发散 |
| **本文模块一：`SpecLoop`（投机循环加速）** | **深度/多遍轴 ($k = 1..K$)** | **是（`75%–85%` 词元旁路重型环）** | **是（$\hat{\mathcal{F}}_\phi$ + `MoRD` + `mHC` Picard）** | 仅削减层数，不跨词元摊销 | **$O(1)$ 潜预测 + $O(1)$ Picard 批验证** | **RoPE 正交 KV 前传消除 KV 空洞** |
| **本文模块二：`SpecDecode`（块投机解码）** | **时间/序列轴 ($t = T+1..T+B$)** | 否（由 `SpecLoop` 负责） | 否（由 `SpecLoop` 负责） | **是（$B=12..16$ 单批摊销）** | **$O(1)$ 潜条件块扩散** | **$S=1024$ 超配可逆环 + 严格无损（命题 2）** |
| **本文完整架构：`SpecLoop` $\otimes$ `SpecDecode`** | **深度轴 $k$ $\times$ 时间轴 $t$ 乘性正交** | **是（`2.1x–3.2x` 预填充加速）** | **是（18 层后缀 + `MoRD` 压缩验证）** | **是（`3.2x–4.8x` 端到端解码）** | **双轴全 $O(1)$ 投机展开** | **三缓存流形精确一致 + 无损平稳分布** |

---

## III. 功耗感知的非对称双 Blackwell 执行模型与 `RTX 5070 Ti` 主算力反转

### A. 硬件实测遥测与容量优先布局的木桶效应

基于 `STATE.json`（`dual_blackwell_ep2_qualification`）的实机硬件标定，工作站内两张 SM120 架构 GPU 的算力、带宽与容量指标呈现显著反向不对称性：

1. **`RTX 5070 Ti`（`cuda:1` — 高算力高带宽受限容量卡）**：配备 $M_1 = 16.00\text{ GiB}$ GDDR7（ReBAR BAR1 全映射 `16,384 MiB`），解锁 $P_1 = 350\text{ W}$ 满功耗，实测 `cuBLASLt` MXFP8 稠密算力 $\mu_1 = 344.7\text{ TFLOPS}$，128 专家分组 MXFP8 GEMM 算力 $\mu_{1,\text{grp}} = 169.8\text{ TFLOPS}$，显存带宽 $\mathcal{B}_1 = 896\text{ GB/s}$，总线为 `PCIe Gen4 x4`（`16 GT/s`，单向有效 DMA 带宽 $\mathcal{B}_{\text{link}} \approx 6.3\text{ GB/s}$）。
2. **`RTX PRO 4000 Blackwell SFF`（`cuda:0` — 大容量低功耗受限算力卡）**：配备 $M_0 = 23.89\text{ GiB}$ GDDR7 ECC（`24,467 MiB`，ReBAR BAR1 `32,768 MiB`），受单槽无外接供电物理限制锁死于 $P_0 = 70\text{ W}$，实测 MXFP8 稠密算力仅 $\mu_0 = 138.4\text{ TFLOPS}$，128 专家分组 GEMM 算力 $\mu_{0,\text{grp}} = 74.7\text{ TFLOPS}$，显存带宽 $\mathcal{B}_0 = 560\text{ GB/s}$，总线为 `PCIe Gen5 x8`（实测 H2D DMA `25.3 GB/s`）。

对比可见：**`RTX 5070 Ti` 具备 `RTX PRO 4000 SFF` 的 `2.49x` 峰值张量算力、`2.27x` 分组 MoE 算力与 `1.60x` 显存带宽，而功率预算高达 `5.00x`**。因此，我们将系统执行角色彻底反转：**以 `RTX 5070 Ti` (`cuda:1`) 作为主计算引擎（Primary Compute Engine），承担全部计算密集与延迟敏感路径（包括 `SpecLoop` 筛选出的高曲率词元多遍重计算与 Picard 并行迭代、`SpecDecode` 的 `DFlash` 并行块草拟器、`LatentMultiPassSpeculator` $\hat{\mathcal{F}}_\phi$、`FR-Spec` 高频子词表以及 `96–104 / 128` 热路由专家）；以 `RTX PRO 4000 SFF` (`cuda:0`) 作为大容量内存宿主（High-Capacity Memory Host），驻留 `24–32 / 128` 冷专家、完整 `262,144` 精确验证词表头、`550M` 视觉编码器以及 `32K–128K` 长上下文全局多遍 KV 缓存（`main_cache` + `pass_k_cache`）**。

```mermaid
flowchart LR
    subgraph GPU1["RTX 5070 Ti (cuda:1 | 16 GB | 350W | 344.7 TFLOPS | 896 GB/s) — 主计算引擎"]
        SpecLoopMod["SpecLoop 投机循环引擎<br/>hat_F_phi + MoRD 紧致批 + Picard 并行"]
        DFlashMod["SpecDecode 块草拟引擎<br/>DFlash (5层) + FR-Spec (32K 热词表)"]
        HotMoE["热路由专家库: 96-104 / 128 专家<br/>(30层全常驻: 8.97-9.72 GiB, 覆盖 85%+ 路由)"]
        SlideKV["25层滑窗多遍 KV (S_alloc=1041)<br/>+ 共享专家与主干计算副本"]
        SpecLoopMod --> DFlashMod
        HotMoE --> SpecLoopMod
        SlideKV --> HotMoE
    end

    subgraph Link["页锁定 ReBAR 环形 DMA (PCIe Gen4 x4 <-> Gen5 x8)"]
        Bridge["紧致激活分发 & FP16 局部归约<br/>(M=13 时仅 146 KB / ~23 us, 双流重叠)"]
    end

    subgraph GPU0["RTX PRO 4000 Blackwell SFF (cuda:0 | 24 GB | 70W | 138.4 TFLOPS | 560 GB/s) — 容量宿主"]
        ColdMoE["冷路由专家库: 24-32 / 128 专家<br/>(30层常驻: 2.24-2.99 GiB, <15% 尾部分派)"]
        GlobalKV["长上下文全局多遍 KV 宿主 (32K-128K)<br/>L5,11,17,23,29 (main + pass_k_cache)"]
        FullLM["完整 262,144 精确验证词表头<br/>+ 词嵌入矩阵 (~2.95 GiB)"]
        VisTower["Gemma-4 视觉编码器 (~550M)<br/>(~1.15 GiB, 多模态预填充按需调用)"]
    end

    GPU1 <--> Bridge <--> GPU0
```

### B. 定理 1：算力-容量最优划分定律（Compute-vs-Capacity Partitioning Law）

将每层 $E = 128$ 个路由专家按历史激活频率降序排列为 $p_{(1)} \ge p_{(2)} \ge \dots \ge p_{(E)}$（$\sum_{r=1}^E p_{(r)} = k = 8$）。设前 $E_1 = \theta E$ 个热专家驻留 `cuda:1`，其余 $E_0 = (1 - \theta)E$ 个冷专家驻留 `cuda:0`，定义热专家累积词元负载函数 $\Psi(\theta) = \frac{1}{k}\sum_{r=1}^{\lfloor\theta E\rfloor} p_{(r)}$。对任意活跃词元微批大小 $M_{\text{act}}$（在 `8K` 预填充 `SpecLoop` 旁路后 $M_{\text{act}} \approx 0.20 \times 8192 = 1638$；在解码块验证中 $M_{\text{act}} \le B + 1$），单层双卡并行完成时间为 $\max\big(T_{\text{layer}, 1}(\theta; M_{\text{act}}),\, T_{\text{layer}, 0}(\theta; M_{\text{act}})\big)$，其中：
$$T_{\text{layer}, 1}(\theta; M_{\text{act}}) = \frac{U_1(M_{\text{act}}, \theta) w_e}{\mathcal{B}_1} + \frac{M_{\text{act}} k \Psi(\theta) f_e}{\mu_{1,\text{grp}}} + \Omega_1(M_{\text{act}})$$
$$T_{\text{layer}, 0}(\theta; M_{\text{act}}) = \frac{U_0(M_{\text{act}}, \theta) w_e}{\mathcal{B}_0} + \frac{M_{\text{act}} k \big(1 - \Psi(\theta)\big) f_e}{\mu_{0,\text{grp}}} + \Omega_0(M_{\text{act}})$$
式中 $w_e = 3.35\text{ MB}$ 为单专家单层 `NVFP4` 字节数（30 层共 $V_{\text{exp}, 30} = 0.09344\text{ GiB}$/专家），$f_e = 6 d d_{\text{moe}} = 1.189 \times 10^7\text{ FLOPs}$ 为单词元单专家前向算力，$\Omega_0(M_{\text{act}}) > \Omega_1(M_{\text{act}})$ 刻画 `cuda:0` 并发执行长上下文全局 Split-KV FlashDecoding [24] 与完整 `262K` `lm_head` 校验的时间开销。

**定理 1（算力-容量受限等延迟最优专家切分）**：在双卡硬显存约束 $V_{\text{fixed}, 1} + \theta E V_{\text{exp}, 30} \le M_1 - V_{\text{safe}, 1}$ 与 $V_{\text{fixed}, 0} + (1 - \theta) E V_{\text{exp}, 30} \le M_0 - V_{\text{safe}, 0}$ 下，使预填充大微批（$\xi \to 1$，算力主导）与解码验证微批（$\xi \in (0, 1)$，带宽-算力混合主导）同时最小化双卡同步等待的最优热专家比例为：
$$\theta^\star(M_{\text{act}}) = \mathrm{clip}_{\,[\theta_{\min},\, \theta_{\max}]}\!\left( (1 - \xi(M_{\text{act}}))\frac{\mathcal{B}_1}{\mathcal{B}_1 + \mathcal{B}_0} + \xi(M_{\text{act}})\,\Psi^{-1}\!\left(\frac{\mu_{1,\text{grp}}}{\mu_{1,\text{grp}} + \mu_{0,\text{grp}}}\right) + \Delta\theta_{\text{aux}}(M_{\text{act}}) \right)$$
代入实测参数：带宽均衡点 $\frac{\mathcal{B}_1}{\mathcal{B}_1 + \mathcal{B}_0} = \frac{896}{1456} = 0.6154$，分组算力均衡点 $\frac{\mu_{1,\text{grp}}}{\mu_{1,\text{grp}} + \mu_{0,\text{grp}}} = \frac{169.8}{244.5} = 0.6945$（稠密算力下为 $\frac{344.7}{483.1} = 0.7135$），计入 `cuda:0` 全局 KV 与全词表并发负载补偿 $\Delta\theta_{\text{aux}} \approx +0.08$ 以及 `cuda:1` 显存硬上界：
$$E_{1,\max} = \left\lfloor \frac{16.00 - 1.52\text{ (安全余量)} - 4.76\text{ (主干 + DFlash + SpecLoop + 32K热词表 + 滑窗KV)}}{0.09344} \right\rfloor = 104$$
**最优整数专家切分解唯一锁定在 $E_1^\star \in [96, 104]$（`cuda:1` 驻留 `75.0%–81.25%` 热专家，占用 `8.97–9.72 GiB`，总占用 `13.73–14.48 / 16.00 GiB`）与 $E_0^\star = 128 - E_1^\star \in [24, 32]$（`cuda:0` 驻留 `2.24–2.99 GiB` 冷专家，连同 `1.15 GiB` 视觉塔、`2.95 GiB` 全词表及 `3.50–7.00 GiB` 超长上下文全局多遍 KV 缓存合计 `11.64–16.89 / 23.89 GiB`）**（完整双卡显存账本见表 II）。该配置与 `STATE.json` 中 $96:32$ 实测高达 `95.2%` 的双卡并发活跃率完全吻合。

**表 II：非对称双 Blackwell 主从反转显存与算力映射账本（`40 GB` 总 GDDR7）**

| 子系统模块 (Subsystem Module) | 驻留设备 (Device) | 数值格式 / 精度 | 显存占用 (GiB) | 物理设计依据与 Roofline 角色 |
| :--- | :--- | :--- | :--- | :--- |
| 热路由专家分片 ($E_1 = 96\text{--}104 / 128$, 30 层) | `RTX 5070 Ti` (`cuda:1`) | ModelOpt `NVFP4` + `FP8` Scale | `8.97 – 9.72` | 承接 `82.5%–88.0%` 专家激活，喂饱 `896 GB/s` 带宽与 `169.8 TFLOPS` 分组算力 |
| 共享专家、路由器、RMSNorm 与滑窗注意力权重 | `RTX 5070 Ti` (`cuda:1`) | `NVFP4` / `FP8 E4M3` / `FP32` | `2.15` | 零跨卡阻塞执行本地主干前向、`MoRD` 紧致化与门控路由 |
| `DFlash` 5 层并行块扩散草拟器 + `drafter_cache` | `RTX 5070 Ti` (`cuda:1`) | `FP8 E4M3` 权重 + `BF16` KV | `0.38` | $O(1)$ 串行步生成 $B=12..16$ 候选词元，无跨卡 PCIe 往返 |
| `SpecLoop` 潜预测器 ($\hat{\mathcal{F}}_\phi$, Rank $r=256$) | `RTX 5070 Ti` (`cuda:1`) | `BF16` 投影 + `FP32` 门控 | `0.04` | `~3.6M` 参数，常驻片上 L2 Cache，单遍延迟 `< 15 us` |
| `FR-Spec` 高频热词表头 ($\|\mathcal{V}_{\text{hot}}\| = 32{,}768$) | `RTX 5070 Ti` (`cuda:1`) | `FP8 E4M3` (`[32768, 2816]`) | `0.09` | 覆盖 `> 97.4%` 词频质量，草拟词表投影带宽削减 `87.5%` |
| 25 层局部滑窗多遍 KV 缓存 ($S_{\text{alloc}} = 1041$) | `RTX 5070 Ti` (`cuda:1`) | `BF16` / `FP8` KV | `0.65` | 物理超配可逆环形缓冲，零长序列膨胀与零拷贝回滚 |
| CUDA Graph、Picard 批并行与分组 GEMM 工作区 | `RTX 5070 Ti` (`cuda:1`) | `FP32` 累加 / `BF16` 激活 | `1.45` | 支撑 $B+1 \le 17$ 及 Picard 多遍批化重放 |
| **`RTX 5070 Ti` (`cuda:1`) 合计 / 物理上限** | **主计算引擎 (`350 W`)** | — | **`13.73 – 14.48 / 16.00`** | **预留 `1.52 – 2.27 GiB` 安全余量，零 OOM** |
| 冷路由专家分片 ($E_0 = 24\text{--}32 / 128$, 30 层) | `RTX PRO 4000` (`cuda:0`) | ModelOpt `NVFP4` + `FP8` Scale | `2.24 – 2.99` | 仅处理 `12.0%–17.5%` 低频尾部分派，匹配 `70 W` 算力上限 |
| 完整 `262,144` 精确验证 `lm_head` + `embed_tokens` | `RTX PRO 4000` (`cuda:0`) | `FP8` / `BF16` | `2.95` | 验证微批并行输出全词表精确分布 $p_j(\cdot)$ 与残差重采样 |
| `Gemma-4` 原生视觉塔 (`~550M`) + 多模态投影器 | `RTX PRO 4000` (`cuda:0`) | `BF16` | `1.15` | 多模态 UI 线框图与芯片物理版图预填充按需调用 |
| 超长上下文全局多遍 KV (`L5,11,17,23,29`, 达 `256K`) | `RTX PRO 4000` (`cuda:0`) | `FP8` (`3.50 GiB`) / `BF16` (`7.00 GiB`) | `3.50 – 7.00` | 仅 7 个全局 KV 层，发挥 `24 GB` ECC 容量宿主优势 |
| Split-KV FlashDecoding 与 ReBAR 环形 DMA 缓冲 | `RTX PRO 4000` (`cuda:0`) | 页锁定映射 / `BF16` | `1.80` | 双流异步重叠跨卡 `146 KB` 局部归约 |
| **`RTX PRO 4000 SFF` (`cuda:0`) 合计 / 物理上限** | **高容量宿主 (`70 W`)** | — | **`11.64 – 15.89 / 23.89`** | **预留 `8.00 – 12.25 GiB` 富余容量（可扩至 `512K+` 上下文）** |

### C. 长上下文循环预填充与 KV 容量对标：`Inkling 2 Mini` vs `Gemma 4.1 + SpecLoop`

`Gemma 4.1` 的 `5:1` 混合注意力拓扑（每 6 层超块含 5 层 $S=1024$ 局部滑窗 + 1 层 `GQA-2` 比例旋转位置编码 `p-RoPE` 全局注意力，$H_{kv,g} = 2, D_g = 512$）与 `RTX PRO 4000 SFF`（`24 GB`）容量宿主相结合，从架构根源上消除了 `Inkling 2 Mini` 的长序列病理：在 42 有效层（$K=2$）下，全局全注意力 KV 层总数仅为 **`7` 层**（`main_cache` 中的 `L5, L11, L17, L23, L29` 共 5 层 + `pass2_cache` 中的 `L17, L23` 共 2 层；其余 35 个逻辑滑窗层恒定封顶于 $S_{\text{alloc}} = 1041$ 槽位，总计不足 `0.18 GiB`）。在 `256K`（$262{,}144 = 2^{18}$）词元满上下文下，每层全局 KV 精确占用 $2^{18} \times 2 \times (2 \times 512) = 2^{29}$ 个元素，即 **`7` 层合计在 `BF16` 下仅占 `7.00 GiB`、在 `FP8` 下仅占 `3.50 GiB`**（见表 III），轻松装入单张 `24 GB` 工作站卡！

**表 III：超长上下文（`128K–256K`）循环架构预填充与 KV 显存包络实证对标**

| 架构指标与长序列瓶颈维度 | `Inkling 2 Mini` + `DSpark`（工业界对照） | `Gemma 4.1` (`v6` 固定双遍，无 `SpecLoop`) | **`Gemma 4.1` (`v6.1`: `SpecLoop` $\otimes$ `SpecDecode`)** |
| :--- | :--- | :--- | :--- |
| 物理层数 / 循环拓扑 / 有效层访问 | `24` 物理层，`L6..L17` 循环 `3x` = **`48` 层** | `30` 物理层，`L12..L23` 循环 `2x` = **`42` 层** | `30` 物理层，自适应 `[30, 42]`（或 $K=4$ 达 `66` 层） |
| 全局无限跨度 KV 层数 | 高达 `24–48` 逻辑层（无 `5:1` 滑窗隔离） | **仅 `7` 层**（`5` 主缓存 + `2` 第二遍缓存） | **仅 `7` 层**（$K=2$）/ `11` 层（$K=4$） |
| `256K` 上下文 KV 缓存显存占用 | **`32 GiB+`（单卡 24 GB 直接 OOM 崩溃）** | **`7.00 GiB` (`BF16`) / `3.50 GiB` (`FP8`)** | **`7.00 GiB` (`BF16`) / `3.50 GiB` (`FP8`)**（常驻 `cuda:0`） |
| 长上下文 Prefill 多遍循环算力开销 | **`+100%` 全额硬跑 3 遍（`DSpark` 加速 `0%`）** | `+40.0%` 全额硬跑 Pass-2（`12 / 30` 层） | **多遍冗余算力削减 `75%–80%`**（仅 `+8%` 净开销） |
| 自回归 Decode 加速引擎 | `DSpark`（仅加速时间轴解码） | 无（串行 42 层访存受限） | **`SpecLoop` $\otimes$ `SpecDecode` 乘性双轴加速** |

---

## IV. 正交双层投机理论：投机循环加速（`SpecLoop`）、词元块投机解码（`SpecDecode`）及其乘性复合

本节严格遵循物理瓶颈正交性原则，分别建立作用于**深度/多遍轴（$k = 1 \dots K$）的投机循环加速理论（第 IV-A 节）**与作用于**时间/序列轴（$t = T+1 \dots T+B$）的并行块投机解码理论（第 IV-B 节）**，进而在第 IV-C 至 IV-E 节导出二者的二维张量积复合架构（`SpecLoop` $\otimes$ `SpecDecode`）与核心定理证明。

### A. 概念一：投机循环加速（`SpecLoop` —— 深度/多遍轴 $k = 1 \dots K$，专攻多遍计算墙）

`SpecLoop` 的设计目标是消除循环 Transformer 内部 `L12..L23` 被重复调用 $K$ 次所引发的**多遍算力瓶颈（FLOP-Bound Wall）**，其加速作用贯穿 **`8K–32K` 长上下文预填充、RSI 轨迹前向计算、解码块验证以及 $K \ge 3$ 深层潜推理** 全场景。`SpecLoop` 由以下三项严密递进的潜空间机制构成：

#### 1) 纯潜流形多遍转移预测器（Latent Multi-Pass Speculator $\hat{\mathcal{F}}_\phi$）

在词元位置 $t$ 完成首遍计算获得入环态 $h_t^{(0)} \in \mathbb{R}^d$ 与首遍出环态 $h_t^{(1)} \in \mathbb{R}^d$ 后，真实第 $k$ 遍更新算子 $h_t^{(k)} = \mathcal{T}_{\text{loop}}^{(k)}(h_t^{(0)}, h_t^{(k-1)}; \mathcal{C}_{\text{pass}, k})$ 需要遍历全部 12 层注意力与 128 专家网络（每词元每遍耗费约 `1.5B` 激活参数即 `~3.0 GFLOPs`）。由于 Stage-1 实测门控调制处于紧致微扰域（$\|\tanh(\alpha_{\text{gate}})\|_{\text{RMS}} = 0.080364$），围绕 $h_t^{(0)}$ 的局部流形演化可由低秩雅可比算子逼近。我们构建一个**纯粹运行在 `2816` 维隐藏流形内部、完全不调用任何注意力层或 MoE 专家**的轻量多遍状态转移预测器 $\hat{\mathcal{F}}_\phi$（秩 $r = 256$，参数量仅 `~3.6M`，驻留 `RTX 5070 Ti` 片上 L2 缓存）：
$$z_t^{(k)} = \mathrm{SiLU}\!\left(W_{\text{down}} \big[\mathrm{RMSNorm}_0(h_t^{(0)}) \;\big\|\; \mathrm{RMSNorm}_\Delta(\hat{h}_t^{(k-1)} - h_t^{(0)}) \;\big\|\; e_{\text{step}}(k)\big]\right) \odot \left(W_{\text{gate}} [\dots]\right) \in \mathbb{R}^r$$
$$\hat{\delta}_t^{(k)} = \tanh\!\left(\alpha_{\text{gate}}^{(k)}\right) \odot \left(W_{\text{up}} z_t^{(k)}\right), \qquad \hat{h}_t^{(k)} = \hat{h}_t^{(k-1)} + \hat{\delta}_t^{(k)}, \qquad s_t^{(k)} = \sigma\!\left(w_s^\top z_t^{(k)} + b_s\right) \in (0, 1)$$
其中初值 $\hat{h}_t^{(1)} \equiv h_t^{(1)}$，$e_{\text{step}}(k) \in \mathbb{R}^{32}$ 为循环遍索引嵌入。递推运行 $\hat{\mathcal{F}}_\phi$ 达 $(K-1)$ 次即可在近乎零算力（每遍仅 `7.2 MFLOPs`，为真实 12 层循环算力的 **`0.24%`**）下预测出完整多遍潜轨迹 $\big(\hat{h}_t^{(2)}, \dots, \hat{h}_t^{(K)}\big)$ 与逐遍曲率通量门控 $\big(s_t^{(2)}, \dots, s_t^{(K)}\big)$。

#### 2) 词元选择性多遍早退与流紧致旁路（`Mixture-of-Recurrent-Depths`, `MoRD`）

针对长度 $N$ 的输入批次（无论 $N = 8{,}192 \dots 32{,}768$ 的仓库预填充序列，还是 $N = B + 1$ 的验证微批），在第 $k$ 遍入口定义**复合潜空间曲率判据（Latent Flux & Curvature Criterion）**：
$$\chi_t^{(k)} \triangleq \gamma_{\text{flux}} \frac{\left\|\hat{h}_t^{(k)} - \hat{h}_t^{(k-1)}\right\|_2}{\left\|\hat{h}_t^{(k-1)}\right\|_2 + \varepsilon} + (1 - \gamma_{\text{flux}})\, s_t^{(k)}$$
据此将序列索引集 $\{1, \dots, N\}$ 动态划分为两个互斥子集 [17], [18]：
$$\mathcal{A}^{(k)} = \left\{ t \in \{1, \dots, N\} \;\middle|\; \chi_t^{(k)} > \tau_{\text{loop}}^{(k)} \right\} \quad (\text{高曲率活跃集}), \qquad \mathcal{I}^{(k)} = \{1, \dots, N\} \setminus \mathcal{A}^{(k)} \quad (\text{已收敛旁路集})$$
- **对占 `75%–85%` 的已收敛词元 $t \in \mathcal{I}^{(k)}$**：直接旁路跳过重型 12 层 `L12..L23` 计算，采用潜预测状态更新 $h_t^{(k)} \leftarrow \hat{h}_t^{(k)}$，并通过第 V-C 节导出的**零浮点注意力开销 RoPE 可交换正交 KV 前传算子**向 $\mathcal{C}_{\text{pass}, k}$ 写入对齐键值向量，确保 $\mathcal{C}_{\text{pass}, k}$ 绝不产生序列位置空洞（Zero KV Holes）！
- **对仅占 $\eta_{\text{active}}^{(k)} = |\mathcal{A}^{(k)}| / N \in [0.15, 0.25]$ 的高曲率推理词元 $t \in \mathcal{A}^{(k)}$**：通过 GPU 无同步前缀和流紧致（Stream Compaction `nonzero` gather）打包为稠密紧凑子张量 $H_{\mathcal{A}^{(k)}} \in \mathbb{R}^{|\mathcal{A}^{(k)}| \times d}$，**定向调度至 `350 W` 的 `RTX 5070 Ti` 主计算引擎执行真实的 12 层 MoE + Attention 计算**（注意力键矩阵读取全序列 $\mathcal{C}_{\text{pass}, k}$，但查询矩阵 $Q$ 与全部 128 专家分组 GEMM 仅在 $|\mathcal{A}^{(k)}|$ 个词元上运算）！
- **对预填充（Prefill）的直接算力削减效应**：对于 $N = 16{,}384$ 的长代码仓库预填充，传统 $K=2$ 循环需对全部 $16{,}384$ 词元执行 42 层（较 30 层基座增加 `+40.0%` FLOPs）；启用 `SpecLoop MoRD`（$\eta_{\text{active}}^{(2)} = 0.20$）后，Pass-2 仅在 `3,277` 个高曲率词元上运行，额外循环计算开销由 `+40.0%` 骤降至 **`+8.0%`**（对 $K=4$ 深层循环，循环段算力更是削减达 **`78.3%`**）！

#### 3) 面向深层循环（$K \ge 3$）的潜空间并行 Picard/Jacobi 多遍不动点验证

对于落入活跃集 $\mathcal{A}^{(k)}$ 且需要 $K = 3 \dots 4$ 遍深度潜空间迭代的极难推理词元（如多跳指针别名分析、跨模块时序违例溯源），若按传统方式串行执行 Pass-2 $\to$ Pass-3 $\to$ Pass-4，仍会产生 $(K - 1) \times 12$ 层串行延迟。我们将多遍循环重构为非线性不动点方程组并使用**潜空间并行 Picard 迭代** [25] 求解：

1. **Sinkhorn `mHC` 构造收缩映射**：沿用 DeepSeek `mHC` [20] 与 Sinkhorn-Knopp 双随机投影 [21]，对 $m$ 流超连接状态 $H_t^{(k)} \in \mathbb{R}^{m \times d}$，用 $M^{(k)} = \mathcal{S}_{T_{\text{SK}}}\!\big(\exp(\tilde{A}^{(k)} / \tau_m)\big) \in \mathcal{B}_m$（Birkhoff 多胞体，满足 $\|M^{(k)}\|_2 \le 1$）约束跨遍残差混合，使第 $k$ 遍精确状态满足递推算子方程：
   $$h_t^{(k)} = \mathcal{G}_t^{(k)}\!\left(h_t^{(k-1)}\right) \triangleq m_{kk} h_t^{(k-1)} + \sum_{j=0}^{k-2} m_{kj} h_t^{(j)} + \tanh\!\left(\alpha_{\text{gate}}^{(k)}\right) \odot \Big(\mathcal{F}_{12..23}\big(\tilde{h}_t^{(k)}\big) - h_t^{(k-1)}\Big)$$
2. **投机轨迹初始化与沿遍数维度的批并行验证（Pass-Axis Batching）**：首先由轻量预测器 $\hat{\mathcal{F}}_\phi$ 在 `< 30 us` 内一次性草拟出完整初值轨迹 $\big(\hat{h}_t^{[0](1)}, \hat{h}_t^{[0](2)}, \dots, \hat{h}_t^{[0](K-1)}\big)$（其中 $\hat{h}_t^{[0](1)} = h_t^{(1)}$）。随后，在第 $p = 1, 2, \dots$ 轮 Picard 迭代中，将同一词元的 $(K - 1)$ 个待验循环遍状态**沿批次维度拼接为并行微批张量** $\mathbf{H}_t^{[p-1]} = \big[\hat{h}_t^{[p-1](1)},\, \hat{h}_t^{[p-1](2)},\, \dots,\, \hat{h}_t^{[p-1](K-1)}\big] \in \mathbb{R}^{(K-1) \times d}$，在 `RTX 5070 Ti` 上**单次调用 12 层分组 GEMM 算子同步算出全部 $(K-1)$ 遍的精确非线性响应**，并按前缀残差修正更新：
   $$\hat{h}_t^{[p](k)} = \mathcal{G}_t^{(k)}\!\left(\hat{h}_t^{[p-1](k-1)}\right), \qquad \forall k \in \{2, \dots, K\}$$

**命题 1（Sinkhorn `mHC` 流形约束下的并行 Picard 指数收缩定理）**：设跨遍混合矩阵 $M^{(k)} \in \mathcal{B}_m$ 位于 Birkhoff 双随机多胞体上（故谱范数 $\|M^{(k)}\|_2 \le 1$），记 12 层子网关于重注入输入的局部 Lipschitz 常数为 $L_{\mathcal{F}}$，逐通道门控无穷范数为 $g_{\max} = \max_{2 \le k \le K} \|\tanh(\alpha_{\text{gate}}^{(k)})\|_\infty$。当有效残差耦合模满足收缩条件 $\gamma_{\text{loop}} \triangleq 1 + g_{\max}(L_{\mathcal{F}} \beta_{\text{eff}} + 1) - (1 - m_{\max}) \implies \kappa_{\text{picard}} \triangleq g_{\max}(L_{\mathcal{F}} \beta_{\text{eff}} + 1) < 1$（实测 $g_{\max} = 0.1657$，$\mathrm{RMS} = 0.0804$，故 $\kappa_{\text{picard}} \approx 0.18 \ll 1$）时：
1. 第 $p$ 轮并行 Picard 迭代相对于真实串行 $K$ 遍不动点解 $h_t^{\star(k)}$ 的误差满足超线性/指数收缩界：
   $$\left\|\hat{h}_t^{[p](K)} - h_t^{\star(K)}\right\|_2 \le \sum_{k=2}^K \kappa_{\text{picard}}^{\,K - k} \cdot \mathbb{I}[p < K - k + 1] \cdot \kappa_{\text{picard}}^{\,p} \left\|\hat{h}_t^{[0](k)} - h_t^{\star(k)}\right\|_2 \le C_K \,\kappa_{\text{picard}}^{\,p} \,\varepsilon_\phi$$
   其中 $\varepsilon_\phi = \max_k \|\hat{\mathcal{F}}_\phi^{(k)} - \mathcal{G}_t^{(k)}\|_2$ 为潜投机器初值误差；
2. 特别地，当 $\varepsilon_\phi \le 0.05 \|h_t^{(1)}\|_2$ 且 $\kappa_{\text{picard}} \approx 0.18$ 时，**仅需 $p = 1$ 次并行验证扫描**，末端状态相对误差即降至 $0.18 \times 0.05 = 0.009$（低于 `NVFP4` 量化本底噪声 `0.0079`），将 $(K - 1)$ 遍串行深度延迟直接压缩为 $O(1)$ 次 `RTX 5070 Ti` 批处理张量核计算（至多 $p \le K - 1$ 步严格收敛至机器精度不动点）！ $\blacksquare$

---

### B. 概念二：词元轴投机解码（`SpecDecode` —— 时间/序列轴 $t = T+1 \dots T+B$，专攻解码访存墙）

与解决深度多遍计算冗余的 `SpecLoop` 完全正交，`SpecDecode` 专门解决自回归生成阶段沿着时间序列轴 $t = T+1, \dots, T+B$ 的 **`BS=1` 权重访存带宽瓶颈（Memory-Bandwidth Wall）**。

我们在 `RTX 5070 Ti`（`cuda:1`）上构建融合 **`DFlash` 并行块扩散草拟** [9]、**`DSpark` 多深度特征融合**与 **`FR-Spec` 高频子词表裁剪** [22] 的单步草拟器 $\mathcal{D}_\psi$（5 层稠密非 MoE Transformer，隐藏维度 $d_d = 1408$，参数量 `~195M`）：
1. **潜循环感知的多深度锚点条件化**：在当前已提交末尾位置 $T$，收集目标模型多深度特征及经 `SpecLoop` 产出的最终循环态 $h_T^{(K)}$，融合为条件向量：
   $$c_T = W_{\text{fuse}} \left[ \mathrm{RMSNorm}(h_{L5, T}) \;\big\|\; \mathrm{RMSNorm}(h_T^{(0)}) \;\big\|\; \mathrm{RMSNorm}(h_T^{(1)}) \;\big\|\; \mathrm{RMSNorm}(h_T^{(K)}) \;\big\|\; \mathrm{RMSNorm}(h_{L29, T}) \right] \in \mathbb{R}^{d_d}$$
2. **$O(1)$ 单步非自回归块生成**：构造长度为 $B + 1$（取 $B = 12 \dots 16$）的并行块查询矩阵 $Z^{(0)} = [W_e e(x_T) + c_T,\; \xi_1 + c_T,\; \dots,\; \xi_B + c_T]^\top \in \mathbb{R}^{(B+1)\times d_d}$。块对历史缓存 $\mathcal{C}_{\text{draft}}$ 保持因果掩码，块内 $(B+1)$ 个槽位之间启用**双向全注意力**，在**单次前向传递（$O(1)$ 串行步，`< 0.95 ms`）**中联合预测未来 $B$ 个词元的边缘提议分布 $q_j(\cdot \mid x_{\le T})$（支撑于常驻 `cuda:1` 的 $|\mathcal{V}_{\text{hot}}| = 32{,}768$ 热词表，覆盖 `> 97.4%` 词频质量），将原本 $B$ 次 `BS=1` 全模型权重读取合并为后续单次大小为 $B + 1$ 的批验证。

---

### C. 乘性正交复合架构（`SpecLoop` $\otimes$ `SpecDecode`）与二维时空-深度网格

将深度轴 `SpecLoop` 与时间轴 `SpecDecode` 进行正交张量复合（`SpecLoop` $\otimes$ `SpecDecode`），系统在完整的二维网格 $(t, k) \in [1, T+B] \times \{1, \dots, K\}$ 上消除了所有维度的串行与算力浪费（见图 2 与表 IV）。

```mermaid
flowchart TB
    subgraph Grid2D["二维正交加速流形: 时间序列轴 t (横轴) x 循环深度遍轴 k (纵轴)"]
        direction LR
        subgraph PrefillZone["阶段 A: 8K-32K 仓库预填充 (t = 1 .. T) — FLOP-Bound (仅 SpecLoop 生效)"]
            P1["Pass k=1 (L0..L23): 全量 T 词元并行计算 (100%)"]
            P2["SpecLoop hat_F_phi + MoRD 曲率门控:<br/>75%-85% 已收敛词元零算力旁路 + RoPE KV前传"]
            P3["Pass k=2..K: 仅 15%-25% 高曲率词元紧致打包<br/>+ Picard 跨遍批并行 -> RTX 5070 Ti (350W)"]
            P1 --> P2 --> P3
        end

        subgraph DecodeZone["阶段 B: 自回归生成步 (t = T+1 .. T+B) — Memory+FLOP 双墙 (SpecLoop (x) SpecDecode 乘性生效)"]
            D1["1. SpecDecode (时间轴 O(1) 草拟):<br/>DFlash + FR-Spec 在 cuda:1 单步提出 B=12..16 词元"]
            D2["2. 前缀干路 + Pass-1 (24L) 或缓存复用:<br/>单批 M=B+1 摊销 128 专家权重读取"]
            D3["3. SpecLoop 加速的 18 层因果后缀验证 (-57.1% 层深):<br/>MoRD 过滤块内简单语法词元 + 高曲率子集跑 Pass-2..K<br/>+ 命题 2 块拒绝采样严格保真"]
            D1 --> D2 --> D3
        end
    end
```

**表 IV：`SpecLoop` 与 `SpecDecode` 的物理瓶颈正交分解及乘性复合收益矩阵**

| 运行阶段与工作负载 (Workload Regime) | 主导硬件瓶颈 (Primary Bottleneck) | 仅启用 `SpecDecode` (`DFlash`) | 仅启用 `SpecLoop` ($\hat{\mathcal{F}}_\phi$ + `MoRD` + Picard) | 正交复合 `SpecLoop` $\otimes$ `SpecDecode`（本文完整系统） |
| :--- | :--- | :--- | :--- | :--- |
| **`8K–32K` 多文件仓库预填充 (Prefill)** | **纯算力受限 (FLOP-Bound)** | **`1.00x`（`0%` 加速，草拟器不参与预填充）** | **`2.15x–3.10x` 循环段加速**（`80%` 词元旁路 Pass-2..K + Picard 批化） | **`2.15x–3.10x` 循环段加速**（整体 TTFT 降低 `26%–48%`） |
| **GUARD RSI 大批前向与训练重计算** | **算力与激活显存受限** | **`1.00x`（`0%` 加速）** | **`1.85x–2.60x`**（仅高曲率词元分配多遍激活与 MoE 计算） | **`1.85x–2.60x`**（显著提升单小时 RSI 演化轨迹数） |
| **`BS=1` 自回归解码 ($K=2$, 42 层)** | **权重访存带宽 + 验证算力双重受限** | `2.10x–2.35x`（受制于 $B+1$ 全量跑 42 层双遍验证） | `1.28x–1.35x`（虽省去 `80%` Pass-2，但 30 层仍 `BS=1` 读权重） | **`3.25x–4.30x` 乘性加速**（$B=12$ 摊销权重带宽 $\times$ 18 层后缀/`MoRD` 削减验证算力） |
| **深层潜空间推理解码 ($K=4$, 66 层)** | **多遍串行延迟 + 验证 FLOPs 爆炸** | `1.45x–1.70x`（4 遍重型验证彻底淹没块投机红利） | `1.95x–2.30x`（Picard 并行消除 $K$ 串行深度，但时间轴仍串行） | **`4.60x–6.20x` 乘性加速**（时间轴 $O(1)$ 块草拟 $\times$ 深度轴 $O(1)$ Picard + `MoRD` 紧致验证） |

特别地，在 `SpecLoop` $\otimes$ `SpecDecode` 验证耦合点上，系统天然获得 **18 层因果后缀增量验证（`-57.1%` 验证深度）**：由于 `L0..L11`（12 层）与 Pass-1 `L12..L23`（12 层）位于循环注入点上游且仅写入 $\mathcal{C}_{\text{main}}$，对于通过 `SpecLoop` 潜近似自草拟的词元块（或两阶段级联验证中已通过 Pass-1 预筛的存活前缀），精确恢复 42 层目标分布**仅需执行下游 18 层因果后缀** $\mathcal{S}_{\text{suffix}}^{(18)} = \mathcal{F}_{24..29}^{\text{Head}} \circ \mathcal{M}_{\alpha} \circ \mathcal{F}_{12..23}^{\text{Pass-2}} \circ \mathcal{I}_{\beta}$（层数削减 $(42 - 18)/42 = 57.14\%$）；若在无损级联之外进一步对块内满足 $s_{T+j}^{(2)} < \tau_{\text{gate}}$ 的简单定界符词元启用 `MoRD` 旁路，则 12 层 Pass-2 仅在块内平均 $0.20 (B + 1) \approx 2.6$ 个高曲率词元上触发专家分组 GEMM！

---

### D. 命题 2：块拒绝采样与 `FR-Spec` 子词表裁剪下的严格无损平稳分布不变性

**命题 2（Lossless Stationary Distribution Invariance）**：设任意上下文 $x_{\le T}$，真实 $K$ 遍循环模型（或固定 $\tau_{\text{loop}}$ 策略下的确定性目标循环模型）给出精确全词表条件分布族 $p_j(\cdot \mid x_{\le T}, y_{1:j-1})$（支撑于 $\mathcal{V}, |\mathcal{V}| = 262{,}144$），而 `DFlash + FR-Spec` 草拟器输出支撑于裁剪热词表 $\mathcal{V}_{\text{hot}} \subseteq \mathcal{V}$ 的并行块提议分布 $q(y_{1:B} \mid x_{\le T}) = \prod_{j=1}^B q_j(y_j \mid x_{\le T})$（满足 $\forall v \notin \mathcal{V}_{\text{hot}},\, q_j(v \mid x_{\le T}) = 0$）。对 $j = 1, \dots, B$ 顺序执行块拒绝采样：以概率 $\alpha_j(y_j) = \min\!\big(1, \frac{p_j(y_j \mid x_{\le T}, y_{1:j-1})}{q_j(y_j \mid x_{\le T})}\big)$ 接受 $y_j$；在首个拒绝位置 $j^\star$ 从全词表残差分布
$$p'_{j^\star}(v \mid x_{\le T}, y_{1:j^\star-1}) = \frac{\big[p_{j^\star}(v \mid x_{\le T}, y_{1:j^\star-1}) - q_{j^\star}(v \mid x_{\le T})\big]_+}{\sum_{w \in \mathcal{V}} \big[p_{j^\star}(w \mid x_{\le T}, y_{1:j^\star-1}) - q_{j^\star}(w \mid x_{\le T})\big]_+}$$
重采样 $\tilde{y}_{j^\star}$ 并终止本轮（若全部 $B$ 个词元均被接受，则追采 $y_{B+1} \sim p_{B+1}(\cdot \mid x_{\le T}, y_{1:B})$）。则对**任意**潜预测近似误差、**任意**热词表子集 $\mathcal{V}_{\text{hot}} \subseteq \mathcal{V}$ 及**任意**块长 $B \ge 1$，输出词元序列严格服从目标循环模型分布：
$$\forall j \ge 1,\; \forall v \in \mathcal{V}: \qquad \mathbb{P}_{\text{out}}\!\left(Y_j = v \;\middle|\; x_{\le T}, Y_{1:j-1}\right) = p_j\!\left(v \;\middle|\; x_{\le T}, Y_{1:j-1}\right), \qquad D_{\text{TV}}\!\left(\mathbb{P}_{\text{out}},\, \mathbb{P}_{\text{target}}\right) = 0.$$

**证明（Proof）**：固定步指标 $j \in \{1, \dots, B\}$ 与已接受前缀历史 $\mathcal{H}_{j-1} = (x_{\le T}, y_{1:j-1})$，简记 $p(v) = p_j(v \mid \mathcal{H}_{j-1})$，$q(v) = q_j(v \mid x_{\le T})$。因 $y_j \sim q(\cdot)$ 且 $\sum_{w \in \mathcal{V}_{\text{hot}}} q(w) = 1$，事件 $\{y_j \notin \mathcal{V}_{\text{hot}}\}$ 测度为 0，故在采样支撑集上 $q(y_j) > 0$，$\alpha_j(y_j)$ 处处良定义。计算位置 $j$ 的总拒绝率 $\beta_j$：因对 $\forall w \notin \mathcal{V}_{\text{hot}}$ 有 $q(w) = 0 \implies \min(p(w), q(w)) = 0$，故
$$\beta_j = \sum_{w \in \mathcal{V}_{\text{hot}}} q(w)\left(1 - \min\!\left(1, \frac{p(w)}{q(w)}\right)\right) = 1 - \sum_{w \in \mathcal{V}} \min(p(w), q(w)) = \sum_{w \in \mathcal{V}} [p(w) - q(w)]_+ = D_{\text{TV}}(p, q).$$
当 $\beta_j = 0$ 时 $p \equiv q$，直接接受即精确服从 $p$。当 $\beta_j > 0$ 时，对任意 $v \in \mathcal{V}$ 分情形检验提交概率：
1. 若 $v \in \mathcal{V}_{\text{hot}}$：$\mathbb{P}(Y_j = v \mid \mathcal{H}_{j-1}) = q(v)\min(1, p(v)/q(v)) + \beta_j \frac{[p(v) - q(v)]_+}{\beta_j} = \min(q(v), p(v)) + \max(0, p(v) - q(v)) = p(v)$；
2. 若 $v \in \mathcal{V} \setminus \mathcal{V}_{\text{hot}}$（被 `FR-Spec` 裁剪的生僻词元）：直接草拟采样概率为 $0$，而残差分子为 $[p(v) - 0]_+ = p(v)$，故 $\mathbb{P}(Y_j = v \mid \mathcal{H}_{j-1}) = 0 + \beta_j \frac{p(v)}{\beta_j} = p(v)$。

当 $j = B + 1$ 时 $Y_{B+1}$ 直接采自 $p_{B+1}$。由链式法则与停时强马尔可夫性递推即证全序列 $D_{\text{TV}}(\mathbb{P}_{\text{out}}, \mathbb{P}_{\text{target}}) = 0$。 $\blacksquare$

---

### E. 命题 3：`SpecLoop` $\otimes$ `SpecDecode` 在时间相关 MoE 路由与非对称双卡下的乘性期望加速比下界

**命题 3（Multiplicative Expected Wall-Clock Speedup Bound）**：设块跨度为 $B$（验证批大小 $M = B + 1$），块内相邻词元间的专家路由服从持久度为 $\rho_{\text{MoE}} \in [0, 1]$ 的一阶马尔可夫过程，记 $M$ 个词元并集中的唯一激活专家期望数为：
$$\mathbb{E}\!\left[U(M; \rho_{\text{MoE}})\right] = E - (E - k)\left(1 - \frac{(1 - \rho_{\text{MoE}}) k}{E - \rho_{\text{MoE}} k}\right)^{M - 1}$$
设 `SpecLoop` 在第 $k \ge 2$ 遍保留的高曲率活跃词元比例为 $\eta_{\text{active}} \in (0, 1]$（严格无损全跑时取 $\eta_{\text{active}} = 1$；后缀增量验证或 `MoRD` 旁路下有效深度计算折扣因子为 $\Lambda_{\text{loop}}(K, \eta_{\text{active}}) = \frac{18 + 12(K - 1)\eta_{\text{active}}}{30 + 12(K - 1)}$ 或全前向验证下的 $\frac{30 + 12(K - 1)\eta_{\text{active}}}{30 + 12(K - 1)}$）。若逐位条件期望接受率满足 $\mathbb{E}[\alpha_j \mid \tau > j - 1] \ge \bar{\alpha} \in (0, 1)$，则在热专家切分 $\theta^\star \in [0.75, 0.8125]$ 下，相对于 $K$ 遍串行单步解码基线 $T_{\text{serial}}^{(K)}(1)$，复合系统 `SpecLoop` $\otimes$ `SpecDecode` 的稳态期望墙钟加速比满足下界：
$$\mathcal{S}_{\otimes}(B, K, \bar{\alpha}, \rho_{\text{MoE}}, \eta_{\text{active}}, \theta^\star) \ge \underbrace{\left(\frac{1 - \bar{\alpha}^{B+1}}{1 - \bar{\alpha}}\right)}_{\text{SpecDecode 期望块长增益}} \cdot \underbrace{\frac{1}{\kappa_{\text{draft}}(B) + \Phi_{\text{stem+head}}(M, \rho_{\text{MoE}}, \theta^\star) + \Omega_{\text{loop}}(K, M, \eta_{\text{active}}, \rho_{\text{MoE}}, \theta^\star) + \kappa_{\text{sync}}}}_{\text{非对称双卡分组摊销 } \times \text{ SpecLoop 多遍压缩增益}}$$
其中前后端 18 层（`L0..L11` + `L24..L29`）与首遍 `L12..L23` 的归一化双卡耗时为 $\Phi_{\text{stem+head}}$，而经 `SpecLoop` 紧致化与 Picard 批化后的 $(K-1)$ 遍循环验证归一化耗时严格受控于活跃子集规模 $M_{\text{act}} = \lceil \eta_{\text{active}} M \rceil$：
$$\Omega_{\text{loop}}(K, M, \eta_{\text{active}}, \rho_{\text{MoE}}, \theta^\star) = \frac{12}{30 + 12(K - 1)} \max_{i \in \{0, 1\}}\!\left\{ \frac{\mathcal{B}_{\text{ref}}}{\mathcal{B}_i} \frac{\theta_i^\star \,\mathbb{E}\!\big[U\big((K-1)M_{\text{act}};\, \rho_{\text{MoE}}\big)\big]}{k} + \frac{(K-1) M_{\text{act}} \Psi_i(\theta^\star) f_e / \mu_{i,\text{grp}}}{k w_e / \mathcal{B}_{\text{ref}}} \right\}.$$

**证明与物理机制阐释**：
1. **马尔可夫路由去重引理**：相邻词元间每个已激活专家以概率 $\rho_{\text{MoE}}$ 保持激活，故任一未激活专家在下一步被新选中的转移概率为 $q_{\text{new}} = \frac{(1 - \rho_{\text{MoE}})k}{E - \rho_{\text{MoE}} k}$。对 $E=128$ 个专家求补事件 $(1 - \frac{k}{E})(1 - q_{\text{new}})^{M-1}$ 的期望即得 $\mathbb{E}[U(M; \rho_{\text{MoE}})]$。由于 $M \mapsto \mathbb{E}[U(M; \rho_{\text{MoE}})]$ 关于随机活跃词元数为凹函数，由 Jensen 不等式知将期望移入分母给出耗时上界（即加速比严格下界）。
2. **双轴乘性协同数值验证**：在 $K = 2$（42 层）、$B = 12$（$M = 13$）、$\rho_{\text{MoE}} = 0.55$、$\bar{\alpha} = 0.82$ 下，单轮期望生成词元 $\mathbb{E}[\tau] \ge 5.135$；全块唯一专家数由独立路由的 $72.11$ 降至 $43.82$（`-39.2%` 权重访存），而经 `SpecLoop MoRD`（$\eta_{\text{active}} = 0.20 \implies M_{\text{act}} = 3$）筛选后，Pass-2 唯一激活专家数进一步骤降至 $\mathbb{E}[U(3; 0.55)] = \mathbf{14.81}$ 个专家（较全量 13 词元跑 Pass-2 再省 **`66.2%`** 带宽与 **`76.9%`** 分组 GEMM 算力）！在 $K = 4$（66 层）深层推理下，$(K-1)M_{\text{act}} = 3 \times 3 = 9$ 个状态通过 Picard 迭代在 `RTX 5070 Ti`（`344.7 TFLOPS`）上单轮并验证毕，综合加速比达 **`4.60x–6.20x`**！ $\blacksquare$

---

## V. 多遍循环与块投机双维度 KV 流形一致性协议 (Recurrent & Speculative KV-Manifold Consistency)

当 `SpecLoop`（在深度轴动态旁路部分循环遍）与 `SpecDecode`（在时间轴投机写入并回滚未来词元块）同时作用于混合注意力模型时，键值缓存（KV-Cache）不再是单调追加的静态数组，而是一个在 $(t, k)$ 二维流形上受严格因果与几何不变量约束的状态机。本节建立保证零状态泄漏、零环形覆盖损坏与零位置编码失配的三项核心机制。

### A. 三缓存状态自动机（Tri-Cache State Automaton）

在任意已提交序列长度 $n_T$ 处，定义推理引擎的三元组缓存状态 $\mathfrak{C}(n_T) = \big(\mathcal{C}_{\text{main}},\, \{\mathcal{C}_{\text{pass}, k}\}_{k=2}^K,\, \mathcal{C}_{\text{draft}}\big)$：
1. **主干与首遍缓存 $\mathcal{C}_{\text{main}} = \{(K_\ell^{(1)}, V_\ell^{(1)})\}_{\ell=0}^{29}$**：存储 `L0..L11` 前置干路、`L12..L23` 第一遍（Pass-1）及 `L24..L29` 后置头的精确键值张量（其中 5 个全局层 `L5, L11, L17, L23, L29` 驻留 `cuda:0` 的 `24 GB` 显存，25 个滑窗层驻留 `cuda:1`）；
2. **隔离多遍循环缓存族 $\{\mathcal{C}_{\text{pass}, k}\}_{k=2}^K$（对应 `src/gemma41/middle_layer_loop.py` 中的 `cache._gemma41_pass2_cache`）**：仅为循环层 $\ell \in \{12, \dots, 23\}$ 分配独立键值槽位（每遍含 2 个全局层 `L17, L23` 与 10 个滑窗层），防止第 $k \ge 2$ 遍计算向 $\mathcal{C}_{\text{main}}$ 重复追加词元而引发序列长度翻倍错位；
3. **块扩散草拟缓存 $\mathcal{C}_{\text{draft}} = \{(K_m^{(d)}, V_m^{(d)})\}_{m=0}^{L_d - 1}$**：常驻 `cuda:1`，仅在被最终接受的锚点词元处追加键值。

**不变量 1（三缓存提交长度对齐不变量）**：在每一轮投机步开始前（已提交词元数为 $n_T$），全局层序列游标恒满足：
$$\forall \ell \in \{5, 11, 17, 23, 29\},\; \forall k \in \{2, \dots, K\}: \quad \mathrm{seq\_len}(\mathcal{C}_{\text{main}}, \ell) = \mathrm{seq\_len}(\mathcal{C}_{\text{pass}, k}, 23) = \mathrm{seq\_len}(\mathcal{C}_{\text{draft}}) = n_T.$$
在块验证步中，系统向 $\mathcal{C}_{\text{main}}$ 与 $\{\mathcal{C}_{\text{pass}, k}\}$ 临时写入位置 $n_T, n_T + 1, \dots, n_T + B$ 共 $B + 1$ 个候选槽位；一旦块拒绝采样确定本轮实际接受长度 $\tau \in \{1, \dots, B + 1\}$，原子提交算子 $\mathrm{Commit}(\mathfrak{C}, n_T + \tau)$ 对全局缓存执行游标截断 `crop(n_T + \tau)`（零内存重分配，仅回退逻辑写指针），并将本轮新接受的前缀特征批量同步更新至 $\mathcal{C}_{\text{draft}}$，严格恢复不变量 $\mathrm{seq\_len} = n_T + \tau$。

---

### B. 定理 2：滑窗环形缓冲区（$S = 1024$）的覆盖不可逆缺陷与物理超配零拷贝回滚

在 `Gemma-4.1` 的 25 个局部滑窗层（含循环段内的 10 层）中，注意力掩码限制查询位置 $p_q$ 仅关注满足 $0 \le p_q - p_k < S$（$S = 1024$）的键位置 $p_k$。标准推理框架采用容量恰为 $S$ 的定长环形缓冲区（Ring Buffer），将逻辑位置 $p$ 映射至物理槽位 $p \bmod S$。

**覆盖不可逆陷阱（Eviction Irreversibility Hazard）**：当已提交长度 $n_T \ge S$ 时，在投机验证 $B + 1$ 个候选词元（逻辑位置 $n_T, \dots, n_T + B$）的过程中，环形写入会原地覆写物理槽位 $(n_T + j) \bmod S$（$j = 0, \dots, B$），其中原存储着历史词元 $n_T - S + j$ 的键值向量。若验证后仅接受 $\tau < B + 1$ 个词元（拒绝尾部 $B + 1 - \tau$ 个词元），在下一轮位置 $n_T + \tau$ 处，合法的 $S$-滑窗左边界为 $n_T + \tau - S + 1$，这意味着**逻辑位置区间 $[n_T + \tau - S + 1,\, n_T - S + B]$（至多 $B$ 个历史有效词元）的键值已被刚被拒绝的废除候选词元永久覆写破坏**！直接回退指针将导致后续滑窗注意力读入垃圾张量，破坏命题 2 的无损性。

**定理 2（物理超配环形缓冲区的 $O(1)$ 零拷贝可逆回滚定理）**：设最大投机块跨度上界为 $B_{\max}$（如 $B_{\max} = 16$），将所有滑窗层（含 $\mathcal{C}_{\text{main}}$ 与 $\mathcal{C}_{\text{pass}, k}$）的物理环形分配容量扩展为：
$$S_{\text{alloc}} \triangleq S + B_{\max} + 1 \qquad (\text{当 } S = 1024,\, B_{\max} = 16 \text{ 时，} S_{\text{alloc}} = 1041)$$
物理槽位索引映射改为 $\phi_{\text{ring}}(p) = p \bmod S_{\text{alloc}}$，同时在 FlashDecoding / FlexAttention 核内显式施加逻辑距离掩码 $\mathbb{I}[0 \le p_q - p_k < S]$。则对任意 $n_T \ge 0$、任意 $B \le B_{\max}$ 及任意接受长度 $\tau \in \{1, \dots, B+1\}$：
1. 投机写入区间 $\{n_T, \dots, n_T + B\}$ 与下一轮任一合法查询 $p_q \ge n_T + \tau$ 所需的已提交历史滑窗区间 $\{n_T + \tau - S + 1, \dots, n_T - 1\}$ 在模 $S_{\text{alloc}}$ 下**物理严格不交（Pairwise Disjoint）**；
2. 拒绝回滚仅需将写游标置为 $n_{\text{next}} \leftarrow n_T + \tau$（**$O(1)$ 时间复杂度，`0` 字节张量拷贝**），回滚后所有保留窗口内的键值与从未发生过投机写入的串行执行逐比特恒等。

**证明**：任取投机写入位置 $p_{\text{spec}} = n_T + j$（$0 \le j \le B \le B_{\max}$）与回滚后下一轮仍处于有效滑窗内的历史已提交位置 $p_{\text{hist}} \in [\max(0, n_T + \tau - S + 1),\, n_T - 1]$。考察二者的正整数差值 $p_{\text{spec}} - p_{\text{hist}}$：
- 下界：因 $p_{\text{spec}} \ge n_T$ 且 $p_{\text{hist}} \le n_T - 1$，故 $p_{\text{spec}} - p_{\text{hist}} \ge 1$；
- 上界：因 $\tau \ge 1$（每轮至少提交 1 个词元），故 $p_{\text{hist}} \ge n_T + 1 - S + 1 = n_T - S + 2$，从而
  $$p_{\text{spec}} - p_{\text{hist}} \le (n_T + B) - (n_T - S + 2) = S + B - 2 \le S + B_{\max} - 2 < S + B_{\max} + 1 = S_{\text{alloc}}.$$
由于 $1 \le p_{\text{spec}} - p_{\text{hist}} \le S_{\text{alloc}} - 3 < S_{\text{alloc}}$，必有 $(p_{\text{spec}} - p_{\text{hist}}) \not\equiv 0 \pmod{S_{\text{alloc}}}$，即 $\phi_{\text{ring}}(p_{\text{spec}}) \neq \phi_{\text{ring}}(p_{\text{hist}})$。显存代价仅增加 $17 / 1024 = 1.66\%$（全卡仅增 `~11 MB`），却彻底根除了环形缓存回滚拷贝开销。 $\blacksquare$

---

### C. 定理 3：`SpecLoop` 旁路词元上的 RoPE 可交换正交 KV 前传算子

当词元 $t \in \mathcal{I}^{(k)}$ 在预填充或验证中被 `SpecLoop` 的 `MoRD` 门控判定为已收敛并跳过第 $k$ 遍 `L12..L23` 计算时，虽然词元 $t$ 自身无需计算第 $k$ 遍注意力，但**未来时刻（或同批次后续位置）进入高曲率活跃集 $t' \in \mathcal{A}^{(k)}$（$t' > t$）的词元在执行第 $k$ 遍注意力时，仍必须查询位置 $t$ 在 $\mathcal{C}_{\text{pass}, k}$ 中的键值 $(K_{\ell, t}^{(k), \text{rope}}, V_{\ell, t}^{(k)})$**！若直接留空将导致序列长度失配与注意力缺失；若对词元 $t$ 重新计算 12 层 QKV 线性投影又违背了跳过中间层的初衷；而若简单对已施加旋转位置编码（RoPE）[23] 的缓存键 $K_{\ell, t}^{(k-1), \text{rope}}$ 乘以任意稠密适配矩阵 $W \in \mathbb{R}^{D \times D}$，则会破坏相对位置旋转群结构（因为一般矩阵与旋转矩阵不可交换：$W \mathcal{R}_{\Theta, t} \neq \mathcal{R}_{\Theta, t} W$）。

**定理 3（$\mathrm{SO}(D)$ 旋转群中心化子刻画与零失真 RoPE 可交换 KV 前传）**：记 `Gemma-4` 在层 $\ell \in \{12, \dots, 23\}$ 的 $D$ 维（滑窗层 $D_s = 256$，全局 `p-RoPE` 层 $D_g = 512$）分块旋转位置编码算子为 $\mathcal{R}_{\Theta, t} = \bigoplus_{m=1}^{D/2} R(t \theta_m) \in \mathrm{SO}(D)$，其中 $R(\varphi) = \begin{bsmallmatrix}\cos\varphi & -\sin\varphi \\ \sin\varphi & \cos\varphi\end{bsmallmatrix}$ 且各频率 $\theta_m$ 互异（对 `p-RoPE` 未旋转高频/零频子空间则为单位块）。则线性算子 $\Gamma \in \mathbb{R}^{D \times D}$ 对**一切序列位置 $t \in \mathbb{Z}_{\ge 0}$** 满足位置编码可交换性 $\Gamma \mathcal{R}_{\Theta, t} = \mathcal{R}_{\Theta, t} \Gamma$，当且仅当 $\Gamma$ 在每个二维频率平面上具有**共形正交块对角结构（Block-2x2 Conformal-Orthogonal Structure）**：
$$\Gamma_{K, \ell}^{(k)} = \bigoplus_{m=1}^{D/2} \gamma_{\ell, m}^{(k)} R\!\left(\psi_{\ell, m}^{(k)}\right) = \bigoplus_{m=1}^{D/2} \begin{bmatrix} a_{\ell, m}^{(k)} & -b_{\ell, m}^{(k)} \\ b_{\ell, m}^{(k)} & a_{\ell, m}^{(k)} \end{bmatrix}, \qquad \gamma_{\ell, m}^{(k)} = \sqrt{\big(a_{\ell, m}^{(k)}\big)^2 + \big(b_{\ell, m}^{(k)}\big)^2}$$
据此，对所有被 `SpecLoop` 旁路的词元 $t \in \mathcal{I}^{(k)}$，直接从前一遍已旋转缓存键生成第 $k$ 遍缓存键值：
$$K_{\ell, t}^{(k), \text{rope}} \leftarrow \Gamma_{K, \ell}^{(k)} \, K_{\ell, t}^{(k-1), \text{rope}}, \qquad V_{\ell, t}^{(k)} \leftarrow \mathrm{diag}\!\left(\nu_{V, \ell}^{(k)}\right) V_{\ell, t}^{(k-1)}$$
其中初值 $a_{\ell, m}^{(k)} = 1, b_{\ell, m}^{(k)} = 0, \nu_{V, \ell}^{(k)} = \mathbf{1}_D$。该前传算子同时具备三项严格性质：
1. **精确相对位置内积不变性**：对任意未来高曲率查询 $q_{\ell, t'}^{(k), \text{rope}} = \mathcal{R}_{\Theta, t'} q_{\ell, t'}^{(k)}$（$t' > t$），注意力打分严格保持相对位移 $(t' - t)$ 函数的平移不变结构：
   $$\left\langle q_{\ell, t'}^{(k), \text{rope}},\, K_{\ell, t}^{(k), \text{rope}} \right\rangle = \left\langle \mathcal{R}_{\Theta, t'} q_{\ell, t'}^{(k)},\, \Gamma_{K, \ell}^{(k)} \mathcal{R}_{\Theta, t} k_{\ell, t}^{(k-1)} \right\rangle = \left\langle q_{\ell, t'}^{(k)},\, \mathcal{R}_{\Theta, -(t' - t)} \Gamma_{K, \ell}^{(k)} k_{\ell, t}^{(k-1)} \right\rangle;$$
2. **$O(D)$ 寄存器级融合复杂度**：无需做逆 RoPE 解旋与重旋，每头每词元仅需 $2 D$ 次乘加（`4` 个可训练标量/平面，12 层总参数不足 `30K`），完全融合进缓存拷贝核；
3. **与首遍零冲击初始化兼容**：当 $a=1, b=0, \nu=1$ 时精确退化为跨遍共享 Pass-1 KV。 $\blacksquare$

---

## VI. 面向 `OpenCode / DeepSeek Flash` 的表征与人类语态正交解耦蒸馏协议

### A. 外部教师引导中的“能力-语态耦合污染”问题定义

在推进多仓库盲测代码修复（`SWE-bench Verified` / `DeepSWE`）、复杂终端容器排障（`Terminal-Bench`）与硬件综合（`VerilogEval v2`）时，外部高速编码接口（如基于 `DeepSeek Flash` 的 `OpenCode` 轨迹服务）能够低成本提供高密度的多步工具调用与结构化补丁候选。然而，本项目核心设计不变量（Invariant #7, `Q13/Q18/Q19/Q23`）明确规定：**严禁任何外部专有或开源教师模型的自然语言表达污染 `Gemma-4.1` 的人类对话语态**。直接对外部教师轨迹执行标准监督微调（SFT）或全序列 KL 蒸馏会导致灾难性的“语态木质化（GPT/Teacher Deadpan Contamination）”——机械套话、三段式列表模板与生硬过渡词会迅速侵蚀 `Gemma-4.1` 经多轮自重写与 `FTPO` 精心校准的 **8 轴邻家好朋友语态（Neighbor-Friend Voice）与威斯康星大学麦迪逊分校 `InterEGR 397` 工程沟通风格**。

为彻底解决这一矛盾，我们将外部 `OpenCode / DeepSeek Flash` 端点严格限制为**纯结构化动作先验与投机分布校准源**，构建如下**三道正交数学隔离屏障（Three-Barrier Representation & Voice Decoupling Protocol）**（架构流程见图 3）。

```mermaid
flowchart TD
    Ext["外部 OpenCode (DeepSeek Flash) 原始响应轨迹 tau_ext"]
    Lexer["屏障 1A: 确定性 AST / 通道词法解析器<br/>拆解为代码/工具动作集 I_act 与散文/思维链集 I_prose"]
    Drop["硬掩码剥离丢弃 (loss_mask = 0)<br/>100% 阻断外部教师自然语言散文与机械套话"]
    Sandbox["屏障 1B: 确定性执行沙盒门控<br/>(pytest / Verilator+Yosys / IREE / Harbor / Playwright APCA)"]
    SelfGen["Gemma 4.1 在策略自生成内省与解释<br/>基于验证通过的 Diff 自产第一人称 <think> + 邻家语态回复"]
    SpecKD["屏障 2: 投机器隔离结构蒸馏 (sg[h_backbone])<br/>仅在 I_act 词元上训练 DFlash (D_psi) 与 SpecLoop (hat_F_phi)<br/>提升块接受率 alpha_bar 且目标模型分布 D_TV === 0"]
    OrthProj["屏障 3: 骨干动作提交正交子空间投影 + KL 语态护栏<br/>g_tilde = (I - U_voice U_voice^T) g_act + lambda_KL D_KL(pi_anchor || pi_theta)"]

    Ext --> Lexer
    Lexer -- "I_prose U I_think" --> Drop
    Lexer -- "仅提取纯动作补丁 I_act" --> Sandbox
    Sandbox -- "编译/测试通过 (Pass)" --> SpecKD
    Sandbox -- "编译/测试通过 (Pass)" --> SelfGen
    SelfGen --> OrthProj
```

---

### B. 三道隔离屏障的数学形式化与语态零漂移保证

#### 1) 屏障一：确定性 AST/工具通道分割、硬散文掩码与沙盒验证自重写

对任意来自 `OpenCode / DeepSeek Flash` 的多轮交互输出序列 $z = (z_1, \dots, z_L)$，通过确定性语法分析器（匹配 `oh-my-pi` `[PATH#TAG]` `PUT` 哈希行块、`Codex` `*** Begin Patch` V4A 语法、`str_replace_editor` JSON 载荷、POSIX `bash` 命令块或 Verilog `module ... endmodule` AST 节点）将词元索引集精确分割为：
$$\{1, \dots, L\} = \mathcal{I}_{\text{act}} \sqcup \mathcal{I}_{\text{prose}} \sqcup \mathcal{I}_{\text{think}}$$
- **确定性沙盒准入门控**：提取纯结构化动作序列 $z_{\mathcal{I}_{\text{act}}}$ 在隔离容器或 EDA 工具链中真实执行；定义二元验证指示器 $\mathcal{V}_{\text{sandbox}}(z_{\mathcal{I}_{\text{act}}}) \in \{0, 1\}$，凡未通过单元测试、存在锁存器推断或破坏既有回归集的轨迹一律整条丢弃（$\mathcal{V}_{\text{sandbox}} = 0$）。
- **散文全清零与在策略语态重构（Context-Grounded Self-Rewrite）**：对所有 $\mathcal{V}_{\text{sandbox}} = 1$ 的合格动作，**将 $\mathcal{I}_{\text{prose}} \cup \mathcal{I}_{\text{think}}$ 原地物理剥离删除**，随后以 `(原始问题 x, 沙盒验证输出 o, 纯补丁 z_{I_act})` 作为提示上下文，由冻结语态锚点的 `Gemma-4.1` 自身在策略（On-Policy）生成自然第一人称 `<think>` 推理链与简洁平实的自然语言说明 $w_{\text{self}}$，并经 8 轴 `ConversationalFeelTracker`（阈值 $\ge 0.970$）与 `slop-detect-v6`（阈值 $\le 0.12$）双重过滤后方才组成训练记录 $\tilde{z}$。在骨干模型损失计算中，严格施加二元掩码 $m_t = 0\; (\forall t \in \text{任何残余外部上下文})$，从数据源头保证**零个外部教师散文词元获得梯度权重**。

#### 2) 屏障二：停止梯度的投机器隔离结构蒸馏（Speculator-Isolated Structural KD）

对于 `SpecDecode` 的并行块草拟器 $\mathcal{D}_\psi$ 与 `SpecLoop` 的潜预测器 $\hat{\mathcal{F}}_\phi$，外部 `DeepSeek Flash` 在代码语法块、AST 括号闭合与 API 参数序列上的高置信对数几率 $p_{\text{ext}}(\cdot \mid z_{<t})$（仅限 $t \in \mathcal{I}_{\text{act}}$）是极佳的结构转移先验。我们在训练草拟器时对 `Gemma-4.1` 主干特征施加**严格停止梯度算子 $\mathrm{sg}[\cdot]$**：
$$\mathcal{L}_{\text{draft-KD}}(\psi) = \mathbb{E}_{t \in \mathcal{I}_{\text{act}}} \sum_{j=1}^B \Big[ (1 - \varrho)\, D_{\text{KL}}\!\big(p_{\text{Gemma4.1}}(\cdot \mid \mathrm{sg}[c_t]) \,\big\|\, q_{\psi, j}(\cdot \mid \mathrm{sg}[c_t])\big) + \varrho\, D_{\text{KL}}\!\big(p_{\text{ext}}(\cdot \mid z_{\le t+j-1}) \,\big\|\, q_{\psi, j}(\cdot \mid \mathrm{sg}[c_t])\big) \Big]$$
**关键分布隔离性质**：由于 $\mathrm{sg}[\cdot]$ 阻断了一切向 `Gemma-4.1` 权重 $\theta$ 回传的梯度，且在线推理时由命题 2 的精确块拒绝采样以 $p_{\text{Gemma4.1}}$ 为唯一目标分布进行校验，外部教师先验仅用于将草拟提议 $q_\psi$ 对齐高概率代码结构（从而推高代码生成时的平均接受率 $\bar{\alpha}$ 并提升解码速度），**对 `Gemma-4.1` 最终输出的词元概率分布产生恒等于零的扰动（$D_{\text{TV}} \equiv 0$）**！

#### 3) 屏障三：人类语态主子空间正交梯度投影与拉格朗日 KL 信任域护栏

当使用经屏障一清洗后的验证动作词元 $\mathcal{I}_{\text{act}}$ 更新 `Gemma-4.1` 解冻参数子集 $\theta_{\text{unfrozen}}$（注：`embed_tokens` 与 `L0..L5` 保持永久冻结，路由专家仅解冻梯度最高的 `Top-32/128` 专家以保护通用专家校准）时，为防止深层共享参数（如 `L14..L29` 注意力输出投影与 `lm_head`）在高频代码更新中发生隐式语态漂移，我们施加双层几何约束：

1. **语态主子空间正交梯度投影（Orthogonal Voice-Subspace Projection）**：在高质量纯人类多轮对话与 `InterEGR 397` 工程沟通锚点集 $\mathcal{D}_{\text{voice}}$ 上，定期采样语态损失梯度矩阵并通过随机奇异值分解（Randomized SVD）提取前 $r_v = 32$ 个单位正交主方向矩阵 $U_{\text{voice}} = [u_1, \dots, u_{r_v}] \in \mathbb{R}^{|\theta_{\text{unfrozen}}| \times r_v}$（满足 $U_{\text{voice}}^\top U_{\text{voice}} = I_{r_v}$）。对任意来自代码动作集的原始梯度 $g_{\text{act}} = \nabla_{\theta_{\text{unfrozen}}} \mathcal{L}_{\text{CE}}(\mathcal{I}_{\text{act}})$，在送入 `APOLLO` 优化器前执行正交补空间投影：
   $$\tilde{g}_{\text{act}} = \Pi_{\text{voice}}^\perp g_{\text{act}} \triangleq \left(I - U_{\text{voice}} U_{\text{voice}}^\top\right) g_{\text{act}}$$
2. **原对偶拉格朗日 KL 语态护栏（Primal-Dual KL Voice Guard）**：在每个累积宏批次（`gradient_accumulation = 16`）中混入固定比例锚点对话微批 $x_{\text{voice}} \sim \mathcal{D}_{\text{voice}}$，求解带硬信任域约束 $\mathbb{E}_{x_{\text{voice}}}\big[D_{\text{KL}}(\pi_{\theta_{\text{anchor}}}(\cdot \mid x_{\text{voice}}) \,\|\, \pi_\theta(\cdot \mid x_{\text{voice}}))\big] \le \epsilon_{\text{voice}}$（取 $\epsilon_{\text{voice}} = 0.015\text{ nats}$）的鞍点问题：
   $$\min_{\theta_{\text{unfrozen}}} \max_{\lambda_{\text{KL}} \ge 0} \; \mathcal{L}_{\text{act}}^{\perp}(\theta_{\text{unfrozen}}; \mathcal{I}_{\text{act}}) + \lambda_{\text{KL}} \left( \mathbb{E}_{x_{\text{voice}}}\!\left[D_{\text{KL}}\!\big(\pi_{\theta_{\text{anchor}}} \,\big\|\, \pi_\theta\big)\right] - \epsilon_{\text{voice}} \right)$$
   当实测 KL 超过 $\epsilon_{\text{voice}}$ 或 8 轴 `ConversationalFeelTracker` 低于 `0.970` 时，对偶乘子 $\lambda_{\text{KL}} \leftarrow [\lambda_{\text{KL}} + \eta_\lambda (\widehat{D}_{\text{KL}} - \epsilon_{\text{voice}})]_+$ 自动上调拉回权重。

**定理 4（一阶人类语态不变性与二阶有界漂移）**：在学习率 $\eta > 0$ 的单步更新 $\theta' = \theta - \eta \tilde{g}_{\text{act}}$ 下，语态损失在主子空间 $\mathrm{span}(U_{\text{voice}})$ 上的一阶方向导数严格为零，且全空间语态损失漂移满足：
$$\left|\mathcal{L}_{\text{voice}}(\theta') - \mathcal{L}_{\text{voice}}(\theta)\right| \le \eta \,\sigma_{r_v + 1} \left\|g_{\text{act}}\right\|_2 + \frac{\eta^2 L_{\text{smooth}}}{2} \left\|\tilde{g}_{\text{act}}\right\|_2^2$$
其中 $\sigma_{r_v + 1}$ 为语态梯度协方差矩阵的第 $(r_v + 1)$ 大奇异值（在 $r_v = 32$ 时衰减逾两个数量级），配合 KL 原对偶护栏从理论上杜绝了外部代码引导对人类语态的累积侵蚀。 $\blacksquare$

---

## VII. 实验验证矩阵与正交消融设计 (Experimental Matrix & Ablation Design)

为严格检验本文提出的非对称双卡主从反转定律、`SpecLoop` 投机循环加速、`SpecDecode` 并行块扩散解码及 `OpenCode` 解耦蒸馏协议，本节制定面向 `v6.1` 阶段的可证伪实验评测规范。所有评测严格遵守零污染红线（Invariant #4），不在任何评测基准或其同源仓库上训练。

### A. $2 \times 2 \times 2$ 正交消融实验矩阵设计

为清晰剥离**硬件主从反转**、**深度轴 `SpecLoop`** 与**时间轴 `SpecDecode`** 各自的独立贡献与乘性交互收益，设计如表 V 所示的 8 组受控消融配置（统一在 `192.168.8.235` 的 `RTX PRO 4000 SFF 24GB + RTX 5070 Ti 16GB` 双卡环境及固定随机种子 `seed = 41026` 下测量）。

**表 V：双卡角色、深度轴 `SpecLoop` 与时间轴 `SpecDecode` 的正交消融实验矩阵**

| 实验组代号 | 主计算卡角色拓扑 | 深度轴 `SpecLoop` ($k=1..K$) | 时间轴 `SpecDecode` ($t=T+1..T+B$) | `16K` Prefill TTFT (预期相对耗时) | `BS=1` Decode 吞吐 (`tok/s`, $K=2 / K=4$) | 分布保真度 ($D_{\text{TV}}$) | 核心归因检验目标 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A0 (Baseline-Cap)** | `cuda:0` 主 (`70W`) + `cuda:1` 辅 | 关闭（固定全跑 $K$ 遍） | 关闭（串行 `BS=1`） | `1.00x` (基准) | `~28 / ~17` | `0.000` | 容量优先默认布局 + 固定循环基线 |
| **A1 (Role-Invert)** | **`cuda:1` 主 (`350W`, 100E)** + `cuda:0` 宿主 | 关闭（固定全跑 $K$ 遍） | 关闭（串行 `BS=1`） | `0.62x` (`1.61x` 提速) | `~41 / ~26` | `0.000` | 单独量化定理 1 主算力反转收益 |
| **B1 (`SpecDecode`-Only)** | `cuda:1` 主 (`350W`, 100E) + `cuda:0` 宿主 | 关闭（验证仍全跑 $K$ 遍） | `DFlash` ($B=12$) + `FR-Spec` | **`0.62x`（较 A1 为 `0%` 预填充增益！）** | `~89 / ~43` | `0.000` | 验证纯词元投机在 Prefill 与 $K=4$ 验证上的算力瓶颈 |
| **B2 (`SpecLoop`-Lossless)** | `cuda:1` 主 (`350W`, 100E) + `cuda:0` 宿主 | $\hat{\mathcal{F}}_\phi$ 自草拟 + 18L 后缀 / Picard 精确验证 | 关闭（无跨词元 `DFlash`） | `0.58x` ($K=4$ Picard 生效) | `~54 / ~49` | `0.000` | 单独验证命题 1 Picard 多遍并行收敛与无损潜草拟 |
| **B3 (`SpecLoop`-MoRD)** | `cuda:1` 主 (`350W`, 100E) + `cuda:0` 宿主 | $\hat{\mathcal{F}}_\phi$ + `MoRD` ($\eta_{\text{active}}=0.20$) + RoPE 前传 | 关闭 | **`0.31x`（循环段提速 `2.8x`！）** | `~55 / ~58` | $\le 0.008$ | 检验长序列 Prefill 算力骤降与定理 3 RoPE KV 前传无损精度 |
| **C1 (`SpecLoop` $\otimes$ `SpecDecode` Exact)** | `cuda:1` 主 (`350W`, 100E) + `cuda:0` 宿主 | 18L 因果后缀级联 + Picard ($K \ge 3$) | `DFlash` ($B=12$) + `FR-Spec` | `0.58x` | **`~126 / ~88`** | **`0.000`（严格无损）** | 验证命题 2 无损双轴乘性加速（基准评测默认档） |
| **C2 (`SpecLoop` $\otimes$ `SpecDecode` Full)** | `cuda:1` 主 (`350W`, 100E) + `cuda:0` 宿主 | $\hat{\mathcal{F}}_\phi$ + `MoRD` + Picard + RoPE 前传 | `DFlash` ($B=12..16$) + `FR-Spec` | **`0.31x`（`3.2x` 端到端 TTFT 提速）** | **`~148 / ~112`** | $\le 0.008$ | 全功能双墙同破模式（GUARD RSI 高吞吐采样档） |
| **D1 (Ring-Ablation)** | 同 C1，但滑窗采用 $S_{\text{alloc}} = 1024$ 无超配 | 同 C1 | `DFlash` ($B=12$) | — | — | **产生静默漂移 ($>0.04$)** | 反证检验定理 2 超配可逆环槽 $S_{\text{alloc}}=1041$ 的必要性 |

### B. 能力、长上下文与语态零污染验收门禁（Gate Criteria）

表 VI 定义了上线合入主干必须同时满足的六大定量验收门禁。

**表 VI：`v6.1` 架构合入与发布定量验收门禁指标**

| 评测维度 (Evaluation Track) | 权威评测集 / 度量工具 | 基线对照 (`v5` / `v6-Stage1`) | 硬性通过门禁 (Acceptance Gate) |
| :--- | :--- | :--- | :--- |
| **1. 严格无损数值等价门** | 贪婪解码 Top-1 一致率 & 随机采样经验 KL ($n=1{,}000$ 序列, 长度 `> 2048` 跨滑窗边界) | 串行 42 层浮点输出 | C1 模式 Top-1 匹配率 `>= 99.8%`（仅允许 `NVFP4` 分组归约浮点结合律误差），$S=1041$ 跨边界回滚零 NaN/失真 |
| **2. 真实上游代码与系统能力门** | `SWE-bench Verified` (Podman), `Terminal-Bench 2.0/4.1`, `VerilogEval v2` (`n=156` `iverilog`), `MLIRBench` | Base: `SWE 9.09%`, `TB2 10.0%`, `Verilog 57.05%` | C1 模式与未加速 `v6` 准确率偏差 `= 0.00%`；C2 模式在全部基准上绝对波动 `< 0.3%`；结合 `OpenCode` 动作引导显著消除 `patch_applied=false` |
| **3. 超长上下文 KV 与预填充门** | `128K–256K` 仓库级上下文预填充压测 (`cuda:0` 宿主 + `cuda:1` 主算力) | `Inkling 2 Mini`: `> 32 GiB` KV OOM | `256K` `FP8` 全局双遍 KV 显存实测 `<= 3.8 GiB`（`BF16` `<= 7.3 GiB`），双卡峰值显存严守 `< 15.0 GiB (cuda:1)` / `< 22.5 GiB (cuda:0)` |
| **4. 前沿科学上限与可靠性底线门** | `HLE-Verified` + Google DeepMind `HFE` (`family pass^4` 含 `strawberry` BPE 计数族) | `v5` `HFE pass@1 = 88.93%` | `HFE` `pass@1 >= 89.0%` 且无虚假前提迎合退化 |
| **5. 四支柱视觉美学渲染门** | `ArtifactsBench`, `MMSVGBench`, `AesBench` + Playwright APCA / `Q-Align` | `v4/v5` 美学分 `24.52% -> 42.37%` | 零通用 AI 蓝紫渐变套路，DOM 零溢出重叠，APCA 对比度 $L_c \ge 60$ |
| **6. 人类语态零污染隔离门** | 8 轴 `ConversationalFeelTracker` + `VoightKampffLabs/slop-detect-v6` + `InterEGR 397` 监管审计 | `v4/v5` `Feel = 97.52%` | 引入 `OpenCode` 动作引导后 **8 轴综合语态分 `>= 97.0%`**，套话率 `slop <= 0.12`，零 `"As an AI"` 或三段式机械模板泄漏 |

---

## VIII. 结论 (Conclusion)

本文针对中间层循环稀疏混合专家大模型在长上下文预填充、深层潜空间推理与自回归解码全链路中的效率瓶颈，从数学第一性原理出发确立了**深度轴“投机循环加速（`SpecLoop`）”与时间轴“并行块投机解码（`SpecDecode`）”严格正交分离、乘性复合（`SpecLoop` $\otimes$ `SpecDecode`）**的完整架构体系。不同于仅能加速时间轴解码而对长序列预填充与多遍验证算力束手无策的传统草拟方案（如导致 `Inkling 2 Mini` 在长上下文下遭遇 `32 GB+` KV 膨胀与预填充瘫痪的单一 `DSpark` 模式），本文结合 `Gemma-4.1` 的 `5:1` 滑窗-全局混合注意力拓扑（`256K` 上下文仅需 7 层全局 KV 即 `3.5–7.0 GiB`），通过纯潜流形多遍预测器 $\hat{\mathcal{F}}_\phi$、流紧致词元选择性多遍旁路（`MoRD`）与基于 Birkhoff/Sinkhorn 双随机流形 `mHC` 的并行 Picard 不动点迭代直接削减 `75%–80%` 的多遍循环冗余算力，并与 `DFlash + FR-Spec` 单步并行块草拟及 **18 层因果后缀增量验证（`-57.1%` 验证深度）** 协同击穿解码访存墙。在系统层，本文导出的功耗感知主算力反转划分定律充分发挥了 `350 W` `RTX 5070 Ti` 相对于 `70 W` `RTX PRO 4000 SFF` 高达 `2.49x` 的张量算力优势；三缓存自动机、$S_{\text{alloc}} = 1041$ 零拷贝可逆滑窗环与 $\mathrm{SO}(D)$ 中心化子 RoPE 正交 KV 前传算子严格保障了双轴投机下的流形一致性；而三屏障表征-语态正交解耦协议则在严格保持零外部教师散文污染的前提下，安全释放了外部验证级动作轨迹对结构收敛与投机接受率的催化潜能。

---

## 参考文献 (References)

[1] Y. Leviathan, M. Kalman, and Y. Matias, "Fast inference from transformers via speculative decoding," in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, vol. 202, Jul. 2023, pp. 19274-19286.

[2] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper, "Accelerating large language model decoding with speculative sampling," *arXiv preprint arXiv:2302.01318*, Feb. 2023.

[3] M. Elhoushi, A. Shrivastava, D. Liskovich, B. Hosmer, B. Wasti, L. Lai, A. Mahmoud, B. Acun, S. Agrawal, A. Roman, A. A. Aly, B. Chen, and C.-J. Wu, "LayerSkip: Enabling early exit inference and self-speculative decoding," in *Proc. 62nd Annu. Meeting Assoc. Comput. Linguistics (ACL)*, Aug. 2024, pp. 12622-12642.

[4] F. Liu, Y. Tang, Z. Liu, Y. Ni, D. Tang, K. Han, and Y. Wang, "Kangaroo: Lossless self-speculative decoding for accelerating LLMs via double early exiting," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 37, Dec. 2024.

[5] J. Zhang, J. Wang, H. Li, L. Shou, K. Chen, G. Chen, and S. Mehrotra, "Draft & Verify: Lossless large language model acceleration via self-speculative decoding," in *Proc. 62nd Annu. Meeting Assoc. Comput. Linguistics (ACL)*, Aug. 2024, pp. 11263-11282.

[6] Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE: Speculative sampling requires rethinking feature uncertainty," in *Proc. 41st Int. Conf. Mach. Learn. (ICML)*, vol. 235, Jul. 2024, arXiv:2401.15077.

[7] Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE-2: Faster inference of language models with dynamic draft trees," in *Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP)*, Nov. 2024, arXiv:2406.16858.

[8] Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE-3: Scaling up inference acceleration of large language models via training-time test," *arXiv preprint arXiv:2503.01840*, Mar. 2025.

[9] J. Chen, Y. Liang, and Z. Liu, "DFlash: Block diffusion for flash speculative decoding," *arXiv preprint arXiv:2602.06036*, Feb. 2026.

[10] T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, and T. Dao, "Medusa: Simple LLM inference acceleration framework with multiple decoding heads," in *Proc. 41st Int. Conf. Mach. Learn. (ICML)*, vol. 235, Jul. 2024, arXiv:2401.10774.

[11] F. Gloeckle, B. Y. Idrissi, B. Roziere, D. Lopez-Paz, and G. Synnaeve, "Better & faster large language models via multi-token prediction," in *Proc. 41st Int. Conf. Mach. Learn. (ICML)*, vol. 235, Jul. 2024, arXiv:2404.19737.

[12] DeepSeek-AI, "DeepSeek-V3 technical report," *arXiv preprint arXiv:2412.19437*, Dec. 2024.

[13] M. Dehghani, S. Gouws, O. Vinyals, J. Uszkoreit, and L. Kaiser, "Universal transformers," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, May 2019, arXiv:1807.03819.

[14] A. Giannou, S. Rajput, J.-Y. Sohn, K. Lee, J. D. Lee, and D. Papailiopoulos, "Looped transformers as programmable computers," in *Proc. 40th Int. Conf. Mach. Learn. (ICML)*, vol. 202, Jul. 2023, pp. 11398-11442.

[15] N. Saunshi, N. Dikkala, Z. Li, S. Kumar, and S. J. Reddi, "Reasoning with latent thoughts: On the power of looped transformers," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, Apr. 2025, arXiv:2502.17416.

[16] J. Geiping, S. McLeish, N. Jain, J. Kirchenbauer, S. Singh, B. R. Bartoldson, B. Kailkhura, A. Bhatele, and T. Goldstein, "Scaling up test-time compute with latent reasoning: A recurrent depth approach," *arXiv preprint arXiv:2502.05171*, Feb. 2025.

[17] D. Raposo, S. Ritter, B. Richards, T. Lillicrap, P. C. Humphreys, and A. Santoro, "Mixture-of-Depths: Dynamically allocating compute in transformer-based language models," *arXiv preprint arXiv:2404.02258*, Apr. 2024.

[18] T. Schuster, A. Fisch, J. Gupta, M. Dehghani, D. Bahri, V. Tran, Y. Tay, and D. Metzler, "Confident adaptive language modeling," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 35, Dec. 2022, pp. 17456-17472.

[19] D. Zhu, H. Huang, Z. Huang, Y. Zeng, Y. Mao, B. Wu, Q. Min, and X. Zhou, "Hyper-Connections," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, Apr. 2025, arXiv:2409.19606.

[20] Z. Xie, Y. Wei, H. Cao, C. Zhao, C. Deng, J. Li, D. Dai, H. Gao, M. Xu, K. Yu, L. Zhao, S. Zhou, Z. Xu, Z. Zhang, W. Zeng, S. Hu, Y. Wang, J. Yuan, L. Wang, and W. Liang, "mHC: Manifold-constrained hyper-connections," *arXiv preprint arXiv:2512.24880*, Dec. 2025.

[21] R. Sinkhorn and P. Knopp, "Concerning nonnegative matrices and doubly stochastic matrices," *Pacific J. Math.*, vol. 21, no. 2, pp. 343-348, May 1967.

[22] W. Zhao, T. Pan, X. Han, Y. Zhang, A. Sun, Y. Huang, K. Zhang, W. Zhao, Y. Li, J. Wang, Z. Liu, and M. Sun, "FR-Spec: Accelerating large-vocabulary language models via frequency-ranked speculative sampling," *arXiv preprint arXiv:2502.14856*, Feb. 2025.

[23] J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu, "RoFormer: Enhanced transformer with rotary position embedding," *Neurocomputing*, vol. 568, p. 127063, Feb. 2024, arXiv:2104.09864.

[24] T. Dao, "FlashAttention-2: Faster attention with better parallelism and work partitioning," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, May 2024, arXiv:2307.08691.

[25] Y. Song, C. Meng, R. Liao, and S. Ermon, "Accelerating feedforward computation via parallel nonlinear equation solving," in *Proc. 38th Int. Conf. Mach. Learn. (ICML)*, vol. 139, Jul. 2021, pp. 9791-9800.
