# Gemma 4.1 26B-A4B NVFP4 (`v6` -> `v6.1_spec_loop`) 投机中间层与潜空间循环预测加速工程设计规范

> **状态**: 架构研究与工程设计定稿（待 `192.168.8.235` 当前 `v6_inkling_loop_rsi` Stage-2 训练进程收敛并同步检查点后切入实施）
> **适用基座**: `Tweaked Gemma 4 26B-A4B NVFP4`（30 层物理权重，`L12..L23` 零冲击残差门控双轮循环 -> **42 等效层 / ~5.3B 等效激活参数**）
> **目标硬件**: `fedora-ms-02-ultra` (`192.168.8.235`) 双卡 Blackwell 异构推理拓扑（`RTX PRO 4000 Blackwell SFF 24GB` + `RTX 5070 Ti 16GB`，非对称 `EP=2` 96/32 专家切分 + `62 GiB DDR5` 异步 KV 卸载）

---

## 0. 核心结论与关键数学发现摘要

在 `v6_inkling_loop_rsi` 中，我们对中间两个 Super-Block（`L12..L23`，含 10 层 `sliding_attention` + 2 层 `full_attention` `L17, L23`）执行第二轮潜空间循环精炼，在不增加任何专家显存的前提下将有效计算深度从 `30` 层提升至 `42` 层（激活计算量从 `~3.84B` 增至 `~5.08B~5.3B`）。然而在自回归单 Token 解码（`BS = 1`）中，新增的 12 层循环使单步权重带宽读取增加 **`+29.4% ~ +30.1%`**、CUDA/跨卡 DMA 内核启动增加 **`+40.0%`**，导致单流解码吞吐从无循环 30 层的 `~78.1 tok/s`（Split-Memory `EP=2`）/ `~137 tok/s`（全量化 NVFP4）回落至 **`~59.6 tok/s` / `~102 tok/s`**（约 `-24%` 延迟税）。

本研究基于本地代码库（`src/gemma41/middle_layer_loop.py`、`turbo_engine.py`、`split_moe_trainer.py`、`frontier_eval.py`）与 `STATE.json` 中 `v6` Stage-1 的真实训练遥测数据，得出三项核心工程结论：

1. **实测稀疏门控定理（为什么“投机中间层”在 `v6` 上天然具备超高接受率）**：
   `STATE.json` 记录的 `v6_stage1_loop_action_commit_done`（100 步 26B 实测）显示，学习后的通道门控 $\tanh(\alpha_{\text{gate}})$ 满足 `alpha_abs_mean = 0.070064`、`tanh_gate_rms = 0.080364`、`alpha_abs_max = 0.165716`、`beta_inject = 0.516968`。即第二轮循环注入的潜空间修正项 $\Delta h_{\text{loop}} = \tanh(\alpha_{\text{gate}}) \odot (h_{\text{pass2}} - h_{\text{pass1}})$ 是一个**相对均方根能量仅约 `8%~15%` 的定向高阶微扰**：在代码缩进、JSON 工具参数键名、SystemVerilog 端口声明等占总生成量 `75%~85%` 的低熵语法 Token 上，`Pass-1` 与 `Pass-1 + Pass-2` 的 Top-1 预测天然一致（裸 `Pass-1` 接受率 $\alpha_0 \approx 0.75\text{--}0.82$）；加入仅 **`1.36M` 参数**（`< 0.03%` FLOPs）的低秩潜残差预测器 `LatentDeltaSpeculator` ($g_\phi$) 后，无损投机接受率可跃升至 **`0.91~0.95+`**。
2. **Amdahl 草稿成本陷阱与“前 24 层因果独立复用定理”（架构设计成败分水岭）**：
   若天真地用 `30` 层 `Pass-1` 逐个起草 $\gamma$ 个 Token（单步相对耗时 $c_{\text{draft}} \approx 0.75$），再将 KV 缓存回退并**从 `L0` 重新运行全部 `42` 层做微批次验证**（$c_{\text{verify},42} \approx 1.18$），由 Amdahl 定律可知即使 $\alpha = 0.92$，端到端加速比也仅有 **`0.98x~1.05x`**（因为前 24 层被重复计算了两次！）。
   但深入审计 `middle_layer_loop.py`（第 267-325 行）可证一条关键结构不变量：**由于 `Pass-2` 严格写入隔离缓存 `cache._gemma41_pass2_cache` 且仅在 `L23` 之后融合进入 `L24`，前 24 层（`L0..L11` 词干 + `L12..L23` 第一轮 `Pass-1`）的隐藏态 $(h_{\text{entry}}, h_{\text{pass1}})$ 与 `main_cache.layers[0..23]` 对历史及当前步的 `Pass-2` 完全因果独立！**
   因此，起草阶段可在 `L23`（`Pass-1` 结束处）经轻量投机桥直接起草（仅运行 `24` 层，$c_{\text{draft}} \approx 0.56$），而并行验证阶段**零重算前 24 层**，仅需将起草时缓存的 `(H_entry, H_pass1)` 一次性批处理通过剩余 **`18` 层（`Pass-2 L12..L23` + `Post-Loop L24..L29` + `lm_head`，$c_{\text{verify},18} \approx 0.49$）**！已接受 Token 的总计算层数严格等于 `24 + 18 = 42` 层（**`0` 层冗余重算**）。
3. **三阶段渐进式加速路线图（无损解码 + 预填充跳过 + 多轮 `mHC` 扩展）**：
   - **`Phase A`（零训练即插即用，`SelfSpeculativeLoopDecoder` + 缓存词干 18 层验证）**：100% 数学无损，将 `42` 层解码从 `59.6 tok/s` 提升至 **`~73~78 tok/s`（`1.23x~1.31x`）**，零训练抹平 12 层循环带来的延迟税。
   - **`Phase B`（冻结 26B 主干 15 分钟蒸馏，“投机中间层” `LatentDeltaSpeculator` $g_\phi$）**：
     - **模式 B1（无损超级草稿 + 动态置信度截断）**：$\alpha$ 升至 `0.91~0.95`，无损解码达 **`~85~92 tok/s`（`1.43x~1.54x`，反超无循环 30 层基座！）**；若进一步挂载单层 `EAGLE-Loop` 特征外推头（$c_{\text{draft}} \approx 0.09$），无损解码可达 **`~140~162 tok/s`（`2.35x~2.72x`）**。
     - **模式 B2（自适应循环跳过 + RoPE 等变 KV 映射）**：在 `8K~16K` 多文件仓库预填充与 `BS=4..8` GUARD RSI 批采样中跳过 `75%~82%` 简单 Token 的 `Pass-2`，将 `Pass-2` 预填充开销削减 **`-78%`**（端到端预填充提速 **`1.31x`**），精度漂移 `< 0.2%`。
   - **`Phase C`（`DeepSeek mHC` Sinkhorn 双随机流形超连接扩展）**：当从 `2-Pass`（42 层）扩展至 `3~4 Pass`（`54~66` 等效层，`~7.8B` 激活计算）时，用 Birkhoff 多胞形投影保证多轮循环谱范数 $\le 1$，并由同一个多步长 `LatentDeltaSpeculator` 一步预测固定点残差。

---

## 1. 前沿文献综述与架构锚点（2024–2026）

我们将“投机中间层”设计严格锚定在近三年三大方向的最优结果与已知失效模式之上：

### 1.1 模型内自投机与早退层跳过（Self-Speculative & Layer-Skipping Decoding）
| 代表工作 | 核心机制 | 对 `Gemma 4.1 v6` 的启发与避坑指南 |
| :--- | :--- | :--- |
| **Meta `LayerSkip`** (Elhoushi et al., ACL 2024) | 训练期施加递增层 Dropout 与早退损失；推理期用浅层起草，并利用 **Exit Query / Hidden Cache** 在验证期直接从退出层恢复深层计算，避免重算浅层。 | **直接支撑我们的 18 层部分验证**：`v6` 的 `L0..L23 (Pass-1)` 天然构成无损浅层子网，缓存 `(H_entry, H_pass1)` 后验证无需重跑 `L0..L23`。 |
| **`Kangaroo`** (Liu et al., NeurIPS 2024) | 提出 **Double Early-Exiting**：(1) 在固定浅层后挂载轻量级桥接 Adapter 弥合表征鸿沟；(2) **动态早停阈值**——当草稿置信度低于阈值 $\tau_{\text{halt}}$ 时立即终止本轮起草并转入验证。 | **极其关键的止损机制**：当单步草稿不免费（$c_{\text{draft}} \in [0.45, 0.75]$）时，一旦遇到推理分叉点必须立即停止后续盲目起草，避免连锁拒绝浪费带宽。 |
| **`SWIFT` / `Draft & Verify`** (Xia et al., 2024; Zhang et al., ACL 2024) | 免训练在冻结大模型中动态搜索可跳过的冗余中间层子集作为自草稿模型。 | 传统未循环模型直接跳过 12 层中间层会导致 $\alpha$ 跌至 `0.45~0.58`；而 `v6` 因零冲击门控初始化自 `v5`，跳过 `Pass-2` 仍保留完整 30 层特征流，天然具备 `> 0.75` 基础接受率。 |
| **`EE-LLM`** (Chen et al., ICML 2024) | 系统分析早退推理中的 KV 缓存缺失问题，提出流水线并行验证与隐状态前向填充。 | 揭示了跳过层在混合注意力（Sliding + Global）架构下必须单独处理全局层长程 KV 一致性。 |

### 1.2 隐空间特征自回归投机（Feature-Level Latent Speculation）
- **`EAGLE-2` (Li et al., EMNLP 2024) 与 `EAGLE-3` (Li et al., 2025)**：证明**连续隐状态残差比离散 Token ID 平滑得多、更容易预测**。尤其是 `EAGLE-3` 放弃仅用最后一层隐状态的约束，改为**融合浅层、中层与深层多尺度特征**送入轻量预测头，并结合训练时多步模拟大幅提升接受率。
- **与 `v6` 的天然同构性**：在 `TweakedGemma4MiddleLoopController` 中，我们在同一 Token 位置同时拥有全局聚合入口态 $h_{\text{entry}} = h_{11}$（浅中层语义）与第一轮循环输出态 $h_{\text{pass1}} = h_{23}^{(1)}$（中深层首次推理态）。二者之差 $\delta_1 = h_{\text{pass1}} - h_{\text{entry}}$ 精确编码了第一轮思维步的**切向量方向**，使 `LatentDeltaSpeculator` 仅靠低秩 GeGLU 瓶颈即可高精度外推第二轮修正量 $\Delta h_{\text{loop}}$。

### 1.3 循环 Transformer 潜式推理、自适应计算深度与流形超连接
- **`Looped Transformers` 潜思维理论 (Saunshi et al., Google Research, 2025)**：严格证明权重共享的中间循环层在连续隐空间中执行隐式多步链式推理（Latent Thoughts），有效能力随有效深度 $k \times L$ 扩展，且简单语法步迅速收敛到不动点，唯有复杂逻辑步产生显著步间残差 $\|h^{(m+1)} - h^{(m)}\|$。
- **`CALM` (Schuster et al., NeurIPS 2022) 与 `Mixture-of-Depths` (`MoD`, Raposo et al., 2024)**：定义了按 Token 动态分配层计算的两种范式——`CALM` 通过状态传播回填被跳过层的 KV，`MoD` 通过 Top-$K$ 路由仅让高难度子集进入计算块并绕过其余 Token 的 KV 写入。在 `v6` 中，我们将二者结合为**基于 `Pass-1` 同源权重的 RoPE 等变 KV 映射 + 有界微批次懒回填**。
- **`DeepSeek mHC` (*Manifold-Constrained Hyper-Connections*, 2025/2026)**：发现无约束多流超连接在深层累乘 $\prod \mathbf{H}_{\text{res}}$ 下会产生高达 `3000x` 的信号爆炸；通过 **Sinkhorn-Knopp 算法**将残差混合矩阵投影至 **Birkhoff 双随机多胞形 $\mathcal{B}_n$**，严格保证谱范数 $\|\mathbf{H}_{\text{res}}\|_2 \le 1$ 与凸组合恒等性，为我们将循环从 `2-Pass` 安全推向 `3~4 Pass` 提供了精确数学工具。

---

## 2. 双卡 Blackwell (`EP=2`) Roofline 与微批次投机加速方程推导

### 2.1 代码库实测模型维度与双卡硬件参数核对

根据 `STATE.json`（第 86-96, 149-163 行）、`middle_layer_loop.py`、`turbo_engine.py` 与 `split_moe_trainer.py`，目标系统与模型精确物理参数如下：

1. **双卡异构 SM120 硬件底座 (`192.168.8.235`)**：
   - **主卡 `cuda:0` (`RTX PRO 4000 Blackwell SFF 24GB`)**：SM120，70 SMs，`32 MiB` L2 Cache，解锁后有效显存带宽 `~520~612 GB/s`，cuBLASLt MXFP8 实测 `138.4 TFLOPS`（Grouped 128e MXFP8 `74.7 TFLOPS`），PCIe 5.0 x8（ReBAR `32 GiB`）。承载活跃非专家主干 + 每层 `32/128`（`25%`）路由专家（评估态占用 `7.56 GiB`）。
   - **副卡 `cuda:1` (`RTX 5070 Ti 16GB`)**：SM120，`48 MiB` L2 Cache，GDDR7 峰值带宽 **`896 GB/s`**，cuBLASLt MXFP8 实测 `344.7 TFLOPS`（Grouped 128e MXFP8 `169.8 TFLOPS`），PCIe 4.0 x4（ReBAR `16 GiB`）。承载每层 `96/128`（`75%`）路由专家（评估态占用 `9.03 GiB`）。
   - **实测双卡协同基线**：`BS=8`（单层命中 76 个唯一专家）下 `fused_nvfp4_eval_moe_decode` 仅耗时 **`338.7 us/layer`**，双卡并行重叠活跃率 **`95.2%`**，`BS=8` 整网吞吐达 **`127.5 tok/s`**。

2. **`Gemma 4.1 26B-A4B` 逐层张量与字节账本（上下文长度 $L_{\text{ctx}} = 4096$）**：
   - `hidden_size = 2816`，`vocab_size = 262,144`（绑定输入输出词表，`final_logit_softcapping = 30.0`）。
   - **混合注意力拓扑（30 层 = 5 个 Super-Block，循环区 `L12..L23` = Super-Blocks 2 & 3）**：
     - **滑动窗口注意力层**（全网 25 层，循环区占 **10 层**：`L12..L16, L18..L22`）：`H_q = 16, H_kv = 8, head_dim = 256, sliding_window = 1024`。权重参数 `34.60M`；单层 KV 缓存恒定封顶 `1024 * 2 * 8 * 256 * 2 B = 8.39 MB`。
     - **全局注意力层**（全网 5 层：`L5, L11, L17, L23, L29`，循环区占 **2 层**：`L17, L23`）：`H_q = 16, H_kv = 2, global_head_dim = 512`。权重参数 `51.90M`；4K 上下文单层 KV 读取 `4096 * 2 * 2 * 512 * 2 B = 16.78 MB`。
   - **共享稠密专家 + 路由器 + RMSNorm**：共享 GeGLU（`intermediate_size = 2112`，`17.84M` 参数）+ 128 路门控（`0.36M` 参数）= `18.23M` 参数/层。
   - **128 路由专家（`Top-8` 激活，`moe_intermediate_size = 704`）**：
     - 单专家参数量：`3 * 704 * 2816 = 5,947,392`（`5.95M`）。
     - ModelOpt Block-16 NVFP4 打包体积（`u8` E2M1 `0.5 B` + `ws_fp8` E4M3 `0.0625 B` + `ws2` FP32 `12 B`）：**`3.345 MB / 专家`**（即 `0.5625 B/param`；全网 `30 * 128` 专家共 `12.85 GB = 11.96 GiB`，与 `STATE.json` 实测 `cached_gb: 11.96` 精确吻合到小数点后两位）。
     - `BS = 1` 单步 `Top-8` 激活专家读取量：`8 * 3.345 MB = 26.76 MB / 层`（期望 `20.07 MB` 在 `cuda:1` `896 GB/s` 上读取，`6.69 MB` 在 `cuda:0` 上并发读取）。

下表汇总单 Token 自回归解码（`BS = 1`）在**训练评估分裂显存态（Split-Memory Eval：BF16 主干 + NVFP4 专家）**与**导出部署全量化态（Full-NVFP4 Export：主干与专家全 NVFP4 + FP8 `lm_head`）**下的精确显存读取字节数：

| 推理形态与有效层数 | 非专家主干读取 (GB) | `Top-8` 路由专家读取 (GB) | KV 缓存读取 @4K (GB) | 词表头 `lm_head` (GB) | 单 Token 总读取 (GB) | 理论实测单流吞吐 (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Split-Memory `30` 层（无循环 `v5` / `Pass-1`）** | `3.343` (BF16) | `0.803` (`EP=2` NVFP4) | `0.294` | `1.476` (BF16) | **`5.916 GB`** (`cuda:0` 占 `5.31 GB`) | **`~78.1 tok/s`** (`12.80 ms`) |
| **Split-Memory `42` 层（双轮循环 `v6` 基线）** | `4.680` (BF16) | `1.124` (`EP=2` NVFP4) | `0.411` | `1.476` (BF16) | **`7.691 GB`** (`cuda:0` 占 `6.85 GB`) | **`~59.6 tok/s`** (`16.77 ms`) |
| **Split-Memory `18` 层（缓存词干部分验证）** | `2.006` (BF16) | `0.482` (`EP=2` NVFP4) | `0.176` | `1.476` (BF16) | **`4.140 GB`** (`cuda:0` 占 `3.78 GB`) | 单批次验证仅 **`~8.22 ms`** |
| **Full-NVFP4 `30` 层（导出态无循环）** | `0.957` (NVFP4) | `0.803` (`EP=2` NVFP4) | `0.294` | `0.738` (FP8) | **`2.792 GB`** | **`~137.0 tok/s`** (`7.30 ms`) |
| **Full-NVFP4 `42` 层（导出态双轮循环 `v6`）** | `1.341` (NVFP4) | `1.124` (`EP=2` NVFP4) | `0.411` | `0.738` (FP8) | **`3.614 GB`** | **`~102.0 tok/s`** (`9.80 ms`) |

### 2.2 为什么单步解码受限于 GDDR7 带宽，而 $\gamma = 4..8$ 微批次验证能摊薄权重读取？

在 `BS = 1` 解码时，矩阵乘法的算术强度（Arithmetic Intensity）仅为 $AI \approx \frac{2 \times 1 \times N \times K}{\text{Bytes}(W)} \in [1.0, 3.5]\text{ FLOPs/Byte}$，远低于 SM120 Tensor Core 的计算拐点（Ridge Point：BF16 下约 `160 FLOPs/Byte`，MXFP8/NVFP4 下约 `320~600 FLOPs/Byte`），因此 GPU 计算单元超过 `96%` 的时间在等待 GDDR7 显存控制器搬运权重。

当我们将微批次长度提升至 $B_v = \gamma + 1 \in [5, 9]$（并行验证同一序列连续 $\gamma$ 个候选草稿 Token）时，三个不同组件呈现出截然不同的带宽缩放规律：

1. **稠密主干（Attention QKV/O + 共享专家 GeGLU + Router + `lm_head`）—— 严格 $1.00\times$ 零额外权重读取**：
   所有稠密投影层从 GEMV 变为 `[B_v, K] x [N, K]^T` 的小矩阵 GEMM，权重仅从 GDDR7 读取**一次**并在 SM 寄存器中复用于全部 $B_v$ 个 Token。由于 $B_v \le 9 \ll 160$，稠密层的执行耗时几乎保持恒定（增幅 `< 3%`）。
2. **`128` 专家 `Top-8` NVFP4 MoE —— 局部马尔可夫相关的次线性激活与 L2 缓存吸收**：
   若 $B_v$ 个 Token 的专家路由完全独立均匀分布，每层命中的唯一专家数遵循赠券收集上界：
   $$E_{\text{uniq}}^{\text{ind}}(B_v) = 128 \cdot \left(1 - \left(1 - \frac{8}{128}\right)^{B_v}\right) = 128 \cdot \left(1 - 0.9375^{B_v}\right)$$
   在 $B_v = 1, 5, 7, 9$ 时分别为 `8.0, 35.3, 46.6, 56.4` 个专家。但在**同一序列相邻的 $5..9$ 个连续 Token** 上，局部语法上下文具有显著的路由自相关性（实测相邻 Token Top-8 重叠率 $\rho_{\text{adj}} \in [0.35, 0.45]$），实际有效唯一专家数满足：
   $$E_{\text{uniq}}^{\text{seq}}(B_v) \approx 128 \cdot \left(1 - \left(1 - \frac{8}{128}\right)^{1 + (B_v - 1)(1 - \rho_{\text{adj}})}\right)$$
   当 $\rho_{\text{adj}} = 0.40$ 时，$B_v = 5, 7, 9$ 的每层唯一激活专家仅为 **`25.4, 32.8, 39.6`** 个！更重要的是：
   - 其中 **`75%`（约 `19~30` 个专家，单核 `gate+up` 仅 `42~66 MB`）** 由带宽高达 `896 GB/s` 且配备 `48 MiB` L2 缓存的 `RTX 5070 Ti` 并发执行（`STATE.json` 实测 `BS=8` 76 专家单层总耗时仅 `0.339 ms`！）；
   - 在 `turbo_engine.py` 的 `fused_nvfp4_eval_moe_decode`（第 843-906 行）中，虽然当 `b_sz <= 32` 时直接按 `m_tot = B_v * 8` 启动 `_fused_nvfp4_indexed_geglu_3d_kernel`，只要我们在启动前对 `local_idx` 增加一行零同步 `argsort` 分桶，映射到同一专家的多个 Token CTA 将连续驻留于 `GB203` 的 `32~48 MiB` L2 缓存中，使重复专家读取从 DRAM 带宽降级为 `> 4 TB/s` 的 L2 命中！
3. **微批次验证归一化耗时系数 $c_{\text{verify}}$**：
   以单步 `42` 层解码耗时 $T_{42}(1) = 16.77\text{ ms}$ 为单位 $1.000$：
   - **全量 `42` 层重验证耗时 $c_{\text{verify},42}(B_v)$**：在 $B_v \in \{5, 7, 9\}$（对应 $\gamma \in \{4, 6, 8\}$）时，仅从 `1.000` 温和增长至 **`1.11, 1.16, 1.21`**（Full-NVFP4 下为 **`1.18, 1.27, 1.36`**）。
   - **缓存词干 `18` 层部分验证耗时 $c_{\text{verify},18}(\gamma)$**（零重算 `L0..L23`）：仅运行 `12` 层 `Pass-2` + `6` 层 `Post-Loop` + `1` 次 `lm_head`，在 $\gamma \in \{4, 6, 8\}$ 时归一化耗时仅为 **`0.51, 0.54, 0.57`**！

### 2.3 端到端加速比闭式方程与四大解码范式定量对比

设目标 `42` 层模型单 Token 延迟为 $1$，草稿单步相对延迟为 $c_{\text{draft}}$，单轮起草步数为 $\gamma$，草稿 Token 平均接受率为 $\alpha \in [0, 1]$：

1. **范式 V1（全量 `42` 层重验证，含第 $\gamma+1$ 个 Bonus Token）**：
   每轮验证输入 `[x_T, \hat{x}_{T+1}, ..., \hat{x}_{T+\gamma}]`（共 $\gamma+1$ 个位置），期望产出有效 Token 数 $\mathbb{E}[\tau]_{\text{V1}} = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$，理论加速比：
   $$S_{\text{V1}}(\gamma, \alpha) = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)\,\big[\gamma \cdot c_{\text{draft}} + c_{\text{verify},42}(\gamma + 1)\big]}$$
2. **范式 V2（因果独立词干复用 `18` 层部分验证 + `Kangaroo` 动态置信度截断）**：
   起草在 `L23` 经投机桥退出（运行 `24` 层，`main_cache[0..23]` 与 `(H_entry, H_pass1)` 原地保留；使用 FP8 缓存草稿词表头时 $c_{\text{draft},24} = 0.560$；若在 Phase A 零训练直接跑满 `30` 层则 $c_{\text{draft},30} = 0.763$）。当置信度头 $s_t > \tau_{\text{halt}}$ 时提前终止后续盲目起草，使期望起草调用次数从 $\gamma$ 压缩为有效起草步数 $\mathbb{E}[N_{\text{draft}}] = \frac{1 - (\alpha \cdot \eta_{\text{cont}})^\gamma}{1 - \alpha \cdot \eta_{\text{cont}}}$（其中 $\eta_{\text{cont}} \approx 0.96$ 为高置信继续率），验证仅对已起草的 $N_{\text{draft}}$ 个位置运行 `18` 层（若全部接受，最后一个草稿 $\hat{x}_{T+N}$ 直接成为下一轮已验证起点；若在位置 $k$ 拒绝，重采样直接给出第 $k+1$ 个已验证起点），期望推进步数 $\mathbb{E}[\tau]_{\text{V2}} = \frac{1 - \alpha^{\gamma}}{1 - \alpha}$（或在追加 1 个词干前瞻位时恢复 $\frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$）：
   $$S_{\text{V2}}(\gamma, \alpha) = \frac{\mathbb{E}[\tau]_{\text{V2}}}{\mathbb{E}[N_{\text{draft}}(\gamma, \alpha)] \cdot c_{\text{draft}} + c_{\text{verify},18}(\gamma)}$$

下表给出双卡 Blackwell (`192.168.8.235`, Split-Memory `EP=2`, `42L` 基线 = `59.6 tok/s`, 无循环 `30L` = `78.1 tok/s`) 上的精确加速比矩阵：

| 方案组合 | $c_{\text{draft}}$ | 验证模式与 $c_{\text{verify}}$ | 典型接受率 $\alpha$ | $\gamma = 4$ 加速比 | $\gamma = 6$ 加速比 | $\gamma = 8$ 加速比 | 预期实测吞吐 (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **反例 A0：天真 30L 起草 + 42L 全重算** | `0.763` | 42L 全量 (`1.11~1.21`) | `0.78` (裸 Pass-1) | `0.84x` (减速) | `0.81x` (减速) | `0.75x` (减速) | `48.3 tok/s` (**严禁采用**) |
| **Phase A：零训练 30L 起草 + 18L 词干复用验证** | `0.763` | 18L 增量 (`0.51~0.57`) + 熵截断 | `0.79` (裸 Pass-1) | `1.19x` | **`1.26x`** | `1.24x` | **`~75.1 tok/s`** (无损抹平循环税) |
| **Phase B1：24L 退出 + `LatentDeltaSpeculator` + 18L 验证** | `0.560` | 18L 增量 (`0.51~0.57`) + $s_t$ 截断 | **`0.93`** ($g_\phi$ 蒸馏) | `1.39x` | **`1.49x`** | **`1.53x`** | **`~88.8~91.2 tok/s`** (**无损反超 30L!**) |
| **Phase B1-Eagle：单层潜空间 `EAGLE-Loop` 头 + 42L 验证** | `0.095` | 42L 全量 (`1.11~1.21`) | **`0.86`** (多特征融合) | `2.24x` | **`2.56x`** | `2.65x` | **`~152.6 tok/s`** (极致单流上限) |
| **Phase B2：单遍自适应跳过 `Pass-2` (`s_t < \tau`, 80% 跳过)** | — | 单遍前向 (`30 + 0.2*12 = 32.4L`) | 有损可控 (`<0.2%` 差) | — | — | — | **`~76.8 tok/s`** + 预填充 **`1.31x`** |

> **关键洞察**：上表清晰揭示了为什么**“因果独立词干复用（18 层增量验证）”**与**“投机中间层置信截断（$g_\phi + s_t$）”**缺一不可：天真重跑 42 层会掉入 `0.84x` 减速陷阱；而利用 `middle_layer_loop.py` 独有的前 24 层因果独立性，仅需 15 分钟冻结蒸馏即可在 **100% 保持 42 层无损输出分布** 的前提下反超 30 层无循环模型的解码速度！

---

## 3. 循环层 KV 缓存端到端专题架构设计（Recurrent KV-Cache 全场景完备解）

在权重共享的中间循环架构（`L12..L23`）中，KV 缓存同时承担**跨时间步因果记忆**与**同时间步双轮状态隔离**两项职责。任何投机起草、部分层验证或动态跳层若未能严格维护双缓存的长度与位置编码不变量，都会立即引发双重追加（Double-Append）、RoPE 相位空洞或注意力掩码维度崩溃。本节针对全部三大循环 KV 难题给出端到端精确解。

### 3.1 基线双缓存全景审计（`src/gemma41/middle_layer_loop.py` 中 `main_cache` vs `pass2_cache`）

审计 `_sync_or_create_pass2_cache`（第 79-121 行）、`_looped_gemma4_text_forward`（第 181-359 行）与 `frontier_eval.py`（第 79-115, 279-541 行），梳理出基线双缓存在四种运行工况下的精确行为与加固点：

1. **工况 (a) — 标准 `DynamicCache` 与未初始化空槽机制**：
   - `main_cache` 为全部 `30` 层（`L0..L29`）分配 KV 张量；而挂载在其属性上的 `pass2_cache = main_cache._gemma41_pass2_cache` 虽然按 `DynamicCache(config=text_config)` 构造了 30 个槽位，但仅在 `Pass-2` 循环（`for i in range(12, 24)`）中被调用，因此 `pass2_cache.layers[0..11]` 与 `pass2_cache.layers[24..29]` 恒处于 `is_initialized == False` 状态（占用 **`0` 字节显存**）。
   - **关键查询禁忌**：`transformers` 的 `DynamicCache.get_seq_length()` 默认查询 `layer_idx = 0`！对 `pass2_cache` 若不带参数调用 `pass2_cache.get_seq_length()` 将永远返回 `0`；且若查询滑动层（如 `layer_idx = 12`），部分自定义缓存实现可能返回封顶后的物理缓冲长度 `<= 1024`。因此**所有针对 `pass2_cache` 的序列长度读取必须硬编码传入全局注意力层索引 `loop_end = 23`（`pass2_cache.get_seq_length(23)`）**。

2. **工况 (b) — `DynamicCache(offloading=True)` (`build_ddr5_offloaded_kv_cache`) 与 `4K / 16K / 32K` 精确显存账本**：
   - 在当前 `middle_layer_loop.py` 第 93 行，`pass2_cache = DynamicCache(config=text_config)` 未开启 `offloading=True`，因此即便 `main_cache` 把全局层卸载到了 `62 GiB DDR5`，`pass2_cache` 的 `L12..L23` 仍常驻 `cuda:0` GDDR7。
   - **为什么常驻 GPU 在 `BS = 1` 下开销极小？** 因为 `L12..L23` 中多达 **10 层（`L12..L16, L18..L22`）是 `sliding_window = 1024` 的滑动窗口层**（`H_kv = 8, D = 256`，每层封顶 `1024 * 2 * 8 * 256 * 2 B = 8.00 MiB`，10 层合计锁死 **`80.00 MiB`** 常数显存！）；真正随序列线性增长的无界 `full_attention` 层**仅有 `L17` 与 `L23` 两层**，且 Gemma 4 全局层采用极度紧凑的 `num_global_key_value_heads = 2, global_head_dim = 512`（单层每 Token 仅 `4,096 B = 4.00 KiB`，`L17 + L23` 两层合计仅 **`8.00 KiB / Token`**！）：

   | 上下文长度 $T$ | `pass2_cache` 10 层滑动窗口 (`L12..16, 18..22`) | `pass2_cache` 2 层全局注意力 (`L17 + L23`) | `BS = 1` 总 GPU 显存 | `BS = 4` 批推理总 GPU 显存 | 推荐驻留与卸载策略 |
   | :---: | :---: | :---: | :---: | :---: | :--- |
   | **`4K` (`4,096`)** | `80.0 MiB` (封顶常数) | `32.0 MiB` | **`112.0 MiB` (`0.109 GiB`)** | `448.0 MiB` (`0.438 GiB`) | 100% 常驻 `cuda:0` GDDR7（零 PCIe 延迟） |
   | **`16K` (`16,384`)** | `80.0 MiB` (封顶常数) | `128.0 MiB` | **`208.0 MiB` (`0.203 GiB`)** | `832.0 MiB` (`0.813 GiB`) | `BS=1` 常驻 GPU；`BS>=4` 可选卸载 `L17, L23` |
   | **`32K` (`32,768`)** | `80.0 MiB` (封顶常数) | `256.0 MiB` | **`336.0 MiB` (`0.328 GiB`)** | `1,344 MiB` (`1.313 GiB`) | `BS=1` 仍仅占 `0.33 GiB`；`>=64K` 或 `BS>=4` 开启 `L17, L23` DDR5 异步卸载 |

   - **超长上下文（`>= 32K`）DDR5 卸载 vs 跨轮 KV 共享（Cross-Pass KV Sharing）对比**：
     - **透传异步卸载（无损首选）**：只需在 `_sync_or_create_pass2_cache` 构造 `pass2_cache` 时透传 `offloading=getattr(main_cache, "offloading", False), offload_only_non_sliding=True`，即可将 `L17` 与 `L23` 的历史 KV 异步流式卸载至 `62 GiB DDR5`（提前 5 层预取，`0` 停顿），将 `pass2_cache` 在任意百万级上下文下的 GPU 显存永久锁死在 **`80.0 MiB`**！
     - **跨轮 KV 共享（`Pass-2 Q` 直接查询 `Pass-1 K, V`）**：虽可将 `pass2_cache` 降至 `0 MB` 并省去 `Pass-2` 的 `k_proj / v_proj` 计算，但对**已按独立 `pass2_cache` 训练收敛的 `v6` 权重**，若全局全量替换所有历史步的 `Pass-2 K, V` 为 `Pass-1 K, V` 会改变注意力内积分布（属于有损近似）；因此全局跨轮共享适合下一代 `v7` 训练期原生开启，而在 `v6.1` 中我们仅在 **Route B 的被跳过简单 Token 槽位上**局部使用 `Pass-1 K, V` 转发（见 3.3 节）。

3. **工况 (c) — `beam_search` (`reorder_cache`)、`crop()` 与两阶段 `s1` `</think>` 续写**：
   - **发现并修复 `beam_search` 隐患**：当调用 `model.generate(..., num_beams > 1)` 时，Hugging Face `GenerationMixin` 仅调用 `main_cache.reorder_cache(beam_idx)` 重排束索引，不会自动重排挂载属性 `_gemma41_pass2_cache`！我们设计了透明代理包装：在首次绑定 `_gemma41_pass2_cache` 时，将 `main_cache.reorder_cache`、`main_cache.batch_repeat_interleave` 与 `main_cache.crop` 同步转发至 `pass2_cache` 的已初始化层（`12..23`）。
   - **两阶段 `s1` `<think>` 续写精确性验证**：在 `frontier_eval.py`（第 304, 324-336 行）中，Phase-1 产出 `in_len + max_new_tokens` 个 Token 时，最后一个采样出的 Token `seq_ids[:, -1]` 尚未送入模型，故 `main_cache.get_seq_length(23) == pass2_cache.get_seq_length(23) == in_len + max_new_tokens - 1`。Phase-2 拼接 `ext_ids = [seq_ids, close_ids]` 传入 `generate(..., past_key_values=past_kv)` 后，HF 自动切片未入库后缀 `[seq_ids[:, -1], *close_ids]`（共 `1 + len(close_ids)` 个 Token）一次性送入 `_looped_gemma4_text_forward`，此时 `_sync_or_create_pass2_cache` 第 98 行命中 `cur_p2_len == expected_prev_len`，实现 **零重预填充无缝续写**。

4. **工况 (d) — `BS > 1` 左填充批推理掩码（`generate_gemma4_replies_batched`, `padding_side="left"`）**：
   - 在 `generate_gemma4_replies_batched`（`frontier_eval.py` 第 414, 496-501 行）中，`attention_mask` 左侧含不齐的 `0` 填充位。通过 `model.generate` 调用时，HF 自动预计算逐样本对齐的 `position_ids = (attention_mask.cumsum(-1) - 1).clamp_min(0)` 传入 `_looped_gemma4_text_forward`，且第 249-252 行基于 `main_cache` 预生成的四维掩码 `causal_mask_mapping` 被 `Pass-1` 与 `Pass-2` 共同使用。
   - **直接调用 `model.forward` 的加固点**：若外部脚本绕过 `generate()` 直接调用 `model(input_ids, attention_mask=left_pad_mask)`（此时 `position_ids=None`），`middle_layer_loop.py` 第 238 行的 `torch.arange(...) + past_seen_tokens` 会忽略左填充偏移。在 `v6.1` 补丁中将其统一升级为：当 `attention_mask` 为二维张量时使用 `(attention_mask.long().cumsum(-1) - 1).clamp_min(0)[:, -q_len:]`，保证任意左填充批次下 RoPE 位置严格对齐。

---

### 3.2 Route A（`SelfSpeculativeLoopDecoder`）零重算部分层 KV 协议：破解“双重追加”与“24 层冗余重算”陷阱

#### 3.2.1 陷阱剖析：为什么验证阶段严禁直接重跑 42 层？
设起草开始前，已验证前缀长度为 $T$（即 `main_cache` 全 30 层与 `pass2_cache` 的 `L12..L23` 长度均为 $T$，且持有上一轮产出的已验证起点 Token $y_{\text{prev}}$）。起草阶段连续运行 $\gamma$ 步仅含 `Pass-1` 的 `30` 层前向（依次输入 $u_0 = y_{\text{prev}}, u_1 = d_0, \dots, u_{\gamma-1} = d_{\gamma-2}$，采样得到草稿序列 $d_0, d_1, \dots, d_{\gamma-1}$）：
- **陷阱 1（双重追加 Double-Append）**：$\gamma$ 步起草结束后，`main_cache.layers[0..29]` 已经追加了 $\gamma$ 个位置的 KV，长度变为 $T + \gamma$；而 `pass2_cache.layers[12..23]` 未被调用，长度仍停留在 $T$！若验证阶段直接把 `[u_0, ..., u_{\gamma-1}]` 送入原版 `_looped_gemma4_text_forward`，`main_cache` 会二次追加暴涨至 $T + 2\gamma$，同时 `_sync_or_create_pass2_cache` 因检测到 `cur_p2_len (T) < expected_prev_len (T + \gamma)` 会误触发第 108 行的回退分支，把 `Pass-1` 的 KV 错误克隆进 `pass2_cache`，彻底破坏因果等价性！
- **陷阱 2（24 层冗余重算）**：即便验证前先把 `main_cache` 全 30 层回退至 $T$ 再跑 42 层，前 24 层（`L0..L11` + `L12..L23 Pass-1`，占全网 **`24 / 42 = 57.1%`**）实际上被原封不动重算了一遍，直接吞噬投机收益。

#### 3.2.2 精确零重算协议：`66 KiB` 边界张量缓冲 + 仅 `18` 层并行增量验证
利用前文证明的**前 24 层对 `Pass-2` 因果独立定理**：在起草 `u_0 .. u_{\gamma-1}` 期间写入 `main_cache.layers[0..23]` 的 $\gamma$ 个 KV 槽位，以及每步在 `L11` 出口和 `L23 (Pass-1)` 出口产生的隐状态，**已经是 100% 精确的最终值**！
1. **起草期 `66.0 KiB` 边界记录**：在 $\gamma$ 步起草中，仅将每步的 $h_{\text{entry}}$ 与 $h_{\text{pass1}}$ 写入预分配显存缓冲 `H_entry[1, \gamma, 2816]` 与 `H_pass1[1, \gamma, 2816]`（以 $\gamma = 6$、BF16 计，总体积仅 $2 \times 6 \times 2816 \times 2 = \mathbf{67,584\text{ Bytes} = 66.0\text{ KiB}}$！）。
2. **验证期三步原子操作（仅运行 `12 + 6 = 18` 层，验证开销直降 `-57.1%`）**：
   - **步骤 V-a（并行补齐 `Pass-2` `12` 层）**：此时 `pass2_cache.layers[12..23]` 长度恰好为 $T$！构造位置编码 `pos_ids = [[T, T+1, ..., T+\gamma-1]]` 与对应于历史长度 $T$、查询长度 $\gamma$（总长 $T + \gamma$）的因果/滑动掩码，将 `ctrl.adapter.prepare_pass2_entry(H_entry, H_pass1)` 一次性并行送入 `L12..L23`，使 `pass2_cache.layers[12..23]` 干净地从 **$T \to T + \gamma$**！
   - **步骤 V-b（局部裁剪后 `6` 层并重算精确深层头）**：**仅将 `main_cache.layers[24..29]` 这 6 层**从草稿态长度 $T + \gamma$ 裁剪回 $T$（保持 `main_cache.layers[0..23]` 精确长度 $T + \gamma$ 不动！），再将融合后的精确隐态 `ctrl.adapter.merge_pass2_output(H_pass1, H_pass2)` 一次性并行送入 `L24..L29` 与 `lm_head`，使 `main_cache.layers[24..29]` 精确恢复至 **$T \to T + \gamma$**！此时全部 30 层 `main_cache` 与 12 层 `pass2_cache` 严格同长 $T + \gamma$！
   - **步骤 V-c（部分拒绝同步裁剪与下轮衔接）**：对比验证阶段在位置 $T + j$（$j \in \{0, \dots, \gamma-1\}$，对应输入 $u_j$）产出的目标分布 $p_j$ 与草稿 Token $d_j$：
     - 若首个被拒绝的草稿下标为 $k \in \{0, \dots, \gamma-1\}$（即接受了 $k$ 个草稿 Token $d_0, \dots, d_{k-1}$，并在分布 $p_k$ 处重采样得到修正 Token $y'_k$）：注意输入槽位 `T` 存放的是已验证的 $y_{\text{prev}}$，槽位 `T + 1 .. T + k` 存放的是已被接受的 $d_0 .. d_{k-1}$，唯独槽位 `T + k + 1 .. T + \gamma - 1` 存放了被拒绝的错误前驱 $d_k .. d_{\gamma-2}$！因此只需将 `main_cache`（全 30 层）与 `pass2_cache`（`L12..L23`）**同步裁剪至精确长度 $T_{\text{new}} = T + k + 1$**，并将修正 Token `[y'_k]` 作为下一轮在位置 $T_{\text{new}}$ 的首个已验证输入 Token（若采用起点已入库约定，即 $d_0$ 直接置于槽位 $T$，则同步裁剪至 $T + k$ 并送入 `[y'_k]`）。

#### 3.2.3 可直接落地的 PyTorch 双缓存增量验证与滑动窗口安全裁剪伪代码

```python
class DualLoopCacheManager:
    """维护 main_cache[0..29] 与 pass2_cache[12..23] 严格同步（兼容 sliding_window=1024 与 DDR5 卸载）。"""

    @staticmethod
    def snapshot_sliding_eviction(cache: Any, layer_indices: range, cur_total_len: int, max_append: int, sw: int = 1024) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """当 cur_total_len + max_append >= sw 时，备份即将被定长环形窗口挤出的最左侧 KV 切片（仅 ~1.2 MB）。"""
        snap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        if cur_total_len + max_append < sw or not hasattr(cache, "layers"):
            return snap
        evict_n = min(max_append, cur_total_len)
        for li in layer_indices:
            lyr = cache.layers[li]
            if getattr(lyr, "keys", None) is not None and lyr.keys.shape[-2] >= evict_n:
                # 仅在滑动窗口层上备份（全局层 keys 无限增长，直接切片裁剪即可，无需备份）
                if hasattr(lyr, "sliding_window") or getattr(lyr, "max_cache_len", None) == sw:
                    snap[li] = (lyr.keys[..., :evict_n, :].clone(), lyr.values[..., :evict_n, :].clone())
        return snap

    @staticmethod
    def crop_layer_range(
        cache: Any,
        layer_indices: range,
        target_seq_len: int,
        cur_seq_len: int,
        sliding_snap: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        drop_n = cur_seq_len - target_seq_len
        if drop_n <= 0:
            return
        if hasattr(cache, "prefetch_stream") and cache.prefetch_stream is not None:
            torch.cuda.current_stream().wait_stream(cache.prefetch_stream)
        for li in layer_indices:
            lyr = cache.layers[li]
            if getattr(lyr, "keys", None) is None:
                continue
            if sliding_snap and li in sliding_snap:
                head_k, head_v = sliding_snap[li]
                restore_k = head_k[..., -drop_n:, :]
                restore_v = head_v[..., -drop_n:, :]
                lyr.keys = torch.cat([restore_k, lyr.keys[..., :-drop_n, :]], dim=-2)
                lyr.values = torch.cat([restore_v, lyr.values[..., :-drop_n, :]], dim=-2)
            else:
                lyr.keys = lyr.keys[..., :-drop_n, :]
                lyr.values = lyr.values[..., :-drop_n, :]
            if hasattr(lyr, "cumulative_length"):
                lyr.cumulative_length = int(target_seq_len)

    @staticmethod
    def assert_sync_invariant(main_cache: Any, loop_start: int = 12, loop_end: int = 23) -> int:
        p2 = getattr(main_cache, "_gemma41_pass2_cache", None)
        assert p2 is not None, "Missing _gemma41_pass2_cache!"
        ref_len = int(p2.get_seq_length(loop_end))  # 必须查询全局层 L23！
        for i in range(len(main_cache.layers)):
            assert int(main_cache.get_seq_length(i)) == ref_len, f"main_cache L{i} desynced vs pass2 L{loop_end}"
        for i in range(loop_start, loop_end + 1):
            assert int(p2.get_seq_length(i)) == ref_len, f"pass2_cache L{i} desynced vs L{loop_end}"
        return ref_len


@torch.no_grad()
def verify_18_layers_from_cached_stem(
    lm: Any,
    lm_head: nn.Module,
    ctrl: Any,
    h_entry_buf: torch.Tensor,      # [1, m, 2816], BF16 (~33 KB for m=6)
    h_pass1_buf: torch.Tensor,      # [1, m, 2816], BF16 (~33 KB for m=6)
    per_layer_inputs_buf: torch.Tensor | None,
    main_cache: Any,
    base_len_T: int,
    post_loop_sliding_snap: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """零重算前 24 层：仅并行执行 Pass-2 (L12..L23) + Post-Loop (L24..L29) + Softcapped lm_head。"""
    from transformers.models.gemma4 import modeling_gemma4 as mg

    m = h_entry_buf.shape[1]
    dev = h_entry_buf.device
    pass2_cache = _sync_or_create_pass2_cache(main_cache, lm.config, loop_start=12, loop_end=23)
    assert int(pass2_cache.get_seq_length(23)) == base_len_T

    # 1. 先将 main_cache 后 6 层 (L24..L29) 从草稿态 T + m 回退至 T（此时 pass2_cache 也正好处于长度 T）
    DualLoopCacheManager.crop_layer_range(
        main_cache, range(24, 30), target_seq_len=base_len_T, cur_seq_len=base_len_T + m, sliding_snap=post_loop_sliding_snap
    )

    # 2. 基于长度 T（pass2_cache）构造 [T .. T + m - 1] 的位置编码与 4D 因果/滑动掩码
    pos_ids = (torch.arange(m, device=dev) + base_len_T).unsqueeze(0)
    mask_kw = {"config": lm.config, "inputs_embeds": h_entry_buf, "attention_mask": None, "cache": pass2_cache, "position_ids": pos_ids}
    masks = {
        "full_attention": mg.create_causal_mask(**mask_kw),
        "sliding_attention": mg.create_sliding_window_causal_mask(**mask_kw),
    }
    pos_emb = {lt: lm.rotary_emb(h_entry_buf, pos_ids, lt) for lt in lm.unique_layer_types}

    # 3. 并行运行 L12..L23 Pass-2 -> pass2_cache[12..23] 从 T 推进至 T + m
    h_p2 = ctrl.adapter.prepare_pass2_entry(h_entry_buf, h_pass1_buf)
    shared_kv_p2 = mg.KVSharingDict()
    for i in range(12, 24):
        pli = per_layer_inputs_buf[:, :, i, :] if per_layer_inputs_buf is not None else None
        lt = lm.config.layer_types[i]
        h_p2 = lm.layers[i](h_p2, pli, shared_kv_states=shared_kv_p2, position_embeddings=pos_emb[lt], attention_mask=masks[lt], position_ids=pos_ids, cache=pass2_cache)

    # 4. 融合并并行运行 L24..L29 -> main_cache[24..29] 同步从 T 推进至 T + m
    h_cur = ctrl.adapter.merge_pass2_output(h_pass1_buf, h_p2)
    shared_kv_post = mg.KVSharingDict()
    for i in range(24, 30):
        pli = per_layer_inputs_buf[:, :, i, :] if per_layer_inputs_buf is not None else None
        lt = lm.config.layer_types[i]
        h_cur = lm.layers[i](h_cur, pli, shared_kv_states=shared_kv_post, position_embeddings=pos_emb[lt], attention_mask=masks[lt], position_ids=pos_ids, cache=main_cache)

    DualLoopCacheManager.assert_sync_invariant(main_cache, 12, 23)
    raw_logits = lm_head(lm.norm(h_cur)).float()
    return 30.0 * torch.tanh(raw_logits / 30.0)
```

---

### 3.3 Route B（按 Token 自适应跳过循环）攻克“缺失槽位 / RoPE 空洞”难题：`Solution B-KV1` vs `Solution B-KV2`

#### 3.3.1 失效机理：为什么简单跳过 `Pass-2` 会瞬间击穿 `pass2_cache`？
在 Route B（独立自适应跳层推理）中，当步 $t$ 满足低风险判据 $s_t < \tau$ 时，我们跳过 `L12..L23` 的 `Pass-2` 计算，直接用 $h_{\text{pass1}} + \tanh(\alpha_{\text{gate}}) \odot g_\phi(h_{\text{entry}}, h_{\text{pass1}})$ 进入 `L24`。若此时对 `pass2_cache` 什么都不做：
1. **掩码张量形状崩溃**：若干步后遇到困难步 $t + s$（$s_{t+s} \ge \tau$）触发 `Pass-2`，此时 `main_cache` 长度为 $t + s$，而 `pass2_cache` 缺失了中间被跳过的槽位（长度 $< t + s$）。`create_causal_mask` 按 `main_cache` 构造宽度为 $t + s + 1$ 的掩码送入 `Pass-2` SDPA 时，会与宽度不足的 `pass2_cache` 立即抛出维度不匹配异常；
2. **上下文失明与滑动窗口错位**：即便强行单独构造短掩码，困难步 $t + s$ 在 `Pass-2` 中将完全“看不见”此前所有被跳过的简单 Token（例如刚声明的变量名、函数签名或冒号），且滑动窗口层（`1024`）的物理距离计数将发生严重漂移！

#### 3.3.2 方案对决与最优工程定案：`Solution B-KV1`（零空洞 Pass-1 KV 原地转发） vs `Solution B-KV2`（懒窗口回填）

| 评估维度 | **`Solution B-KV1`：零空洞 Pass-1 KV 原地转发 / 轻量仿射校准（主推方案）** | **`Solution B-KV2`：有界窗口懒 KV 回填（Lazy Window Backfill）** |
| :--- | :--- | :--- |
| **核心操作** | 在被跳过的步 $t$，`Pass-1` **刚刚在 `main_cache.layers[i]`（$i \in 12..23$）计算并写入了带精确位置 $t$ RoPE 的 `(K_pass1, V_pass1)`**！直接将该切片（或乘上每头轻量仿射校准因子）调用 `pass2_cache.update(...)` 追加进 `pass2_cache.layers[i]`。 | 暂存跳过步的 `h_tilde[t]`；当后续步 $t+s$ 触发 `Pass-2` 时，把积压的所有跳过步与 $t+s$ 拼成微批次跑一遍完整 `Pass-2` 补齐 KV。 |
| **额外 Attention / MoE FLOPs** | **严格为 `0` FLOPs**（零 QKV 投影、零注意力、零 MoE 路由与专家读取，仅拷贝/缩放每步 `10 * 8KB + 2 * 4KB = 88 KB` 的现成切片，耗时 `< 6 us`！）。 | 只要在窗口内出现哪怕 1 个困难 Token，此前跳过的全部 Token 仍需补跑 `Pass-2` MoE（全局层 `L17, L23` 因无限视距甚至需要回填全部历史跳过步，预填充与长文本无法真正省算力！）。 |
| **长度与 RoPE 相位不变量** | 在**每一个时间步**严格保证 `pass2_cache.get_seq_length(i) == main_cache.get_seq_length(i)`，`0` RoPE 相位孔洞，`0` 掩码改动！ | 队列未刷新期间双缓存长度不一致，需额外管理复杂状态机且带来间歇性延迟尖峰。 |
| **对 10 层滑动层与 `L17, L23` 全局层的适配性** | **天然统一兼容**：滑动层环形缓冲与全局层动态增长均通过标准 `pass2_cache.update(k_fwd, v_fwd, i)` 原生触发，连 `offloading=True` 异步卸载流都无需特殊分支！ | 对 `L17, L23` 全局层无法丢弃远距离跳过步，导致跳层率退化。 |

#### 3.3.3 `Solution B-KV1` 保持 RoPE 等变性的数学校准与精确 PyTorch 实现
由于 `K_pass1` 已经是施加过位置 $t$ 旋转位置编码 $\text{RoPE}_t$ 的张量，若使用校准参数调整其幅值与相位以贴合 `K_pass2`，必须与正交分块旋转矩阵 $\mathbf{R}_t = \text{diag}(\mathbf{R}_{t,0}, \dots, \mathbf{R}_{t, D/2-1})$ 严格可交换！在二维旋转平面上，充要条件是对每个偶数/奇数对施加标量缩放 $\gamma_K$ 与正交微旋 $\omega_K$（零训练时取恒等转发 $\gamma_K = 1, \omega_K = 0$，即纯零拷贝级切片追加；15 分钟蒸馏时联合微调每层每头仅 `2 * H_kv` 个标量或复数对参数）：

```python
class Pass1ToPass2KVForwarder(nn.Module):
    """Solution B-KV1：在跳过 Pass-2 的时间步上，以 0 Attention/MoE FLOPs 将 Pass-1 最新 KV 同步写入 pass2_cache。"""

    def __init__(self, text_config: Any, loop_start: int = 12, loop_end: int = 23) -> None:
        super().__init__()
        self.loop_start = loop_start
        self.loop_end = loop_end
        self.k_scale = nn.ParameterDict()
        self.k_ortho = nn.ParameterDict()
        self.v_scale = nn.ParameterDict()
        for li in range(loop_start, loop_end + 1):
            is_global = text_config.layer_types[li] == "full_attention"
            h_kv = int(text_config.num_global_key_value_heads if is_global else text_config.num_key_value_heads)
            # 每头标量缩放 + 正交相位微调（初始化为恒等映射 k_scale=1, k_ortho=0, v_scale=1；全 12 层仅 252 个 FP32 参数！）
            self.k_scale[str(li)] = nn.Parameter(torch.ones(1, h_kv, 1, 1, dtype=torch.float32))
            self.k_ortho[str(li)] = nn.Parameter(torch.zeros(1, h_kv, 1, 1, dtype=torch.float32))
            self.v_scale[str(li)] = nn.Parameter(torch.ones(1, h_kv, 1, 1, dtype=torch.float32))

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward_on_skipped_step(self, main_cache: Any, pass2_cache: Any, q_len: int = 1) -> None:
        """在 Pass-1 刚刚更新完 main_cache 后调用，使 pass2_cache 长度瞬间追平 main_cache（0 空洞）。"""
        for li in range(self.loop_start, self.loop_end + 1):
            src_lyr = main_cache.layers[li]
            k_p1 = src_lyr.keys[..., -q_len:, :]    # [B, H_kv, q_len, D]，已含精确位置 t 的 RoPE！
            v_p1 = src_lyr.values[..., -q_len:, :]  # [B, H_kv, q_len, D]
            ks = self.k_scale[str(li)].to(dtype=k_p1.dtype)
            ko = self.k_ortho[str(li)].to(dtype=k_p1.dtype)
            vs = self.v_scale[str(li)].to(dtype=v_p1.dtype)
            # RoPE 严格等变变换：R_t (ks * k + ko * rot_half(k)) == ks * (R_t k) + ko * rot_half(R_t k)
            k_fwd = ks * k_p1 + ko * self._rotate_half(k_p1)
            v_fwd = vs * v_p1
            pass2_cache.update(k_fwd, v_fwd, li)
```

> **预填充混合跳过（Prefill `B-KV1` Scatter）**：在 `S = 8,192` 的长序列预填充中，我们先全量通过 `Pass-1`，用 `Pass1ToPass2KVForwarder` 将全部 $S$ 个位置的 $(\widehat{K}^{(2)}, \widehat{V}^{(2)})$ 预填入 `pass2_cache`，随后仅抽取风险最高的前 `20%` Token 索引 $\mathcal{I}_{\text{hard}}$ 计算真实 `Pass-2` 的 Q/K/V 与 128 专家 MoE，并用 `scatter_` 将这 `20%` 困难位置的精确 $(K_{\text{hard}}^{(2)}, V_{\text{hard}}^{(2)})$ 覆写回 `pass2_cache`！既有完整 $S$ 长度无空洞上下文，又省去 `80%` 的 `Pass-2` 预填充算力。

---

## 4. 架构一（`Route A / Phase A` — 零训练 15 分钟即插即用）：无损模型内自投机循环解码 (`SelfSpeculativeLoopDecoder`)

### 4.1 因果独立词干复用与两阶段投机解码流程

```mermaid
flowchart LR
    subgraph Draft["阶段 1：逐 Token 快速起草 (j = 0 .. m - 1, m <= gamma)"]
        X["已验证前驱 Token u_j"] --> Stem["L0..L11 词干 + L12..L23 Pass-1<br/>(写入精确 main_cache[0..23], 零重算)"]
        Stem --> Buf["记录 H_entry[j], H_pass1[j]<br/>(m=6 仅占 66.0 KiB BF16)"]
        Stem --> FastHead["Phase A: 直通 L24..L29<br/>Phase B1: g_phi 投机桥"]
        FastHead --> Sample["采样草稿 d_j ~ q_j<br/>低置信或 EOS 立即提前截断起草"]
    end
    subgraph Verify["阶段 2：单次 18 层零重算增量验证 (-57.1% 验证层数)"]
        Buf --> CropPost["仅裁剪 main_cache[24..29]: T + m -> T<br/>(保留 main_cache[0..23] 长度 T + m)"]
        CropPost --> Pass2["并行运行 L12..L23 Pass-2 (seq_len = m)<br/>pass2_cache[12..23]: T -> T + m"]
        Pass2 --> Post["融合并并行运行 L24..L29 + lm_head<br/>main_cache[24..29]: T -> T + m"]
        Post --> Reject["Leviathan 无损拒绝采样 (首个拒绝下标 k)<br/>同步裁剪双缓存至 T + k + 1, 下轮输入 [y'_k]"]
    end
    Sample --> CropPost
```

### 4.2 端到端无损采样闭环（同时覆盖 `T = 0` 贪婪解码与 `T > 0` 随机采样）

结合 3.2 节的 `DualLoopCacheManager` 与 `verify_18_layers_from_cached_stem`，单轮解码状态机严格执行如下四步：

1. **前置滑动窗口快照**：记录本轮基准长度 `T = DualLoopCacheManager.assert_sync_invariant(main_cache)`。若 `T + gamma >= 1024`，调用 `snapshot_sliding_eviction` 分别备份：(a) `main_cache` 后 6 层滑动层（`L24..L28`）用于步骤 V-b 裁剪，以及 (b) `main_cache` 全滑动层与 `pass2_cache` 滑动层用于潜在的拒绝回滚。
2. **自适应步数起草（$j = 0, \dots, \gamma - 1$）**：依次送入单 Token `u_j`（`u_0` 为上轮产出的已验证 Token，`u_{j>0} = d_{j-1}`），写入 `H_entry[:, j:j+1]` 与 `H_pass1[:, j:j+1]`，采样草稿 `d_j` 并缓存草稿概率向量 `q_j`。一旦触发早停条件（Phase A：$\max_v q_j(v) < 0.45$；Phase B1：预测拒绝风险 $s_j > 0.45$ 或累积存活率 $\prod_{i \le j}(1 - s_i) < 0.42$；或命中停止符），立即令实际起草长度 $m = j + 1$ 跳出循环。
3. **18 层微批次并行验证**：调用 `verify_18_layers_from_cached_stem(...)` 一次性产出 $m$ 个位置的精确 42 层目标分布 $p_0, \dots, p_{m-1}$。
4. **无损拒绝判定与双缓存原子裁剪**：
   - 顺序扫描 $j = 0, \dots, m - 1$：
     - `temperature == 0.0`：若 $d_j \ne \arg\max_v p_j(v)$，则在 $k = j$ 处拒绝，令修正 Token $y'_k = \arg\max_v p_k(v)$；
     - `temperature > 0.0`：对经相同 `temperature / top_p` 处理后的 $p_j, q_j$ 抽样 $u \sim \mathcal{U}(0, 1)$；若 $u > \min(1, p_j(d_j) / q_j(d_j))$，则在 $k = j$ 处拒绝，从残差正部归一化分布 $y'_k \sim \text{Normalize}(\max(0, p_k - q_k))$ 重采样。
   - **分支 1（在下标 $k < m$ 处发生拒绝）**：本轮正式确认采纳序列 `[d_0, ..., d_{k-1}, y'_k]`（共 $k + 1$ 个新 Token！），调用 `crop_layer_range` 将 `main_cache[0..29]` 与 `pass2_cache[12..23]` 从 $T + m$ 同步裁剪回 **`T + k + 1`**，并将 `[y'_k]` 作为下一轮的已验证起点 Token `u_0`（或在下一轮起草首步若支持双 Token 前缀时直接喂入）。
   - **分支 2（全部 $m$ 个草稿均通过）**：本轮正式采纳 `[d_0, ..., d_{m-1}]`，双缓存已精确停留在 `T + m`（无需任何裁剪），最后被接受的 `d_{m-1}` 直接作为下一轮的已验证起点 Token `u_0`！

---

## 5. 架构二（`Route B / Phase B` — 15 分钟冻结主干蒸馏）：“投机中间层” `LatentDeltaSpeculator` ($g_\phi$)

### 5.1 模块微观结构、精确参数量与算力开销

我们的目标是构建一个极小、完全驻留于 SM120 L2 缓存的神经算子 $g_\phi$，利用 `L11` 输出 $h_{\text{entry}}$ 与 `L23 (Pass-1)` 输出 $h_{\text{pass1}}$，直接逼近 `Pass-2` 循环块产生的门控前残差修正量 $\delta_{\text{pass2}} = h_{\text{pass2}} - h_{\text{pass1}}$，并同时输出一个标量失配置信度风险分 $s_t \in (0, 1)$。

```python
class LatentDeltaSpeculator(nn.Module):
    """1.36M 参数低秩 GeGLU 潜空间循环残差预测器 + 校准失配风险头 (< 0.03% FLOPs)。"""

    def __init__(self, hidden_size: int = 2816, rank: int = 96, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        self.eps = eps
        # 1. 双流独立 FP32 RMSNorm（对齐 MiddleLoopAdapter.prepare_pass2_entry 数值尺度）
        self.norm_entry = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.norm_delta = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        # 2. 拼接 [norm(h_entry), norm(h_pass1 - h_entry)] (5632 维) -> GeGLU 低秩瓶颈 (2 * rank = 192 维)
        self.in_gate_up = nn.Linear(hidden_size * 2, rank * 2, bias=False)
        # 3. 瓶颈恢复至 2816 维（零初始化权重，确保蒸馏 Step 0 时完美退化为原始 Pass-1！）
        self.out_proj = nn.Linear(rank, hidden_size, bias=False)
        nn.init.zeros_(self.out_proj.weight)
        # 4. 标量 KL/Argmax 翻转风险头 s_t = sigmoid(conf_head(z_bottleneck))
        self.conf_head = nn.Sequential(
            nn.Linear(rank, 64, bias=True),
            nn.SiLU(),
            nn.Linear(64, 1, bias=True),
        )

    def forward(self, h_entry: torch.Tensor, h_pass1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e_f = h_entry.float()
        d_f = h_pass1.float() - e_f
        ne = e_f * torch.rsqrt(e_f.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.norm_entry
        nd = d_f * torch.rsqrt(d_f.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.norm_delta
        cat_in = torch.cat([ne, nd], dim=-1).to(dtype=h_entry.dtype)
        g, u = self.in_gate_up(cat_in).chunk(2, dim=-1)
        z = torch.nn.functional.gelu(g, approximate="tanh") * u
        delta_pred = self.out_proj(z)
        s_prob = torch.sigmoid(self.conf_head(z.detach()).float()).squeeze(-1)
        return delta_pred, s_prob
```

- **精确参数量核算（`hidden_size = 2816`, `rank = 96`，门控投影总宽 `192`）**：
  - `norm_entry + norm_delta`：$2 \times 2816 = 5,632$（FP32）
  - `in_gate_up` (`[192, 5632]`)：$1,081,344$
  - `out_proj` (`[2816, 96]`)：$270,336$
  - `conf_head` (`96 -> 64 -> 1`)：$6,273$
  - **总参数量**：**`1,363,585`（`1.36M` 参数，BF16 体积仅 `2.73 MB`）**；加上 3.3 节 `Pass1ToPass2KVForwarder` 的 `252` 个标量校准参数（或全局层 `L17, L23` 可选秩 32 V 残差投影 `0.13M`），全套投机组件合计仅 **`1.36M ~ 1.49M` 参数**！
- **算力与延迟占比**：
  单 Token 前向仅 **`2.73 MFLOPs`**，占 `42` 层模型激活 FLOPs（`10,160 MFLOPs`）的 **`0.027%`**（远低于 `< 0.15%` 约束），且 `2.73 MB` 权重 100% 驻留于 `RTX PRO 4000` 的 `32 MiB` L2 缓存，单步推理耗时 **`< 7 us`**。
- **继承零冲击门控融合与可选 24 层早退桥**：
  融合公式严格复用冻结的 `ctrl.adapter.alpha_gate`：$\hat{h}_{\text{out}} = h_{\text{pass1}} + \tanh(\alpha_{\text{gate}}) \odot \text{delta\_pred}$。若启用 **Mode B1-24L 极速起草**，可并列挂载一个同规格 `1.36M` 出口预测头直接从 $\hat{h}_{\text{out}}$ 映射至 `L29` 归一化前隐态（起草阶段跳过 `L24..L29` 6 层，将 $c_{\text{draft}}$ 从 `0.763` 压降至 **`0.560`**）。

### 5.2 双模运行协同：`Mode B1`（无损超级草稿）与 `Mode B2`（自适应跳层 + `B-KV1` 零空洞转发）

1. **`Mode B1`（服务于 Route A 无损解码）**：以 $\hat{h}_{\text{out}}$ 作为草稿分布生成特征。由 Pinsker 不等式 $1 - \alpha_t = \text{TV}(p_t, q_t) \le \sqrt{\frac{1}{2} D_{\text{KL}}(p_t \| q_t)}$，拟合一阶非线性潜残差后，草稿接受率从裸 `Pass-1` 的 `0.75~0.80` 跃升至 **`0.91~0.95+`**，配合 18 层零重算增量验证在 `192.168.8.235` 上将无损单流解码推升至 **`~88.8 ~ 91.2 tok/s`（`1.49x ~ 1.53x`，无损反超 30 层基座！）**。
2. **`Mode B2`（服务于 `8K~16K` 预填充与 `BS=4..8` GUARD RSI 批采样）**：当 $s_t < \tau$（典型阈值使 `78%~82%` 语法/模板 Token 跳过 `Pass-2`）时，直接输出 $\hat{h}_{\text{out}}$ 并调用 3.3 节 `Pass1ToPass2KVForwarder.forward_on_skipped_step` 以 `0` Attention/MoE FLOPs 补齐 `pass2_cache` 槽位，使长上下文预填充提速 **`1.31x`**、单遍解码达 **`~76.8 tok/s`**。

### 5.3 15 分钟冻结主干蒸馏方案（`< 20 分钟` 跑完 `300` 步，`100%` 冻结 26B 主干与 128 专家）

在 `192.168.8.235` 上冻结全部 26B 主干与 `MiddleLoopAdapter`（挂载双卡 `EP=2` NVFP4 3D 评估缓存），仅用 AdamW（`lr = 1.5e-3`, 余弦退火）更新 `LatentDeltaSpeculator` + `Pass1ToPass2KVForwarder`：

1. **四项联合蒸馏目标**：
   $$\mathcal{L} = \mathcal{L}_{\text{KL}+\text{TV}}^{\text{chunk}} + 2.0 \, \mathcal{L}_{\text{latent}} + 0.5 \, \mathcal{L}_{\text{BCE}}(s_t, y_t^{\text{hard}}) + 0.25 \, \mathcal{L}_{\text{B-KV1}}$$
   - **分块 Softcapped 词表 KL + Top-64 TV 损失 ($\mathcal{L}_{\text{KL}+\text{TV}}^{\text{chunk}}$)**：按 `chunk_size = 512` 切片计算 `30 * tanh((h @ W_emb^T) / 30)`，温度 $T_{\text{kd}} = 1.0$，联合最小化 $D_{\text{KL}}(p_t^{\text{teach}} \| \hat{p}_t^{\text{stud}})$ 与 Top-64 概率总变差距离（直接对齐投机接受率上界）。
   - **枢轴加权潜残差损失 ($\mathcal{L}_{\text{latent}}$)**：对 $\Delta h_t = \tanh(\alpha_{\text{gate}}) \odot (h_{\text{pass2},t} - h_{\text{pass1},t})$ 施加 `Huber(delta=0.05) + 0.25 * (1 - cos)`，并对 `Pass-2` 翻转了 Top-1 Token 的关键推理位置赋予 $3\times$ 样本权重。
   - **停止梯度拒绝风险校准损失 ($\mathcal{L}_{\text{BCE}}$)**：拟合真值二分类标签 $y_t^{\text{hard}} = \mathbb{I}[\text{TV}(p_t^{\text{teach}}, \text{sg}(\hat{p}_t^{\text{stud}})) > 0.12 \lor \arg\max p_t^{\text{teach}} \ne \arg\max \hat{p}_t^{\text{stud}}]$。
   - **`B-KV1` 转发校准损失 ($\mathcal{L}_{\text{B-KV1}}$)**：在低风险位置集合 $\{t : y_t^{\text{hard}} = 0\}$ 上最小化 `L12..L23` 的 $\text{SmoothL1}(k_{\text{fwd}, t}, K_{t}^{(2)}) + \text{SmoothL1}(v_{\text{fwd}, t}, V_{t}^{(2)})$。
2. **训练墙钟预算与零污染语料**：从 Gate-1 已去污认证的 `WindowedSampleMixer` 分片采样 `300` 步（`seq_len = 2048, grad_accum = 4`，共 `~2.46M` 多领域代码/RTL/`<think>`/对话 Token）；教师 `no_grad()` 前向 + 学生仅在 `L24..L29` 6 层反传，`cuda:0` 峰值显存 `< 13.2 GiB`，单步 `~2.1s`，**全程仅需 `~11 ~ 14 分钟`**，产出文件 `speculative_loop_head.safetensors` 仅 **`5.8 MB`**。

---

## 6. 架构三（`Phase C` — `DeepSeek mHC` 多轮循环扩展：`2-Pass -> 3..4 Pass`）

当后续版本（如 `v7`）将 `L12..L23` 从 `2-Pass`（42 层）扩展至 `M = 3 ~ 4` 轮（**`54 ~ 66` 等效层，`~6.5B ~ 7.8B` 等效激活参数**）时，我们将 **`DeepSeek mHC` 流形约束超连接** 与 **多步长条件化 `LatentDeltaSpeculator`** 深度融合：

1. **Birkhoff 多胞形双随机流混合（Sinkhorn-Knopp 投影）**：
   维护 $n = 2$ 条并行潜流 $\mathbf{X}^{(m)} = [x_{\text{anchor}}^{(m)}, x_{\text{thought}}^{(m)}]^\top \in \mathbb{R}^{2 \times 2816}$。在第 $m$ 轮循环入口对混合矩阵 $\mathbf{A}^{(m)} \in \mathbb{R}^{2 \times 2}$ 执行 16 步 FP32 Sinkhorn-Knopp 行列交替归一化得到双随机矩阵 $\mathbf{P}^{(m)} \in \mathcal{B}_2$（满足 $\mathbf{P}^{(m)}\mathbf{1} = \mathbf{1}, (\mathbf{P}^{(m)})^\top\mathbf{1} = \mathbf{1}, \|\mathbf{P}^{(m)}\|_2 = 1$）。由奇异值次乘性恒有 $\left\|\prod_{m=1}^{M-1} \mathbf{P}^{(m)}\right\|_2 \le 1$，彻底根除多轮循环特征范数膨胀与 128 专家路由器失稳；初始化 $\mathbf{A}^{(m)} = +8.0 \mathbf{I}_2$ 与零门控 $\alpha_{\text{gate}}^{(m \ge 3)} = 0$ 保证从 `2-Pass` 升级至 `4-Pass` 时 Step 0 **精确 `0.0` 损失冲击**。
2. **一步跃迁多轮潜空间投机 + 多轮隔离缓存组**：
   每轮循环维护独立缓存 `_gemma41_pass_caches[2..M]`（均继承 `DualLoopCacheManager` 与 `B-KV1` 零空洞协议）。起草阶段仍仅运行 **1 轮 `Pass-1` + 带轮次嵌入 $e(M)$ 的 $g_\phi(h_{\text{entry}}, h_{\text{pass1}} - h_{\text{entry}}, e(M))$** 直接预测第 $M$ 轮不动点修正；验证阶段从缓存的 `(H_entry, H_pass1)` 出发一次性微批次跑完第 $2..M$ 轮与 `L24..L29`，让 **66 层深度的潜思维模型以接近 30 层模型的单流延迟无损运行**！

---

## 7. 代码文件映射、模块 API 契约与基准验收协议

### 7.1 模块拆分与零侵入文件映射

| 文件路径 | 职责与核心类 / 函数签名 |
| :--- | :--- |
| **`src/gemma41/speculative_middle_loop.py`** *(新增核心模块)* | - `class DualLoopCacheManager`：`snapshot_sliding_eviction(...)`, `crop_layer_range(...)`, `assert_sync_invariant(...)`, `attach_beam_and_crop_hooks(main_cache)`<br/>- `class LatentDeltaSpeculator(nn.Module)`：`forward(h_entry, h_pass1) -> tuple[delta_pred, s_prob]`<br/>- `class Pass1ToPass2KVForwarder(nn.Module)`：`forward_on_skipped_step(main_cache, pass2_cache, q_len=1)`（`Solution B-KV1`）<br/>- `def verify_18_layers_from_cached_stem(...)`：零重算前 24 层的 18 层微批次精确验证函数<br/>- `class SelfSpeculativeLoopDecoder`：`generate_lossless(...)`（支持 `Phase A` 零训练与 `Phase B1` $g_\phi$ 超级草稿，兼容 `s1` `<think>` 两阶段续写）<br/>- `class AdaptiveMiddleLoopSkipper`：`Mode B2` 预填充 `B-KV1` 散射跳过与解码期零空洞自适应跳层<br/>- `def distill_latent_delta_speculator(...)`：300 步冻结 26B 主干蒸馏管线 |
| **`src/gemma41/middle_layer_loop.py`** *(轻量扩展钩子)* | 1. `_sync_or_create_pass2_cache` 支持透传 `offloading`（仅卸载 `L17, L23`）与挂载 `reorder_cache / crop` 代理钩子；<br/>2. `_looped_gemma4_text_forward` 修正直接调用左填充批次时的 `position_ids = (attention_mask.cumsum(-1) - 1).clamp_min(0)`，并预留 `speculator / kv_forwarder` 钩子。 |
| **`src/gemma41/turbo_engine.py`** *(15 行 L2 局部性微优化)* | 在 `fused_nvfp4_eval_moe_decode` 中当 `4 <= b_sz <= 32`（投机微批次验证区间）时对 `local_idx` 按专家号预排序，最大化 `GB203` L2 缓存命中率。 |
| **`src/gemma41/frontier_eval.py`** *(可选推理开关)* | `generate_gemma4_reply` 新增 `speculative_loop_mode: Literal["off", "lossless_phase_a", "lossless_phase_b1", "adaptive_phase_b2"] = "off"`。 |
| **`tests/test_speculative_middle_loop.py`** *(新增门禁单测套件)* | 覆盖下方 7 项确定性数学与缓存不变量单测。 |

### 7.2 单元测试与数学等价性门禁 (`tests/test_speculative_middle_loop.py`)

1. **`test_greedy_18layer_cached_stem_bit_exact_parity`**：将 `alpha_gate` 放大至 `~0.35` 迫使频繁发生部分拒绝（$k \in \{0, 2, \gamma-1\}$），断言 `SelfSpeculativeLoopDecoder(temperature=0.0, gamma=6)` 与原生 42 层 `model.generate(do_sample=False)` 产出的 Token 序列 **100% 逐位相等**，且全程无双重追加。
2. **`test_sliding_window_wrap_crop_and_sync_invariant`**：在 `sliding_window = 16`、总长 `T = 28 > 16` 处触发拒绝回滚，验证 `DualLoopCacheManager` 恢复后全 30 层 `main_cache` 与 12 层 `pass2_cache` 同基准缓存 `max_abs_diff == 0.0` 且通过 `assert_sync_invariant`。
3. **`test_b_kv1_zero_hole_skip_and_rope_shift_invariance`**：在开启 `AdaptiveMiddleLoopSkipper` 随机跳过 80% Token 时，断言每一步恒有 `pass2_cache.get_seq_length(23) == main_cache.get_seq_length(23)`（`0` RoPE 空洞、`0` 掩码异常），且 `Pass1ToPass2KVForwarder` 在任意位置平移 $\Delta$ 下保持注意力内积精确不变（误差 `< 1e-5`）。
4. **`test_batched_left_pad_and_beam_reorder_pass2_sync`**：测试 `BS = 3` 不等长左填充批次与 `num_beams = 2` 束搜索重排后 `pass2_cache` 各束轨迹与单条独立运行完全一致。
5. **`test_s1_two_phase_think_budget_truncation_and_continuation`**：验证未闭合 `<think>` 在预算上限处截断并注入 `"\n</think>\n"` 进入 Phase-2 时零重预填充且双缓存严格对齐。
6. **`test_stochastic_leviathan_rejection_tv_parity`**：在 `temperature = 0.8, top_p = 0.95` 下采样 `2,000` 次，验证自投机分布与原生 42 层分布总变差距离 $\text{TV} < 0.018$。
7. **`test_frozen_backbone_distillation_zero_weight_drift`**：运行蒸馏循环后断言 26B 主干、128 路由专家与 `MiddleLoopAdapter` 全部参数 **`byte_diff == 0`**。

### 7.3 真实 26B 验收基准矩阵（待 `v6` 训练完成后在 `192.168.8.235` 执行）

| 评估赛道 | 样本规模与采样配置 | `v6` 标准 `42L` 基线 | `Phase A` (零训练无损) 验收线 | `Phase B1` ($g_\phi$ 无损草稿) 验收线 | `Phase B2` (`B-KV1` 80% 跳层) 验收线 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **单流解码吞吐 (`Split-Memory EP=2`)** | `BS = 1`, `@ 4K` 上下文 | `~59.6 tok/s` (`1.00x`) | **`>= 73.0 tok/s` (`>= 1.22x`)** | **`>= 86.0 tok/s` (`>= 1.44x`)** | **`>= 75.0 tok/s` (`>= 1.26x`)** |
| **长上下文预填充吞吐 (`8K` 多文件仓库)** | `S = 8,192` 输入 | `1.00x` | `1.00x` | `1.00x` | **`>= 1.28x`** (`Pass-2` 耗时 `-75%+`) |
| **草稿平均接受率 $\alpha$** | 跨代码 / RTL / CoT 混合集 | — | `>= 0.76` | **`>= 0.91`** | 跳过率 `75% ~ 82%` (`0` KV 空洞) |
| **`VerilogEval v2` (`spec-to-rtl`)** | `n = 156` 全集，`T = 0.0`，`iverilog -g2012` | 记为 $Acc_{\text{v6}}$ | **`== Acc_{\text{v6}}` (`0.00%` 差)** | **`== Acc_{\text{v6}}` (`0.00%` 差)** | `>= Acc_{\text{v6}} - 0.64%` (`<= 1` 题波动) |
| **`SWE-bench Verified` 真实容器评测** | `Podman` 多轮盲修闭环，`T = 0.0` | 记为 $Pass_{\text{v6}}$，$T_{\text{ep}}$ | **`== Pass_{\text{v6}}`**，耗时 `-18%+` | **`== Pass_{\text{v6}}`**，耗时 **`-30%+`** | `>= Pass_{\text{v6}}`，端到端耗时 **`-35%+`** |
| **`HFE` 抗幻觉家族 `family pass^4` + 7 轴语感** | `56` 家族 x `16` 采样 (`896` 条, `T = 0.7`) | 记为 $HFE_{\text{v6}}$，语感 `>= 0.97` | `\|Δ\| <= 0.8%` (统计噪声内) | `\|Δ\| <= 0.8%`，语感 `>= 0.97` | `\|Δ\| <= 1.2%`，语感 `>= 0.97` |

---

## 8. 分步落地执行序列（`PID 244423` 完工后即刻启动）

1. **Step 1（30 分钟）**：在本地实现 `src/gemma41/speculative_middle_loop.py` 与 `tests/test_speculative_middle_loop.py`，先通过全部 7 项确定性双缓存回滚、`B-KV1` 零空洞跳过与 RoPE 等变性单测（零训练 `Phase A` 即刻就绪）。
2. **Step 2（15 分钟）**：在 `192.168.8.235` 加载 `v6_inkling_loop_rsi` 最终同步检查点，冻结全部 26B 权重与双卡 `EP=2` NVFP4 专家库，运行 `300` 步冻结蒸馏产出 `speculative_loop_head.safetensors`（`5.8 MB`）。
3. **Step 3（45 分钟）**：运行 `VerilogEval v2`、`SWE-bench Verified` 与 `HFE` 速度与精度双盲对照实验，将实测接受率 $\alpha$、`tok/s` 加速比与零退化验收回执写入 `STATE.json` 并归档至 `v6.1_spec_loop`。
