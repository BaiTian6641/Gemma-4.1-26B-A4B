# 跨仓库架构精粹抽取与双向互哺规范：`BaiTian6641/Qwen3.6-35B-A3B-Loop60` <-> `Gemma 4.1 26B-A4B NVFP4`

> **文档定位**: 面向 `Gemma 4.1 26B-A4B NVFP4` (`v6` -> `v6.1+`) 与兄弟仓库 `https://github.com/BaiTian6641/Qwen3.6-35B-A3B-Loop60`（代码库版本 `v2.3` / `HEAD 0265542`）的去芜存菁技术审计、`< 350` 行 `Minimal-D-LSA` 外科手术式移植规范及双向破局路线图。
> **关联权威设计文件**: [DESIGN_TRACKER.md](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/docs/DESIGN_TRACKER.md#L152-L154) (`Q26`) | [SPECULATIVE_MIDDLE_LOOP_PLAN.md](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/docs/SPECULATIVE_MIDDLE_LOOP_PLAN.md) | [IEEE_PAPER_SPECULATIVE_LOOP_TRANSFORMER.md](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/docs/IEEE_PAPER_SPECULATIVE_LOOP_TRANSFORMER.md) | [middle_layer_loop.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/middle_layer_loop.py) | [turbo_engine.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/turbo_engine.py)

---

## 0. 核心定性与执行摘要（区分“已跑通实证资产”与“全量训练卡点”）

对 `BaiTian6641/Qwen3.6-35B-A3B-Loop60`（`src/qloop/` 共 `84` 个源码文件、`125,303` 行 Python/Triton 代码、`92` 个测试文件共 `760` 项单测与 Blackwell `sm_120` CUDA 测试）的逐模块源码与实验台账核验表明，必须严格区分该项目的**已完成架构消融资产**与**当前全量训练停滞点**：

1. **架构消融已完结且 `D-LSA` + 分级内存卸载已 100% 真机验证跑通**：
   - **`D-LSA`（Distilled Latent Sparse Attention）与分级 KV 体系绝非纸面设想**：已在单张 `RTX PRO 6000 Blackwell (96 GB GDDR7 ECC, sm_120)` 上跑通 `8K -> 64K -> 128K -> 512K -> 1M (1,048,576)` 全阶梯实测（`s2_v2@600` 与 `s2_v3@500` 均取得 **`20/20 (100.0%)` 四针 RULER 精确匹配**，`128K` 稀疏与稠密 NLL 差距收紧至 **`+0.00007 ~ +0.00050` nats**，`1M` 峰值显存仅 **`65.19 GiB`**，`0` OOM，`0` NaN，且在 `88L` 下反比 `40L` 稠密原版快 **`1.32x`**）。
   - **关键组件因果消融已全部闭环**：六维 `mHC` 连接审计（`M1-M5` 修复后，`Stage U1 s2_v4@300` 首次实现 `64L d=2` 在无泄漏留出 `+28.39 sigma` 与未见 `wikitext-103` OOD `+6.10 sigma` 上同时严格击败 `40L d=1`）、`K0` 跨会话记忆 6 臂消融（`Pre-RoPE H64-INT4 + SuffixReplay` 将 NLL 差距压降 **`-52.3%`**，额外状态仅 **`+2.91 KB`**）、跨遍动态专家重路由（`PassRouterAdapters` `+6.8 sigma`）、以及 `MoE-Engram + SMF + Cluster-WISE + GUARD G4`（遗忘率降低 **`7.65x`**，`0.0` 位精确事务回滚）均已完成真机实证。
2. **停滞点唯一定位在全量训练阶段（整体模型端到端能力处于“薛定谔的猫”未验态）**：
   - `Loop60` 当前卡壳**不是**因为 `D-LSA` 或循环架构失效，而是因为：(a) `32.212B` (`40 x 256`) NVFP4 路由专家被 100% 静态死锁冻结，缺乏类似 `Gemma 4.1` 的分片锁页 `FP8 Master + NVFP4 STE QAT` 原生专家训练底座，被迫在低容量 `loop_adapters` 与 `1.88%` 局部旁路 `HotExpertDeltas` 间反复试错；(b) `GRPOTrainer` 在线 Rollout 依赖纯串行逐词元自回归采样（无 `DFlash-DSpark` 并行块扩散与 `SpecLoop` 跳层），单轮门控评测耗时近 `50` 分钟，致使 `Stage U6B/U6C` 仅推进 `16 ~ 20` 步微步长 RL，最新 `Stage U7` (`0265542`) 刚完成管线合入尚未完成全量收敛。
3. **跨仓协同总方针（对齐 `DESIGN_TRACKER.md` Q26）**：
   - **`Gemma 4.1 26B-A4B` 当前战役**：稳守零膨胀原生 **`256K` (`262,144`) `p-RoPE` + `5:1` 滑窗混合上下文**（42 等效层仅含 **`7` 个全局 KV 层**，`FP8` 仅占 **`3.50 GiB`** / `BF16` `7.00 GiB`），优先落地立即可用、零膨胀的 `Loop60` 算子与门控精粹（跨遍路由适配器、`CUDAGraph` 零同步规范、O(1) 缓存回滚、`SI-RSI SLAP` 反退化、`mHC` 凸约束）；同时将 `D-LSA` + 分级卸载精炼为 **`< 350` 行的独立可插拔规范 `Minimal-D-LSA`**（专门攻克 `Gemma 4.1` 的 `D=512` 全局头维与 `SM120 99 KB` 共享内存边界），留待未来冲击 `1M ~ 10M+` 时零包袱挂载。
   - **反向赋能 `Loop60`**：将 `Gemma 4.1` 已在双卡 Blackwell 跑通的 `ContiguousLayerExpertBank + 3D NVFP4-STE + Batched3DExpertApolloOptimizer`、`SpecLoop` $\otimes$ `DFlash-DSpark` 极速采样引擎与分层 `WiSE-FT` 同策自蒸馏迁回 `Loop60`，直接解开其全量训练死结并削减 `> 25,000` 行历史包袱代码。

---

## 1. `Qwen3.6-35B-A3B-Loop60` 核心架构与已完结消融资产盘点

### 1.1 核心子系统源码清单与状态定级

| 模块域 | `Loop60` 源码路径（行数） | 核心机制与架构设计 | 实证消融状态 |
| :--- | :--- | :--- | :--- |
| **三明治循环与动态深度** | `src/qloop/model/loop.py` (`1,946` 行) | `Prelude [0,12)x1 + Core [12,36)xR + Coda [36,40)x1` -> `40L / 64L / 88L`；零初始化退出门控 + `SharedKVView` (`kv_share=True` `1.0x` KV) + `PassAttnAdapters` (`Q/O r=64`) + `PassRouterAdapters` (`r=32`) + `MoR` 写掩码 | **已完结验证**：`64L (d=2)` 胜出，`PassRouter` `+6.8 sigma`，`U=18.19` 唯一专家/词元 |
| **流形约束回环桥 (`mHC`)** | `src/qloop/model/mhc.py` (`228` 行) | `sinkhorn_project` + `BirkhoffMix` + 子空间对齐 `ReEntryBridge` (`r=256`)；经 `M1-M4` 升级支持锚点上限退火 `0.85 -> 0.20`、剔除原始共线 `h_prev` 及 `RMS(x_out) <= RMS(anchor)` 非扩张球投影 | **已完结验证**：`Stage U1` 实现 `d=2 > d=1`（Holdout `+28.39 sigma`，OOD `+6.10 sigma`） |
| **线性注意力底座 (`GDN-2`)** | `src/qloop/model/gdn2.py` (`3,248` 行) | 解耦通道级擦除/写入/非对称衰减（视界拉伸 `20.1x`），映射至 `fla 0.6.0` DPLR Triton 核 + `4x8K` 宏分段检查点（瞬时显存 `23.05 -> 7.03 GiB`，`-3.28x`） | **已完结验证**：基础 `GDN-2` `+156.6 sigma`；确证 `QED` (`-0.31 sigma`) 与 `neg_eigval` (`-0.97 sigma`) 零增益可裁撤 |
| **潜在稀疏注意力 (`D-LSA`)** | `src/qloop/model/lsa.py` (`7,097` 行) | 仅在 `NoPE` 子空间做 `64-D` 投影 -> `4:1` 池化 -> 零同步 `ward_cluster` -> 活跃槽紧致化 (`spb=64`) -> `Sinks(64) + Window(512) + TopBuckets(<=768)` 融合 Triton FlashAttn + 两遍无原子 KL 蒸馏 + `StaticLSABucketBuffer` | **已完结验证**：`8K-1M` RULER `20/20 (100%)`，`128K` 稀疏差 `+0.00007 ~ +0.00050`，`9.3x-13.0x` 核提速 |
| **三级 KV 压缩与跨会话挂载** | `src/qloop/model/offload.py` (`623` 行)<br/>`src/qloop/model/pos_rerope.py` (`261` 行)<br/>`src/qloop/memory/kv_blob.py` (`1,069` 行) | Tier-1 `FP8 E4M3` (`1.0 B/scalar`)；Tier-2 `Block64HadamardINT4Cache` (`I_4 x H_64`, `0.5625 B/scalar`, 提前 3 层异步预取 + 单次 $H_{64}$ `V` 重建)；Tier-3 去汇点逆旋转 `Pre-RoPE KVMemBlob` + `ReRoPE` 平滑对数限幅 + `SuffixReplay` | **已完结验证**：`tf5.24.1` `4/4 PASS`；`K0` `SuffixReplay` 缩减 `-52.3%` 跨会话差距，状态仅 `+2.91 KB` |
| **零遗忘持续记忆与 `GUARD`** | `src/qloop/memory/esm.py` (`608` 行)<br/>`src/qloop/memory/engram.py` (`2,625` 行)<br/>`src/qloop/memory/guard_outer.py` (`2,187` 行)<br/>`src/qloop/train/guard_playbook.py` (`1,178` 行) | `Float64 DGKS AlphaEdit` 零空间岭回归 (`< 1e-12` 泄漏) + 球面 k-means `Cluster-WISE` 作用域门控 + 五重护盾 `MoE-Engram` + `SMF` 稀疏更新 + `GUARD Soft-HURT` 事务回滚与 `[iff]` 剧本进化 | **已完结验证**：35B 实测遗忘率比稠密 LoRA 低 `7.65x`；L27 OOD 拒绝率 `65.1% @ 95.0%` 召回；回滚误差 `0.0` |
| **自投机解码与混合回滚** | `src/qloop/infer/loopspec.py` (`1,407` 行) | `d=1 -> d=2` 模型内自投机 (`exact_loopspec` 无损拒绝采样 + `Floodgates` 熵门控早退) + 零 KV 拷贝 `HybridStateSnapshot` + O(1) `_truncate_lsa_cache` | **单测与服务验证通过**；尚未接入 RL 在线 Rollout 热路径 |
| **局部热专家增量与量化反传** | `src/qloop/model/experts.py` (`1,431` 行)<br/>`src/qloop/model/quant_autograd.py` (`6,090` 行)<br/>`src/qloop/train/optim.py` (`1,427` 行) | `192/10,240 (1.88%)` 热专家 `rank=64` 增量 `HotExpertDeltas`（含零同步 `_delta_static` 恢复 `CUDAGraph` `~3x` 提速）+ 融合 Triton `NVFP4` 反量化核 (`1,148 GB/s`) + `APOLLOAdamW` (`r=256`) | **算子已验证**；但冻结基座约束限制了全量训练上限 |
| **`SI-RSI` 与多沙盒 RL** | `src/qloop/train/sirsi.py` (`1,723` 行)<br/>`src/qloop/env/agent_harness.py` (`5,675` 行)<br/>`src/qloop/eval/hfe_suite.py` (`1,396` 行)<br/>`src/qloop/train/rl.py` (`2,768` 行) | 局部 n-gram/尾部重复起始点检测 + 有界词元级 `unlikelihood (SLAP)` 损失 + 中英双语“反死人感”平局打破惩罚 + 三工具沙盒 (`oh_my_pi` / `codex` / `deepseek_dsh`) + `HFE family_pass^4` | **组件单测完备**；全量多周期 RL 训练 (`Stage U7`) 尚待算力跑完 |
| **已退役负向消融与打包冗余** | `src/qloop/model/hssd.py` (`13,255` 行)<br/>`src/qloop/infer/hf_custom_modeling.py` (`9,808` 行) | 早期 `HSSD v3.1/v3.2`（造成 `+0.79` nat 分布冲击、记忆页失活与 `5.6x` 解码减速）及内嵌 `~7.9K` 行字符串源码的导出包装器 | **明确归档淘汰**：严禁跨仓移植 |

### 1.2 对 `Gemma 4.1` 极具指导价值的五条黄金实证定律

1. **改造式循环的“锚点捷径与退出门饥饿定律”（`MIDWAY_REVIEW §8.2`）**：
   在预训练单遍模型上加装中间循环时，若桥接层给入口锚点 `h_entry` 过高固定权重（如 `w_anchor = 0.85`）且退出门初始化为 `0` 且无下界，模型会陷入 `McLeish et al.` 指出的捷径局部极小（`Loop60` 历经 `350M` 词元后 `|alpha_2|` 仍卡在 `0.0218`，进入桥接层的梯度被衰减 `45x`，导致等参数对比输给单遍 LoRA）。**破局处方**：剔除未归一化的共线原始流、强制球面范数非扩张约束 $\mathrm{RMS}(h_{\text{in}}^{(2)}) \le \mathrm{RMS}(h_{\text{entry}})$、将锚点占比余弦退火收紧至 `<= 0.20 ~ 0.40`，并对退出门施加 `[0, 1]` 凸组合投影或 `softplus_floor`。同时实证表明 **`2-Pass`（`Gemma 4.1` 的 `42L` / `Qwen` 的 `64L`）已可捕获 `67% ~ 70%` 的留出深度增益**，盲目上 `3-Pass` 若无跨遍路由约束会出现第 3 遍专家回弹至第 1 遍（`Jaccard = 0.43`）。
2. **跨遍动态专家重路由定律（`S2.3 no_pass_router: +6.8 sigma`）**：
   在循环区为第 $r \ge 2$ 遍挂载零初始化低秩路由器残差适配器（`rank = 32`），可使第 2 遍重路由率达 **`82.3% ~ 87.8%`**，在不增加任何存储专家体积的前提下把单次前向实际调阅的互补专家数从 `8` 推升至 `14 ~ 18`。目前 [middle_layer_loop.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/middle_layer_loop.py#L291-L315) 的 `Pass-2` 仍复用完全相同的静态路由器权重，补上这一轻量钩子具有极高性价比。
3. **热专家“离线 SFT 毒化 vs 零初始化同策 RL 保真”定律（`Stage U6A vs U6C`）**：
   `Stage U6A` 实证显示，即便在 `100%` 洁净推理语料上对高亲和度 MoE 专家做离线非同策 SFT，虽然留出集 NLL 快速下降，却会覆写基座原有的长链推理流形，使 `AIME + GPQA` 硬核推理暴跌 **`-7.00 pp`**；唯有从零初始化增量出发执行 KL 锚定同策采样/自蒸馏（`Stage U6C` `AIME +10.0 pp`）或分层 `WiSE-FT` 锚定（`Gemma 4.1 v5`），才能实现无退化能力跃升。
4. **跨会话记忆的 `SuffixReplay` 极简胜出定律（`Kill-Gate K0`）**：
   多会话拼装 Pre-RoPE 压缩 KV 时，保存并重放上一会话末尾 `96 ~ 256` 个高显著度词元 ID（仅占 **`+2.91 KB`**，比合并稠密线性状态小 **`211,000x`**），即可将总体 NLL 差距削减 **`-52.3%`**、代码库问答差距压至 **`+0.0619` nats**，并自然解决前后会话事实覆盖冲突。
5. **`Cluster-WISE` 多原型作用域门控校准铁律（`EMPIRICAL_LEDGER §2.3 & §6`）**：
   切勿使用单一全文档均值向量配高余弦阈值（`0.85`）做作用域门控，否则域内词元会被全部误杀归零；采用确定性球面 k-means（`K = 8` 个簇原型）并将阈值校准在 **`[0.45, 0.60]`**，可在 `95.0%` 域内召回下实现 **`65.1%` 域外拒绝率**与 **`0.0` 旧任务遗忘**。

---

## 2. `D-LSA` 与三级存储卸载（`VRAM -> DDR5 -> NVMe`）深度拆解及 `< 350` 行 `Minimal-D-LSA` 方案

### 2.1 `D-LSA` 与三级卸载的精确数学与算子核心

#### (1) `NoPE` 内容子空间聚类与亚二次桶检索 (`src/qloop/model/lsa.py`)
设全局注意力层查询头数为 $H_q = 16$，键值头数为 $G = 2$（每组共享头数 $H_g = H_q / G = 8$），单头维度 $D$ 被比例旋转位置编码（`p-RoPE` / `partial_rotary_factor = 0.25`）划分为旋转子空间 $D_{\text{rot}} = D / 4$ 与纯内容无位置子空间 $D_{\text{nope}} = 3D / 4$：
1. **无相位污染索引投影**：仅截取非旋转切片 $k_{\text{nope}} \in \mathbb{R}^{B \times G \times T_k \times D_{\text{nope}}}$ 与 $q_{\text{nope}} \in \mathbb{R}^{B \times H_q \times T_q \times D_{\text{nope}}}$（使用相同 JL 随机正交基初始化使第 0 步内积保持余弦近似，支持按循环遍解耦 $W_q^{(p)}$）：
   $$z_k = \operatorname{Normalize}\!\left(k_{\text{nope}} W_k\right) \in \mathbb{R}^{B \times G \times T_k \times d_{\text{idx}}}, \qquad z_q^{(p)} = \sum_{h=1}^{H_g} \operatorname{Normalize}\!\left(q_{\text{nope}, (g,h)} W_{q,(g,h)}^{(p)}\right) \in \mathbb{R}^{B \times G \times T_q \times d_{\text{idx}}}$$
   其中默认潜在索引维 $d_{\text{idx}} = 64$。因彻底剥离了 RoPE 相位，语义相同的跨文件函数定义无论相距 `4K` 还是 `1M` 词元均凝聚至同一球面邻域。
2. **4:1 单元池化 + 零主机同步有界 Ward 凝聚聚类**：在每个完整长度 $B_{\text{blk}} = 512$ 的历史键值块内，先以步长 $P = 4$ 池化为 $n = 128$ 个微页单元 $u_i = \operatorname{Normalize}\big(\frac{1}{4}\sum_{r=0}^3 z_{k, 4i+r}\big)$，随后在 GPU 上执行固定步数、零 `.item()` 同步的 `ward_cluster` 最小方差合并：
   $$\Delta_{\text{Ward}}(C_a, C_b) = \frac{|C_a|\,|C_b|}{|C_a| + |C_b|} \left\|\mu_a - \mu_b\right\|_2^2, \qquad \text{约束 } |C_a| + |C_b| \le \frac{M_{\max}}{P} = 8\text{ 单元（即 }32\text{ 键）}$$
   并经 `topk(spb=64)` 紧致化为每块固定 $S_{\text{blk}} = 64$ 个槽位，存储单位质心 $c_{b,g,s} \in \mathbb{R}^{64}$ 与成员索引表。
3. **三区联合稀疏注意力与精确 LSE 合并**：对位置 $t_q$ 的查询，仅在已封存历史块（$\text{slot\_end}(s) \le \lfloor t_q / 512 \rfloor \times 512$）中按 $z_{q,t_q}^\top c_s / \tau$ 选出 Top-$K_{\text{sel}} = 64$ 个桶（去重并受上限 $L_{\text{pack}} \le 768$ 约束），最终参与精确 Softmax 的键集合为：
   $$\mathcal{K}(t_q) = \underbrace{[0, N_{\text{sink}})}_{\text{汇点 } 64} \;\cup\; \underbrace{[t_q - W + 1, t_q]}_{\text{局部窗 } 512} \;\cup\; \underbrace{\bigcup_{s \in \operatorname{TopK}(t_q)} \operatorname{Members}(s)}_{\text{动态语义桶 } \le 768}$$
   单查询总读取键数封顶 **`1,344`**（在 `1M` 上下文下稀疏压缩比高达 **`780 : 1`**！）。在 `_TritonSparseGatherAttnFn` 中，`Window + Sinks` 与 `Selected Buckets` 分别在寄存器内跨 `Hg = 8` 个查询头复用 `K/V` 瓦片（消除 `70 TB/step` 中间张量物化），并通过精确对数和指数律无损合并：
   $$m = \max(m_1, m_2), \quad \ell = e^{m_1 - m}\ell_1 + e^{m_2 - m}\ell_2, \quad O = \frac{e^{m_1 - m}\ell_1 O_1 + e^{m_2 - m}\ell_2 O_2}{\ell}$$
4. **两遍无原子 KL 蒸馏核**：训练索引器 $(W_q^{(p)}, W_k)$ 时，`_lsa_distill_lse_kernel` 先算全因果配分函数 $\mathrm{LSE}_t$，`_lsa_distill_block_mass_kernel` 利用块内独热矩阵乘 `tl.dot` 无原子竞争地聚合每个桶的真实注意力质量 $M_{t,s} = \sum_{k \in \text{slot } s} \exp(q_t^\top k / \sqrt{D} - \mathrm{LSE}_t)$，最后直接用闭式梯度 $\partial D_{\text{KL}} / \partial \text{logits} = (p - M/\sum M)/\tau$ 反传至 $W_q^{(p)}, W_k$，将每步 `90,112` 次主机同步清零。

#### (2) 三级存储卸载架构 (`Tier-1 GDDR7 -> Tier-2 Pinned DDR5 -> Tier-3 NVMe SSD`)

```mermaid
flowchart LR
    subgraph T1["Tier-1: GPU 常驻热区 (GDDR7)"]
        H1["活跃近程窗口 + FP8 E4M3 热槽 (1.0 B/scalar)<br/>+ 全部历史块 64-D fp16 粗语义头 (~1.3 KB/512 tok)"]
    end
    subgraph T2["Tier-2: 主机锁页内存温区 (62 GiB Pinned DDR5)"]
        H2["Block64HadamardINT4 微页库 (4-tok/页, 0.5625 B/scalar)<br/>I_{D/64} x H_64 正交隔离 p-RoPE 与 NoPE<br/>提前 N 层异步 Stream DMA 预取 + 单次 H_64 V 重建"]
    end
    subgraph T3["Tier-3: 本地高速固态冷区 (NVMe SSD, <=350 GB 总盘配额)"]
        H3["Pre-RoPE 去汇点 KVMemBlob (512-tok/块)<br/>逆旋转 R(-p*omega) 消除会话位置偏置<br/>+ SuffixReplay 尾部词元锚点 (+2.91 KB)"]
    end
    H1 <-->|"D-LSA 命中文页预取 (<60 us)"| H2
    H2 <-->|"跨会话挂载 + ReRoPE 距离平滑限幅"| H3
```

1. **分块 Walsh-Hadamard 变换的正交隔离与单次逆变换定理（`offload.py`）**：
   对每组 `64` 维通道独立施加自伴正交矩阵 $H_{64}$（满足 $H_{64}^\top = H_{64}$ 且 $H_{64}^2 = I_{64}$，将离群通道尖峰摊薄 $1/\sqrt{64} = 1/8$），再按 `Group-64` 打包为无符号 `INT4`（`32 B` 双半字节 + `2 B` `fp16 scale` + `2 B` `fp16 min` = **`36 B / 64 标量 = 0.5625 B/标量`**）：
   - **正交子空间零串扰（Fix C2）**：只要旋转维度 $D_{\text{rot}}$ 是 `64` 的整数倍，$H_{\text{blk}} = I_{D/64} \otimes H_{64}$ 严格不会把旋转通道混入 NoPE 内容通道，因此查询侧平滑对数限幅 `ReRoPE` 与 Hadamard 压缩满足 `fp64` 机器精度交换律（误差 `< 1e-12`）；
   - **注意力后单次逆变换（Theorem 3）**：对查询预乘一次 $\tilde{q} = H_{\text{blk}} q$，即可直接在压缩反量化后的 Hadamard 空间计算精确内积 $\langle \tilde{q}, \widehat{H_{\text{blk}} k}_j \rangle = \langle q, \hat{k}_j \rangle$；对值向量先在 Hadamard 空间完成注意力加权求和，再由线性性执行**唯一一次**逆变换 $\hat{o} = H_{\text{blk}} \big(\sum_j \alpha_j \widehat{v}_{h,j}\big)$，彻底省去对数千个候选键值的逐个逆 Hadamard 开销！
2. **跨会话去汇点逆旋转封存与 `ReRoPE` 挂载（`kv_blob.py` + `pos_rerope.py`）**：
   会话归档为 Tier-3 NVMe Blob 时，剥离前 `4` 个注意力汇点（`EPIC` 规则防止跨会话汇点劫持），仅对 $D_{\text{rot}}$ 维施加 `float64` 精确逆旋转 $R(-p_j \omega)$；重新挂载至超长虚拟位置时，当相对距离 $\Delta = p_q - p_k > L_c$（如 `131,072`）时施加 $C^1$ 连续对数压缩 $\Delta_{\text{eff}} = \min\!\big(P_{\max},\, L_c + S_c \ln(1 + (\Delta - L_c)/S_c)\big)$，使旋转角永远停留在模型原生预训练的 `[0, 262K]` 弧段之内。

---

### 2.2 臃肿根因诊断（“去芜存菁”：为何原版相关模块膨胀至 `> 35,000` 行？）

直接将 `Loop60` 的长上下文代码原样拷入 `Gemma 4.1` 不仅会带来严重维护负担，还会触发两处硬件级退化。经逐文件解剖，原仓库的五大臃肿源与适配陷阱如下：

| 臃肿/不兼容病灶 | `Loop60` 位置与体量 | 具体成因剖析 | 在 `Gemma 4.1 Minimal-D-LSA` 中的外科裁剪对策 |
| :--- | :--- | :--- | :--- |
| **1. 硬编码头维上限 `dh <= 256` 与 `SM120` 共享内存溢出** | `lsa.py:4169, 5796` | 原核硬编码 `dh in (32, 64, 128, 256)`！而 `Gemma 4.1` 的 5 个全局层为 **`global_head_dim = 512`**（若直接调用会静默跌落至慢速 FP32 PyTorch 分支；若强开 `D=512, BLOCK_K=32, num_stages=2` 则 `K+V` 占 `128 KB > 99 KB` `SM120` SMEM 上限导致编译崩溃）。 | **核心突破**：在 Triton 核内将 `D=512` 沿特征维拆为两块 `256` 寄存器/SRAM 子瓦片（`lo=[0:256], hi=[256:512]`，`BLOCK_K=32, num_stages=1` 或 `BLOCK_K=16, num_stages=2`），峰值 SMEM 压至 **`48 ~ 64 KB < 99 KB`**！ |
| **2. 五套异构缓存代理与多后端胶水** | `lsa.py` (`7,097` 行) + `engine.py` (`3,719` 行) | 为同时兼容 `SharedKVView`、`_ReplayKVCacheProxy`、`QuantizedHybridCache`、`ToyHybridCache`、`HSSDHybridCache` 及 cuDNN Ring-SDPA 探测、树搜索/逐头分支，衍生出 `> 5,500` 行防御性解包与重复回退分支。 | **一刀切净**：直接对接 `Gemma 4.1` 唯一的 `DualLoopCacheManager`（`main_cache` 5 个全局层 + `pass2_cache` 2 个全局层），仅保留 `GQA 16:2` 组级平面/超节点检索快路径。 |
| **3. 即席 `int64` `BucketIndex` 显存浪费** | `lsa.py:788-798` (`+1.04 GiB @ 1M`) | `_assemble()` 每次构造全尺寸 `int64` `members` 与 `key2slot` 张量，在 `1M` 下白白吃掉 `+1.04 GiB` 显存。 | 桶内仅存块内局部相对偏移 `uint16`（`0..511` 仅需 `uint16` 甚至 `uint8` 单元号 `0..127`），检索时按 `blk_id * 512 + rel_off` 寄存器即时还原，`1M` 索引体积从 `1.04 GiB` 骤降至 **`< 48 MiB`**！ |
| **4. 退役 `HSSD` 与字符串拼接模型导出** | `hssd.py` (`13,255` 行) + `hf_custom_modeling.py` (`9,808` 行) | 保留了已证伪的 `HSSD` 线性层及 `~7.9K` 行拼字符串式独立 HF 建模文件。 | **100% 剥离丢弃**（共砍掉 `23,063` 行零价值负担）。 |
| **5. 仅支持 `Tq == 1` 的静态 Split-KV 解码核** | `lsa.py:5699, 5776` | `static_kv_decode_attention` 断言 `query.shape[2] == 1`，无法直接用于 `DFlash-DSpark` 的 `q_len = 13` 并行块验证。 | 将同一 KV 头的 `Hg=8` 个查询头与 `Tq <= 16` 个候选槽展平打包为 `M_pack = 8 * Tq <= 128`（仅 2 个 `BLOCK_M=64` 瓦片），**一石二鸟同时解决 `D-LSA` 长程检索与 `SPECULATIVE_MIDDLE_LOOP_PLAN.md §9.3` 的 `97%` SM 饥饿瓶颈**！ |

---

### 2.3 专为 `Gemma 4.1` 定制的 `< 350` 行 `Minimal-D-LSA` 架构与字节账本

#### (1) `Gemma 4.1` 全局注意力物理拓扑与天然预取掩盖优势
`Gemma 4.1 26B-A4B`（42 等效层 = `L0..L11` + `L12..L23 x 2` + `L24..L29`）与 `D-LSA` 存在惊人的几何同构性，甚至在预取掩盖上比 `Qwen3.6` 更优越：
- **完全相同的 `16:2` 极窄 GQA 比**：5 个物理全局层 **`L5, L11, L17, L23, L29`**（42 层运行中仅访问 **`7` 个全局 KV 实例**：`main_cache` 5 层 + `pass2_cache` `L17, L23` 2 层；其余 35 个逻辑滑窗层恒定封顶 `1024`，总显存 `< 0.18 GiB`）均采用 **`H_q = 16, num_global_key_value_heads = 2, global_head_dim = 512`**。
- **整除 `64` 的 `p-RoPE` 正交划分**：`global_head_dim = 512` 在 `p-RoPE` (`partial_rotary_factor = 0.25`) 下精确划分为 **`128` 维旋转编码（`2 x 64` 组） + `384` 维纯内容 `NoPE`（`6 x 64` 组）**，与 `I_8 x H_64` 的 `64` 维分组边界 **100% 严丝合缝对齐**！
- **5 层滑窗 MoE 构成的黄金预取掩盖窗**：任意相邻两个全局层之间（如 `L5 -> L11`、`L11 -> L17`、`L17 -> L23`）都隔着整整 **5 个 `sliding_1024 + 128e MoE` 层**（耗时约 `2.0 ~ 2.8 ms`）。而 `D-LSA` 单层仅需从锁页 DDR5 拉取最多 `64` 个被选微桶（`64 x 8` 个 4-token 微页，单层 `H64-INT4` 载荷仅 `64 x 32 x 2 x 2 x 512 x 0.5625 B = 1.125 MiB`），在 `PCIe 5.0 x8` (`~26 GB/s` 实测有效带宽) 上异步 DMA 仅需 **`~43 us`**（即便是从 Gen4 NVMe 直读也仅需 **`~160 us`**），**100% 被前序 5 个滑窗 MoE 层彻底掩盖，零流水线停顿**！

| 上下文规模 | 7 个全局 KV 层裸 `BF16` | Tier-1 `FP8` (`cuda:0`) | Tier-2 `H64-INT4` (`0.5625 B/s`) | 推荐驻留拓扑（严格遵守 `work/ <= 350 GB` 铁律） |
| :---: | :---: | :---: | :---: | :--- |
| **`256K` (`262,144`，当前默认)** | `7.00 GiB` | **`3.50 GiB`** | `1.97 GiB` | **无需 `D-LSA`**：原生稠密 `FP8` 全驻 `24 GB RTX PRO 4000` (`cuda:0`) |
| **`1M` (`1,048,576`，近中期扩展)** | `28.00 GiB` (OOM) | `14.00 GiB` | **`7.88 GiB`** (`kv_share` 下 `5.63 GiB`) | **Tier-1/2**：`7.88 GiB` `H64-INT4` 常驻 `cuda:0` 或 `62 GiB` 锁页 DDR5 + `38 MiB` 索引 |
| **`4M` (`4,194,304`，仓库级长程)** | `112.0 GiB` (OOM) | `56.00 GiB` | **`31.50 GiB`** (`62 GiB DDR5` 仅占一半) | **Tier-1 + Tier-2**：热 `256K` `FP8` 驻 `cuda:0` (`3.5 GiB`) + 温 `3.75M` `H64-INT4` 驻锁页 DDR5 (`29.5 GiB`) |
| **`16M` (`16,777,216`，终身项目库)** | `448.0 GiB` (OOM) | `224.0 GiB` | **`126.0 GB`** (`32,768` 个 `512-tok` Blob) | **三级全开**：GPU 仅驻 `31 MiB` 粗质心头 + DDR5 驻热微页 + NVMe 占 `126 GB`（连同训练分片总盘仍 `< 260 GB <= 350 GB`！） |

#### (2) `< 350` 行独立插件骨架设计（`Minimal-D-LSA` 核心代码蓝图）
未来在 `v6.2 / v7` 需要突破 `262K` 时，仅需新建一个独立单文件（约 `240 ~ 320` 行，零侵入现有训练管线），包含以下三个纯净原语：

```python
"""Minimal-D-LSA (<350 lines) for Gemma 4.1 5 Global Layers (L5, L11, L17, L23, L29; H_q=16, G=2, D=512)."""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. I_8 x H_64 分块正交 Walsh-Hadamard + Group-64 INT4 编解码 (严格隔离 128-D p-RoPE 与 384-D NoPE)
def hadamard64_transform(x: torch.Tensor) -> torch.Tensor:
    orig_dt = x.dtype
    h = x.float().reshape(*x.shape[:-1], x.shape[-1] // 64, 64)
    step = 1
    while step < 64:
        h = h.view(*h.shape[:-1], 64 // (2 * step), 2, step)
        h = torch.cat([h[..., 0, :] + h[..., 1, :], h[..., 0, :] - h[..., 1, :]], dim=-1).reshape(*h.shape[:-3], -1, 64)
        step *= 2
    return (h.reshape_as(x) * 0.125).to(orig_dt)

def pack_h64_int4(x: torch.Tensor) -> torch.Tensor:
    xh = hadamard64_transform(x).float().reshape(*x.shape[:-1], x.shape[-1] // 64, 64)
    mn = xh.amin(dim=-1, keepdim=True).to(torch.float16)
    sc = ((xh.amax(dim=-1, keepdim=True).float() - mn.float()) / 15.0).to(torch.float16)
    q = ((xh - mn.float()) / sc.float().clamp_min(1e-7)).round().clamp_(0, 15).to(torch.uint8)
    nibs = (q[..., 0::2] & 0x0F) | ((q[..., 1::2] & 0x0F) << 4)
    return torch.cat([nibs, sc.view(torch.uint8), mn.view(torch.uint8)], dim=-1).contiguous()  # [..., 8, 36] uint8

def unpack_h64_raw(packed: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    nibs, sc, mn = packed[..., :32], packed[..., 32:34].view(torch.float16), packed[..., 34:36].view(torch.float16)
    q = torch.stack([nibs & 0x0F, (nibs >> 4) & 0x0F], dim=-1).reshape(*packed.shape[:-1], 64)
    return (q.float() * sc.float() + mn.float()).reshape(*packed.shape[:-2], packed.shape[-2] * 64).to(dtype)

# 2. 零主机同步有界 Ward 聚类 + uint8 块内单元紧凑索引 (消除原版 +1.04 GiB int64 膨胀)
@torch.no_grad()
def compact_ward_block_cluster(units: torch.Tensor, n_clusters: int = 64, max_units: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # units: [N_prob, 128, 64] -> 返回 (centroids [N_prob, 64, 64], unit_members_u8 [N_prob, 64, 8], active [N_prob, 64])
    npb, n, d = units.shape
    dev = units.device
    cent = units.float().clone()
    sz = torch.ones((npb, n), device=dev)
    act = torch.ones((npb, n), device=dev, dtype=torch.bool)
    lab = torch.arange(n, device=dev).expand(npb, n).clone()
    inf = torch.finfo(torch.float32).max
    dist = (0.5 * torch.cdist(cent, cent).pow(2)).masked_fill(torch.eye(n, device=dev, dtype=torch.bool), inf)
    rows, ar_n = torch.arange(npb, device=dev), torch.arange(n, device=dev)
    for _ in range(n - n_clusters):
        best, idx = dist.view(npb, -1).min(dim=-1)
        ok, a, b = best < inf, torch.minimum(idx // n, idx % n), torch.maximum(idx // n, idx % n)
        na, nb = sz[rows, a], sz[rows, b]
        mc = (na[:, None] * cent[rows, a] + nb[:, None] * cent[rows, b]) / (na + nb).clamp_min(1e-12)[:, None]
        cent[rows, a] = torch.where(ok[:, None], mc, cent[rows, a])
        sz[rows, a] = torch.where(ok, na + nb, na)
        sz[rows, b] = torch.where(ok, torch.zeros_like(nb), nb)
        act[rows, b] = torch.where(ok, torch.zeros_like(ok), act[rows, b])
        lab = torch.where(ok[:, None] & (lab == b[:, None]), a[:, None], lab)
        sa = sz[rows, a][:, None]
        dn = (sa * sz / (sa + sz).clamp_min(1e-12)) * (cent - cent[rows, a][:, None]).pow(2).sum(-1)
        dn = dn.masked_fill((~act) | (sa + sz > max_units) | (ar_n[None, :] == a[:, None]), inf)
        upd = torch.where(ok[:, None], dn, dist[rows, a, :])
        dist[rows, a, :] = dist[rows, :, a] = upd
        dist[rows, b, :] = dist[rows, :, b] = torch.where(ok[:, None], torch.full((npb, n), inf, device=dev), dist[rows, b, :])
    cnts = torch.zeros_like(lab).scatter_add_(1, lab, torch.ones_like(lab))
    scnt, rep = cnts.topk(n_clusters, dim=-1)
    order = torch.argsort(lab * n + ar_n, dim=-1)
    offs = cnts.cumsum(-1) - cnts
    rk = (ar_n.expand(npb, n) - offs.gather(1, lab.gather(-1, order))).clamp(0, max_units)
    umem = torch.full((npb, n, max_units + 1), 255, device=dev, dtype=torch.uint8)
    umem[rows[:, None].expand(npb, n), lab.gather(-1, order), rk] = order.to(torch.uint8)
    umem_c = umem[:, :, :max_units].gather(1, rep.unsqueeze(-1).expand(npb, n_clusters, max_units))
    cent_c = F.normalize(cent.gather(1, rep.unsqueeze(-1).expand(npb, n_clusters, d)), dim=-1)
    return cent_c.to(torch.float16), umem_c, (scnt > 0)

# 3. Gemma4GlobalDLSAIndexer: 384-D NoPE 投影 + O(1) 投机回滚截断 + 5 层提前 DDR5 微页预取
class Gemma4GlobalDLSAIndexer(nn.Module):
    def __init__(self, nope_slice: slice = slice(128, 512), index_dim: int = 64, num_passes: int = 2) -> None:
        super().__init__()
        self.nope_slice = nope_slice
        din = nope_slice.stop - nope_slice.start  # 384-D NoPE
        base = torch.randn(2, din, index_dim) / math.sqrt(din)
        self.wk = nn.Parameter(base.clone())                                              # [2, 384, 64]
        self.wq = nn.Parameter(base.repeat_interleave(8, 0).unsqueeze(0).repeat(num_passes, 1, 1, 1))  # [P, 16, 384, 64]
        self.synced_blocks = 0

    def truncate_on_spec_reject(self, accepted_len: int, block_size: int = 512) -> None:
        """配合 DualLoopCacheManager / TriCacheDFlashCoordinator 实现 O(1) 零重建投机回滚！"""
        self.synced_blocks = min(self.synced_blocks, accepted_len // block_size)
```

配合一个 **双切片 `D=512 (2x256)` Split-KV + 稀疏桶收集 Triton 核**（将 `Hg=8, 1 <= Tq <= 16` 打包为 `M_pack <= 128`，网格设为 `(NUM_SPLITS=32, B * G * cdiv(M_pack, 64)) = 128` 个线程块铺满 `70` 个 SM，并在注意力归约后调用一次 `hadamard64_transform(agg_v)`），即可用不到 `350` 行净代码同时打通 **`DFlash` 块验证加速**与 **`1M+` 分级上下文扩展**。

---

## 3. 全量训练“薛定谔的猫”根因剖析：为什么 `Loop60` 卡在全量训练，以及 `Gemma 4.1` 如何反向破局？

`Loop60` 的架构组件与消融实验已经非常扎实，之所以卡在最终全量训练阶段（使整体端到端训练效果悬而未决），根源在于以下 **四大全量训练系统瓶颈**——而这四项瓶颈恰好都已被 `Gemma 4.1 26B-A4B` 的现有实战引擎彻底攻克：

| `Loop60` 全量训练停滞根因 | `Loop60` 现状与实测代价 | `Gemma 4.1` 已验证的反向破局武器（可直接回哺 `Loop60`） |
| :--- | :--- | :--- |
| **1. `32.212B` 专家 100% 死锁冻结，缺乏分片 `FP8 Master + NVFP4 STE QAT` 引擎** | 为避免在单张 `96 GB` 卡上展开 BF16 专家权重与 AdamW 状态，`Loop60` 彻底冻结全部 `10,240` 个专家，用 `quant_autograd.py` 在每次前向与 `checkpoint_every=1` 重算中反复临时反量化为 BF16：只训 `loop_adapters` 时容量不足（`Stage U2` RL 崩溃回滚）；改挂 `1.88%` 热专家 LoRA (`HotExpertDeltas`) 时离线 SFT 覆写推理轨迹 (`U6A -7.00 pp`)，表达上界被死死卡住。 | **移植 [turbo_engine.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/turbo_engine.py) + [nvfp4_qat.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/nvfp4_qat.py) + [split_moe_trainer.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/split_moe_trainer.py)**：以 `Block16FP8MasterMatrix` 维护精确主权重（在 `Loop60` 的 `185 GiB` 主机 DDR5 上仅占 `~33 GiB`，双缓冲异步 PCIe 预取零停顿；甚至可在 `96 GB` 显存内常驻深层活跃层），前向走单遍 3D Triton `NVFP4 E2M1 STE` (`6.06 ms`) + 分组 Tensor Core GEMM，反向按层深度与 `Top-M` 梯度热度直接经 `Batched3DExpertApolloOptimizer` 原地更新真实专家，彻底摆脱 `HotExpertDeltas` 钩子复杂度！ |
| **2. 在线 RL Rollout 纯串行逐词元解码，单步门控耗时过长** | `GRPOTrainer` (`rl.py:1252`) 以纯串行自回归生成 `G=8, P=4`（每步 `32` 条 `2048` 词元序列 @ `64L`），即便修复 `CUDAGraph` 后单次 `AIME-30 + GPQA-50` 门控评测仍耗时 **`48.5 分钟`**，导致数小时仅跑完 `16 ~ 20` 步 RL（远未达到数百步策略收敛阈值）。 | **移植 [SPECULATIVE_MIDDLE_LOOP_PLAN.md](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/docs/SPECULATIVE_MIDDLE_LOOP_PLAN.md) 的 `SpecLoop` $\otimes$ `DFlash-DSpark + FR-Spec`**：在 `96 GB RTX PRO 6000` 上挂载 `~150M` 5 层并行块扩散草稿头 + `32K` 热词头，单次前向并行起草 `12 ~ 16` 词元并经 18/28 层词干复用验证，将 RL Rollout 与 `GUARD` 门控评测吞吐直接拉升 **`6x ~ 9x`**（把 `48.5 分钟` 门控压至 **`~6 分钟`**，单日轻松跑完 `300+` 步完整 RL！）。 |
| **3. 纯微步长 PG 高方差震荡 + 缺少分层 `WiSE-FT` 与同策轨迹自蒸馏** | `U6B` 因 `lr=3e-5, G=4` 在回滚后重入峰值学习率引发 `AIME` 与 `GPQA` 跷跷板效应；`U6C` Cycle 2 虽取得 `+4.0 pp` 与 `AIME 8/30` 突破，却被 `rl.py:1459` 严格 `soft_hurt > 0.0`（实测 `0.0000`）与 `allow_tf32=True` 的 `1-ULP` 贪婪翻转噪声误伤回滚。 | **移植 `Gemma 4.1 v5/v6` 的分层 `WiSE-FT` 锚定 + 同策验证轨迹自蒸馏 (`GUARD RSI`)**：100% 冻结浅层词法层（`Prelude L0..L11`），对中深层施加渐进 `WiSE-FT` 权重插值锚（零额外参考模型显存！），并将沙盒/数学验证通过的同策轨迹经 `FTPO` + 单遍融合 `FLCE` 稳定内化，根除纯小批量 PG 的跨领域遗忘震荡。 |
| **4. 全层 `checkpoint_every=1` 重算与代码历史包袱** | `64L` 核心层全部重算放大反传耗时，`hssd.py` (`13.2K` 行) 与 `hf_custom_modeling.py` (`9.8K` 行) 拖慢工程迭代与维护。 | **移植 `enable_selective_gemma4_checkpointing`（削减 `-53%` 重算）+ 单遍融合 `fused_softcapped_gemma4_lm_loss`**（在 `96 GB` 卡上充裕的 `~60 GiB` 空闲显存中免除线性层重算），并按第 2.2 节清单一次性归档删除 `> 25,000` 行退役代码。 |

---

## 4. 双向高价值组件互哺行动矩阵（按 ROI 与零膨胀原则严格分级）

### 4.1 从 `Loop60` 抽取并入 `Gemma 4.1` (`v6.1 / v6.2`) 的分级清单

#### Tier S：高 ROI / 零膨胀，建议在 `v6` Stage-2 完结后立即并入 `Gemma 4.1 v6.1`
1. **跨遍动态专家重路由适配器（`Pass2RouterAdapter`，源自 `loop.py PassRouterAdapters`）**
   - **做法**：在 [middle_layer_loop.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/middle_layer_loop.py) 的 `MiddleLoopAdapter` 中，为 `L12..L23` 共 12 层的 128 路路由器在 `Pass-2` 增加零初始化低秩残差 `down(2816 -> 32) -> up(32 -> 128)`（`up` 零初始化，第 0 步逐位恒等，12 层合计仅 **`1.13M` 参数 / `2.26 MB`**）。
   - **收益**：`Loop60` 因果消融实证 `+6.8 sigma`，让 `Pass-2` 在零新增专家显存下招募与 `Pass-1` 互补的专精专家（如 `Pass-1` 路由语法结构专家、`Pass-2` 路由边界校验/时序专家）。
2. **双卡 `CUDAGraph` 零主机同步铁律与静态索引契约（源自 `experts.py:828` & `lsa.py:5753`）**
   - **做法**：吸收 `Loop60` 提交 `39e89bc` 捕获 `~3x` 解码加速的实战经验，在 `v6.1` 实现 `DFlash-DSpark-Loop` 与双卡 `EP=2` 静态解码图时，清零热路径上全部 `.nonzero()`、`.item()` 与 `describe()` 同步，统一使用固定容量张量掩码与设备端标量 `valid_len_t`。
3. **O(1) 零拷贝混合状态快照与单调块索引回滚（源自 `loopspec.py:168-456`）**
   - **做法**：将 `_truncate_lsa_cache` 与紧凑状态快照思想融入 [SPECULATIVE_MIDDLE_LOOP_PLAN.md](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/docs/SPECULATIVE_MIDDLE_LOOP_PLAN.md#L184-L241) 的 `DualLoopCacheManager` / `TriCacheDFlashCoordinator`：拒绝采样回滚时仅回退尾部槽位与 `synced_blocks` 游标，绝不重算或清空前序已封存块的缓存状态。
4. **六维 `mHC` 流形非扩张约束（源自 `mhc.py` & `MIDWAY_REVIEW §8.3 M1-M4`）**
   - **做法**：在 `Gemma 4.1` 推进多遍潜推理（`SpecLoop` $K=3..4$ Picard 不动点迭代）时，直接套用 `M2/M3/M4` 不变量——剔除未归一化原始共线流、强制 $\mathrm{RMS}(\tilde{h}^{(k)}) \le \mathrm{RMS}(h_{\text{entry}})$ 非扩张球投影、并将残差门约束在 `[0, 1]` 凸组合域内，严格保障 [IEEE_PAPER_SPECULATIVE_LOOP_TRANSFORMER.md](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/docs/IEEE_PAPER_SPECULATIVE_LOOP_TRANSFORMER.md#L212-L216) 命题 1 的 Picard 指数收缩界 $\kappa_{\text{picard}} < 1$。
5. **`SI-RSI` 局部循环起始点检测 + 词元级有界 `SLAP` 负向损失 + 双语反腔调守卫（源自 `sirsi.py`）**
   - **做法**：抽取 `_detect_loop_onset`（支持短周期公式免误伤）、`unlikelihood_span_loss` 以及仅在 `not all_fail` 且位于 `</think>` 之后才触发的中英双语“反客服腔/反公文腔”平局打破器（约 `180` 行纯 Python/PyTorch），无缝增强 [guard_rsi.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/guard_rsi.py) 的 `ConversationalFeelTracker` 与 `FTPO`。
6. **`GUARD` 方向性遗憾优先级 + 确定性 `FP32` 门控评测 + 回滚学习率冷却（源自 `guard_playbook.py` & `s7` 配置）**
   - **做法**：在 `GUARD` 晋升门控评测期强制开启 `deterministic_fp32_matmul`（消除 Blackwell `allow_tf32=True` 引起的 `1-ULP` 贪婪翻转底噪），采用 `NEWLY_HURT` 严格优先于 `UNSOLVED_GAP` 的遗憾路由，并在触发回滚时施加 `rollback_lr_decay = 0.75` 防止重入峰值学习率震荡。
7. **`HFE` 四变体家族一致性检验（源自 `hfe_suite.py` `family_pass^4`）**
   - **做法**：吸收其 13-gram 零重叠程序化四变体生成思路由 `Arc Pro B50` / CPU 并发执行，强化模型在改写提问下的零失误一致性。

#### Tier A：高价值战略储备插件（待未来需要突破 `262K` 上下文或做跨项目热插拔记忆时启用）
1. **`Minimal-D-LSA`（第 2.3 节 `< 350` 行 `D=512` 双瓦片核 + `uint8` 紧凑桶索引 + `Tier-2 Block64HadamardINT4` + `Tier-3 Pre-RoPE KVMemBlob` + `+2.91 KB SuffixReplay`）**：保持当前 `v6 / v6.1` 在原生 `256K` 下零膨胀高速运行；未来冲击 `1M ~ 16M` 仓库长程记忆时按独立模块一键挂载（其中 `D=512 (2x256)` Split-KV 块验证核在 `v6.1` 即可提前用于消除 `DFlash` 验证时的全局层 SM 饥饿！）。
2. **`Float64 DGKS AlphaEdit + 球面 k-means Cluster-WISE` 零反传侧记忆（`esm.py`）**：挂载于非尾声全局层边界（`L11, L17, L23`，严格遵照 `S2` 规则跳过贴近 `lm_head` 的末层 `L29`！），以 `threshold in [0.45, 0.60]` 实现零反向传播、零域外漂移（`< 1e-12` 零空间泄漏）的特定代码库/芯片 PDK 规则热插拔。

#### Tier X：明确舍弃项（严禁引入 `Gemma 4.1`）
- `hssd.py` (`13,255` 行负向消融)、`QED` 与 `Soft Neg-Eigval`（实证零增益）、`hf_custom_modeling.py` 字符串拼接大文件、未压缩 `int64` `BucketIndex`、单均值向量 `WISE @ 0.85` 门控，以及对高亲和度 MoE 专家做离线非同策 SFT 或混入高比例闲聊语料的训练配方。

---

### 4.2 从 `Gemma 4.1` 反向移植至 `Qwen3.6-35B-A3B-Loop60` 的破局清单

| `Gemma 4.1` 源模块 | 反向移植至 `Loop60` 的落点 | 解决 `Loop60` 的核心痛点与预期定量收益 |
| :--- | :--- | :--- |
| **[turbo_engine.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/turbo_engine.py) + [nvfp4_qat.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/nvfp4_qat.py) + [split_moe_trainer.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/split_moe_trainer.py)** | 替代 `quant_autograd.py` + `HotExpertDeltas` 训练路径 | 解锁 `32.212B` 路由专家的**原生分片 `Block16FP8Master + NVFP4 STE QAT + Batched3DExpertApollo`**（支持冻结浅层 + 深层 `Top-M` 专精专家直接原地更新，零外部钩子开销），彻底打破冻结基座天花板。 |
| **[SPECULATIVE_MIDDLE_LOOP_PLAN.md](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/docs/SPECULATIVE_MIDDLE_LOOP_PLAN.md) (`DFlash-DSpark-Loop` + `FR-Spec` + `SpecLoop MoRD`)** | 接入 `src/qloop/train/rl.py` Rollout 与 `infer/engine.py` | 消除 `GRPOTrainer` 串行逐词元采样瓶颈，将 `64L` 在线 Rollout 与 `GUARD` 基准评测提速 **`6x ~ 9x`**，使 `Stage U7` 及后续多轮 RSI 可在单卡数小时内跑完数百步充分收敛。 |
| **[middle_layer_loop.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/middle_layer_loop.py) + `DualLoopCacheManager` + `Pass1ToPass2KVForwarder (B-KV1)`** | 精简 `loop.py` + `lsa.py` 缓存代理层 | 用 `~400` 行清晰的双缓存/共享缓存控制器与 RoPE 等变零空洞 KV 转发替代数千行多层代理包装，同时支持长序列预填充 `80%` 简单词元免跑第 2 遍（预填充提速 `~1.3x`）。 |
| **[multi_harness_agent_env.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/multi_harness_agent_env.py) + [inkling_loop_rsi.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/inkling_loop_rsi.py)** | 升级 `src/qloop/env/agent_harness.py` | 引入真实 `omp v18.20+` `[PATH#TAG]` 无行号漂移补丁引擎、盲盒多文件 Git 仓库症状排障、有状态 Linux 容器排障与分层 `WiSE-FT` 同策自蒸馏，助推 `Loop60` 从“薛定谔的猫”一举跨入全基准实证收敛态。 |
