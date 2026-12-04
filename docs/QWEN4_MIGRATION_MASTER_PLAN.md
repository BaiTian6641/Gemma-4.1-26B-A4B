# Qwen4-35B-A3B-NVFP4 全栈 RSI、活人感升级与 1M 上下文迁移总方案

> **决策锚点**: `Q27.1`（见 [DESIGN_TRACKER.md](DESIGN_TRACKER.md)） | **状态**: 架构终版定稿（含 `64L` 边缘友好中层循环 + `SpecLoop` $\otimes$ `DSpark` + 完全迁移 Gemini 4 活人对话风格），立即启动 `Phase Q0 -> Q5`
> **目标基座**: `local-inference-lab/Qwen4-35B-A3B-NVFP4`（已拉取至 `192.168.8.235:work/models/Qwen4-35B-A3B-NVFP4`，全盘 `45.62 GB`）
> **核心理念**: **保留并升级本项目沉淀的全部 12 份设计资产（芯片全栈 RSI、8 赛道前哨与多框架 SWE GUARD RSI、4 支柱视觉美学 RLRF、UW-Madison `ESL 118 + InterEGR 397` 生成与全局监管 RSI、实时联网抗投毒检索 RSI、以及零外师蒸馏完全迁移 Gemini 4 鲜活邻家对话风格）**，全面迁移至 **`Qwen4-35B-A3B-Loop64`**（原生 `1,048,576` 1M 上下文 + 3:1 GDN/QSA 稀疏注意力 + 256 专家 MoE + 4 流 HC + CPU Engram PLE + **边缘友好 `40L -> 64L` 零新增专家循环** + **`SpecLoop` $\otimes$ `DSpark` 双轴正交投机加速**）。

---

## 1. 为什么迁移到 `Qwen4-35B-A3B-NVFP4`：实机架构探针与基线对账

### 1.1 实测权重与张量物理账本（`192.168.8.235` 真机扫描）

对 `work/models/Qwen4-35B-A3B-NVFP4/model.safetensors.index.json`（共 `124,417` 个张量、`45.62 GB`）逐张量统计如下：

| 子系统模块 | 参数/存储体积 | 量化精度格式 | 架构角色与迁移核心优势 |
| :--- | :---: | :--- | :--- |
| **`engram_ple_L2` (CPU 卸载 N-gram 表)** | `20.52 GB` | `F8_E4M3` 表 + `BF16` 门控/conv1d | 100% 驻留 62 GiB DDR5，**零 GPU 显存占用**；训练期永久冻结，天然充当零遗忘词法/事实外部记忆库 |
| **`moe_experts_256x40` (40 层 x 256 专家)** | `19.73 GB` | ModelOpt `NVFP4` (`U8` + `F8_E4M3` + `F32`) | 每层 256 专家（Top-8 激活，`d_moe=512`），专家粒度为 Gemma 4 的 **2 倍**，极其适合细粒度专精专家子空间隔离 |
| **`embed_and_lm_head` (248,320 词表)** | `2.03 GB` | `BF16`（非绑定输入/输出头） | 词表较 Gemma 4 略小且独立解耦，便于保护词法输入同时精调输出语态 |
| **`linear_attn_30L` (30 层 Gated DeltaNet)** | `1.05 GB` | `MXFP8` (`g=32`) + `BF16` 状态参数 | 占全网 **75%**（3:1 混合），**任意 1M 上下文下循环状态恒为 ~63 MB ($O(1)$ 内存)** |
| **`vision_encoder_27L` (27 层 ViT)** | `0.89 GB` | `BF16` (`d=1152 -> 2048`) | 原生支持高分辨率多模态版图 PNG、4 面板 PnR 热力图与 16:9 幻灯片视觉审计 |
| **`hyper_connections` (4 流超连接)** | `0.69 GB` | `BF16` (`hc_count=4, lowrank=256`) | 原生预训练内建 4 流残差混合，省去外挂循环初期的信号失配冲击 |
| **`shared_expert_and_router`** | `0.29 GB` | `BF16` (`shared=512`, `gate=256`) | 全程高精更新，严禁低秩压缩路由器 |
| **`full_attn_10L` + `sparse_indexer_10L`** | `0.31 GB` | `MXFP8` + `BF16` QSA Indexer | 全网仅 **10 层**（`L3,7,11,15,19,23,27,31,35,39`）全局注意力，`H_kv=2, D=256`，内建 `indexer_budget=2048` 稀疏选择 |
| **`mtp_spec_head` (原生混合 MTP 层)** | `0.11 GB` | `BF16` (`Qwen4ExpMTP`) | **开箱即用的原生投机解码头**，免去冷启动训练草拟器即可把 vLLM Rollout 推向 `130-160+ tok/s` |
| **非专家 GPU 活跃主干总计** | **`5.37 GB`** | 混合 `MXFP8 / BF16` | **比 Gemma 4 (`6.8 GB`) 更轻量！** |

### 1.2 同硬件同评测器基线跃迁实绩

| 实测指标 | `Base Gemma-4-26B-A4B-NVFP4` | `Gemma 4.1 v6-b` (42L) | **`Qwen4-35B-A3B-NVFP4` (零微调起点)** | 迁移增益 |
| :--- | :---: | :---: | :---: | :---: |
| 双卡工作站单路解码 (`BS=1`) | `~26 tok/s` | `19.6 tok/s` | **`80.5 tok/s`**（4 并发 **`222.4 tok/s`**） | **4.1x** |
| 官方 `VerilogEval v2 (N=156)` | `57.05% (89/156)` | *(BS>1 mask bug)* | **`67.31% (105/156)`** (`0 missing_module`) | **+10.26 pp** |
| `SiliconBench-Omni flagship12` | — | `0/12` 严格 (`3/12` 核心) | **`5/12 (41.67%)` Zero-Hint A0 一次通过** | **七维分 46.85** |
| 多模态视觉定制门版图 (`NAND2`) | — | `FAIL (LVS 0T)` | **`PASS A0` (`DRC=0, LVS=4T, 1854B GDS`)** | 质变级能力 |
| 原生上下文上限与 1M FP8 KV | `262K` (`3.5 GiB` @256K) | `262K` | **`1,048,576 (1M)`（全 1M 仅 `10.4 GiB` FP8！）** | **4x 窗口** |

---

## 2. 全仓库资产迁移矩阵（约 85% 零重写直接复用，仅 7 个底层文件需适配）

对全仓 46 个 `src/gemma41/*.py` 模块及 12 份 `docs/*.md` 规范逐一审计，形成精确迁移分工：

### 2.1 零重写直接复用模块（39 个核心文件，100% 模型无关）
1. **全栈芯片评测与多模态 MCP 引擎**：`siliconbench_eda/*` 全部 20 个文件（80 题 6 阶段、Verilator/Yosys/ABC、Calma GDSII 6.0、DRC/LVS/PEX/PNG、12 工具 JSON-RPC 2.0 `OmniEDAMCPServer`、7 维雷达、6 阶段淘汰门禁）。
2. **芯片体系结构与物理版图 RSI**：`chip_arch_accelerator_rsi.py`（A1..A7 + 4 面板 OKLCH 架构画布 + Verilator 微模块）与 `chip_layout_multimodal_rsi.py`（`RTX 5070 Ti` `TorchPlaceSurrogate` + `/dev/shm` `OpenROAD/OpenSTA` + G1..G5 + Shift-Left Retiming + 4 类跨域数学同构）。
3. **动态规则进化与多框架 SWE/Terminal 沙盒**：`guard_rsi.py`（Soft-HURT、Directional Regret、`[iff]` 规则钉死、8 轴 `ConversationalFeelTracker`、`DecontaminationScanner`、`auto-antislop` FTPO 分支定位）、`multi_harness_agent_env.py`（`oh-my-pi`、`Codex`、`DeepSeek`、POSIX bash、4 角色 RTL PPA）、`inkling_loop_rsi.py`（8 类盲测多文件 Git 仓库 + 6 类有状态容器 + 线框图 UI-to-Code + BPE 拼写兄弟集）。
4. **UW-Madison 沟通伦理与全局监管 RSI**：`uw_comm_ethics_rsi.py`（`ESL 118` + `InterEGR 397` 五大任务族 + 6 维扩展追踪 + 全局 `InterEGRSupervisoryGovernor` 与 `OpenCode` 散文焚毁器）。
5. **实时联网检索与抗虚假信息 RSI**：`web_research_rsi.py`（`LiveWebSearchTool` + 5 类对抗虚假信息与 HTML/CSS 提示注入防御 + `BenchmarkContaminationFirewall` + `EvidenceLedger`）。
6. **数据混排、通用优化器与官方评测框架**：`rolling_shuffle.py`（4 级 MoE 安全确定性混排 + 350 GB 滚动盘）、`corpus_builder.py`、`apollo_optimizer.py`、`nvfp4_qat.py`、`benchmark_sandboxes.py`、`official_upstream_benchmarks.py`、`sandbox_verifiers.py`、`hf_publisher.py`、`common.py`。

### 2.2 需定向适配 `Qwen4Exp` 的 7 个底层引擎文件（新建干净适配层 `src/gemma41/qwen4_engine/`）

| 原 Gemma 4 模块 | Qwen4 迁移目标与技术要点 |
| :--- | :--- |
| `full_gemma4_loader.py` | 新建 **`qwen4_loader.py`**：使用 `transformers.models.qwen4_exp.Qwen4ExpForConditionalGeneration` + `Qwen4ExpConfig`（已实证 1,227/1,312 键精准匹配），将 `engram_ple_L2` (`20.52 GB`) 映射至 CPU 冻结表，将 40 层 `256` 专家加载为只读 `NVFP4` 基础库 + 可训练专精专家 `Block16FP8Master` 增量槽。 |
| `split_moe_trainer.py` + `turbo_engine.py` | 新建 **`qwen4_split_moe.py`**：将 `turbo_engine.py` 的 3D Triton `NVFP4-STE`、`SM120` Grouped GEMM 与 `Batched3DExpertApolloOptimizer` 参数化至 `E=256, d=2048, d_moe=512, SwiGLU`（替换 Gemma 4 硬编码 `E=128, d=2816, d_moe=704, GeGLU`），支持 `L0..L11` 只读零漂移 + `L12..L39` 静态锁定的 `Top-32..64/256` 专家更新。 |
| `coat_gemma.py` | 泛化为 **`coat_qwen4.py`**：支持 `SwiGLU`（`SiLU(gate) * up`）、`GatedDeltaNet` 线性注意力块与 `4x8K` 宏分段激活检查点（复用 `Loop60` 验证的 `-3.28x` GDN 激活显存压缩）。 |
| `frontier_eval.py` | 新建 **`qwen4_vllm_actor.py`**：通过原生 `vllm 0.35.0rc1`（`PP=2 (24,16)` + `MTP` + `qwen4` tool parser + `s1` 防截断保底 + 多模态 base64 图 + `--kv-offloading-size` 1M 上下文）替代慢速 PyTorch 串行 Rollout，推理吞吐提升 **10x+**。 |
| `middle_layer_loop.py` + `speculative_middle_loop.py` + `dflash_loop_drafter.py` | **迁移升级为 `qwen4_loop64_specloop_dspark.py`（主循环严格锁死 64 层 + 数理专责子块定向潜空间微循环 `SpecLoop-MP` + `SpecLoop` $\otimes$ `DSpark`）**：<br/>1. **主三明治循环严格 64 层（边缘计算友好，0 新增专家存储）**：沿用 `Loop60` 实证最优拓扑 **`Prelude [0..11] (12L) + Core [12..35] x 2 (48L) + Coda [36..39] (4L) = 64 等效层`**（入环 `L11` 与出环 `L35` 精准落在 QSA 全注意力锚点上），叠加零冲击 FP32 残差门控 + `Loop60` 实证 `+6.8 sigma` 的 **`Pass2RouterAdapter (r=32)`** + `mHC` 非扩张球投影；1M 上下文下 `Pass-2` 仅涉及 6 个 QSA 层（配合 `B-KV1` / `SharedKVView` 维持 `1.0x` KV 零膨胀！）。<br/>2. **数理专责层因果探针定位与定向潜空间微循环（`SpecLoop-MP`, `Q27.2`）**：在 `Phase Q1` 启动前，对 `Qwen4-35B-A3B` 执行逐层因果归因扫描（对比 $\mathcal{D}_{\text{Math/Physics}}$：数理证明、Elmore RC/2D 泊松/基尔霍夫 PDN/Roofline/排队论公式推导，vs $\mathcal{D}_{\text{General}}$：日常对话与常规语法），通过**逐层隐藏态曲率增益 $\|\Delta h_l\|_2$ + 逐层因果敲除困惑度跳变 $\Delta \text{NLL}_l$ + 差分专家亲和度 $A_{l,e}$** 实证锁定负责数学与物理推理的 **1–2 个 4 层 QSA 锚定超块 $\mathcal{L}_{\text{MP}} = [l_s, l_e] \subseteq [12, 35]$**（仅 4–8 物理层）。仅当门控检测到高曲率数理/物理推导词元（$s_t^{\text{MP}} \ge \tau_{\text{MP}}$，约占 `10%–20%` 词元）时，在 $\mathcal{L}_{\text{MP}}$ 上执行 1 次额外潜空间精炼（零初始化 $\alpha_{\text{MP}}$ + `mHC` 非扩张球投影 + `Pass3RouterAdapter (r=32)` + `B-KV1` 零空洞前传 + 并行 Picard 验证），日常对话与普通代码保持 `0` 额外延迟，整体边缘均摊算力增幅 `< 1.5%`！<br/>3. **双轴正交极速加速**：`Phase Q0` 先在原生 40L vLLM 上开 `Qwen4ExpMTP + flashinfer-cubin` 立享极限 Rollout 吞吐；`Phase Q1–Q4` 上线 64L 循环后，全面部署 **深度轴 `SpecLoop`**（$\hat{\mathcal{F}}_\phi$ + `MoRD` 75%–85% 简单词元跳 Pass-2 + `SpecLoop-MP` 条件数理微循环 + `B-KV1` + `28L` 因果后缀增量验证 `-56.25%`）$\otimes$ **时间轴 `DSpark`**（5 层并行块主干 + `<35 us` 秩-256 马尔可夫头 + 动态存活截断 $B_{\text{eff}}$ + `FR-Spec` Top-32K FP8 热词头，常驻 `RTX 5070 Ti 896 GB/s`），把 64L 模型压缩至超越原版 40L 的边缘实时推理体验！ |

---

## 3. 双 Blackwell 工作站（40 GB + 62 GiB DDR5）与 Colab G4（96 GB）内存安全训练与双模闭环

### 3.1 破解 `62 GiB DDR5` 关键瓶颈：外科手术分层冻结 + 专精专家子空间

实机账本暴露了一个关键物理约束：`engram_ple_L2` 占 `20.52 GB`，若对全部 `40 x 256` 专家无差别展开 FP8 主权重（`34.2 GB`），`20.52 + 34.2 = 54.7 GB` 将逼近工作站 `62 GiB` DDR5 上限且诱发灾难性遗忘。结合我们此前在 `v5/v6` 和 `Loop60` 验证的**分层防遗忘黄金定律**，在 Qwen4 上实施更彻底的外科隔离：

1. **永久冻结层（`lr = 0.0`，`0.0` 比特量化漂移）**：
   - **`engram_ple_L2`（20.52 GB）**：100% 冻结驻留 CPU，保护全部预训练世界知识与词法 N-gram 记忆；
   - **`embed_tokens` + `L0..L11`（前 12 层全部主干与 `12 x 256` 专家，`5.92 GB` 只读 NVFP4）**：保护底层语法、BPE 子词拼写（`strawberry` 族）、代码词法与 Engram 注入接口；
   - **`L12..L39` 中其余 `192–224 / 256`（`75%–87.5%`）通用专家**：保持只读 NVFP4，**无需 FP8 主权重副本、零 APOLLO 状态、零漂移**！
   - **`vision_encoder_27L` 前 23 层**：冻结通用视觉特征提取器，仅以 `0.20x` 低学习率微调顶层 4 块空间关系自注意力与 `merger` 投影器（专攻芯片版图 4 联图、UI 截图与幻灯片几何）。
2. **精准解冻的可训练参数子空间（总主权重 + APOLLO 优化器仅占 `3.8 – 6.2 GB`！）**：
   - **按域标定的 `Top-32..64 / 256` 专精专家**（`L12..L39` 共 28 层）：通过差分路由亲和度 $A_{l,e}$ 划分为正交专家槽位——例如芯片/EDA 占 `16/256`、SWE/代码/MLIR 占 `16/256`、UW 沟通/活人感/美学占 `16/256`、1M 长程推理/Web 核验占 `16/256`；
   - **高精 Exact AdamW 组**：`L12..L39` 的 `mlp.gate` 路由器、`shared_expert`、`hyper_connections` (`0.25x` LR + `WiSE-FT` 锚)、`QSAIndexer`（长程稀疏检索微调）以及 `lm_head`（受语态正交子空间投影保护）。

### 3.2 显存与内存全景预算对比

| 运行模式与主机 | GPU 显存占用 | 主机 DDR5 占用 | 吞吐 / 上下文上限 |
| :--- | :--- | :--- | :--- |
| **模式 A：Rollout / MCP 代理 / GUARD 评测**（`192.168.8.235` `vllm serve PP=2 (24,16)`） | `PRO 4000`: `~21.5 / 24.5 GiB`<br/>`5070 Ti`: `~14.7 / 16.3 GiB` | `20.5 GB` Engram + `10.4 GB` `--kv-offloading-size` 1M KV = **`~31 / 62 GiB`** | **`80.5–150+ tok/s`** (MTP + `flashinfer-cubin`)，最高 **`1M`** 上下文 |
| **模式 B：Split-Memory NVFP4-QAT + APOLLO 巩固训练**（`192.168.8.235`） | `PRO 4000`: 主干 `5.4 GB` + COAT 激活 `9.5 GB` + 缓冲 `4.5 GB` = **`19.4 / 24.5 GiB`**<br/>`5070 Ti`: `L12..L39` 热专家常驻 + `TorchPlaceSurrogate` = **`12.5 / 16.3 GiB`** | `20.5 GB` Engram + `10 GB` 冷 NVFP4 专家 + `5.5 GB` 专精 FP8 Master/APOLLO = **`~36 / 62 GiB`** | `8K–32K` 打包训练，`0` OOM |
| **模式 C：Colab `G4` (`RTX PRO 6000 Blackwell 96 GB`) 全速巩固** | 全量 GPU 权重 `23.4 GB` + 专精 Master/APOLLO `6.0 GB` + 激活/KV `28 GB` = **`~57.4 / 96 GiB`** | `20.5 GB` Engram | **全 HBM 零 PCIe 换页**，原生 `64K–128K` 长上下文训练 & 全 HBM **`1M`** 推理 |

### 3.3 双模闭环工作流（彻底终结 `Loop60` 的 48 分钟串行采样瓶颈）

1. **Step 1（极速 Rollout 与多轮 MCP 探索期）**：启动 `vllm serve`（开启 `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`、`--reasoning-parser qwen4`、`--enable-auto-tool-choice --tool-call-parser qwen4`、`--kv-offloading-size 12`），以 **`222–400+ tok/s`** 并发驱动全部 9 条 RSI 赛道（含 12 工具 `OmniEDAMCPServer` 多轮交互、Docker/Podman/Verilator/OpenROAD/Playwright 沙盒执行、`InterEGRSupervisoryGovernor` 过滤与 `GUARD Soft-HURT` 门控）。
2. **Step 2（同策自蒸馏与 FTPO/ORPO 权重巩固期）**：暂停/休眠 vLLM（`--enable-sleep-mode` 或干净停止释放显存），拉起 `qwen4_split_moe.py` 执行同策验证轨迹自蒸馏 + 反 AI 腔 `FTPO/ORPO` + `WiSE-FT` 阻尼锚定，用 `< 32 MB` 内存的 `StreamingSafetensorsWriter` 在 `< 60s` 内导出标准 ModelOpt `NVFP4 + MXFP8` 权重，直接热切回 `vllm serve` 进入下一轮！

---

## 4. 全域九大 RSI 协同架构（一个都不能少，统一接入 `GuardRSIEngine`）

遵循 `35% / 25% / 40%` 防遗忘与跨域同构混排原则（通过 `WindowedSampleMixer` v2 4 级确定性混排进入每个 `grad_accum=16` 宏批次），九大 RSI 域共用统一的 `GuardRSIEngine` Soft-HURT 铁闸（`lambda_hurt = 2.5`，`PinnedRegressions == 0`）与 `DecontaminationScanner` 零污染防火墙：

| 赛道编号 | RSI 领域与模块 | 核心闭环机制与硬件加速 | 严格零污染留出评测基准 |
| :---: | :--- | :--- | :--- |
| **1** | **全栈芯片设计（多模态 + MCP 版图 + 架构 + PnR）** | 接入 12 工具 `OmniEDAMCPServer` 实操闭环（攻克 Qwen4 单轮盲算格点与 EM 误差）+ `chip_arch_accelerator_rsi` (A1..A7) + `chip_layout_multimodal_rsi` (G1..G5 + `RTX 5070 Ti` `TorchPlaceSurrogate` + `OpenROAD/OpenSTA` + 4 类数学同构) | `SiliconBench-Omni v2.0` (80 题，严禁训其 Canary/原题)、`VerilogEval v2`、`CVDP`、`ChiPBench`、`ISPD/ICCAD` |
| **2** | **多框架自主 SWE 与有状态容器排障** | `multi_harness_agent_env.py`（`oh-my-pi` `[PATH#TAG]`、`Codex` V4A、`DeepSeek` `str_replace_editor`、POSIX bash）+ `inkling_loop_rsi.py` 盲测多文件 Git 仓库与容器 | `SWE-bench Verified`、`SWE-bench Pro`、`DeepSWE`、`Terminal-Bench 2.0 / 4.1` |
| **3** | **编译器 IR (`MLIR / IREE / CIRCT`) 推理** | 局部 `mlir-opt` / `circt-opt` 等价变换、语义分歧反例与 `FIRRTL <-> SV` 芯片编译器桥 | `mlirbench/MLIRBench` |
| **4** | **四支柱视觉美学与闭环渲染反馈 (`RLRF`)** | Web UI (`WebGen-Bench` train + OKLCH/APCA，禁蓝紫渐变)、SVG (`VectorGym` + `resvg`)、3D (`ThreeJS` + `SyncCraft` OKLCH `v25`) + Playwright 双视口 DOM 几何与 Qwen4 27L 视觉自评 | `ArtifactsBench`、`MMSVGBench`、`AesBench` |
| **5** | **UW-Madison `ESL 118` + `InterEGR 397` 生成式 RSI** | 冲突学术文献综合与反拼贴、可验算 `Pugh` 工程提案、`16:9` 零项目符号 `Assertion-Evidence` 幻灯片（Playwright + Qwen4 Vision 双审）、前 3 句 `BLUF` 高管摘要、零说教 `NSPE` 首席工程师伦理备忘录（双轮导师红线修订 -> 单轮内化） | 留出未见跨学科工程写作、幻灯片与伦理压力考题 + 10 项确定性验收测试 |
| **6** | **全局跨领域 `"监管 RSI"` (`InterEGRSupervisoryGovernor`)** | 横跨全部赛道，对所有入库技术解释执行四门硬审（8 维人味 + 定量诚实度反吹嘘/反骑墙 + BLUF 连贯 + 代码-数值零幻觉）；**100% 焚毁 `OpenCode / DeepSeek Flash` 外部教师散文**，由 Qwen4 原生重写 | `telemetry_mismatch == 0`, `epistemic_puffery == 0`, `teacher_prose_bytes == 0` |
| **7** | **实时联网检索、多源三角互证与抗投毒 RSI** | `web_research_rsi.py`（Live 检索 + 5 类版本漂移/冲突数字/HTML-CSS 提示注入/迷思反驳/传闻弃权）+ `BenchmarkContaminationFirewall` + `EvidenceLedger` 零幻觉引用锁 | 15 题对抗测试 + 实时 2026 文档核验 |
| **8** | **新增核心：`1M` 超长上下文实战与抗退化 RSI** | 见第 6 节：全仓芯片/软件/多标准 `128K -> 512K -> 1M` 跨文件依赖与冲突定位 + **"读 1M，记 2.5K"** 工作记忆压缩蒸馏 + 超长上下文后活人感防衰退门控 | 留出 `128K / 512K / 1M` RULER-for-Silicon 跨文件针与长程依赖考题 |
| **9** | **前沿数理上限 + 可靠性底线 + 2026 世界知识** | Fable 5.1 锐利 `<think>` + `OpenThoughts3` + `2025-2026` Entigraph 多视角反事实问答 + BPE 字符拼写兄弟集 | `HLE-Verified / Rolling`、`HFE family pass^4`（含 `strawberry` 族）、`2026` 知识审计 |

---

## 5. 完全迁移 Gemini 4 风格对话与“活人感 v3”（零外师蒸馏，100% 同策校准）

本迁移将我们在 Gemma 4.1（`Q6 / Q13 / Q18 / Q19 / Q25`）上反复验证的 **Gemini 4 鲜活“邻家好朋友”自然人感对话风格** **100% 完整迁移至 Qwen4-64L**（严格执行 `0` 外部闭源教师散文蒸馏，全部靠 Qwen4 同策自重写 + 反 AI 腔 `FTPO` + `ORPO` + `Human-Like-DPO` + 多轮平顺转向对驱动），并针对 Qwen 系列思考模型特有的四类机械病灶精准下药：

| Qwen4 特有机械病灶 | 根治机制（全部基于 Qwen4 同策自对比，**0 外部教师散文**） | 确定性门控指标 |
| :--- | :--- | :--- |
| **1. `<think>` 过度发散与自言自语死循环**（首测 8/12 题思考耗尽 6K 词元未出代码！） | 1. **双模式自适应开关**：日常闲聊、简短问答与明确轻量指令以 `30%` 比例强制走 `enable_thinking=False` 瞬时直答；深度工程题走 `enable_thinking=True` 且要求第一人称紧凑内省；<br/>2. **移植 `Loop60` `SI-RSI` 的 `_detect_loop_onset` + 有界词元级 `SLAP` 负向损失**：精准惩罚 `<think>` 中反复自我怀疑（*"Wait, let me double check again..."*）与 n-gram 绕圈起点，不伤正常短周期公式。 | `rep_4gram <= 0.08`, `backtracks <= 4`, `<think>` 截断率 `< 2%` |
| **2. 中英双语公文腔、粗体三分点与“综上所述/需要注意的是”八股** | 1. **中英双语 `auto-antislop` + `FTPO` 末词元外科手术**：抑制 *"综上所述"*、*"值得注意的是"*、*"显著提升"*、*"赋能"*、*"delve"*、*"tapestry"* 及无端嵌套 `1. **xxx**：` 模板；<br/>2. **移植 `Loop60` `sirsi.py` 中英双语反死人感平局打破器**（仅作用于 `</think>` 之后且 `not all_fail` 样本）；<br/>3. **8 轴 `ConversationalFeelTracker` + 6 轴 `UWCommEthicsTracker` 条件耦合**：日常轻松聊天保持 `100%` 邻家好朋友松弛感，硬核技术论述自动切换 `InterEGR 397` 量化诚实与可操作切换阈值。 | `base_8axis_feel >= 0.97`, `slop_prob <= 0.12`, 无数据最高级 `== 0` |
| **3. 读完 `64K–512K` 长文档/日志后“语态塌陷”退化为复读摘要机** | **新增 `Long-Context Voice Retention` 同策偏好对**：专门在 `64K–256K` 原始芯片日志/代码库输入后，对比 Qwen4 自然直击要害的首席工程师同事回复（`chosen`）与机械罗列长篇大论的 AI 摘要腔（`rejected`）做 ORPO/FTPO 强化。 | `>= 64K` 上下文后 `Feel >= 0.95` |
| **4. 外部代码引导污染与多轮纠偏卑微道歉** | 1. **三道正交隔离屏障**：`InterEGRSupervisoryGovernor` 100% 焚毁 `OpenCode / DeepSeek Flash` 散文，仅保留通过沙盒验证的纯补丁/工具调用；<br/>2. **语态主子空间正交梯度投影**（`r_v = 32`）+ **原对偶 KL 语态护栏**（$\epsilon_{\text{voice}} = 0.015\text{ nats}$）；<br/>3. **零卑微多轮转向**：拦截 *"非常抱歉之前的疏忽"*，直接平实交付修正结果。 | `teacher_prose_bytes == 0`, `GROVELING_APOLOGY == 0`, `WOODEN_DEFENSE == 0` |

---

## 6. 充分利用 `Qwen4` 原生 `1M` (`1,048,576`) 上下文的架构与训练设计

不同于在 `262K` 模型上硬外推，`Qwen4-35B-A3B` 的 **30 层 Gated DeltaNet + 10 层 `QSAIndexer (budget=2048)` + `rope_theta=10M`** 天生就是为 1M 上下文而造。我们要把 **1M 原生能力** 与 **`Write-as-You-Go` 紧凑工作记忆** 结合成“**吞得下 1M，记得住 2.5K**”的超级范式：

### 6.1 精确 1M 上下文 KV 账本与分级卸载策略

| 上下文跨度 | 30 层 GDN 循环状态 | 10 层全注意力 FP8 KV | 10 层 QSA Indexer FP8 KV | **总上下文状态体积** | 运行位置（双卡 40GB 工作站 / 96GB G4） |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`32K`** | `0.06 GiB` | `0.31 GiB` | `0.01 GiB` | **`0.38 GiB`** | 100% GPU 常驻 |
| **`128K`** | `0.06 GiB` | `1.25 GiB` | `0.04 GiB` | **`1.35 GiB`** | 100% GPU 常驻（双卡工作站直接开！） |
| **`256K`** | `0.06 GiB` | `2.50 GiB` | `0.08 GiB` | **`2.64 GiB`** | 100% GPU 常驻（工作站 `BS=1` 轻松装下！） |
| **`512K`** | `0.06 GiB` | `5.00 GiB` | `0.16 GiB` | **`5.22 GiB`** | 工作站开启 vLLM `--kv-offloading-size 8`；G4 全 GPU |
| **`1M (1,048,576)`** | **`0.06 GiB`** | **`10.00 GiB`** | **`0.31 GiB`** | **`10.37 GiB`** | **工作站开启 vLLM `--kv-offloading-size 12`（走 62 GiB DDR5，每步 QSA 仅取 `<=2048` 稀疏槽约 `20 MB` = `~0.8 ms`！）；Colab G4 100% 全 HBM 常驻！** |

### 6.2 四大真正发挥 1M 上下文威力的高价值 RSI 场景（告别“大海捞针”玩具题）

1. **全芯片 / 全 SoC 整库直吞（`200K–800K` Tokens）**：把完整超标量核（RV64IMAC + RVV 1.0 + L1/L2 + AXI4/TileLink + SDC + 完整 OpenSTA/Verilator 日志 + PDK TechLEF/DRM 手册片段）一次性喂入，训练跨 50+ 文件追踪隐蔽时序违例、CDC `set_false_path` 冲突、位宽不匹配与宏引脚朝向错误。
2. **整仓企业级 SWE 诊断（`128K–512K` Tokens）**：一次性吃下大型仓库核心源码 + Git Commit 历史 + 全量 pytest/CI 报错轨迹，彻底根治 `SWE-bench Verified / Pro` 中因盲人摸象式局部 grep 引发的 `patch_applied=false` 探索瘫痪。
3. **多文献/多标准交叉核验（`200K–900K` Tokens）**：一次性喂入 15–30 篇论文/芯片规格书/官方 Changelog（`ESL 118` + `InterEGR 397` + `WebResearch`），执行零幻觉跨文档条款对照、数值一致性核查与冲突消解。
4. **“读 1M，记 2.5K” 混合记忆范式（Unifying 1M Context + Write-as-You-Go）**：
   - **长上下文摄入期**：用 Qwen4 原生 `256K–1M` 窗口无损吃透海量一手原材料；
   - **长航时执行期**：将验证过的关键决策、精确 EDA/测试指标与剩余风险实时浓缩进 `<= 10 KB`（`~2.5K` tokens）的 `STATE_LEDGER.json` + `LAB_NOTEBOOK.md` 并封存检查点——既享有 1M 无损全局视野，又让数十轮工具调用维持极速低延迟与抗上下文腐烂！

### 6.3 渐进式长上下文训练梯队（零 OOM 保护 `1M` 原生外推性）

- **Stage 1（双卡工作站）**：`8K -> 16K -> 32K` 分层打包训练（采用 `Loop60` 验证的 **`4x8K` GDN 宏分段检查点**将线性注意力激活显存压缩 `-3.28x`，保持 `QSAIndexer` 稀疏路由校准与 `rope_theta=10M` 不变）；
- **Stage 2（长程巩固 / Colab G4 96GB）**：`64K -> 128K` 专项长上下文跨文件芯片/SWE/文献综合与长上下文后活人感巩固（含 `SuffixReplay` 跨会话续接测试），并在 `256K / 512K / 1M` 上执行留出 RULER-for-Silicon 零退化验收！

---

## 7. 350 GB 工作站磁盘滚动账本与分阶段迁移路线图（`Phase Q0 -> Q5`）

### 7.1 工作站磁盘账本（严格恪守 `work/ <= 350 GB` 铁律）

| 目录池 | 当前占用 | 迁移期规划上限 | 滚动清理策略 |
| :--- | :---: | :---: | :--- |
| `work/models/Qwen4-35B-A3B-NVFP4` | `45.6 GB` | `46.0 GB` | 只读基座基准（永久保留） |
| `work/checkpoints/slot_qwen4_{0,1}/` | `0 GB` | `92.0 GB` (`2 x 46 GB`) | 2 槽位乒乓轮转，推送私有 `TassP0lar/Qwen4-35B-A3B-Omni-RSI-ckpt-{a,b}` 验证 SHA256 后清理旧槽 |
| `work/rolling_shards/` | `~18 GB` | `45.0 GB` | `RollingShardCache` 4 GB 分片租借，消费即逐 |
| `work/tools/` + `work/sandboxes/` + `work/reports/` | `~22 GB` | `35.0 GB` | EDA (`Verilator`/`Yosys`/`OpenROAD`), Playwright, Harbor 容器 |
| 历史 Gemma 4.1 资产（按需归档释放） | `~107 GB` | `<= 45 GB`（保留 `v6-b` 最终槽；旧 `v4/v5` 已在 HF 备份，待确认后可轮出释放 ~65 GB） | 全量均已 SHA-256 备份至私有 HF 仓库 |
| **总计划峰值** | **`193 GB`** | **`~245–263 GB <= 350 GB`** | **始终留有 `>= 85 GB` 磁盘安全裕量** |

### 7.2 六阶段可证伪执行路线图（`Phase Q0 -> Q5`）

1. **`Phase Q0`（立即可行，零训练风险，~2 小时）— 满血 `vLLM` + 12 工具 `OmniEDAMCPServer` 闭环与 1M 实测**：
   - 安装 `flashinfer-cubin` + 启用 `Qwen4ExpMTP` 投机解码 + 开启 `--enable-auto-tool-choice --tool-call-parser qwen4` + 验证 `--kv-offloading-size 12` 下 `128K -> 256K -> 512K -> 1M` 真机吞吐与 RULER 精确度；
   - 编写 `scripts/eval_siliconbench_omni_mcp_agent.py`，让 `Qwen4-35B-A3B-NVFP4` 真正接入 12 工具 `OmniEDAMCPServer`（带 PNG 多模态回传）重跑 `SiliconBench-Omni flagship12`（目标：检验实时工具闭环把零微调基线从 `5/12` 推升至 `8-10/12`！）；
   - 在 `Qwen4` 上跑基线 **8 轴活人感 + `UW-Madison ESL 118/InterEGR 397` + `HFE family pass^4` + `WebResearch`** 全维摸底，精确记录迁移前基线画像。
2. **`Phase Q1`（训练底座落地与 Gate-0 门禁，~1 天）— `Qwen4` Split-Memory NVFP4-QAT + APOLLO + COAT 引擎**：
   - 实现 `src/gemma41/qwen4_engine/`（`qwen4_loader.py`、`qwen4_split_moe.py`、`coat_qwen4.py`、`qwen4_exporter.py`）；
   - 通过 Gate-0 全量真机单测：打包段隔离最大误差 `0.0`、3D Triton `NVFP4-STE` `SwiGLU` `256`-专家前反向误差 `< 0.008`、`L0..L11` 与未选中 `192/256` 专家 **`0` 字节漂移**、导出 ModelOpt `NVFP4+MXFP8` 后被 `vllm serve` 原生无缝加载且贪婪 Top-1 一致。
3. **`Phase Q2`（零污染全栈数据 + 1M 语料合成与 Gate-1，~0.5 天）**：
   - 复用 Gate-1 全部 23K–36K 洁净多领域分片，增补：芯片架构/版图第一性原理闭环轨迹（`A1..A7` + `G1..G5` + 4 类数学同构，严格排除 `SiliconBench` Canary）、`ESL 118 + InterEGR 397` 拷打与红线修订轨迹、`WebResearch` 对抗轨迹、以及 `32K–256K` 跨文件依赖与“读长记短”语料；经 4 级 `WindowedSampleMixer` 散列混排并过 `0` 泄漏审计。
4. **`Phase Q3`（Stage-1 专精巩固 + Stage-2 活人感 v3 `FTPO/ORPO` 对齐）**：
   - 标定 `L12..L39` 四个正交专家子空间（每层 `Top-64/256`），运行分层 `WiSE-FT` 锚定的专精巩固与双语反 AI 腔 / 反 `<think>` 绕圈 `SLAP` / 长上下文后语态保真 `FTPO + ORPO`；门禁：`Feel-8Axis >= 0.97`, `slop <= 0.12`, `HFE >= Base`。
5. **`Phase Q4`（多轮双模全栈 `GUARD RSI` — `vLLM` 极速采样 <-> Split-Memory 自蒸馏）**：
   - 执行 `4–6` 轮跨全部 9 赛道的闭环 `GUARD RSI`（所有技术说明必过 `InterEGRSupervisoryGovernor`，所有 `OpenCode` 散文 100% 焚毁），每轮通过双层 `Soft-HURT` 铁闸 + 通用零退化哨兵后巩固入权并同步私有 HF 乒乓仓。
6. **`Phase Q5`（全基准零污染终验、1M 压测与开源发布；可选 `SpecLoop` 研究分支）**：
   - 在全部官方基准（`SiliconBench-Omni v2.0` 全 80 题 6 阶段、`VerilogEval v2`、`SWE-bench Verified/Pro`、`Terminal-Bench 2.0/4.1`、`MLIRBench`、`HLE`、`HFE pass^4`、`ArtifactsBench/MMSVGBench/AesBench`、`128K-1M` RULER-for-Silicon、8 轴活人感 + 6 轴 UW 沟通伦理）上输出完整对账报告，导出发布 `TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4`！
