# Qwen4-35B-A3B 黑盒拆解统一总蓝图（`Q33`）：训练语料探针、层级动力学分化与社区开源 MoE 路由手册

> **Authoritative Community Dissection & Modding Blueprint (`Q33`)**: Fuses the 5-Phase / 6-Dimension Blackbox Dissection Protocol (`Min-K%++`, L2 Engram Ablation, Dual-Axis Routing Lift x Functional JSD, Static `W_gate / W_down` SVD Geometry, Auto-Interp Precision/Recall F1, Focused CLT/Top-k SAE, and `CSI` Causal Verification) with our empirically verified `Q29 / Q32` `Qwen4-35B-A3B-NVFP4` circuits (`4-stream mHC` Basal/Apical disentanglement, `L08` 3-hemisphere geometry, `L06.E212 / L06.E018` mirror servility split, `L26` wit switch, `L27` Master Eureka Hub, and live `vLLM` streaming telemetry hooks).

---

## 1. 实机核验的 Qwen4-35B-A3B 精确物理结构（0-Indexed）

所有坐标均已对照本机 `work/models/Qwen4-35B-A3B-NVFP4/config.json` 与 `model.safetensors.index.json` 逐键核实（零猜测）：

| 物理组件 | 精确 0-Indexed 坐标与规格 | 对黑盒拆解与社区魔改的决定性意义 |
| :--- | :--- | :--- |
| **总参数 / 激活参数** | 总计 `~56.0B`（`35.0B` 主干 + `20.5B` Engram PLE + `0.45B` 27L ViT + `2B` MTP）；单词元激活 `~3.0B-3.8B` | 20.5B Engram 放 DDR5 CPU 查表，35B 主干 NVFP4/FP8 单卡 24GB 或双卡 40GB 即可高速跑完全域采样 |
| **MoE 路由矩阵** | `40` 层（`L00..L39`），每层 `256` 路由专家（`Top-8` 激活，稀疏度 `3.125%`）+ `1` 共享专家 = **`10,240` 路由专家 + `40` 共享专家** | 极高稀疏度赋予专家极强的细粒度单义性；`shared_expert` 吸收通用残差，路由专家承担语义与操作特化 |
| **3:1 混合注意力节律** | `10` 个 4 层 Superblock（`SB0..SB9`）：`30` 层标量 `GDN-1`（`linear_attn`）+ `10` 层全局 `QSA`（**`L03, L07, L11, L15, L19, L23, L27, L31, L35, L39`**） | 专家分化呈严格 4 层周期节律；跨 Superblock 转移矩阵 $P(E_{\ell+4,j} \mid E_{\ell,i})$ 专抓 QSA 长程接力 |
| **Engram PLE 表** | **0-Indexed `L01`**（1-Indexed 第 2 层，`layers.1.ple`，128 分片 Bigram+Trigram `ngram_embedding`） | 将 `layers[1].ple` 输出乘 `0.0` 即可执行 **1 行零侵入 Engram 消融对照**，分离“死记词表”与“深层推理” |
| **4 路 `mHC` 残差流** | `hc_count=4`，`hidden_size=2048`（总流宽 `8192`），已实证分化为 **Basal `[s0, s1]`（语感/情绪/习惯）** vs **Apical `[s2, s3]`（事实/符号/逻辑）** | 每个专家增加 **`basal_apical_write_ratio`** 字段，社区魔改前一眼看清改它动的是“语气”还是“事实逻辑” |
| **词表与推理档位** | `vocab_size=248,320`，原生 `1M`（QSA），支持 `reasoning_effort`（`off/low/high/xhigh`） | 固定同一题切换 `reasoning_effort`，精准分离“快直觉专家”与“慢 `<think>` 规划/回溯/校验专家” |

---

## 2. 已实证基线成果（`Q29` + `Q32`）与本蓝图的五大增量升级

我们已完成的部分（见 [`QWEN4_AFFECTIVE_AND_COGNITIVE_CIRCUIT_ATLAS.md`](QWEN4_AFFECTIVE_AND_COGNITIVE_CIRCUIT_ATLAS.md) 与已公开 Apache-2.0 路由表 [`configs/qwen4_35b_directed_rsi_expert_table.json`](../configs/qwen4_35b_directed_rsi_expert_table.json)）：
- 跨版本（`v3 -> v4`）跨卡验证 96.0% 复现的 8 域路由特化、`L08` 三认知半球（93.8% LOOCV）、`L26` 幽默共情因果开关、`L27` 总顿悟枢纽、`SB6-SB8` Silicon/RTL 因果主导、`278` 纯讨好 vs `463` 自信共情镜像拆分（`L06.E212` vs `L06.E018`），以及 10 层权重谱证实 `3,853` 个“暗专家”并非死权重（`0/320` 范数坍缩）。

本 `Q33` 蓝图补齐 **五大高价值缺失维度**，将路由表从“训练定向路由表”升级为 **“社区可交互、可因果复现的完整黑盒解剖手册（Schema v3）”**：
1. **输入 Routing Lift x 输出 Functional JSD（Logit Lens）双维分离**：严格区分 *Semantic-Domain*（领域语义专家）与 *Operational-Syntax*（括号闭合、`<=`、JSON 转义等操作型专家）。
2. **`L01`（第 2 层）20.5B Engram 剥离对照 + Tier 1-4 角落知识**：按维基热度和合成伪实体基线，标出每类冷门知识是 `Engram-Anchored Fact` 还是 `Deep-MoE Internalized Knowledge`。
3. **全量 `10,240` 专家静态权重几何（零 GPU，纯 CPU 立即执行！）**：`W_gate` 行余弦聚类 + `W_down` 截断 SVD 子空间主夹角，把高余弦孪生拆分为 **真冗余可合并/可覆写孪生** vs **输入相近但输出正交的互补搭档**！
4. **`Min-K%++` + Zlib 校准 + 路由熵 + 原题/改写对照 + 时间切片维基**：定量画像语料配比、知识截止拐点与评测污染度（**严格隔离于 `work/probe_corpus/` 只读目录，绝不进入任何训练流**）。
5. **双轨执行引擎（速度 x10）**：Phase 1+2 路由/熵/Engram 遥测支持通过我们的 `vLLM` `sitecustomize` 插件在 **NVFP4/FP8 全速 Prefill（`3,000-6,000 tok/s`）** 下流式采集 `2M -> 50M` tokens（内存 `<2 GB`，零盘 I/O）；Phase 5 定向屏蔽 `CSI` 与 `L01` Engram 置零消融在拆分显存 PyTorch 下对关键簇执行（`~200K` tokens，~15 分钟，0 CU）。

---

## 3. 全域六维分层探针语料矩阵（只读目录 `work/probe_corpus/`，严格零训练污染）

| 维度 | 核心子集与对照设计 | 本地快扫（`2M-5M` tok） | 完整社区版（`50M` tok） | 核心探测目标 |
| :--- | :--- | ---: | ---: | :--- |
| **A. 多语种与文字系统** | 高资源（中/英/日/韩/法/德/西/俄/阿）+ 中低资源 + FLORES-200 平行句对 + 文言文/混合语码 | 0.6M | 12M | 剥离浅层文字外壳专家 vs 中高层跨语言共享语义专家；保护长尾多语种暗专家 |
| **B. 时间切片维基与 Tier 1-4 角落知识** | 2020 前 / 2022-2024 / 2025 / 2026H2 维基 + Tier 1(头部) / Tier 2(专业) / Tier 3(长尾冷门) / Tier 4(合成伪实体) + 反事实篡改句 | 0.6M | 12M | 测知识截止拐点；配合 `L01` Engram 置零区分静态查表 vs 深层内化；抓事实冲突专家 |
| **C. Benchmark 原题 vs 改写对照（只读评测）** | MMLU-Pro / GPQA / MATH / LiveCodeBench / C-Eval 原题与同义改写/变量重命名配对 | 0.4M | 8M | 用 `Min-K%++` 差值 + 路由熵差值测记忆度与应试模板专家（严禁训练接触！） |
| **D. 代码、硬件、数学与形式语言** | Python/C++/Rust/TS/Go + Verilog/SV/TCL/CUDA/MLIR/ASM + LaTeX/Lean/SQL/JSON/Regex | 0.6M | 12M | 激发细粒度操作专家，配合 Functional JSD 测跨语言编程共享电路 |
| **E. 推理节奏、语用风格与对齐探针** | 同题四档 `reasoning_effort`（`off/low/high/xhigh`）+ 学术/自然口语/反讽/古诗/AI Slop + 奉承诱饵/拒答边界 | 0.4M | 8M | 分离快直觉 vs `<think>` 规划/回溯/校验专家；交叉验证 `L06.E212` 与 `L26` |
| **F. 长上下文与多模态探针** | 16K-128K Needle/多跳检索/长代码仓 + 27L ViT 图表/公式/电路图/UI/OCR | 0.4M | 8M | 专项激活 10 层 QSA 后继专家与视觉-文本路由重合度 |

---

## 4. 五阶段模块化流水线与脚本落盘映射

| 阶段 | 执行引擎与硬件需求 | 对应仓库脚本 / 产物 | 核心输出 |
| :--- | :--- | :--- | :--- |
| **Phase 3（立即可跑！）静态权重几何** | **纯 CPU（0 GPU，不打扰训练），~3 分钟** | [`scripts/probe_qwen4_static_weight_geometry.py`](../scripts/probe_qwen4_static_weight_geometry.py)<br>-> `work/reports/QWEN4_PHASE3_STATIC_WEIGHT_GEOMETRY_10240.json` | 全部 `10,240` 专家 `W_gate` 孪生聚类、`W_down` SVD 有效秩与主夹角（真冗余 vs 互补搭档）、全 40 层零坍缩谱 |
| **Phase 1 + 2 白盒全层流式遥测** | 单卡 `RTX PRO 4000`（`~5.6 GB` 拆分显存快扫 15 分钟）或 `vLLM` 插件高速全扫（`~2.5h`） | [`scripts/probe_qwen4_blackbox_full_dissection.py`](../scripts/probe_qwen4_blackbox_full_dissection.py)（含 `probe_qwen4_dark_matter_triage.py`） | `Min-K%++` / Zlib / 路由熵 / `L01` Engram 占比 / 4 路 Basal-Apical 写入比 / Routing Lift x Functional JSD / 跨层共激活图 |
| **Phase 4 分层 Auto-Interp + 关键层 CLT/SAE** | 规则预标 30% + 本地 Qwen4/批处理 Explainer-Scorer（Precision & Recall F1）+ 5 瓶颈层 Top-k SAE（`L01, L11, L19, L27, L35`） | `scripts/autointerp_qwen4_experts_f1.py`（Phase 2 完成后运行） | 全部 `10,240` 专家可读标签 + 留出集 F1；F1 < 0.55 标 `Polysemantic / Needs SAE Split` |
| **Phase 5 因果消融（`CSI` + `L01` Engram 剥离 + Steering）** | 单卡 `RTX PRO 4000`（~15-60 分钟，0 CU） | [`scripts/probe_qwen4_blackbox_full_dissection.py`](../scripts/probe_qwen4_blackbox_full_dissection.py) `--run-causal-csi` | 每簇 $\text{CSI} = \Delta\text{PPL}_{\text{target}} / \Delta\text{PPL}_{\text{general}}$、`Engram-Anchored` vs `Deep-MoE` 判定 |
| **社区交付产物（Apache-2.0 公开）** | GitHub + HuggingFace `TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4` | `qwen4_35b_community_expert_atlas_v3.jsonl` + `.parquet` + 分层/概念反查 Markdown 手册 | 含完整 `basal_apical_write_ratio`、`redundant_vs_complementary_twins`、`engram_dependency`、`CSI` 与直接可加载的微调/剪枝配置 |

---

## 5. 升级版社区路由表统一 Schema（`v3`，兼容正向逐层与反向概念查表）

在原 Schema 基础上增补我们实证发现的 **4 个高价值魔改字段**（带 `*` 标注）：

```json
{
  "expert_id": "L19_E142",
  "layer": 19,
  "superblock": "SB4",
  "layer_attention_type": "QSA",
  "activation_stats": {
    "global_activation_rate": 0.0341,
    "mean_gate_weight": 0.168,
    "routing_entropy_mean": 2.14,
    "is_dormant_en_zh": false,
    "dark_matter_triage_class": "ACTIVE_SPECIALIST"
  },
  "static_weight_geometry": {
    "router_weight_norm": 0.942,
    "w_down_frobenius_norm": 4.812,
    "w_down_effective_rank": 118.4,
    "redundant_twins": ["L19_E037"],
    "complementary_partners": ["L19_E211"]
  },
  "mhc_stream_profile": {
    "basal_s01_write_ratio": 0.24,
    "apical_s23_write_ratio": 0.76,
    "dominant_compartment": "APICAL_SYMBOLIC_LOGIC"
  },
  "specialization_metrics": {
    "expert_archetype": "Semantic-Domain",
    "routing_lift_top3": [
      {"tag": "code:verilog_rtl", "lift": 11.4, "pmi": 3.51}
    ],
    "functional_jsd_k10": 0.44,
    "functional_jsd_k50": 0.37,
    "functional_jsd_k1000": 0.42,
    "top_promoted_tokens": ["always_ff", "posedge", "endmodule", "logic", "<="]
  },
  "human_interpretation": {
    "primary_label": "Verilog/SystemVerilog 时序逻辑块与非阻塞赋值结构",
    "secondary_label": "静态时序约束（SDC）时钟沿定义",
    "auto_interp_precision": 0.86,
    "auto_interp_recall": 0.81,
    "auto_interp_f1": 0.83,
    "polysemantic_flag": false
  },
  "structural_relations": {
    "engram_l01_dependency": "low",
    "coactivation_committee_id": "C_HW_RTL_04",
    "upstream_partners": ["L15_E204", "L18_E089"],
    "downstream_partners": ["L23_E011", "L27_E178"]
  },
  "causal_validation": {
    "ablation_target_ppl_delta_pct": 28.4,
    "ablation_general_ppl_delta_pct": 0.9,
    "causal_selectivity_index": 31.5,
    "verified_status": "CAUSALLY_VERIFIED"
  },
  "community_modding_policy": "TRAINABLE_IN_CODING_RTL_CARTRIDGE"
}
```
