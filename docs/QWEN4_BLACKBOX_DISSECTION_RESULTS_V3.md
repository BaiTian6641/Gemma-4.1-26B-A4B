# Qwen4-35B-A3B 社区黑盒全量拆解实测报告 (`Q33 Schema v3`: Phase 1 + 2 + 3 + 5A + 5B)

> **实测平台**：本地 Dual-Blackwell SM120 双卡全驻留模式（`cuda:0` RTX PRO 4000 24GB 放骨架 + `L00..L15` `12.90 GB`；`cuda:1` RTX 5070 Ti 16GB 放 `L16..L39` `10.87 GB`；0 CPU 换页、`0.00 CU`）。
> **探针规模**：`622` 条只读多域探针 / **`457,427` tokens** / `36` 细分标签（8 语种 Wikipedia + STEM + Verilog RTL + Linux CLI + JSON Tool Calling + 通用对话 + Tier 1–4 角落知识 + 反事实 + 抗谄媚 + 长程多跳），全量耗时 **`618.2s`**，暗专家分诊耗时 **`19.9s`**。
> **原始产物**：
> - `work/reports/qwen4_blackbox_v3/qwen4_35b_community_expert_atlas_v3.jsonl`（`10 MB`，全部 `10,240` 专家 Schema v3 记录）
> - `work/reports/qwen4_blackbox_v3/QWEN4_BLACKBOX_DISSECTION_SUMMARY_V3.json`
> - `work/reports/qwen4_blackbox_v3/QWEN4_DARK_MATTER_SHADOW_TWIN_TRIAGE.json`
> - `configs/qwen4_35b_directed_rsi_expert_table_v2_triaged.json`（含长尾保护 vs 可招募影子孪生分诊）
> - `docs/QWEN4_PHASE3_STATIC_GEOMETRY_REPORT.md`（Phase 3 全网 `10,240` 专家静态 `W_gate / W_down` SVD 几何）

---

## 核心六大实测发现（直接指导社区魔改、剪枝、定向微调与架构升级）

### 1. `L01` (`layers.1.ple`) 20.5B CPU Engram 零消融核爆（Phase 5A）
`L01` 20.5B FP8 N-gram Engram 并非边缘附加模块，而是 **Qwen4-35B-A3B 百科与长尾词法事实的绝对主存储**：
- 其在 `L01` 残差流中贡献了 **`16.8%–42.2%`** 的范数占比（JSON/正则 `42.2%`、标准基准措辞 `36.2%`、Tier 3–4 长尾 `33.9%–34.1%`、德语维基 `32.9%`）。
- 将 `layers.1.ple` 输出置零后，全部 6 类角落知识出现 **+612% 至 +21,412% (215 倍!)** 的灾难性 PPL 崩塌：

| 角落知识层级 | Engram ON PPL | Engram OFF PPL | `ΔPPL (%)` | 归属判定 |
| :--- | ---: | ---: | ---: | :--- |
| `corner:tier1_head`（牛顿 1687 / 东京） | 4.58 | 69.06 | +1,406.65% | `Engram-Anchored` |
| `corner:tier2_mid_domain`（CMOS STA setup/hold） | 38.55 | 274.71 | +612.61% | `Engram-Anchored` |
| **`corner:tier3_long_tail`（长尾拉丁学名 / IATA UBN / RFC 8446 / CAS）** | **10.33** | **2,222.01** | **+21,412.35% (215x)** | **`Engram-Anchored`** |
| `corner:tier4_synthetic_zero`（虚构零样本实体） | 60.77 | 1,108.27 | +1,723.60% | `Engram-Anchored` |
| `corner:counterfactual_conflict`（反事实冲突） | 9.09 | 94.46 | +939.12% | `Engram-Anchored` |
| `wiki:temporal_2025_2026`（2025/2026 新架构） | 23.81 | 321.31 | +1,249.34% | `Engram-Anchored` |

- **社区魔改红线**：**绝对不要裁剪、置零或激进二次量化 `layers.1.ple`**；同时因为后训练通常冻结 `L01` Engram，新增百科/新实体知识时必须注意中高层 MoE 路由补偿或局部 Engram 行注入。

---

### 2. “暗物质专家”彻底揭秘：全网 `99.97%` 鲜活（仅 `3 / 10,240` 未触发）
- 此前中英/代码探针中静默的 `3,853` 个专家，在引入 **8 语种（ZH/EN/JA/KO/FR/DE/RU/AR）+ STEM + Verilog + CLI + JSON + 对话**（`457,427` tokens）后，**`10,237 / 10,240 (99.97%)` 全部激活**！
- 全网仅 **`3`** 个专家未触发：`L09_E131`、`L10_E008`、`L11_E193`，且 Phase 3 静态几何证实它们依然具备满秩（`w_down_eff_rank = 379–385 / 512`）与满范数（`W_down Frob ≈ 24.7–25.1`）。
- 专项暗专家分诊（`probe_qwen4_dark_matter_triage.py`, `19.9s`）从原 `1,280` 个低活跃槽位中精准拆分出：
  - **`502 / 1,280 (39.2%)` 受保护长尾多语/稀有语法 Engram**（`L39` 达 `26/32 = 81.3%`，`L35` 达 `24/32 = 75.0%` -> **训练锁定保护，严防覆盖**）；
  - **`778 / 1,280 (60.8%)` 安全可招募影子孪生（Recruitable Shadow Twins）**，已按目标域路由余弦排序写入 `configs/qwen4_35b_directed_rsi_expert_table_v2_triaged.json`。
- **结合 Phase 3 静态几何警示**：在 `9,069` 对高路由余弦专家（`W_gate cos >= 0.78`）中，**仅 `14` 对 (`0.15%`) 为真正冗余孪生**，**`8,891` 对 (`98.04%`) 属于正交宽基互补搭档**——**严禁社区做朴素路由余弦/共激活专家合并**！

---

### 3. 4-Stream `mHC` 基底/顶树突深度相变与输出语法专家定位（Phase 2）
全 40 层实测首次揭示了 Qwen4 四流超连接（`Basal [s0, s1]` vs `Apical [s2, s3]`）的清晰分工相变曲线：

| 层段 | 代表层 | 路由熵 | `Basal [s0,s1]` 占比 | `Apical [s2,s3]` 占比 | `Semantic-Domain` 数 | `Operational-Syntax` 数 | 机制职能 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 浅层输入 | `L00..L03` | `5.38–5.44` | `12.4% -> 28.1%` | **`87.6% -> 71.9%`** | `0` | `0` | 顶树突主导，接管词法与 `L01` Engram 注入 |
| 相变赤道 | **`L11 (QSA)`** | `5.402` | **`49.87%`** | **`50.13%`** | `3` | `0` | Basal / Apical 精确 `50/50` 能量交叉点 |
| 中深推理核 | `L18..L35` | `5.25–5.34` | **`58.6% -> 77.5%`** | `41.4% -> 22.5%` | `48 -> 124` | `0` | 基底高速主干，`L33..L35` 语义专才爆发 |
| 结晶读出层 | **`L36..L39`** | `5.21–5.31` | `63.2% -> 56.9%` | **`36.8% -> 43.1%` 反弹** | **`79 -> 179`** | **`1 -> 10 -> 13 -> 15` (共 41)** | **所有输出语法专家 100% 集中于 `L36..L39`** |

- **捕获到的典型输出语法专家（宽输入 + 高 Logit-Lens JSD）**：
  - `L39_E130 (QSA)`：`[',', 'and', '(', '.', 'or']`（`JSD_1k = 0.466`）
  - `L39_E108 (QSA)`：`[')', ').', '),', ',', ';']`（右括号/分号闭合专才，`JSD_50 = 0.451`）
  - **`L37_E241 (GDN)`**：`['<|endoftext|>', '<|im_start|>', ...]`（**轮次边界 / EOS 终止专才**，`JSD_1k = 0.409`）
  - `L39_E016 (QSA)` / `L39_E151 (QSA)`：Markdown 代码块/加粗（`` ` ``, `**`）与表格分隔符（`|`, `-`）专才。
- **反哺 `v6_omni_clean` 故障定位**：`L24..L31` 正是 Basal 主干能量最集中（`71.6%–77.5%`）的核心高速路，对连续 8 层 `out_proj` 直接施加 `eta=0.35`（`~0.9%` Frobenius 偏移）再叠加 `5e-5` ORPO 会直接扰动 GDN 长程状态机导致 `<think>` 复读；未来抗谄媚微调应仅轻触稀疏层或使用低幅激活导向。

---

### 4. Phase 5B 定向路由屏蔽因果验证（`CSI`）
- **`code:verilog_rtl` (`n=41`)**：仅屏蔽全网 **6 / 10,240 (`0.058%`)** 个专家（`L28.E064, L24.E050, L29.E077, L16.E212, L34.E237, L33.E089`）：
  - 目标 Verilog RTL 困惑度暴涨 **`+22.14%`**
  - 通用英文对照仅变动 **`+0.60%`**
  - 因果特异度指数 **`CSI = 20.12` (`VERIFIED`，远超 `3.0` 门槛)**！
- **方法论对照**：单样本（`n=1`）标签 `math:latex_proof` 与 `style:warm_natural_zh` 的 6 专家屏蔽 `CSI ≈ 0`，验证了（1）因果专家提取必须基于多样本统计（`n >= 40`），（2）语用风格比强语法领域更分布式地叠加在 `mHC` 通道与更大专家委员会中。

---

### 5. Phase 1 `Min-K%++` 语料与记忆指纹
- **原题 vs 同义改写对照**：标准竞赛题措辞 `bench:orig_style`（`Min-K%++ = -1.30`, `PPL = 2.60`, `L01 Engram = 0.362`）相对同义改写 `bench:paraphrase_ctrl`（`Min-K%++ = -3.51`, `PPL = 18.74`, `L01 Engram = 0.216`）困惑度低 **7.2 倍**。
- **跨语种与代码基线密度**：`code:verilog_rtl` (`PPL = 2.44`), `stem:science_rqa` (`2.84`), `lang:en_wiki` (`4.43`), `de_wiki` (`5.38`), `ru_wiki` (`6.49`), `fr_wiki` (`6.55`), `ko_wiki` (`8.98`), `ja_wiki` (`13.40`), `zh_wiki` (`13.69`), `ar_wiki` (`14.27`)。

---

## 验证收据
- Local Dual-Blackwell GPU Pytest (`tests/test_qwen4_neuro_tripeak_loop.py`): **`16/16 PASSED in 10.37s`**（覆盖 `BiCorticalVerticalMHC v2`、`oHC SO(4)`、`L_bPC`、`vLLM` 零分叉插件以及 Gate 14 骨干保护）。
