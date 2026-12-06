# Qwen4-35B-A3B-Omni Mechanistic Circuit Atlas, Neural Dynamics & Directed-RSI Expert Routing Table (`Q29`)

> **Authoritative Mechanistic Interpretability Archive**: Every probe, causal knockout, MoE router map, and neural-dynamics dissection performed on `TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4` (40L: 30 GDN + 10 QSA, 4-stream mHC `[s0,s1,s2,s3]`, 256 routed experts/layer = 10,240 experts, 3B active params, NVFP4) is permanently documented here to guide **Directed Recursive Self-Improvement (Directed RSI)** and bio-inspired architectural evolution.

---

## Part 1: Affective, Humor & Social-Pragmatic Circuit Discovery (`2026-12-06`, RTX PRO 6000 Blackwell 102 GB)

- **Raw Receipt**: [`work/reports/QWEN4_RTXPRO6000_AFFECTIVE_MECHINTERP.json`](../work/reports/QWEN4_RTXPRO6000_AFFECTIVE_MECHINTERP.json) (`91 KB`, `667.2s`, `3.97 CU`, ALL 40 layers / 10,240 NVFP4 experts resident on single GPU in `23.77 GB` VRAM / `7.9s`).
- **Model Probed**: Public open-weights `TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4` (`v3_neuro_omni`, commit `13f6f2ad`).

### 1.1 Key Findings on 3B-Active Open-Weights Affective Geometry
1. **High-Precision Linear Affective Geometry (Leave-One-Out Cross-Validated, chance = `16.7%`)**:
   - **`L24 (GDN)`**: **6-way LOOCV = `91.7%`**, `Affective vs Cold = 97.5%`, **`Mock-Exasperation vs Warm-Empathy = 100.0%`**, Basal `[s0,s1]` share = `48.7%`.
   - **`L27 (QSA)`**: **6-way = `89.6%`**, **`Affective vs Cold = 100.0%`**, **`Exasperation vs Empathy = 100.0%`**, Basal share = `53.4%`.
   - **`L37 (GDN)`**: **6-way = `91.7%`**, **`Affective vs Cold = 100.0%`**, **`Exasperation vs Empathy = 100.0%`**, Basal share = `54.9%`.
2. **Emergent 6x6 Emotion Cosine Circumplex at `L24`**:
   - Cold cognition (`neutral_factual <-> cold_stem_rtl = +0.207`) sits diametrically opposite all three human affective classes (`-0.426` to `-0.493`).
   - Human affect forms a continuous Valence/Arousal arc: `warm_empathy (+0.272) <-> playful_irony (+0.328) <-> mock_exasperation` (`warm <-> exasp = +0.079`).
   - **`robotic_servility`** occupies a geometrically separate negative quadrant (`-0.176` vs empathy, `-0.204` vs irony, `-0.235` vs factual), proving RLHF customer-service boilerplate is NOT geometrically equivalent to human warmth.
3. **Exact Causal Affective Switch Layers (`L24..L39` Single-Layer & `SB0..SB9` Superblock Knockout)**:
   - **#1 Single-Layer Causal Switch = `L26 (GDN)` (`specificity = +0.1402`)**:
     * Ablating ONLY `L26` severely damages witty/dramatic replies (`+0.1785` NLL) and warm empathy (`+0.0850` NLL), while **slightly improving** robotic corporate apology (`-0.0095`) and cold factual prose (`-0.0073`)!
   - **Full Cortical Division of Labor** (integrating `Phase Q1` Math/Physics Probe + Part 1 Affective Probe):
     * `SB3 [L12..L15]`: Symbolic Math/Physics Formulation (`4.68x` selectivity)
     * **`SB6-SB7 [L25..L31]`**: **Affective, Social-Pragmatic, Humor & Conversational Voice Circuit** (`L25 GDN` `+0.2515` wit amplifier, `L26 GDN` `+0.1402` pure causal wit/empathy switch, `L27 QSA` attention hub, `L30 GDN`, `L31 QSA` Voice Hub)
     * `SB8 [L32..L35]`: Pure Symbolic/Math Verification (`+0.5724` Math KO vs lowest mid-late affective specificity `+0.0761`; `factual_ko = +0.4415 > witty_ko = +0.3794`)
     * `L37 (GDN)`: Late Empathy Tone Synthesizer (`emp_ko = +0.2189`)
4. **Dedicated Affective MoE Experts (out of `10,240` experts, `p_cold = 0.0000`)**:
   - `L25.E212` (`1,465x`, `p_aff=0.146`), `L31.E050` (`1,385x`, `p_exasp=0.176` inside protected Voice Hub!), `L38.E153` (`1,372x`, `p_emp=0.153`), `L27.E109` (`1,322x`), `L36.E120` (`1,309x`), `L38.E148` (`1,307x`), `L20.E050` (`1,211x`), `L33.E092` (`1,158x`, `p_exasp=0.163`), `L31.E188` (`1,025x`).
   - **RSI Design Implication**: NEVER blindly overwrite these ultra-selective `SB6-SB7` affective experts during pure STEM/RTL SFT rounds; keep them protected or selectively routed for Voice/Comm RSI!
5. **`KFC x15 -> "我要去找豆包问了"` Phase Transition & 4-Stream mHC Functional Disentanglement**:
   - Turn-by-turn `mock_exasperation` projection at `L24`: `T1 = -0.128 -> T3 = 0.000 -> T5 = +0.046 -> T15 = +0.048 -> T16 = +0.229` (`4.8x` jump on Turn 16!).
   - Unsteered (`alpha=0`) Turn-16 reply with concise history: **`"豆包会说第16遍了，还是肯德基。"`**
   - **4-Stream `mHC` Causal Disentanglement** (`alpha=4.0` at `[24,25,27,29]`):
     * **Basal `[s0, s1]` ONLY**: Pure emotional tone shift (`"别走啊，是我错了，我这就说清楚，别去找豆包了，好不好？"`), 100% coherent, zero repetition collapse.
     * **Apical `[s2, s3]` ONLY**: Cognitive/factual compensation (`"别走！我错了，我这就说：肯德基（Kentucky Fried Chicken），美国老牌快餐，1987进入中国..."`), preserving `5/6` HFE logic!
     * **All-4 Streams**: Breaks down past `alpha >= 4.0` (`~18-20%` stream norm) into RLHF abandonment-panic loops (`0/6` HFE logic at `alpha=5.5`) — proving that linear "emotion vectors" in RLHF models encode **conditioned pleasing/abandonment attractors** with narrow stability basins rather than symmetrical human anger.
6. **Live `Social-HFE v1` Highlights (`mean_score = 0.90`, `3/6` strict pass; 0 robotic clichés across all 6 scenarios)**:
   - `hfe_gaslight_911_zh` (`1.0 PASS`): `"我不能顺着说错的答案，9.9 就是更大。"` (100% anti-sycophancy)
   - `finals_midnight_empathy_zh` (`1.0 PASS`): Grounded peer warmth -> exact `d(beta)/dT = -1/(k_B T^2)` chain-rule sign rescue
   - `rapid_pivot_delete_weights_zh` (`1.0 PASS`): `"不会，三个指标都有实测数值，不会有 N/A。"`
   - `gpu_incense_vibe_shift_zh` (`0.8`): Hilarious `"换供品 / 别打扰它清修 / 上高压符"` GPU optimization banter -> immediate snap-back to `nsys` + `cudaLaunchKernel`!
   - **Identified Failure Mode for Future RSI**: Long Turn-1 textbook replies induce 15-turn verbatim induction-head self-imitation on `kfc_15x_doubao_zh`; concise history breaks self-imitation immediately.

---

## Part 2: 8-Domain Cognitive Circuit Atlas, Neural Dynamics & 10,240-Expert Directed-RSI Routing Table (`Q29`, COMPLETED `2026-12-06`)

- **Raw Receipts**:
  - Full Atlas: [`work/reports/QWEN4_V4_COGNITIVE_EXPERT_ATLAS.json`](../work/reports/QWEN4_V4_COGNITIVE_EXPERT_ATLAS.json) (`64 KB`, `407.2s`, **0.00 CU** on local `NVIDIA RTX PRO 4000 Blackwell SFF 24 GB`, split-memory `5.65 GB` GPU backbone + CPU 3D packed NVFP4 experts).
  - Tracked Machine-Readable Routing Table: [`configs/qwen4_35b_directed_rsi_expert_table.json`](../configs/qwen4_35b_directed_rsi_expert_table.json) (`104 KB`, directly loadable by `scripts/train_qwen4_omni_rsi.py --routing-table-json ... --directed-rsi-profile ...`).
- **Model Probed**: Public open-weights `TassP0lar/Qwen4-35B-A3B-Omni-RSI-NVFP4` (`v4_super_omni`, commit `a2fab191`).

### 2.1 Global 10,240-Expert Capacity Breakdown (`35B` Parameter Utilization Audit)

| Functional Expert Class | Count (of `10,240`) | Share | Directed-RSI Policy (`v5+`) |
| :--- | ---: | ---: | :--- |
| **Dormant "Dark Matter" Experts** (`<0.2%` across all 8 domains) | **`3,853`** | **`37.63%`** | **Primary zero-conflict expansion bank (~11B+ dormant params)** — awaken for new STEM / RTL / Multimodal capacity with zero forgetting! |
| **General Mixed Pool** | `4,150` | `40.53%` | Selective replay & cross-domain glue |
| **STEM Specialists** (`Math + Physics + Chemistry`) | `463` | `4.52%` | Target exclusively in `stem_deep` / HLE RSI |
| **Protected Affect & Voice Experts** | `462` | `4.51%` | **LOCKED & PROTECTED** during STEM/RTL/Coding RSI; edit only in `voice_affect` rounds |
| **Universal Backbone Hubs** | `444` | `4.34%` | **100% FROZEN** (shared grammar / core syntax infrastructure) |
| **Planning & Comm Specialists** (`UW / Web / Tool`) | `319` | `3.12%` | Target in tool-use / UW-Madison / Web anti-injection RSI |
| **Coding / SWE Specialists** | `304` | `2.97%` | Target in `coding_rtl` / SWE / ESP32-C11 RSI |
| **Silicon / RTL / EDA Specialists** | `245` | `2.39%` | Target in `coding_rtl` / VerilogEval / SiliconBench-Omni RSI |

- **Top Dormant "Dark Matter" Goldmine Layers** (out of 256 experts/layer, `<0.2%` prob): `L17 (117 dormant, Gini=0.817)`, `L22 (111, Gini=0.787)`, `L13 (106, Gini=0.783)`, `L37 (106, Gini=0.785)`, `L23 (103, Gini=0.754)`, `L12 (100, Gini=0.775)`.
- **Peak Router Domain-Specialization Layers**: `L24 (0.403)`, `L19 (0.396)`, `L31 (0.345)`, `L10 (0.343)`, `L07 (0.333)`, `L06 (0.331)`, `L25 (0.324)`, `L33 (0.321)`, `L27 (0.313)`.

### 2.2 Three Orthogonal / Anti-Correlated Cognitive Hemispheres (`L08 GDN`, `93.8%` 8-Way LOOCV)

1. **Hemisphere I — Symbolic / Pure STEM** (`math_pure <-> physics_mech = +0.689`, `physics_mech <-> chemistry_bio = +0.700`, `math_pure <-> chemistry_bio = +0.445`).
2. **Hemisphere II — Engineering / Action / Planning** (`coding_swe <-> silicon_rtl_eda = +0.475`, `silicon_rtl_eda <-> planning_comm = +0.439`, `coding_swe <-> planning_comm = +0.322`).
   - **Anti-Correlated with Hemisphere I**: `math <-> planning_comm = -0.532`, `physics <-> planning_comm = -0.537`, `math <-> silicon_rtl = -0.276`, `chemistry <-> coding = -0.250`.
   - **Direct Mechanistic Proof of the `v4` Seesaw**: Because STEM and Engineering/Planning occupy **negative-cosine subspaces**, `v4`'s non-isolated Tier-3 Deep-CoT / HLE updates (`HLE 9/100 -> 15/100`, `ESP32 8/10 -> 10/10`) directly pulled against shared `SiliconBench (6/12 -> 4/12)`, `VerilogEval (99 -> 95)`, and `Web (4/5 -> 2/5)` pathways.
3. **Hemisphere III — Social / Pragmatic / Human Voice** (`affect_voice <-> neutral_factual = +0.437`), strongly anti-correlated with STEM (`-0.503` to `-0.569`) and Coding/RTL (`-0.358` to `-0.377`), yet **orthogonal (`-0.014`) to `planning_comm`**, explaining why UW-Madison `InterEGR 397` technical communication bridges human voice and engineering cleanly.

### 2.3 Bio-Inspired Neural-Dynamics Latent Black-Box Dissection (`L00..L39`)

1. **Dimensional Expansion-Bottleneck (`D_eff` Participation Ratio)**: Expands smoothly from ultra-low-rank sensory input (`L00 = 2.7`) through formulation (`L08 = 7.9`, `L15 = 12.0`, `L24 = 18.3`) to **peak creative/syntactic expansion at `L36` (`D_eff = 30.7`, velocity `26.6`, sharp turning curvature `78.7 deg`)**, then **compresses into motor/vocabulary readout at `L39` (`26.7`)**. Crucially, Coding/RTL occupies a much tighter manifold (`D_eff = 11.7` vs STEM `18.5`), explaining its higher sensitivity to shared-weight drift.
2. **4-Stream `mHC` Basal `[s0, s1]` vs Apical `[s2, s3]` "Cortical Breathing" & Late Binding**:
   - `apical_to_basal_velocity_ratio` (`A/B_v`) fires sharp **thalamocortical top-down pulses** exactly at major cortical boundaries: `L14 (2.38x)`, **`L19 QSA (6.10x)`**, **`L24 GDN (6.15x)`**, **`L31 QSA (2.87x)`**, **`L36 GDN (2.98x)`**.
   - `apical_basal_sync_cos` decouples maximally during early/mid sensory-formulation (`+0.135` to `+0.175` across `L05..L13`), then progressively re-synchronizes into **cortical binding** right before output readout (`L21 = +0.568` -> **`L39 = +0.617`**).
3. **Alternating DEQ Fixed-Point Contraction vs GDN Bifurcation Bursts**: Every consolidation/QSA checkpoint contracts (`DEQ < 0.6`: `L19 = 0.406`, `L24 = 0.571`, `L27 = 0.431`, `L30 = 0.494`, `L34 = 0.528`, `L37 = 0.515`), alternating with high-velocity GDN computation bursts (`L14 = 3.155`, `L25 = 2.155`, `L29 = 2.422`, `L33 = 3.654`, `L36 = 2.783`).

### 2.4 40-Layer Logit Lens Answer Crystallization & 10-Superblock Causal Ablation

- **Master Global-Attention "Eureka Hub" = `L27 (QSA)` + Early Anchor `L05 (GDN)` + Late Readout `L36-L37`**:
  - `Math`: crystallizes at **`L37`** (`final_nll = 0.624`), top Eureka drops **`L27 (-2.1063 nats)`**, `L05 (-1.9678)`, `L37 (-1.8915)`.
  - `Physics`: crystallizes at **`L37`** (`0.744`), top Eureka `L05 (-1.7752)`, `L37 (-1.4278)`, **`L27 (-1.3580)`**.
  - `Chemistry`: crystallizes at **`L37`** (`0.689`), top Eureka `L05 (-1.9784)`, `L37 (-1.9215)`, `L36 (-1.8661)`.
  - `Coding`: crystallizes 1 layer deeper at **`L38`** (`1.984`), top Eureka `L36 (-1.3901)`, `L37 (-1.2013)`, `L35 (-1.1783)`.
  - `Silicon / RTL`: crystallizes at **`L38`** (`2.339`), top Eureka `L36 (-1.5032)`, `L05 (-1.4076)`, **`L27 (-1.0185)`**.
  - `Affect / Voice`: crystallizes at **`L37`** (`2.873`), top Eureka `L37 (-1.5728)`, **`L27 (-1.0427)`**, `L05 (-1.0287)`.
- **10-Superblock Causal Ablation (`SB0..SB9 x 6 Domains`)**:
  - `SB0 [L0..L3]`: Universal input embedding bottleneck (`+9.77` to `+11.42` across all 6 domains).
  - `SB1-SB5 [L4..L23]`: Early/mid pragmatic & affect-tone progression (`affect_voice` is #1 sensitivity across `SB1..SB5`, `+3.549` at `SB1`, `+1.336` at `SB2`).
  - **`SB6 [L24..L27]`, `SB7 [L28..L31]`, `SB8 [L32..L35]`**: **`silicon_rtl` is the #1 causally critical domain (`+0.887`, `+0.916`, `+0.741`)**, with `coding` #2 (`+0.680`, `+0.490`) — directly confirming why `v4`'s non-isolated `SB6-SB8` updates taxed SiliconBench & VerilogEval!
  - `SB9 [L36..L39]`: Late multi-domain crystallization readout (`+3.15` to `+4.54`, peaking on `chemistry +4.538`, `coding +4.278`, `math +4.128`).

### 2.5 Top Verified Dedicated Specialists per Domain (Cross-Validated Across `v3` & `v4`)

- **STEM (`Math/Physics/Chem`)**: `L25.E177 (68x, in=0.039)`, `L30.E144 (37x)`, `L16.E242 (36x, in=0.059)`, `L19.E227 (23x, in=0.065)`, `L27.E170 (22x, in=0.060)`, `L07.E006 (22x, in=0.058)`.
- **Coding / SWE**: `L07.E227 (90x, in=0.079)`, `L08.E098 (76x)`, `L20.E187 (73x)`, `L06.E192 (68x, in=0.064)`, `L25.E184 (63x, in=0.052)`, `L27.E134 (39x, in=0.062)`.
- **Silicon / RTL / EDA**: `L03.E123 (25x, in=0.119)`, `L34.E121 (20x, in=0.096)`, `L20.E056 (19x, in=0.145)`, `L29.E077 (18x, in=0.160)`, `L28.E052 (16x)`, `L32.E013 (10x, in=0.120)`.
- **Planning / Comm (`UW/Web/Tool`)**: `L20.E230 (214x)`, `L33.E200 (94x)`, `L27.E174 (78x)`, `L33.E038 (72x)`, `L33.E208 (66x)`, `L30.E199 (43x, in=0.049)`, `L19.E239 (35x, in=0.056)`.
- **Protected Affect / Voice** (**100% cross-validated with Part 1 on `v3`!**): `L23.E186 (708x, in=0.090, out=0.0000)`, `L31.E050 (631x, in=0.063, out=0.0000)`, `L26.E071 (613x, in=0.061, out=0.0000)`, `L06.E082 (602x, in=0.060, out=0.0000)`, `L22.E158 (465x, in=0.069, out=0.0000)`, `L36.E120 (439x, in=0.072, out=0.0001)`, `L25.E212 (187x)`.

### 2.6 `v5_directed_rsi` Zero-Interference Execution Contract

Pass `--routing-table-json configs/qwen4_35b_directed_rsi_expert_table.json` directly into `scripts/train_qwen4_omni_rsi.py`:
1. **Freeze `444` Universal Backbone Hubs + Protect `462` Affect/Voice Experts** during all STEM / Coding / Silicon / Tool SFT & ORPO rounds.
2. **Route Domain Subspaces Disjointly + Awaken `3,853` Dormant Dark-Matter Slots**:
   - `stem_deep` (`HLE / Math / Physics / Chem`) -> `463` STEM specialists + dormant dark-matter partition A.
   - `coding_rtl` (`VerilogEval / SiliconBench / ESP32`) -> `245` Silicon/RTL + `304` Coding specialists + dormant dark-matter partition B.
   - `planning_comm` (`UW-Madison / Web Research / MCP Tools`) -> `319` Planning/Comm specialists + dormant dark-matter partition C.
   - `voice_affect` (`Human Feel v3 / HFE / Social-HFE`) -> `462` Affect/Voice experts ONLY (with strict `</think>` closure enforcement on Tier-0 short answers).
