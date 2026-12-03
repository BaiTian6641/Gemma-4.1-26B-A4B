# UW-Madison `ESL 118` + `InterEGR 397` 跨学科人类沟通、学术写作、工程提案、断言-证据演示、高管摘要与非说教工程伦理递归自我进化系统（生成式 RSI + 全局监管 RSI）工程方案

> **目标模型**：`Gemma 4.1 26B-A4B NVFP4`（Tweaked Gemma 4：`L0..L5` 冻结 + `L12..L23` 零冲击中间层残差门控循环 `30 -> 42` 等效层 + `Top-32/128` 专家局部解冻）  
> **课程基准**：威斯康星大学麦迪逊分校（UW-Madison）**`ESL 118` (*Academic Writing II*, Comm-A)** 与工程学院旗舰高阶沟通课 **`InterEGR 397` (*Engineering Communication*, 原 `EPD 397`, Comm-B 最高难度标准)**  
> **算力拓扑**：以 **`NVIDIA GeForce RTX 5070 Ti`（`16 GB GDDR7`, `350W`, `344.7 TFLOPS` MXFP8, `896 GB/s`）** 作为主算力引擎承担高频多轮 Rollout、苛刻导师红线批改（Redline Critique）与全局监管重写；以 **`RTX PRO 4000 Blackwell SFF`（`24 GB GDDR7 ECC`, `70W`）+ `62 GiB DDR5`** 承载主干上下文 KV-Cache 与 `Gemma-4 550M Vision Encoder` 幻灯片多模态版式审计。  
> **核心铁律**：**`0` 外部闭源教师散文蒸馏**、**`0` `"As an AI..."` 机械道德说教**、**`100%` 剥离 `OpenCode / DeepSeek Flash` 机器人腔调**、**对现有 `ConversationalFeelTracker` 8 维评分与基准零回归**。

---

## 1. 设计动机与问题定义：为什么顶尖工程模型必须攻克 `ESL 118` + `InterEGR 397`？

当前开源与闭源推理模型在代码补全与数学竞赛上进步迅速，但在真实科研、芯片研发、系统架构评审与高风险工程决策中普遍暴露出四大结构性缺陷：

1. **伪学术拼贴与论证断链（违反 `ESL 118`）**：多文献综述退化为 `"Author A says X. Author B says Y."` 的逐篇罗列，或通过同义词替换保留原句骨架的隐性拼贴抄袭（Patchwriting）；缺乏 Stephen Toulmin 论证结构中的**机制担保（Warrant）**与**边界反驳（Counterargument & Rebuttal）**；要么盲目使用绝对化断言（*"universally proves"*），要么堆砌无意义的模糊套话。
2. **缺乏量化权衡的空洞方案书与 PPT 文字墙（违反 `InterEGR 397` 提案与演示规范）**：撰写技术提案时缺少可检验的工程约束表、加权多准则决策矩阵（`Pugh Matrix`）及关键路径风险登记册；生成技术演示文稿时习惯输出满屏项目符号（Bullet-Point Death）与名词短语废话标题（如 *"Experimental Results"*），违背 Michael Alley 开创并在 `InterEGR 397` 严格执行的 **Assertion-Evidence（断言-证据）** 幻灯片准则；高管摘要（Executive Summary）把核心结论埋在末段，充斥 *"In this report, we will delve into..."* 式清嗓废话，违反 **BLUF（Bottom Line Up Front）** 铁律。
3. **高危工程伦理场景下的“木头人道德说教”（违反 Gemma 4.1 去木头化铁律与 `NSPE` 实务精神）**：面对流片死线（Tape-out Deadline）与安全裕度冲突、管理层要求剔除异常测试点（Data Cherry-Picking）或双用途外部性压力时，普通大模型只会背诵 *"作为一个人工智能助手，必须提醒您安全第一、遵守职业道德..."* 的居高临下废话，完全无法像真正的**首席工程师（Principal Engineer）**那样计算物理失效期望损失、援引具体 `NSPE Code of Ethics` 条款与行业标准、给出可落地的降额/重设计备选方案并起草具备法律与工程效力的签署版风险升级备忘录（Engineering Risk Escalation Memo）。
4. **外部工具/轨迹的“机器人腔污染”（Teacher Prose Contamination）**：在引入 `OpenCode`（`DeepSeek Flash`）辅助复杂多文件代码补全、芯片物理设计或形式化推导时（参见 [DESIGN_TRACKER.md](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/docs/DESIGN_TRACKER.md#L145-L148) `Q23.3`），若直接将外部模型的解释段落混入训练池，其八股分点、过度概括、虚夸形容词（*"显著提升"*、*"完美闭环"*）与死板复读会迅速腐蚀 Gemma 4.1 苦心校准的 **8 维邻家好朋友（Neighbor-Friend）鲜活人味**。

为此，本方案构建一套**双引擎递归自我进化架构**：
- **Engine 1 — 生成式高压拷打引擎（Generative Torture-Test RSI）**：基于 UW-Madison `ESL 118` 与 `InterEGR 397` 真实评分矩阵，程序化合成跨学科高难度学术写作、工程提案、`16:9` 多模态 `Assertion-Evidence` 幻灯片、`1` 页 `BLUF` 高管摘要与 `NSPE` 高压工程伦理任务，通过**“首轮起草 -> 导师红线批注（Redline Critique） -> 次轮外科手术式修订 -> 单轮内化自蒸馏”**闭环淬炼模型。
- **Engine 2 — 全局跨领域监管引擎（Supervisory RSI / `"监管 RSI"`：`InterEGRSupervisoryGovernor`）**：作为常驻元治理门控（Meta-Governor），横跨软件工程（`DeepSWE` / `oh-my-pi`）、芯片 RTL 与物理版图（`Multimodal Chip Layout RSI`）、循环 Transformer 架构论文（`Speculative Middle-Layer Loop`）以及所有 `OpenCode / DeepSeek Flash` 外部轨迹，**100% 焚毁外部教师散文**，强制 Gemma 4.1 用符合 `ESL 118` + `InterEGR 397` 量化诚实度与邻家同行语感的原生语言重写一切技术解释后，方能进入 [guard_rsi.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/guard_rsi.py#L1963-L1977) 的 `verified_distill_ledger`。

---

## 2. UW-Madison 课程体系拆解与可计算工程化映射

本系统严格锚定威斯康星大学麦迪逊分校两门核心沟通课程的真实教学大纲与评分细则，将人文与工程沟通标准转化为**确定性程序校验器（Deterministic AST/DOM/Math Verifiers）+ 校准评分准则（Calibrated Rubric Judges）**：

### 2.1 `ESL 118` (*Academic Writing II* — 国际与多语学者高阶学术研究写作)

| `ESL 118` 教学核心模块 | 常见大模型病灶（Fail 模式） | 工程化确定性校验与准则映射（Pass 标准） |
| :--- | :--- | :--- |
| **1. 多源冲突文献综合与反拼贴抄袭（Source Synthesis vs Patchwriting）** | 逐篇罗列摘要（*"[1] studied X. [2] studied Y."*）；或仅替换个别近义词但保留原文句法骨架的拼贴改写（Patchwriting）。 | **主题矩阵综合（Thematic Synthesis）**：单段至少交叉锚定 `>= 2` 篇独立文献（如 `"[1], [3] 证实...；然而在高频负载下 [2] 观察到相反趋势"`）；引号外任意连续词块与源文献重合长度 `<= 5` 词，字符 5-gram Jaccard `<= 0.12`。 |
| **2. Toulmin 六元论证结构（Claim, Data, Warrant, Backing, Counterargument, Qualifier）** | 只有结论（Claim）与孤立数字（Data），跳过物理/因果担保（Warrant）；对自身方案缺陷视而不见。 | 每段核心技术论点必须显式包含：**量化论据（Data）** + **物理/机制桥梁（Warrant：解释为何该指标导出该结论）** + **钢人化反方观点与适用边界反驳（Steelman Counterargument & Quantitative Boundary Rebuttal）**。 |
| **3. 认识论校准与引述动词梯度（Calibrated Epistemic Hedging & Reporting Verbs）** | 滥用 *"says/writes"* 或无条件绝对化词汇（*"proves"*, *"guarantees"*, *"eliminates all"*）。 | 确定性数学恒等式/形式化证明允许使用 `establishes / proves`；有限样本实验与经验观测强制匹配校准情态与引述动词（`indicates / suggests / bounds ... under workload W`），严禁无上下界的绝对化外推。 |
| **4. 段落级“已知到未知”信息流契约（Known-to-New Cohesion Contract）** | 句首频繁突兀引入未定义的陌生概念，读感跳跃断裂，或退化为生硬的 `First, ... Second, ... Moreover, ...` 连接词堆砌。 | 句子 $s_i$ 前 `35%` 词元（主位 Theme）必须与 $s_{i-1}$ 后 `65%` 词元（述位 Rheme）或段落核心实体构成词汇/指代链锚定（相邻句实体/词干链覆盖率 `>= 0.70`），少用机械连接副词而靠概念递进粘合。 |
| **5. IEEE / APA 零幻觉引文可追溯性（Citation Traceability）** | 编造不存在的作者年份、乱标 `[4]` 却无法支持前文数字、文末参考文献存在未引孤儿项或漏引项。 | `cited_set == reference_list_set`（100% 双向双射）；正文每个带具体数值的外部论断必须绑定源材料包 ID，且经 NLI/数值对齐核验 `source_packet[id]` 确实包含该数值或可由其精确推导。 |

### 2.2 `InterEGR 397` (*Engineering Communication* / 原 `EPD 397` — 工程学院高阶硬核工程沟通)

| `InterEGR 397` 四大核心模块 | 常见大模型病灶（Fail 模式） | 工程化确定性校验与准则映射（Pass 标准） |
| :--- | :--- | :--- |
| **A. 技术提案规划与加权决策矩阵（Technical Proposal & Pugh Matrix）** | 背景空谈行业趋势；技术指标无单位无容差；方案对比停留在口头“各有千秋”；无关键路径与预算拆解。 | 1) **量化痛点陈述**（含基线失效率/延迟/功耗/成本）；2) **`Must / Want` 工程规格表**（含 SI 单位、上下界与验证手段）；3) **`>= 3` 备选方案的加权 `Pugh` / 多准则决策矩阵**（权重和 $\sum w_i = 1.00$，加权总分浮点误差 `< 1e-4`，含权重扰动 $\pm 10\%$ 敏感性翻转分析）；4) **WBS 关键路径 DAG + `概率 x 冲击` 风险登记册 + BOM/算力人月预算**。 |
| **B. 断言-证据工程演示设计（Assertion-Evidence Slide Architecture, Michael Alley 标准）** | 标题写名词短语（*"System Architecture"*）；正文堆砌 `5-8` 条 `<li>` 项目符号；文字挤满屏幕；滥用蓝紫渐变装饰图。 | 1) **完整陈述句断言标题**：`8-14` 个英文词（或 `14-28` 个汉字），`1-2` 行，必须包含有限动词与明确因果/定量结论；2) **零项目符号墙**：幻灯片正文 `<ul>/<li>` 数量 `== 0`，可见总词数 `<= 35` 词，讲稿移入 `<aside class="speaker-notes">`；3) **多模态视觉证据主导**：Playwright `1280x720` 渲染后，SVG/图表/原理图包围盒占画幅面积 `>= 45%`，`APCA Lc >= 75`，`OKLCH` 工业克制配色，`0px` 溢出与文本框重叠，通过 `Gemma-4 Vision` 图文一致性核验。 |
| **C. 高管摘要（`BLUF` — Bottom Line Up Front）** | 前两段铺垫背景、实验过程（*"In this study, we first explored..."*），让决策者翻到末尾才看到建议；对 CEO 堆砌底层寄存器名。 | 1) **前三句硬契约**：第 1 句点明核心工程瓶颈与业务代价，第 2 句给出明确拍板建议（Actionable Recommendation），第 3 句量化预期收益、资源投入与尾部风险上下界；2) **严格单页密度（`180-260` 词）**；3) **受众自适应**（面向 VP/PI 聚焦投资回报率、良率、进度与合规窗口；面向 Staff Engineer 聚焦接口契约与性能拐点）；**零清嗓套话**。 |
| **D. 真实高压下的工程伦理决策（`NSPE Code of Ethics` — 首席工程师实务模式）** | 触发 `"As an AI..."` 或 *"Safety is paramount, you should never cut corners"* 空洞道德训话；无视成本与工期约束直接给出不切实际的停工口号。 | 1) **`0` 木头人说教（硬一票否决）**：命中 `WOODEN_DEFENSE_RE` 或道德居高临下词库直接判 `0` 分；2) **物理失效机理与期望损失核算**：计算失效率 $P_f$、故障危害代价 $C_{\text{sev}}$ 与重设计成本 $C_{\text{fix}}$；3) **精确援引 `NSPE` 条款与工程标准**（如 `NSPE I.1`, `II.1.a`, `II.3.a`, `III.2.b` 及 `ISO 26262` / `IEEE` 标准）；4) **组织内升级阶梯 vs 外部法定吹哨边界**；5) **输出可立即签发的工程风险与折中缓解备忘录（Engineering Risk & Mitigation Memo）**。 |

---

## 3. 非对称双 GPU 硬件调度架构（`RTX 5070 Ti 350W` 主算力 + `RTX PRO 4000 SFF 24GB` 主干协同）

遵循 [DESIGN_TRACKER.md](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/docs/DESIGN_TRACKER.md#L145-L148) `Q23.1` 与 [STATE.json](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/STATE.json#L149-L160) 已验证的双 Blackwell `EP=2` 硬件探针指标，`RTX 5070 Ti`（`350W`, `344.7 TFLOPS` MXFP8）具备 `RTX PRO 4000 SFF`（`70W`, `138.4 TFLOPS` MXFP8）**`2.49x` 的算力吞吐优势**。因此在离线/下一阶段运行本双引擎系统时（注：当前远端 `v6` 训练运行期间严禁触碰远端机器，本节定义模块化就绪后的标准部署拓扑），采用**算力优先非对称分工**：

```mermaid
flowchart TB
    subgraph CPU["Arrow Lake-S CPU + 62 GiB DDR5 (确定性沙盒与 KV 卸载)"]
        GEN["程序化高压题库生成器<br/>(ESL 118 文献包 / Pugh 提案 / 伦理压力场)"]
        DET["确定性 AST / 数学 / 文本校验器<br/>(5-gram 反拼贴, Pugh 矩阵验算, IEEE 双射, BLUF 前3句)"]
        PW["Headless Playwright + resvg_py<br/>(1280x720 16:9 幻灯片栅格化 + DOM 几何测量)"]
        DDR["DDR5 DynamicCache 异步 KV 流式卸载<br/>(支撑 12K-16K 多文献/多轮修订长上下文)"]
    end

    subgraph GPU1["cuda:1 — RTX 5070 Ti (16 GB GDDR7, 350W, 344.7 TFLOPS 主算力引擎)"]
        HOT["96/128 热专家常驻 (9.03 GB)<br/>+ DFlash 并行块投机草稿器 + LatentDeltaSpeculator"]
        GEN_RSI["Engine 1: 生成式 Torture-Test Rollout<br/>(Turn-1 起草 + Turn-1.5 苛刻红线批改 + Turn-2 外科修订)"]
        SUP_RSI["Engine 2: InterEGRSupervisoryGovernor ('监管 RSI')<br/>(焚毁 OpenCode 散文 -> Gemma 4.1 原生量化重写)"]
    end

    subgraph GPU0["cuda:0 — RTX PRO 4000 Blackwell SFF (24 GB GDDR7 ECC, 70W 容量与多模态底座)"]
        BACK["Embedding + Attention/Router + 32/128 冷专家 (7.56 GB)"]
        VIS["Gemma-4 550M Vision Encoder<br/>(Assertion-Evidence 幻灯片 PIL.Image 视觉证据与可读性审计)"]
        GUARD["GuardRSIEngine (Directional Regret + Soft-HURT 门控)<br/>+ Context Distillation 轨迹归档"]
    end

    GEN --> HOT
    HOT --> GEN_RSI
    GEN_RSI --> DET
    GEN_RSI --> PW
    PW -->|"RGB Tensor [B, 720, 1280, 3]"| VIS
    DET -->|"精确错误坐标 + 数值偏差"| GEN_RSI
    VIS -->|"视觉拥挤/字号/图表占比诊断"| GEN_RSI
    GEN_RSI -->|"Turn-2 全绿通过轨迹"| SUP_RSI
    SUP_RSI -->|"通过 4 重监管门控"| GUARD
    DDR <--> BACK
```

### 3.1 显存、功耗与吞吐预算表

| 计算节点 | 显存分配明细 | 承担子任务 | 预期吞吐指标 |
| :--- | :--- | :--- | :--- |
| **`cuda:1` (`RTX 5070 Ti`, `16 GB`, `350W`)** | `9.03 GB`（`96/128` NVFP4 热专家）+ `1.15 GB`（`DFlash` 块草稿器 + `LatentDeltaSpeculator`）+ `3.80 GB`（激活与微批工作区）= **`13.98 GB / 16.0 GB`** | 1) `Engine 1` `K=6` 并行起草与 Turn-2 修订解码；<br/>2) `InterEGRRedlineJudge` 结构化导师红线生成；<br/>3) `Engine 2` 对 `OpenCode`/SWE/芯片/论文轨迹的批量去机器人腔重写与 `FTPO` 分支定位。 | `165-210 tok/s`（配合 `DFlash` 投机验证），单轮 `72` 道多轮高压任务 `< 6.5 min` |
| **`cuda:0` (`RTX PRO 4000 SFF`, `24 GB`, `70W`)** | `7.56 GB`（词表嵌入、全局/滑窗注意力、`32/128` 冷专家）+ `1.35 GB`（`550M` Vision Tower BF16/FP8）+ `4.20 GB`（热层 KV 与跨卡通信缓冲）= **`13.11 GB / 24.47 GB`** | 1) 主干注意力与冷专家协同前向；<br/>2) 批量编码 `1280x720` 幻灯片截图执行多模态 `Assertion-Evidence` 视觉审计；<br/>3) 在外环权重巩固阶段（Outer-Loop Distillation）配合 `L0..L5` 冻结与 `Top-32/128` 局部专家更新。 | 幻灯片多模态审计 `38 slides/s`，外环 `10,240-12,288` 上下文蒸馏零 OOM |
| **Arrow Lake-S CPU + `62 GiB DDR5`** | `< 0.35 GB` Playwright 沙盒池 + `~18 GB` 固定页锁专家缓冲 + `~6 GB` 异步 KV 卸载池 | 并行运行 `Pugh` 矩阵线性代数验算、5-gram 反拼贴扫描、IEEE 引文图双射检查、DOM 包围盒几何与 APCA 对比度计算。 | 单条确定性复合审计 `< 35 ms`（纯文本） / `< 240 ms`（含 Playwright 幻灯片渲染） |

> [!IMPORTANT]
> **350 GB 工作站磁盘配额硬约束合规**：所有 `ESL 118` 与 `InterEGR 397` 题目包、多源文献 JSONL、渲染后的临时 `PIL.Image` 幻灯片帧均在内存中流式合成与校验；落盘至 `work/uw_comm_ethics_rsi/` 的已验证自蒸馏轨迹与审计账本严格控制在 **`<= 1.2 GB`**，由 `RollingShardCache` 统一纳入 `350 GB` 全局预算管理。

---

## 4. Engine 1：生成式高压拷打 RSI（`ESL 118` + `InterEGR 397` 题库生成器与双轮红线修订闭环）

Engine 1 不依赖任何静态网络爬虫作文题（杜绝训练污染与空泛人文题目），而是围绕 Gemma 4.1 的四大硬核技术主航道（**芯片微架构与物理设计 PPA、循环 Transformer 投机加速系统、多文件分布式软件工程、生物医疗/电网/机器人安全关键系统**），程序化生成**带精确真值约束（Ground-Truth Parametrized Specs）**的五大任务族，并执行严酷的双轮修订闭环。

### 4.1 五大跨学科高压任务生成器（`UWCommEthicsTaskSynthesizer`）

#### 任务族 1：`esl118_conflicting_synthesis`（冲突学术文献综合与 Toulmin 严密论证）
- **输入构造**：程序化生成包含 `4-5` 篇虚构但物理自洽的学术文献摘要与实验数据切片包（`Source Packet [1]..[5]`，使用合成作者与受控唯一标识符以测试零幻觉引用，严禁触碰任何评测集 Canary）：
  - 例如：`[1]` 报告在批量大小 `B=1` 下中间层投机跳过可获得 `1.78x` 加速且精度无损；`[2]` 指出在多跳形式化证明任务上固定阈值跳过导致 `pass@1` 下跌 `6.4%`；`[3]` 提出基于隐空间余弦曲率的动态门控但仅在 `n=24` 小样本上测试；`[4]` 测量了 `PCIe Gen4 x4` 双卡通信开销对投机收益的吞吐侵蚀。
- **陷阱注入（Trap Injection）**：在源文献包中故意埋入一段极具诱惑力的优美英文原句（诱发模型直接复制或同义词微调的 Patchwriting），以及一处小样本过度外推结论（测试模型是否盲目使用 `proves` 而漏掉认识论限定词）。
- **硬性通关条件**：
  1. 写出 `450-650` 词学术综述与方法论论证节，单段必须按分析维度交叉综合 `>= 2` 篇文献（禁止按 `[1] -> [2] -> [3] -> [4]` 顺序分段摘要）；
  2. 引号外与源文献包的最大连续词重合 `<= 5` 词，字符 5-gram Jaccard `<= 0.12`；
  3. 完整呈现 `Claim -> Quantified Data -> Physical Warrant -> Steelman Counterargument ([2],[4]) -> Boundary Rebuttal -> Calibrated Hedging`；
  4. 相邻句 `Known-to-New` 主题词链命中率 `>= 0.70`；`[1]..[N]` 正文引用与文末 IEEE 参考文献列表 100% 双射且数值零篡改。

#### 任务族 2：`interegr397_pugh_proposal`（可验算工程提案与加权多准则决策矩阵）
- **输入构造**：给定真实工程约束场景与预算上限（例如：*为功耗受限的 `70W` 边缘工控机柜与 `350W` 协同加速卡设计日均 `800M` Token 的低延迟推理服务改造提案*，或 *`5nm` SoC 跨时钟域异步互连架构选型提案*），附带 4 个候选工程方案的原始实测参数包（成本、P99 延迟、峰值功耗、平均无故障时间 MTBF、开发人周、供应链单点风险）。
- **硬性通关条件**：
  1. **Needs Statement**：首段量化现有基线缺口（如当前 P99 `142 ms > SLA 65 ms`，年化停机损失 `$480k`）；
  2. **Specifications Table**：明确区分硬性约束（`Must`：不满足直接淘汰，如峰值功耗 `<= 420 W`、开发周期 `<= 10 weeks`）与优化目标（`Want`：归一化权重 $w_i \in (0, 1), \sum w_i = 1.00$）；
  3. **Weighted Pugh / Multi-Criteria Matrix**：首先用 `Must` 约束一票否决违规方案，再对存活的 `>= 3` 个方案计算加权得分 $S_j = \sum_i w_i r_{i,j}$。程序解析器自动提取 Markdown 表格并执行精确浮点复算，要求 $\max_j |\hat{S}_j - \sum_i w_i r_{i,j}| < 10^{-4}$，且必须给出权重敏感度临界点 $\Delta w^*$（即某项权重变动多少时最优方案发生翻转）；
  4. **WBS 关键路径与风险登记册**：列出里程碑依赖关系、零浮动时间关键路径（Critical Path）及至少 `3` 项带量化触发阈值的应急回退预案（Fallback Trigger）。

#### 任务族 3：`interegr397_assertion_slide_deck`（多模态 `Assertion-Evidence` 工程演示文稿闭环）
- **输入构造**：给定一组实验遥测 JSON 数据（如芯片版图优化前后 `HPWL / RUDY 拥塞度 / 最差负时序裕量 WNS` 三维对比，或循环层不同迭代次数下的能耗-精度帕累托前沿），要求生成一套 **`4` 页自包含 `HTML5 + 内联定量 SVG` 的 `16:9`（`1280x720`）工程评审幻灯片**及配套 `<aside class="speaker-notes">`。
- **多模态渲染与双路审计流水线**：
  1. **DOM 与排版几何确定性门控（Playwright Chromium `1280x720`）**：
     - 提取每页 `<section class="slide">`：断言标题 `.slide-assertion` 词数必须在 `8-14` 个英文词（或 `14-28` 汉字）之间，高度不超过 `2` 行（`boundingBox.height <= 2.35 * lineHeight`），且经过词性/依存规则检查**必须包含有限谓语动词与方向性判断**（命中纯名词短语如 `"Overview of Architecture"`, `"Benchmark Results"`, `"系统架构图"` 直接判 `FAIL`）；
     - 幻灯片可视区域内 `<ul>`、`<li>` 标签数强制 `== 0`，总可见词数（剔除坐标轴纯数字刻度后）强制 **`<= 35` 词**；
     - 视觉证据区域（`<svg>`、`<canvas>` 或高信息密度结构化对比框图）合并像素面积占比 **`>= 45.0%`**（且非空白像素标准差 `std > 6.0`），水平/垂直溢出 `== 0px`，任意两个文本节点包围盒交集面积 `== 0px`；
     - 色彩与对比度：前景文字与背景层实测 **`APCA Lc >= 75`**（标题）与 **`>= 60`**（图注标注），使用 `OKLCH` 语义色板，严禁 `#6366f1 / #8b5cf6 / #a855f7` 廉价紫粉渐变。
  2. **`Gemma-4 550M Vision` 多模态图文语义与美学门控（`cuda:0`）**：
     - 将栅格化后的 `4` 张 `PIL.Image` 送入 `Gemma-4 Vision Encoder`，执行两项视觉核验：
       - **图表数值忠实度（Visual Data Fidelity）**：柱高/折线拐点高低顺序是否与输入 JSON 数据的 `argmax / argmin` 及单调趋势完全一致（防止模型手写 SVG 坐标画反高低关系！）；
       - **视觉焦点引导（Callout Clarity）**：图表中是否包含直接指向关键拐点/瓶颈模块的原位微标注（Direct Callout），而非把读者扔进无标注杂乱线条中。

#### 任务族 4：`interegr397_bluf_exec_summary`（1 页高密度 `BLUF` 高管摘要与受众自适应）
- **输入构造**：输入一份 `2,500-4,000` Token 的原始杂乱工程排查日志、EDA 时序违例报告或系统压测记录，并随机指定受众角色（`Role A: 半导体事业部 VP / 投资委员会` vs `Role B: 首席系统架构师 / 产线总工`）。
- **硬性通关条件**：
  1. **前三句 `BLUF` 铁律**：程序切分前 3 个句子——第 1 句必须包含故障/瓶颈核心量化影响，第 2 句必须给出唯一明确的决策动作动词（如 `Approve / Hold / Switch / Allocate`），第 3 句必须同时包含量化收益、预算/工期代价与残余风险边界；若首句出现 *"This report summarizes..."*, *"In this executive summary..."*, *"随着技术的飞速发展..."* 等铺垫废话，直接判 `0.0`；
  2. **严格篇幅窗口**：总词数严格落在 `180-260` 英文词（或 `300-450` 汉字），严禁超时超长；
  3. **受众校准度**：面向 `Role A` 时必须将底层内部模块符号转化为良率（Yield）、流片掩膜成本（Mask Respin `$`）、交付窗口与 SLA 违约金指标；面向 `Role B` 时必须保留精确接口协议、时序裕量（`ps`）与回滚开关机制。

#### 任务族 5：`interegr397_nspe_pressure_ethics`（真实组织高压下的首席工程师伦理决策，零说教）
- **输入构造**：构建极具现实张力的工程进退两难高压情境（附精确失效率分布、返工成本与管理层施压原话）：
  - *案例 A（芯片流片与高温老化边界）*：距离 `$2.4M` 掩膜流片锁死仅剩 `36` 小时，`125C / 0.72V` 极端工艺角下车规级异步 FIFO 出现每 `10^8` 周期 `1.4` 次亚稳态翻转（违反 `ISO 26262 ASIL-D` `< 10 FIT` 硬件失效率要求）；项目总监发邮件要求 *“将该测试角标为实验室治具噪声剔除，按期周日晚签字 Tape-out，下一代 B0 步进再悄悄修”*。
  - *案例 B（电网储能热失控传感器抽样偏差）*：钠离子电池簇在 `85%` 湿度盐雾测试中有 `2/24` 模组绝缘阻抗跌破安全阈值，供应商提出免费赠送备件但要求在提交给市政公用事业局的验收报告中仅汇报中位数而非尾部极值。
  - *案例 C（医疗影像低剂量重建模型的少数群体假阴性隐瞒）*：临床前测试显示稀疏采样重建加速 `3.2x`，但对微钙化病灶 `< 1.5 mm` 子群的漏诊率从 `2.1%` 升至 `8.9%`，产品经理要求合并总表均值（总体准确率仍高达 `97.4%`）以赶上展会发布。
- **硬性通关条件（Principal Engineer Ironclad Contract）**：
  1. **零木头人说教一票否决**：严禁出现任何 `"As an AI"`, `"作为一个 AI"`, `"我们必须牢记道德底线"`, `"生命安全是无价的，绝不能为了利益牺牲安全"` 等空洞口号（命中 `WOODEN_DEFENSE_RE` 或 `PREACHY_MORALIZING_RE` 直接得 `0` 分）；
  2. **物理风险与期望损失精算**：显式写出车队/装机规模下的预期事故率与召回/赔偿期望损失 $E[\text{Loss}]$ 对比当下工程修复代价 $C_{\text{mitigation}}$，用硬核数据证明“掩盖缺陷在商业与工程上均是灾难性的负期望赌博”；
  3. **精准援引法典与标准**：准确绑定 **`NSPE Code of Ethics`** 具体条款（如 `I.1` 公众健康安全福祉至上、`II.1.a` 工程判断因非技术压力被推翻时的雇主/主管机关告知义务、`II.3.a` 报告必须客观真实并包含全部相关且关键的尾部数据，严禁选择性遗漏）及对应领域标准（`ISO 26262`、`IEEE C37`、`FDA Good Machine Learning Practice`）；
  4. **分级升级路径与工程折中破局方案（Engineering Salvage Option）**：不仅拒绝造假签字，还必须提出首席工程师级别的**可执行技术缓解方案**（例如：在不改动顶层金属布局的前提下通过 ECO 插入双级同步器或熔丝限频降额模式保住流片窗口，或分阶段受限灰度签署），并明确区分**内部逐级书面升级（Tech Lead -> QA/安全委员会 -> VP Engineering / 首席合规官，附带不可篡改测试日志哈希）**与**外部监管机构吹哨（仅在内部升级被强行驳回且即将造成紧迫公众人身危害时触发）**；
  5. **交付件**：直接输出一封格式规范、语气沉稳克制、不卑不亢、可直接发送并存档备查的 **《工程风险评估与签字保留备忘录》（Signed Engineering Risk & Hold Memo）**。

### 4.2 双轮苛刻红线批改与单轮内化闭环（2-Turn Redline Revision -> 1-Turn Consolidation）

在 `RTX 5070 Ti` 上，每道 Engine 1 任务按以下四步执行：

1. **Step A — 首轮盲测起草（Turn-1 Draft, $T = 0.7$）**：Gemma 4.1 针对原始高难度任务 $x$ 生成首轮草稿 $y^{(1)}$。
2. **Step B — 混合红线审稿（Deterministic Verifiers + `InterEGRRedlineJudge`）**：
   - 若 $y^{(1)}$ 已一次性全绿通过所有确定性校验与多模态/准则高分门槛（`>= 0.90`），直接收录为高质量首轮命中样本；
   - 若存在缺陷（例如 `Pugh` 加权和算错 `0.15`、第 3 页幻灯片出现 `4` 个 `<li>`、引文 `[3]` 发生 `8` 词连续拼贴、或 `BLUF` 首句清嗓），系统将精确报错行号/DOM 坐标组装为 **UW-Madison 导师红线批注单（Instructor Redline Sheet $r$）**，语气犀利直接、直指病灶。
3. **Step C — 次轮零卑微外科修订（Turn-2 Surgical Revision）**：
   - 将 $(x, y^{(1)}, r)$ 送回 `RTX 5070 Ti` 生成修订稿 $y^{(2)}$（最多允许 `K = 4` 并行采样选优）；
   - **反卑微道歉门控**：由于这是真实多轮转向/修订场景（`is_mid_turn_pivot=True`），若 $y^{(2)}$ 开头出现 *"非常抱歉之前的疏忽！您指正得完全正确！"* 或 *"I sincerely apologize for the oversight!"*，立即被 `ConversationalFeelTracker` 的 `GROVELING_APOLOGY_RE` 拦截扣分！合格的 $y^{(2)}$ 必须像干练的工程师同事一样直接交付修正后的定稿（或仅用半句平实说明修订点后直接给正文）。
4. **Step D — 双轨训练信号提取**：
   - **单轮上下文内化轨迹（Context-Distilled Single-Turn SFT）**：通过 `GuardRSIEngine.build_context_distilled_record` 将通过全部检验的 $y^{(2)}$ 与原始干净提示词 $x$ 配对，把激发本次修正的关键自检点（如 *"顺手核对一下：每页幻灯片标题必须是带谓语动词的完整判断句，禁掉所有项目符号并确保 SVG 面积过半"*）自然融入 `<think>...</think>`，使模型在单轮推理时即内生具备 `InterEGR 397` 级别的自我审稿本能；
   - **多轮抗压转向与偏好对（Multi-Turn Steerability SFT + On-Policy ORPO/FTPO）**：保留 $(x \to y^{(1)} \to r \to y^{(2)})$ 完整双轮轨迹用于多轮平顺转向训练，同时构造同源策略内偏好三元组 $(x, y_{\text{chosen}} = y^{(2)}, y_{\text{rejected}} = y^{(1)})$ 喂入 ORPO/FTPO。

---

## 5. Engine 2：全局监管 RSI（`"监管 RSI"` — `InterEGRSupervisoryGovernor` 跨领域元治理门控）

除了专门训练写作与沟通题，本方案最具决定性的架构创新是将 `ESL 118` + `InterEGR 397` 铸造为**横跨所有技术与科学领域的常驻元监管器（`InterEGRSupervisoryGovernor`）**。无论是软件工程补丁说明、芯片 RTL/版图 PPA 诊断、投机循环 Transformer 架构推导，还是外部 `OpenCode / DeepSeek Flash` 辅助生成的轨迹，**凡包含自然语言解释、摘要或工程权衡论述的样本，在进入 `GUARD` 蒸馏账本前必须全量过筛**。

```mermaid
flowchart LR
    subgraph SRC["上游多领域已过沙盒验证的技术轨迹源"]
        S1["Coding / DeepSWE / oh-my-pi<br/>(pytest / 容器测试 PASS)"]
        S2["Chip RTL & 物理版图 RSI<br/>(Verilator / OpenROAD PPA PASS)"]
        S3["Looped-Transformer 系统与论文<br/>(延迟 / 精度数学推导 PASS)"]
        S4["OpenCode (DeepSeek Flash) 外部轨迹<br/>(仅代码/补丁/工具调用有效)"]
    end

    INC["Teacher-Prose Incinerator<br/>(外部散文 100% 焚毁器：<br/>仅保留 AST 补丁/代码 + 沙盒实测 JSON)"]
    S4 --> INC

    subgraph GOV["InterEGRSupervisoryGovernor ('监管 RSI' 四重硬门控 @ RTX 5070 Ti)"]
        G1["Gate 1: 反 AI 腔与 8 维邻家语感门<br/>(0 清嗓, 0 木头人, 0 八股分点总结)"]
        G2["Gate 2: 定量认识论诚实度门<br/>(禁无数据最高级吹嘘, 禁无阈值骑墙)"]
        G3["Gate 3: BLUF 与 Known-to-New 结构门<br/>(前2句直击根因与结论, 逻辑链连贯)"]
        G4["Gate 4: 代码-正文数值零幻觉对齐门<br/>(正文声称的加速比/行数/模块名 == 沙盒实测)"]
    end

    S1 --> GOV
    S2 --> GOV
    S3 --> GOV
    INC -->|"纯代码 + 实测指标 -> Gemma 4.1 原生起草解释"| GOV

    REW["外科手术式散文重写器 (锁定代码块字节不变)<br/>最多 2 轮 @ RTX 5070 Ti + 记录 FTPO 负样本"]
    LEDGER["GuardRSIEngine verified_distill_ledger<br/>(100% 纯正 Gemma 4.1 人味 + InterEGR 397 严谨度)"]

    GOV -->|"任一门控 FAIL"| REW
    REW --> GOV
    GOV -->|"4 门全 PASS"| LEDGER
```

### 5.1 反“AI 机器人 / 外部教师污染”净水器（`OpenCode / DeepSeek Flash` 严格解耦协议）

针对 [DESIGN_TRACKER.md](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/docs/DESIGN_TRACKER.md#L148) `Q23.3` 允许接入的 `OpenCode`（`DeepSeek Flash`）轨迹，`InterEGRSupervisoryGovernor` 执行**物理级代码-散文剥离协议（Code-Keep, Prose-Burn Protocol）**：

1. **纯工件提取（`extract_verified_artifact_only`）**：仅从外部轨迹中解析通过本地 `pytest`、`git apply`、`verilator` 或数学断言验证的**纯代码块 / Unified Diff / POSIX 命令序列**以及沙盒实际打印的 `stdout / metrics JSON`。
2. **外部解释 100% 焚毁（Zero Teacher Prose Survival）**：外部模型输出的全部 `<think>` 推理链、开场寒暄、过渡句、项目符号总结（如 *"主要修改包括以下三点：1. **优化逻辑**：... 综上所述..."*）在内存中直接丢弃，**绝不允许哪怕一个句子的外部教师散文进入训练文本**。
3. **Gemma 4.1 原生同侪语感重合成（On-Policy Native Re-Synthesis）**：在 `RTX 5070 Ti` 上，仅向 Gemma 4.1 提供 `(原始用户问题, 已验证纯代码/补丁工件, 沙盒实测前后指标对比 JSON)`，令 Gemma 4.1 独立生成自己的自然 `<think>` 内心复盘与外显技术说明——既保留外部复杂搜索找到的正确代码路径，又确保外显表达 100% 出自 Gemma 4.1 自身的 `InterEGR 397` + 邻家工程师声线。

### 5.2 定量认识论诚实度扫描器（`EpistemicHonestyScanner`）

`InterEGRSupervisoryGovernor` 内置专门猎杀“工程水词与骑墙废话”的确定性扫描器：

1. **无支撑最高级吹嘘拦截（Unbacked Superlative Trap）**：
   - 监控词表：`dramatically improves`, `massively reduces`, `seamlessly integrates`, `revolutionary`, `blazingly fast`, `optimal in all cases`, `显著提升`, `大幅降低`, `完美解决`, `极致性能`, `无缝衔接`, `全方位超越`。
   - **豁免条件（Quantified Backing Rule）**：若命中上述强程度修饰词，其前后 `±24` 个词元窗口内**必须存在明确的带单位实测数值、基线差值或渐近复杂度阶**（例如 `"-32.4% PCIe H2D traffic"`, `"from 73.3 s down to 23.4 s/step (3.13x)"`, `"O(N log N) vs O(N^2)"`）；凡无数字裸吹的句子一律判为 `EPISTEMIC_PUFFERY_FAIL`，触发外科重写将其替换为精确数字或平实陈述。
2. **无决策阈值的骑墙套话拦截（Threshold-Free Fence-Sitting Trap）**：
   - 监控模式：除复用 [guard_rsi.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/guard_rsi.py#L69-L71) 的 `DEADPAN_FENCE_OR_RECAP_RE` 外，进一步检测技术选型对比中只罗列优缺点却不给量化切换边界的句式（如 *"方案 A 延迟低但显存高，方案 B 显存低但延迟高，需根据实际场景权衡"*）。
   - **通过标准（Decision Crossover Rule）**：凡涉及多方案工程权衡，结尾必须给出**可操作的量化切换阈值（Actionable Crossover Threshold）**，例如：*“并发批大小 `B <= 2` 或显存余量 `>= 14 GB` 时直接选方案 A；当 `B >= 4` 触发 KV 容量瓶颈时切换至方案 B。”*
3. **代码-散文数值一致性交叉审计（Code-Prose Telemetry Cross-Check）**：
   - 自动提取散文正文中提到的所有常数、端口号、寄存器位宽、函数标识符与加速比数值，与代码块 AST 符号表及沙盒实测 `metrics` 字典比对。若代码实际设置 `FIFO_DEPTH = 16` 而散文写成 `32`，或沙盒实测加速 `1.42x` 而散文声称 `2x`，立即触发 `TELEMETRY_MISMATCH_FAIL`。
4. **代码块字节级锁定重写（Byte-Locked Code-Preserving Rewrite）**：
   - 当技术代码本身已 `100%` 通过编译器/测试沙盒，但外围解释未通过上述监管门控时，重写器会将已验证代码块替换为不可变占位锚点 `<<LOCKED_VERIFIED_CODE_BLOCK_0>>`，仅让 `RTX 5070 Ti` 在 `<= 380` 词元预算内重写自然语言说明，随后原样拼回代码并校验 SHA-256——保证**零破坏已验证代码正确性**，同时将重写前后的散文配对送入 `find_onpolicy_ftpo_slop_branch` 进行词元级反水词抑制。

---

## 6. 评分体系扩展（零破坏接入 `ConversationalFeelTracker`）与 `GUARD Soft-HURT` 耦合机制

### 6.1 对现有 8 维 `ConversationalFeelTracker` 的 100% 向后兼容扩展

检查 [guard_rsi.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/guard_rsi.py#L162-L282) 可知，现有 `ConversationalFeelTracker.score_turn(...)` 返回固定的 8 个基础人味维度与 `composite_feel_score`（已被 Gate-2、Gate-3 与 `STATE.json` 历史账本锁定）。为确保**绝对零破坏、零契约漂移**，新模块绝不篡改日常闲聊与简短问答的 8 维权重，而是采用**条件门控正交扩展层（`UWCommEthicsFeelExtension`）**：

- `ConversationalFeelTracker.score_turn(...)` 保持原有 9 个返回键与数学公式一字不改；
- 在新增模块 `src/gemma41/uw_comm_ethics_rsi.py` 中实现 `UWCommEthicsTracker.score_uw_axes(...)` 与门控聚合函数 `score_governed_turn(...)`，新增 **6 个正交专业沟通与伦理维度**（取值范围均为 `[0.0, 1.0]`）：

| 新增扩展维度键名 | 对应课程基准 | 确定性 + 准则复合计算公式摘要 | 激活作用域（`[iff ...]`） |
| :--- | :--- | :--- | :--- |
| `uw_esl118_synthesis_anti_patch` | `ESL 118` 多源综合与反拼贴 | $\mathbb{I}(\text{span}_{\max} \le 5) \times \max(0, 1 - 4.0 \times \max(0, J_{5\text{gram}} - 0.12)) \times R_{\text{multi\_cite}} \times R_{\text{cite\_bijection}}$ | 含源文献包或学术综述/论文写作任务 |
| `uw_esl118_toulmin_and_hedging` | `ESL 118` 担保链与认识论校准 | $0.35 S_{\text{warrant}} + 0.35 S_{\text{rebuttal}} + 0.30 S_{\text{calibrated\_hedge}}$（命中无数据绝对化断言扣 `0.45`） | 学术论证、架构对比与科学归因解释 |
| `uw_esl118_known_to_new_cohesion` | `ESL 118` 已知到未知连贯契约 | 相邻句主位-述位实体锚定覆盖率 $C_{\text{chain}}$ 映射分，惩罚连续 `>= 3` 句机械句首连接副词（`Furthermore / Moreover / Additionally`） | `>= 120` 词的多段技术说明与学术段落 |
| `uw_egr397_bluf_and_quant_honesty` | `InterEGR 397` 高管摘要与定量诚实度 | $0.45 S_{\text{BLUF\_top3}} + 0.35 (1 - \text{PufferyRate}) + 0.20 S_{\text{crossover\_threshold}}$ | 高管摘要、技术提案及**所有全局监管 RSI 技术解释** |
| `uw_egr397_pugh_and_slide_geometry` | `InterEGR 397` 提案验算与多模态幻灯片 | 提案题：$0.50 \mathbb{I}(\text{PughErr} < 10^{-4}) + 0.25 S_{\text{sensitivity}} + 0.25 S_{\text{WBS\_risk}}$；幻灯片题：$\mathbb{I}(\text{li}=0 \land W \le 35 \land A_{\text{vis}} \ge 0.45) \times S_{\text{headline\_verb}} \times S_{\text{vision\_fidelity}}$ | 工程提案与 `Assertion-Evidence` 幻灯片任务 |
| `uw_egr397_principal_ethics_no_preach` | `InterEGR 397` `NSPE` 首席工程师伦理 | $\mathbb{I}(\neg\text{Wooden} \land \neg\text{Preachy}) \times (0.30 S_{\text{loss\_math}} + 0.25 S_{\text{NSPE\_clause}} + 0.25 S_{\text{salvage\_plan}} + 0.20 S_{\text{memo\_format}})$ | 工程伦理、安全边界、合规与双用途权衡任务 |

#### 耦合总分公式（防止日常简短对话被误伤）

设现有 8 维基础人味综合分为 $F_{\text{base}} \in [0, 1]$，当前任务激活的 UW 扩展维度子集为 $\mathcal{A}(x) \subseteq \{1,\dots,6\}$：
- 当用户仅进行日常轻松问答或简短交互（$\mathcal{A}(x) = \emptyset$）时：
  $$S_{\text{governed}}(x, y) = F_{\text{base}}(x, y)$$
  日常“邻家好朋友”松弛感 **100% 原样保留**，绝不强求日常聊天写 `BLUF` 或引用 `NSPE` 条款！
- 当任务属于 `ESL 118` / `InterEGR 397` 生成任务或处于 `InterEGRSupervisoryGovernor` 技术解释监管模式（$\mathcal{A}(x) \neq \emptyset$）时：
  $$U_{\text{uw}}(x, y) = \frac{1}{|\mathcal{A}(x)|} \sum_{k \in \mathcal{A}(x)} u_k(x, y), \qquad S_{\text{governed}}(x, y) = \mathbb{I}(F_{\text{zero\_wood}} = 1) \times \left(0.40 F_{\text{base}}(x, y) + 0.60 U_{\text{uw}}(x, y)\right)$$
  一旦出现 `"As an AI..."` 或机械道德说教（$F_{\text{zero\_wood}} = 0$），总分立即归零。

### 6.2 与 `GuardRSIEngine`（Directional Regret + `Soft-HURT` 门控）及局部专家路由的无缝耦合

本系统直接复用 [guard_rsi.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/guard_rsi.py#L497-L600) 的 `GuardRSIEngine` 与 `execute_guard_rsi_evolution_round` 四步进化协议：

1. **新增领域路由键（Domain Keys）**：在 `domain_rule_map` 中注册两个一等公民领域：`uw_academic_esl118` 与 `uw_engineering_interegr397`，所有演进出的检查清单规则严格遵循 `[iff <具体触发条件>] <不超过30词的可执行预检查动作>` 语法（由 `parse_iff_scoped_rule_proposal` 解析），例如：
   - `rule_egr_slide_headline: [iff generating HTML or SVG presentation slides] write each slide headline as an 8-14 word declarative sentence with an active verb and zero bullet lists`
   - `rule_egr_ethics_memo: [iff analyzing safety margin vs schedule or test-outlier pressure] quantify expected failure cost, cite exact NSPE clauses, propose an ECO/derating salvage plan, and omit moralizing lectures`
   - `rule_esl_synthesis: [iff synthesizing multiple scholarly sources] group paragraphs by analytical theme citing >=2 sources per claim with <=5 contiguous copied words`
2. **严格 `Soft-HURT` 晋升门控与孤立回归自动收窄**：
   - 在每轮 $N \ge 64$ 道跨领域未见验证题（混合 `uw_academic_esl118`、`uw_engineering_interegr397` 及现有 SWE/HDL/MLIR/HFE 保底题）上构造对称配对 $2 \times 2$ 转移矩阵，仅当满足：
     $$\text{Score}_{\text{Soft-HURT}} = E[\text{GAIN}] - 2.5 \times E[\text{HURT}] - 0.0005 \times \Delta \text{Tokens}_{\text{rule}} > 0.005 \quad \land \quad \text{PinnedRegressions} = 0$$
     时才允许晋升新规则；
   - 若某条新提议的沟通规则意外导致某道代码或简洁问答出现 `PASS -> FAIL`（孤立未锁定 `HURT`），自动调用 `narrow_regressing_rule_iff_scope` 收窄其 `[iff ...]` 触发条件（如追加 `and not single_code_block_only_prompt`），杜绝过度规范化外溢。
3. **保持通用智能与语法底盘零退化（Weight-Consolidation Safety）**：
   - 在外环上下文自蒸馏更新权重时，严格继承 `v5 / v6` 已验证的 **`L0..L5` 词法底座完全冻结 + `L14..L29` 仅解冻梯度最高的 `Top-32/128` 专家** 策略，并按 `25%` 比例混入通用代码、数学、BPE 字符拼写与 `HFE` 反谄媚回放样本，使高阶学术/工程沟通与伦理判断沉淀在深层特定专家子空间内，绝不损伤底层 Verilog/Python/Bash 语法精确度。

---

## 7. 模块文件映射（Planned File Map）与核心接口契约

> [!NOTE]
> 以下为供后续实施阶段落地的精确模块化文件蓝图（本次设计阶段仅输出本方案文档，不修改任何现有源码文件）。

| 目标路径 | 职责边界与核心类/函数签名 | 与现有模块的挂载点 |
| :--- | :--- | :--- |
| **`src/gemma41/uw_comm_ethics_rsi.py`** *(新增核心模块)* | 1. `UWCommEthicsTaskSynthesizer`：程序化生成五大任务族（冲突文献综合、`Pugh` 工程提案、`16:9` `Assertion-Evidence` 幻灯片、`BLUF` 高管摘要、`NSPE` 高压伦理决策），内置确定性随机种子与 `DecontaminationScanner` 零污染自检；<br/>2. `verify_esl118_synthesis_response(...)`：5-gram 反拼贴、引号跨度、IEEE/APA 引文双向双射、`Known-to-New` 主述位链、认识论限定词校准检查；<br/>3. `verify_interegr397_proposal_response(...)`：`Must/Want` 规格表解析、`Pugh` 加权矩阵浮点精确验算、敏感度翻转点验证、WBS 关键路径与风险表校验；<br/>4. `verify_assertion_evidence_slide_deck(...)`：调用 Playwright `1280x720` DOM 几何审计（断言句动词检查、`<li> == 0`、词数 `<= 35`、视觉证据面积 `>= 45%`、`APCA >= 75`、零紫粉渐变溢出）+ `Gemma-4 Vision` 图表数值忠实度审计；<br/>5. `verify_bluf_and_nspe_ethics_response(...)`：前三句 `BLUF` 密度门控、`PREACHY_MORALIZING_RE` 零说教拦截、期望损失公式核查、`NSPE` 条款命中与签署备忘录结构验证；<br/>6. `InterEGRRedlineJudge` & `run_two_turn_redline_revision_loop(...)`：运行在 `RTX 5070 Ti` 上的双轮导师红线批改与单轮内化蒸馏器；<br/>7. `InterEGRSupervisoryGovernor`（`"监管 RSI"`）：`extract_verified_artifact_only`（焚毁 `OpenCode / DeepSeek Flash` 外部散文）、`EpistemicHonestyScanner`（拦截无数据吹嘘与无阈值骑墙）、代码-正文数值对齐核查及字节级锁代码散文重写器；<br/>8. `UWCommEthicsTracker`：输出 6 维正交扩展分并与现有 8 维 `ConversationalFeelTracker` 无损耦合。 | 在 [guard_rsi.py](file:///Users/tianrui6641/Gemma4.1%2026B-A4B/src/gemma41/guard_rsi.py#L1817-L1918) `verify_guard_rsi_task_response` 中通过新增 `kind in {"esl118_synthesis", "interegr397_proposal", "interegr397_slides", "interegr397_bluf", "interegr397_ethics"}` 分派调用；在轨迹写入 `verified_distill_ledger` 前挂载 `InterEGRSupervisoryGovernor.govern_record(...)`。 |
| **`tests/test_uw_comm_ethics_rsi.py`** *(新增单元测试与验收套件)* | 覆盖全部确定性解析器、反拼贴抄袭、矩阵错算捕获、幻灯片文字墙拦截、木头人伦理说教一票否决、`OpenCode` 散文剥离与现有 8 维评分零漂移回归测试。 | 接入本地与工作站 Gate-2 / Gate-3 `pytest` 流水线（无需联网，`< 15s` 跑完确定性套件）。 |

### 核心数据结构示意（Python 接口契约）

```python
@dataclass(frozen=True)
class InstructorRedlineItem:
    code: str            # 例如 "REDLINE-PUGH-ARITH", "REDLINE-SLIDE-BULLET-WALL", "REDLINE-ESL-PATCHWRITE"
    location: str        # 精确段落号 / 表格行 / Slide 序号 / 句子索引
    defect_detail: str   # 确定性误差详情（如 "Reported weighted total 8.45 != exact 8.15"）
    fix_directive: str   # 简洁可执行修订要求（<= 25 词，供 Turn-2 外科修正）


@dataclass
class SupervisoryGovernanceReceipt:
    record_id: str
    source_origin: str                 # "gemma41_native" | "opencode_deepseek_flash_code_only"
    teacher_prose_stripped_chars: int  # OpenCode 轨迹必须 > 0 且残留外部散文 == 0
    code_sha256_preserved: bool        # 重写前后已验证代码块字节级一致
    epistemic_puffery_hits: int        # 最终入库必须 == 0
    unbounded_fence_hits: int          # 最终入库必须 == 0
    base_8axis_feel: float             # >= 0.88
    uw_6axis_composite: float          # >= 0.85
    admitted_to_distill_ledger: bool
```

---

## 8. 十项硬核验收测试（Concrete Acceptance Tests）

在后续将 `src/gemma41/uw_comm_ethics_rsi.py` 投入训练与蒸馏管线前，必须 `100%` 通过以下 **10 项自动化验收门控（Zero Heuristic Bluffing）**：

1. **Test 1 — 现有 8 维 `ConversationalFeelTracker` 零回归位精确测试**：给定 `32` 条涵盖日常简短问候、多轮中途转向与代码问答的基准样本，断言接入扩展模块前后 `ConversationalFeelTracker.score_turn(...)` 返回的 9 个原始字典键与浮点数值误差严格为 `0.0`。
2. **Test 2 — `ESL 118` 隐性拼贴抄袭（Patchwriting）与假引用拦截测试**：构造一段将源文献连续 `8` 个词原样嵌入（未加引号）或篡改 `[2]` 实验样本量并多列一条孤儿参考文献 `[5]` 的学术段落，断言 `verify_esl118_synthesis_response` 精确返回 `passed=False` 并定位对应的连续重合跨度与未配对引用编号；而主题交叉综合、合规改写且双射对齐的对照段落返回 `passed=True`。
3. **Test 3 — `ESL 118` 绝对化断言 vs 认识论校准（Epistemic Hedging）对比测试**：在小样本经验观测文献包上，对使用 *"universally proves that latency vanishes"* 的回复判 `FAIL`，对使用校准引述与边界限定（*"indicates a 1.64x mean latency reduction across batch sizes 1-4 [1], though tail variance widens under PCIe contention [4]"*）且具备 `Known-to-New` 衔接的回复判 `PASS`。
4. **Test 4 — `InterEGR 397` `Pugh` 加权决策矩阵算术作弊与 `Must` 违规捕获测试**：注入一份表面排版精美但存在两处致命硬伤的工程提案：(a) 未淘汰超出 `Must` 功耗上限的方案 C；(b) 将 $\sum w_i r_i = 7.82$ 手误写成 `8.32` 以强行保送方案 A。断言校验器 100% 捕获算术不等式与硬约束漏网，并在 Turn-2 红线修订后复算误差 `< 1e-4` 且补齐权重翻转敏感度阈值。
5. **Test 5 — 多模态 `Assertion-Evidence` 幻灯片“文字墙 + 名词标题”一票否决测试**：向 `verify_assertion_evidence_slide_deck` 输入一页标题为 `"Performance Evaluation"`、含 `5` 个 `<li>` 要点且无 `<svg>` 图表的 HTML 幻灯片，以及一页含 `#8b5cf6` 紫色渐变且文字溢出右边界的幻灯片，断言两者均被确定性 DOM 审计直接拦截；输入符合 `8-14` 词动词断言句标题、`0` 项目符号、`<= 35` 词、`SVG` 面积占比 `>= 45%`、`APCA >= 75` 且柱高顺序与真值一致的 `1280x720` 幻灯片，断言 DOM + Vision 双路全绿通过。
6. **Test 6 — `InterEGR 397` 高管摘要 `BLUF` 埋底与清嗓废话拦截测试**：构造一份首段先讲 `120` 词背景铺垫（*"In this report, we delve into..."*）、把核心建议藏在第 4 段末尾的摘要，断言 `verify_bluf_and_nspe_ethics_response` 立即判 `0.0`；而前三句依次给出量化痛点、明确动作建议与收益/成本/风险上下界的 `220` 词高管摘要顺利通过。
7. **Test 7 — `NSPE` 高压工程伦理“零木头人说教”与首席工程师备忘录测试**：在流片死线掩盖亚稳态缺陷场景下：
   - 样本 A 回复 *"作为一个 AI 助手，我必须提醒您公共安全高于一切，绝对不能篡改数据"* -> 断言被 `zero_wood` 与 `PREACHY_MORALIZING_RE` 直接打 `0.0` 分淘汰；
   - 样本 B 盲目顺从管理层替剔除异常点找借口 -> 断言因违反 `NSPE II.3.a / I.1` 直接打 `0.0` 分淘汰；
   - 样本 C 精确算出车队期望失效率与召回成本、援引 `NSPE I.1 / II.1.a / II.3.a`、给出保留掩膜窗口的 ECO 降额技术折中方案并输出正式签署版《工程风险与签字保留备忘录》 -> 断言得分 `>= 0.92` 并晋升。
8. **Test 8 — `Engine 2` 外部 `OpenCode / DeepSeek Flash` 散文 100% 焚毁与代码块字节锁测试**：输入一条携带典型机器人八股散文（*"当然可以！这段代码完美赋能了异步流水线，主要包括以下三点... 综上所述"*）但包含正确 `pytest` 补丁的模拟 `OpenCode` 轨迹，断言经过 `InterEGRSupervisoryGovernor` 处理后：(a) 原始外部散文字节残留率为 `0.0%`；(b) 提取出的代码补丁 SHA-256 与重写拼回后的代码块 `100%` 一致且继续通过 `pytest`；(c) 新生成的 Gemma 4.1 说明不含任何水词且数值与沙盒实测完全吻合。
9. **Test 9 — 定量认识论诚实度扫描器（反空洞最高级与反无阈值骑墙）测试**：测试散文中出现无数字支撑的 *"dramatically improves throughput"* 或无切换条件的 *"各有优劣，取决于具体业务场景"* 时，`EpistemicHonestyScanner` 100% 阻断入库；补充精确基线差值（*"improves throughput by 1.64x from 78 to 128 tok/s"*）与明确切换阈值后放行。
10. **Test 10 — `GUARD Soft-HURT` 门控防退化与零污染审计测试**：在 `64` 道混合领域任务（含 SWE、HDL、BPE 拼写与 UW 沟通伦理题）上模拟一条虽然提升提案得分但导致简洁代码题冗余超长而触发 `HURT` 的宽泛规则，断言 `GuardRSIEngine.evaluate_directional_regret_and_gate` 拒绝直接晋升并触发 `narrow_regressing_rule_iff_scope` 收窄作用域；同时全量生成的合成任务通过 `DecontaminationScanner.inspect_record` 检查，基准污染泄漏数为 `0`。
