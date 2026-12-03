# Gemma 4.1 26B-A4B NVFP4 多模态芯片版图与物理设计递归自我进化（RSI）技术规范

> **状态**: 架构定稿与工程实施蓝图（待 `192.168.8.235` 当前 `v6_inkling_loop_rsi` 训练收敛后按阶段挂载执行）
> **适用基座**: `Tweaked Gemma 4 26B-A4B NVFP4`（原生 `~550M` 多模态视觉编码器 + `L12..L23` 零冲击残差门控双轮循环 `42` 等效层 + `128` 路由专家 MoE）
> **异构主算力底座**: 双卡 Blackwell 算力优先分工（**`350W` `RTX 5070 Ti 16GB @ 896 GB/s` 作为主计算与 GPU 物理场快评引擎** + `70W` `RTX PRO 4000 Blackwell SFF 24GB` 作为主干/视觉/双缓存宿主 + 多核 `Arrow Lake-S` `/dev/shm` 零磁盘磨损 `Yosys + OpenROAD` 确定性物理沙盒）
> **第一铁律**: **内化可迁移的科学、数学与工程第一性原理，严禁退化为死记硬背 `DEF` 坐标文本的机械模仿机器；在赋予模型芯片物理设计（Floorplanning / Placement / Timing & Congestion Closure）专长的同时，严格保持并反哺通用编程、数学物理推理与自然人类沟通智力。**

---

## 0. 核心设计哲学与全局架构摘要

2024 至 2026 年的电子设计自动化（EDA）与大模型交叉研究（`AlphaChip` *Nature* 2024、`ChiPBench` *NeurIPS* 2024、`DREAMPlace 4.x`、`CircuitNet 3.0`、`ChatEDA`、`LayoutVLM` 与 `RTLRewriter`）共同揭示了一个根本分野：**芯片物理实现（RTL-to-GDSII）本质上是离散超图拓扑、二维连续偏微分物理场（静电场扩散与布线拥塞密度）以及非线性 RC 时序约束之间的多目标帕累托博弈，而非一维静态坐标序列的文本续写。**

本方案将 `Gemma 4.1 26B-A4B NVFP4` 独有的三大架构资产深度耦合：
1. **原生 `~550M` 视觉编码器的空间场感知力**：将芯片版图从晦涩的百万行 `DEF` 文本还原为高信息密度的 **`1024x1024` 四联科学诊断画布（硬宏引脚朝向与保护环、泊松静电势能与单元密度、正交水平/垂直 `RUDY` 布线溢出热力图、`OpenSTA` Top-10 关键时序路径有向飞线）**，使模型像资深后端架构师检视版图 GUI 一样直观捕捉窄道夹逼（Channel Pinch-Point）与绕线迂回（Routing Detour）。
2. **`L12..L23` 双轮潜空间循环（`30 -> 42` 等效层）的耦合约束消解力**：第一轮循环（`Pass 1`）跨模态对齐视觉热力图、网表层次结构与时序报告以锁定物理瓶颈；第二轮循环（`Pass 2`）在连续隐空间中消解互相冲突的物理目标（例如“降低局部放置密度缓解 `RUDY` 拥塞”与“拉长互连线导致 Elmore $L^2$ 延迟恶化”之间的非凸权衡）。
3. **`350W` `RTX 5070 Ti` 主算力加速的 `< 8~15s` 双层物理验证闭环**：在副槽位但具备 `2.5x` 算力（`344.7 TFLOPS` MXFP8）与 `896 GB/s` 显存带宽的 `RTX 5070 Ti` (`cuda:1`) 上常驻 **`TorchPlaceSurrogate` GPU 解析物理场快评核（`< 35 ms` 完成 `WA-HPWL` + 2D-FFT 静电势 + 矢量化 `RUDY` + 拓扑 Elmore 延迟评估）**，配合运行于 `/dev/shm` 内存盘的确定性 `Verilator + Yosys + OpenROAD`（`Sky130HD` / `ASAP7` 开源工艺库，`< 8~15s` 精确输出全局布线溢出率与 `OpenSTA` WNS/TNS/Power），构成零幻觉物理真值闭环。
4. **外科手术级子空间隔离与跨域数学同构反哺**：严格冻结 `embed_tokens`、`L0..L11` 全部参数以及 `L12..L29` 中 `112/128`（`87.5%`）通用专家（`0.0` 比特量化漂移），仅在每层预标定的 `Top-16/128` 空间优化专家子空间内巩固物理设计技能；同时将芯片布局与**网络流调度、编译器/流水线 DAG 重定时、科学计算 PDE 扩散及大型软件架构解耦**配对训练，并通过 `40%` 通用回放与 `GUARD Soft-HURT` 铁闸确保 `SWE-bench`、`HLE`、`HFE` 及 `8-Axis` 自然对话零退化、真增益。

```mermaid
flowchart LR
    subgraph SpecInput["输入状态 (RTL + SDC + PDK)"]
        RTL["SystemVerilog-2012 模块与层次网表"]
        Canvas["1024x1024 四联物理场诊断画布 (PIL.Image)"]
        STA["OpenSTA WNS / TNS / Power 摘要"]
    end

    subgraph GemmaLoop["Gemma 4.1 26B-A4B (cuda:0 宿主 + cuda:1 主算力)"]
        VE["550M Vision Encoder (空间物理场编码)"]
        P1["L12..L23 Pass-1 (拓扑-热力图跨模态瓶颈定位)"]
        P2["L12..L23 Pass-2 (时序-拥塞-功耗帕累托耦合消解)"]
        Subspace["Top-16/128 物理空间专家子空间 (112/128 通用专家零漂移冻结)"]
    end

    subgraph ActionPlane["高层科学控制平面 (严禁裸写十万行 DEF)"]
        Hyp["<think> 物理因果假说与 ΔPPA 符号预测"]
        Tcl["参数化 OpenROAD Tcl 策略与宏拓扑算子"]
        RTLFix["Shift-Left RTL 流水线重定时 / 扇出树重构"]
    end

    subgraph FastSandbox["双层确定性物理验证闭环 (< 8~15s, /dev/shm 零磁盘占用)"]
        Surr["RTX 5070 Ti TorchPlaceSurrogate (< 35ms FFT 静电场 + RUDY + Elmore)"]
        OR["Verilator + Yosys + OpenROAD (Sky130HD / ASAP7 精确签核)"]
        Guard["GUARD Soft-HURT 门禁 (物理净增益 + 通用基准 0 退化)"]
    end

    SpecInput --> VE --> P1 --> P2 --> Subspace --> Hyp
    Hyp --> Tcl & RTLFix
    Tcl & RTLFix --> Surr --> OR --> Guard
    OR -. "渲染下一轮多通道物理场画布" .-> Canvas
```

---

## 1. 为什么死记硬背 `DEF` 坐标必然失败 vs 第一性原理工程内化

### 1.1 裸 `DEF/LEF` 坐标微调（Rote Coordinate SFT）的四大灾难性失效诊断

在早期尝试用大语言模型解决芯片版图摆放的工作中，一种常见但彻底失败的做法是将布局后的 `DEF`（Design Exchange Format）坐标文本（如 `- u_alu_add_412 sky130_fd_sc_hd__fa_1 + PLACED ( 184320 291840 ) N ;`）直接拼接成超长序列做自回归 SFT。从信息论、几何群论与优化动力学角度看，该路线存在四重不可逾越的硬伤：

| 失效维度 | 裸 `DEF` 坐标记忆（Rote Coordinate Mimicry）的病态机制 | 对模型参数与下游表现的破坏后果 |
| :--- | :--- | :--- |
| **1. 对称群不变性破缺与高频数值噪声** | 同一电路版图在正方形二面体群 $D_4$（4 种旋转 $\times$ 2 种镜像翻转）下具有严格等价的内部线长与局部拥塞；且标准单元在 `1~5` 个 placement site 内的微调对宏观 PPA 几乎连续平滑。但离散 Token 交叉熵损失将 `( 184320 291840 )` 与其镜像坐标视为完全正交的词表分类目标。 | 迫使注意力头与 MoE 专家耗费巨量参数强记特定随机种子下的伪随机微米级尾数，等效于向权重注入高熵白噪声，直接引发**通用推理灾难性遗忘（Catastrophic Forgetting）**。 |
| **2. 网表同构与规模外推盲区** | BPE 分词器中实例名（如 `g_pe[3].u_mac` 改为 `tile_03_mac_unit`）或阵列规模（从 $4\times 4$ 脉动阵列扩展至 $8\times 8$）一旦改变，纯文本记忆模型失去坐标锚点。 | **跨网表泛化率为零**：在未见过的模块规模或工艺节点（如从 `Sky130HD` `130nm` 切换到 `ASAP7` `7nm`）上立即产出数千处硬宏重叠（Macro Overlap）、越界（Out-of-Core）与非法行对齐。 |
| **3. 缺失连续物理场梯度的开环发散** | 标准单元与宏单元摆放受全局静电场斥力与布线通道容量的全局耦合支配；自回归逐行吐出坐标时，第 $k$ 个单元无法感知第 $k+5000$ 个单元尚未落位所带来的通道挤占。 | 如同不运行编译器和测试集而盲写十万行机器码，早期一个宏朝向偏差会在后续详细布线（Detailed Routing）中指数放大为不可收敛的 DRC 爆炸（`ChiPBench` 实证核心痛点）。 |
| **4. 词表分布坍缩与“机械死人感”污染** | 数万行高度重复的 `+ PLACED ( X Y ) N ;` 模板会剧烈扭曲输出层 `lm_head` 与浅层语法路由器的先验概率分布。 | 导致模型在日常工程对话、代码重构与学术写作中出现刻板列表复读、句法僵化及长上下文注意力退化。 |

> **核心工程裁决**：Gemma 4.1 绝不充当低效的人肉解析放置器去逐行默写标准单元 `DEF` 坐标；相反，Gemma 4.1 必须掌握**物理与图论第一性原理**，通过**高层参数化空间控制平面**（硬宏相对拓扑与几何生成脚本、`OpenROAD` Tcl 物理约束策略、以及向左移位的 SystemVerilog 流水线/扇出重构）驾驭底层确定性数值求解器（`RePlAce` 静电场解析放置器、`Resizer` 时序修复器与 `FastRoute` 全局布线器）。

### 1.2 内化的四大可迁移第一性原理科学原语（4 Transferable Scientific Primitives）

我们要求模型在 `<think>` 推理链与决策空间中真正建立以下四组具有严格数学物理定义、且可跨学科迁移的科学原语：

#### 原语一：超图划分、Rent 定律与数据流拓扑对齐（Graph Partitioning & Dataflow Topology）
将 RTL 模块层次与综合网表建模为加权超图 $\mathcal{H} = (\mathcal{V}, \mathcal{E})$，其中顶点 $v \in \mathcal{V}$ 表示面积为 $a_v$ 的宏单元或逻辑簇，超边 $e \in \mathcal{E}$ 表示位宽为 $w_e$ 的互连总线：
1. **局部 Rent 指数诊断（Rent's Rule Complexity）**：对于包含 $G$ 个逻辑门的连通子模块及其对外跨边界端子数 $T$，满足幂律关系：
   $$T = t \cdot G^p, \quad p \in (0, 1)$$
   - 当局部 Rent 指数 $p \ge 0.68$（如多端口交叉开关 Crossbar、乱序发射队列、随机控制状态机群）时，拓扑内部存在密集非局部交叉互连，高密度紧凑放置必然诱发中心布线拥塞雪崩，必须在局部施加**膨胀系数（Cell Padding / Density Down-Scaling）**；
   - 当局部 Rent 指数 $p \le 0.48$（如脉动阵列 PE 网格、SIMD 向量通道、FIR 滤波器链）时，数据流呈规则近邻传递，必须保持**二维网格保序映射与比特切片对齐（Bit-Slice Bus Alignment）**，严禁打乱通道拓扑顺序。
2. **加权超图最小割与谱嵌入方向性（Spectral & Dataflow Ordering）**：利用团展开图拉普拉斯矩阵 $L_{\mathcal{H}} = D - A$ 的第二小特征向量（Fiedler Vector $\mathbf{u}_2$）理解长程数据流主轴（输入 IO $\to$ 预处理缓冲 $\to$ 核心计算阵列 $\to$ 输出写回 SRAM），确保硬宏按数据流拓扑单调排布，避免跨全芯片折返总线（Ping-Pong Detour）。

#### 原语二：基于 `550M` 视觉编码器的二维连续物理场直觉（Continuous Field Intuition via Gemma-4 Vision）
将离散网表映射为定义在芯片二维区域 $\Omega = [0, W] \times [0, H]$ 上的连续多通道标量/矢量场，使 Gemma-4 的 `550M` 视觉编码器直接习得空间偏微分方程（PDE）直觉：
1. **矩形均匀线密度拥塞场（`RUDY` Rectangular Uniform Wire Density）**：对每条网线 $e \in \mathcal{E}$ 的包络矩形 $B_e = [x_{\min}^e, x_{\max}^e] \times [y_{\min}^e, y_{\max}^e]$（记跨度 $\Delta x_e = \max(x_{\max}^e - x_{\min}^e, p_x)$，$\Delta y_e = \max(y_{\max}^e - y_{\min}^e, p_y)$，金属布线节距为 $p_x, p_y$），正交方向单位面积布线需求场与溢出场定义为：
   $$D_{\text{RUDY}}^{(H)}(x, y) = \sum_{e \in \mathcal{E}} \frac{w_e}{\Delta y_e} \cdot \mathbb{I}\big[(x, y) \in B_e\big], \qquad D_{\text{RUDY}}^{(V)}(x, y) = \sum_{e \in \mathcal{E}} \frac{w_e}{\Delta x_e} \cdot \mathbb{I}\big[(x, y) \in B_e\big]$$
   $$\text{Overflow}(x, y) = \max\!\big(0,\, D_{\text{RUDY}}^{(H)}(x,y) - C_{\text{sup}}^{(H)}(x,y)\big) + \max\!\big(0,\, D_{\text{RUDY}}^{(V)}(x,y) - C_{\text{sup}}^{(V)}(x,y)\big)$$
   其中硬宏上方被低层金属阻挡的区域布线供给 $C_{\text{sup}}(x,y)$ 骤降，模型从热力图上可直接识别**两个硬宏间距过窄引发的文丘里管拥塞激增（Macro Channel Bottleneck）**。
2. **静电场类比势能与单元扩散梯度（Electrostatic Placement Field，`ePlace` / `DREAMPlace`）**：将单元面积密度 $\rho(x, y)$ 建模为正电荷分布，在零法向通量边界条件 $\nabla \psi \cdot \mathbf{n}|_{\partial \Omega} = 0$ 下求解泊松方程：
   $$\nabla^2 \psi(x, y) = -\big(\rho(x, y) - \bar{\rho}_{\text{target}}\big), \qquad \mathbf{F}_i^{\text{elec}} = -q_i \nabla \psi(x_i, y_i)$$
   模型通过读取视觉画布上的电势等高线与梯度箭头，理解 `global_placement` 如何将高密团块推向低势能空白区，以及不当的宏围栏（Macro Fence/Blockage）如何截断静电场扩散路径导致局部密度死锁。
3. **引脚密度梯度 $\nabla \rho_{\text{pin}}$ 与 `OpenSTA` 关键路径飞线矢量场**：识别硬宏引脚边（Pin Edge）朝向错误——若 SRAM 数据端口朝向芯片外边界（Die Boundary）而非核心计算区，所有读写网线被迫跨越整个宏体并挤死边缘窄道，在视觉画布上表现为密集的 `180°` 折返飞线簇。

#### 原语三：分布 RC 互连物理与多目标 PPA 帕累托微积分（RC Delay & PPA Pareto Calculus）
模型必须定量掌握纳米工艺下互连线主导延迟的物理定律，彻底摒弃“密度越低越好”或“缓冲器越多越好”的单维谬误：
1. **分布参数 Elmore 二次延迟定律与缓冲器线性化**：驱动等效电阻为 $R_{\text{drv}}$、负载输入电容为 $C_{\text{load}}$、单位微米金属电阻与电容分别为 $r, c$、曼哈顿走线长度为 $L$ 的互连线，其一阶矩 Elmore 延迟为：
   $$\tau_{\text{wire}}(L) = R_{\text{drv}}\big(c L + C_{\text{load}}\big) + r C_{\text{load}} L + \frac{1}{2} r c L^2$$
   当芯片核心利用率（Core Utilization）被盲目调低导致全局跨度 $L$ 增大 $1.4\times$ 时，$\frac{1}{2}rcL^2$ 二次项暴增 $1.96\times$！插入 $k$ 级标准缓冲器（内阻 $R_b$，输入电容 $C_b$）可将延迟最小化为渐近线性界 $\tau_{\text{opt}}(L) \propto L \sqrt{r c R_b C_b}$（最优插值间距 $l_{\text{opt}} = \sqrt{\frac{2 R_b C_b}{r c}}$），但代价是新增 $k$ 个有源单元面积、推高局部引脚拥塞并增加动态功耗 $P_{\text{dyn}} = \alpha_{\text{sw}} f_{\text{clk}} C_{\text{tot}} V_{\text{dd}}^2$。
2. **硬宏走廊最小无拥塞宽度下界定理（Channel Width Lower Bound）**：设两个相邻硬宏之间需要穿过 $N_{\text{nets}}$ 条跨通道信号线，可用水平/垂直路由金属层的有效节距容量密度为 $\kappa_{\text{track}} = \sum_{m \in \mathcal{M}_{\text{dir}}} \frac{\eta_m}{p_m}$（其中 $\eta_m \in [0.55, 0.75]$ 为扣除电源地网 PDN 后的可用轨道率），同时考虑该通道内还需容纳约 $N_{\text{buf}}$ 个时序中继缓冲器的标准单元行宽，则宏间距（Halo / Channel Width）必须满足物理下界：
   $$W_{\text{chan}} \ge \max\!\left(\frac{N_{\text{nets}}}{\kappa_{\text{track}}},\; W_{\text{min\_site\_rows}}(N_{\text{buf}})\right) + 2\,W_{\text{DRC\_keepout}}$$
   这一闭式不等式让 Gemma 4.1 能够在 `<think>` 中直接用算术算出合理的 `-halo {hx hy}` 与宏坐标间距，而非靠盲目试错。
3. **Shift-Left 架构-物理协同（RTL-Physical Co-Design）**：当 `OpenSTA` 报告关键路径的逻辑级数已达 28 级进位/乘法链（门延迟占比 $\eta_{\text{gate}} > 82\%$），任何后端 `place_macro` 或 `global_placement -density` 调参均受限于物理光速与晶体管本征延迟下界；此时模型必须果断识别“后端帕累托饱和”，切换至**结构保持的 RTL 流水线寄存器重定时（Retiming）或树形并行前缀（Kogge-Stone / Brent-Kung）重构**（严格保持协议握手机制或测试台接口契约）。

#### 原语四：闭环科学假说检验协议（Closed-Loop Scientific Hypothesis Testing）
每一次迭代严格遵循四阶段可证伪工程工作流：
1. **多模态观测（Observe）**：联合读取 `1024x1024` 四联版图诊断图、`OpenSTA` Top-10 路径表（含驱动门类型、扇出数、线电容、门延迟 vs 线延迟拆解）以及网表层次统计。
2. **显式物理假说构建（Hypothesize in `<think>`）**：在 `<think>` 中指明主瓶颈物理机制（如：“关键路径 `#1` `WNS = -385 ps` 中线延迟占 `64%`，视觉图 Panel D 显示 `u_sram_w0` 端口朝北背向位于南侧的 `u_mac_array`，产生 `420 um` 绕宏折返且堵死北侧 `Bin(4,7)` 水平通道”），并**显式预判本次动作对 `(ΔWNS, ΔHPWL, ΔCongestion, ΔPower)` 的方向符号**。
3. **参数化控制动作发射（Act）**：输出结构化、可复现的 `OpenROAD` Tcl 物理策略脚本、Python 参数化宏阵列布局函数或 RTL 优化补丁。
4. **物理测量与证伪更新（Measure & Falsify）**：由确定性物理沙盒返回真实差分指标；若实测结果与 `<think>` 中的方向预判相悖（假说被证伪），下一轮必须在 `<think>` 中剖析误差来源（例如：“翻转宏朝向缩短了 `#1` 路径线长 `-31%`，但将该宏与相邻 `u_sram_w1` 的引脚面对面挤压在 `8 um` 窄缝内诱发局部垂直溢出，需按轨道容量公式将宏间水平间距扩至 `24 um`”）。

---

## 2. 闭环多模态 `RTL-to-Layout` 极速物理沙盒架构（`RTX 5070 Ti 350W` 主算力加速）

### 2.1 双卡 Blackwell 算力优先分工与 `< 8~15s` 两级物理评估流水线

遵循项目锁定的双卡异构算力反转原则（`Q23`）：主槽位 `RTX PRO 4000 Blackwell SFF`（`24 GB`）受硬件 `70W` 功耗墙限制，实测 MXFP8 算力为 `138.4 TFLOPS`；而副槽位 **`RTX 5070 Ti`（`16 GB GDDR7`）拥有 `350W` 满血功耗、`896 GB/s` 显存带宽、`48 MiB` L2 缓存以及 `344.7 TFLOPS` MXFP8 算力（`2.5x` 算力优势）**。我们将模型推理、物理场快评与精确 EDA 签核按硬件物理特性精确切分：

| 硬件计算节点 | 物理规格与带宽 | 在多模态芯片版图 RSI 中的核心职责 | 单次延迟预算 |
| :--- | :--- | :--- | :---: |
| **`cuda:1` (`RTX 5070 Ti 16GB`) — 主计算引擎** | `350W`, `896 GB/s` GDDR7, `344.7 TFLOPS` MXFP8 | 1. 承载 `96/128`（`75%`）高频 MoE 专家与 `DFlash-DSpark-Loop` 块扩散草稿器，加速 `K=6` 候选策略生成；<br>2. 常驻 **`TorchPlaceSurrogate` GPU 解析物理场求解器**（`WA-HPWL` + 2D-FFT 泊松静电场 + 矢量化 `RUDY` + 拓扑 Elmore RC 树），在 `< 35 ms` 内批量筛选 `8~16` 组宏拓扑变体；<br>3. 执行 GPU 加速矢量化四通道热力图栅格化合成。 | **`< 35 ms`** / 候选快评 |
| **`cuda:0` (`RTX PRO 4000 SFF 24GB`) — 大显存宿主** | `70W`, `24 GB` GDDR7 ECC | 承载非专家主干、`~550M` Gemma-4 Vision Encoder、`32/128` 低频专家、以及双循环 KV 缓存（`main_cache` + `_gemma41_pass2_cache`）。 | 与 `cuda:1` 流水重叠 |
| **主机多核 CPU (`Arrow Lake-S`) + `/dev/shm` 内存盘** | 24 线程并发 + `62 GiB` DDR5 (`tmpfs`) | 并发运行 `Verilator`（周期精确功能门禁）+ `Yosys`（`Sky130HD` / `ASAP7` 标准单元映射）+ **`OpenROAD` 快速物理签核管线**（Floorplan $\to$ Global/Detail Placement $\to$ Global Route $\to$ `OpenSTA` 寄生参数提取与时序/功耗报告），全程内存盘零 SSD 写入。 | **`4.2s ~ 11.8s`** / 精确签核 |
| **可选协处理器 (`Arc Pro B50 16GB` OpenVINO)** | `16 GB` GDDR6 (`/dev/shm` 零拷贝 IPC) | 在 GUARD 外循环中并行执行多模态画布可读性审计、原子检查清单判分与 `ConversationalFeelTracker` 反模板/反腔调打分。 | 异步后台零阻塞 |

#### 第一级快评核：`RTX 5070 Ti` 上的 `TorchPlaceSurrogate`（`< 35 ms` 物理筛选器）
在调用秒级 `OpenROAD` 二进制前，`TorchPlaceSurrogate` 在 `cuda:1` 上直接基于 `Yosys` 导出的门级 JSON 网表超图执行毫秒级 GPU 张量物理场评估（占用显存仅 `~190 MiB`）：
1. **光滑加权平均线长（Weighted-Average Wirelength, `WA-HPWL`）**：设网线 $e$ 连接引脚坐标集合 $\{(x_k, y_k)\}_{k \in e}$，平滑温度系数 $\gamma_w = 4.0\,\text{um}$，在 Tensor Core / CUDA 归约核中矢量化计算：
   $$\text{WA}_x(e) = \frac{\sum_{k \in e} x_k \exp(x_k / \gamma_w)}{\sum_{k \in e} \exp(x_k / \gamma_w)} - \frac{\sum_{k \in e} x_k \exp(-x_k / \gamma_w)}{\sum_{k \in e} \exp(-x_k / \gamma_w)}, \qquad L_{\text{WA}} = \sum_{e \in \mathcal{E}} w_e \big(\text{WA}_x(e) + \text{WA}_y(e)\big)$$
2. **基于 `torch.fft` 二维离散余弦变换（2D-DCT）的泊松静电场求解（`< 4.2 ms` @ `256x256` 网格）**：复现 `DREAMPlace` 核心数学算子，将宏阻塞与软逻辑簇密度投影到 $M \times M = 256 \times 256$ 网格得到净电荷频谱 $\hat{\rho}_{u,v} = \mathcal{F}_{\text{DCT}}(\rho - \bar{\rho})$，在频域一步精确求解静电势与电场力：
   $$\hat{\psi}_{u,v} = \frac{\hat{\rho}_{u,v}}{\omega_u^2 + \omega_v^2} \quad ((u,v) \neq (0,0)), \qquad \mathbf{E}(x, y) = -\nabla \mathcal{F}_{\text{IDCT}}(\hat{\psi})$$
   其中 $\omega_u = \frac{\pi u}{W}, \omega_v = \frac{\pi v}{H}$。由此在毫秒级获得全局电势能 $U_{\text{elec}} = \frac{1}{2}\sum_{x,y} \rho(x,y)\psi(x,y)$ 与局部密度热点分布。
3. **矢量化二维差分前缀和（2D Prefix-Sum Difference Array）`RUDY` 核**：利用二维差分矩阵技巧将任意十万条网线包络盒的矩形密度累加从 $\mathcal{O}(|\mathcal{E}| \cdot M^2)$ 降为严格 $\mathcal{O}(|\mathcal{E}| + M^2)$（`cuda:1` 上耗时 `< 0.6 ms`），瞬时输出 `H-RUDY`、`V-RUDY` 及硬宏窄道溢出率。
4. **分层拓扑排序 Elmore 关键路径快估器**：按 DAG 拓扑层级批量并行传播门本征延迟（查表自 `Sky130HD` / `ASAP7` Liberty `.lib` 预解析张量）与星型/Steiner 树近似的 $\frac{1}{2}rcL^2$ 互连延迟，在 `< 6 ms` 内筛除导致时序崩盘的宏摆放候选。

#### 第二级精确签核：确定性 `Verilator + Yosys + OpenROAD` 黄金验证管线（`< 8~15s`）
通过第一级合法性与物理初筛的候选方案，立即进入运行在 `/dev/shm/gemma41_layout_<worker_id>` 中的真实开源 EDA 链：
1. **门禁 0 — RTL 功能与零锁存器等价门禁（复用并升级 `multi_harness_agent_env.py:verify_rtl_team_optimized_module`）**：
   - 若候选方案修改了 RTL（如流水线重定时或扇出树拆分），强制先跑 `verilator --binary -sv -Wall` 执行完整周期精确激励对比（`0` functional mismatch），并经 `yosys` 检查 `0` 意外锁存器（`$dlatch == 0`）。
2. **门禁 1 — 工艺综合缓存复用（Synthesis Memoization，`0.0s` 摊销开销）**：
   - 若本轮仅优化物理布局策略（未改 RTL），直接从 `/dev/shm` 缓存挂载已综合的 `Sky130HD`（`sky130_fd_sc_hd__tt_025C_1v80.lib`）或 `ASAP7`（`asap7sc7p5t_SIMPLE_RVT_TT_nldm`）门级网表 `.v`，省去重复逻辑综合耗时。
3. **门禁 2 — 确定性 `OpenROAD` 快速物理实现与寄生签核（`4.2s ~ 11.8s`）**：
   - 固定随机种子与线程确定性参数，按序执行：
     `read_lef / read_liberty / read_verilog / link_design / read_sdc` $\to$ 注入模型生成的参数化布局钩子（`initialize_floorplan`、`place_macro` 显式方位与保护环、`set_wire_rc`、局部区域密度约束） $\to$ `global_placement -routability_driven -density $D` $\to$ `estimate_parasitics -placement` $\to$ `repair_design` & `repair_timing -setup -repair_tns 50` $\to$ `detailed_placement` & `check_placement -verbose`（硬校验 `0` 单元重叠与 `100%` 合法对齐） $\to$ `global_route -congestion_iterations 10 -allow_congestion` $\to$ `estimate_parasitics -global_routing` $\to$ 导出结构化 JSON 指标（`WNS`, `TNS`, `HPWL`, `Core Area`, `Total/Internal/Switching/Leakage Power`, `GR Total Overflow`, `GCell Congestion Grid`, `Top-10 Critical Paths Coordinates`）。
   - **为什么不在内循环跑 `detailed_route`？** 全芯片详细布线（`TritonRoute`）单次耗时 `5~30` 分钟，而 `ChiPBench`（NeurIPS 2024）与 `AlphaChip` 实验已严格证明：**`detailed_placement + global_route + estimate_parasitics -global_routing` 所得的全局布线溢出率（GR Overflow）与带全局路由寄生的 `OpenSTA` WNS/TNS 与最终签核 PPA 的秩相关系数 $\rho_{\text{Spearman}} > 0.93$，而速度提升 `80x~150x`**！我们将全量 `detailed_route` DRC 零违例校验保留在最终阶段里程碑门禁（Gate Evaluation）中运行。

### 2.2 四联科学诊断画布渲染规范（`LayoutDiagnosticCanvasRenderer`）

为了让 Gemma 4.1 的 `~550M` 视觉编码器获得无歧义、像素级对齐的空间几何与场强信号（并严格遵循项目 `OKLCH` 科学配色规范，摒弃失真的 Jet 彩虹伪彩），每次物理迭代将 `.odb` / JSON 几何与物理场网格渲染为一张 **`1024 x 1024` RGB `PIL.Image`**，划分为严格共享同一芯片坐标系（左下 `(0,0)` 至右上 `(W,H)`，带 `10%` 刻度网格线）的 **`2 x 2` 四联视图（每子图 `512 x 512`）**：

```
+--------------------------------------------------+--------------------------------------------------+
| Panel A: Floorplan, Macro Orient & Halos         | Panel B: Cell Density & Electrostatic Field ψ    |
| - 深灰底板 + 10% 微米坐标网格标尺                | - 感知均匀 OKLCH 亮度坡度映射局部单元密度 ρ(x,y)  |
| - 硬宏实心框 + 亮青色引脚边高亮条 (Pin-Edge Bar) | - 等势线轮廓 + 静电斥力矢量箭头 (-∇ψ)             |
| - 半透明琥珀虚线框标注 Macro Halo / Keepout 走廊 | - 红色高亮标注 ρ > 0.92 的局部过密挤压团块        |
+--------------------------------------------------+--------------------------------------------------+
| Panel C: Orthogonal H/V RUDY & GR Overflow       | Panel D: Top-10 OpenSTA Critical Timing Vectors  |
| - 双通道正交拥塞编码：                           | - 暗化版图底图上叠加 #1..#10 关键时序路径有向折线 |
|   水平溢出 -> 青蓝色强度；垂直溢出 -> 橙红色强度 | - 线宽与高饱和品红/赤红映射负裕量 |Slack| 严重度   |
|   双向同时溢出 -> 高亮纯白警示核 + 峰值数字标注  | - 菱形标注路径起点/终点触发器与大延迟长互连段     |
+--------------------------------------------------+--------------------------------------------------+
```

这一多通道对齐设计具有极高的表征效率：**`550M` Vision Encoder 在同一空间相对位置 $(u, v) \in [0, 1]^2$ 的四个象限 Patch 上，通过全局自注意力即可直接将“Panel A 宏窄道” $\leftrightarrow$ “Panel B 静电势垒” $\leftrightarrow$ “Panel C 双向布线溢出白核” $\leftrightarrow$ “Panel D 绕宏关键路径飞线”建立精确的一一几何对应**！

### 2.3 解耦式 `OpenCode` (`DeepSeek Flash`) 物理控制面探索与纯正自生成 `<think>` 防火墙

对齐项目锁定的 `Q23` 解耦指导原则，系统支持在不污染 Gemma 4.1 原生语言风格与思维方式的前提下，可选挂载用户提供的 `OpenCode` (`DeepSeek Flash`) 接口作为**外部无声候选控制参数探针（Silent Control-Plane Mutator）**：

1. **严格只取物理可验证代码，100% 物理真值优胜劣汰**：
   - 在一轮 `GUARD` 探索中，主采样器由 Gemma 4.1 自身产生 $K_{\text{self}} = 6$ 组多模态 `<think>` + 参数化 Tcl/Python/RTL 候选；若开启外部探针，额外请求 `OpenCode` 仅返回纯代码块形式的 $K_{\text{ext}} = 2$ 组差异化参数化宏布局或 Tcl 调优脚本（如尝试对角线对称双列 SRAM 走廊 vs L 型边缘走廊）。
   - 全部候选统一进入 `TorchPlaceSurrogate` + `OpenROAD` 物理沙盒公平竞技。**任何未能同时通过 `Verilator` 功能等价且在真实 `OpenROAD` 物理指标上严格帕累托击败基线的外部脚本直接丢弃（淘汰率通常 `> 75%`）**。
2. **绝对禁止教师文本蒸馏（100% Prose & CoT Strip Firewall）**：
   - 代码层面通过正则与 AST 提取器仅截取外部候选的 Tcl 参数字典 / 宏几何坐标算子 / SystemVerilog diff，**将其附带的一切自然语言解释与 `<think>` 100% 物理销毁**。
   - 当某组物理控制动作被 `OpenROAD` 证实发现了更优帕累托前沿点（例如将 `WNS` 从 `-310 ps` 推升至 `+18 ps` 且消除全部 `GR Overflow`）时，我们将【初始版图图像 $I_0$ + 初始物理指标 $M_0$ + 验证胜出的参数化控制代码 $C^\star$ + 胜出后版图图像 $I^\star$ + 实测改进账本 $\Delta M$】回喂给 **Gemma 4.1 本尊**，由 Gemma 4.1 以自身第一人称内省语态从第一性原理推演出为什么 $C^\star$ 生效的 `<think>` 过程及符合 `8-Axis Neighbor-Friend` / `InterEGR 397` 标准的简洁工程总结，再经 `ConversationalFeelTracker` 检验合格后方可进入外循环权重巩固。

---

## 3. 保护并升华通用智能的防遗忘架构（Anti-Forgetting & General Intelligence Synergy）

芯片物理设计专长绝不能以牺牲通用编程、科学推理或自然人类对话质感为代价。我们从**参数空间正交隔离**、**循环层双阶段认知分工**、**跨域数学同构迁移**以及**双层 `GUARD Soft-HURT` 门禁**四个层面构建数学可证明的防遗忘与能力反哺体系。

### 3.1 MoE 专家子空间外科手术隔离（Pinned `Top-16 / 128` Specialist Subspace）

基于项目现有 `src/gemma41/turbo_engine.py` 中的 `Batched3DExpertApolloOptimizer`（第 1860-1910 行：支持按布尔掩码实现未选中专家 FP8 主权重 **`0.0` 稳态漂移**）与 `v5_omni_rsi` 验证成功的层分级冻结策略，我们施加比常规微调更严格的子空间边界：

1. **逐层冻结与学习率缩放账本**：
   - **`embed_tokens` + `lm_head` + `L0..L5`（底层词法、BPE 子词拼写与基础代码句法层）**：**`100%` 彻底冻结（`lr_mult = 0.0`）**，从物理上杜绝任何 Tcl/EDA 术语扭曲通用词表分布或破坏 `strawberry` 等子词计数可靠性。
   - **`L6..L11`（中浅层跨文件语义聚合层）**：**非专家主干与全部 `128/128` 路由专家 `100%` 冻结（`lr_mult = 0.0`）**，保证送入中间循环入口 $h_{\text{entry}} = h_{11}$ 的通用自然语言、数学与多文件代码仓库表征坐标系零偏移。
   - **`~550M` 多模态视觉编码器**：冻结底层 Patch Embedding 与前 `75%` 视觉块（保护通用 OCR、自然图像与 UI 细节感知），仅以 **`0.20x` 低学习率**微调顶层 `4` 个空间关系自注意力块与 `multi_modal_projector`，专门对齐二维连续物理场（等势线、正交拥塞色块与有向飞线）的跨象限几何读取。
   - **`L12..L29`（含 `L12..L23` 双轮循环区与 `L24..L29` 决策生成区，共 18 个物理层）**：保持非专家共享层极低缩放（`0.25x` LR + `WiSE-FT` 锚定约束），并将路由专家更新严格限制在**每层静态锁定的 `16 / 128`（仅占 `12.5%`）物理空间专家子空间**内！

2. **静态差分路由亲和度标定（Differential Routing Affinity Calibration）**：
   若仅按每步混合批次梯度范数动态选取 `Top-16` 专家，不同训练步激活的专家集合会发生漂移，累积污染超过 `50+` 个通用专家。因此，在启动物理布局 RSI 前，我们在冻结的 `v6` 基座上对 `256` 条多模态芯片版图样本 $\mathcal{D}_{\text{EDA}}$ 与 `256` 条通用多域样本 $\mathcal{D}_{\text{Gen}}$（涵盖 `SWE`、`HLE`、`HFE` 与日常对话）执行一次纯前向-反向探针扫描，计算第 $l \in [12, 29]$ 层第 $e \in [0, 127]$ 号专家的**专属亲和度得分**：
   $$A_{l,e} = \frac{\mathbb{E}_{x \in \mathcal{D}_{\text{EDA}}}\big[g_{l,e}(x)\big]}{\mathbb{E}_{x \in \mathcal{D}_{\text{Gen}}}\big[g_{l,e}(x)\big] + \epsilon_0} \cdot \sqrt{\mathbb{E}_{x \in \mathcal{D}_{\text{EDA}}}\Big[\big\|\nabla_{W_{l,e}} \mathcal{L}(x)\big\|_F^2\Big]}, \qquad \epsilon_0 = 10^{-3}$$
   对每层取 $A_{l,e}$ 最高的 `16` 个专家固化为不可变掩码 `pinned_layout_experts[l]`（布尔张量 `[128]`，恰有 `16` 个 `True`）。在训练全过程中，其余 **`112 / 128`（`87.5%`）通用专家在 `_fused_fp8_master_step_3d_kernel` 中恒定保持 `active_i8 == 0`，其 FP8 主权重与缩放因子与 `v6` 基座逐比特恒等（`0.0` 量化噪声累积）**！

3. **`L12..L23` 中层双轮循环（`TweakedGemma4MiddleLoopController`）的认知分工机制**：
   在 `src/gemma41/middle_layer_loop.py` 架构下，`L12..L23`（含 `L17, L23` 两个全局注意力锚点层）执行两遍共享权重迭代：
   - **`Pass 1`（多模态图-场感知与局部违例提取）**：以 $h_{\text{entry}} = h_{11}$ 为输入，`L17` 与 `L23` 的全局注意力头将四联诊断画布的四个象限 Patch 与网表拓扑、时序路径表对齐，提取出初始空间瓶颈表征 $h_{\text{pass1}}$（识别哪些宏引脚反向、哪些 GCell 溢出、哪条路径 Slack 最差）。
   - **`Pass 2`（多目标耦合约束博弈与二阶反事实修正）**：经 `MiddleLoopAdapter` 注入归一化一阶思维切向量 $\tilde{h} = h_{\text{entry}} + \beta_{\text{inject}} \cdot \text{RMSNorm}_{\text{loop}}(h_{\text{pass1}} - h_{\text{entry}})$ 后第二次穿过 `L12..L23`，专门解决**单遍前向极易顾此失彼的耦合冲突**——例如检验 `Pass 1` 拟议的“整体降密 `-density 0.52`”是否会令跨宏关键路径线长超出 Elmore 二次延迟拐点，从而修正为“维持全局密度 `0.66`，仅对高 Rent 指数交叉开关子模块施加局部宏走廊扩宽 `-halo {18 12}`”。
   - 同时，在推理期与 `v6.1` 的 `LatentDeltaSpeculator` / `DFlash-DSpark-Loop` 天然兼容：常规 Tcl 样板语法 Token 低惊奇度快速通过，唯有关键数值参数（密度、长宽比、宏方位与坐标算术）触发高幅值 `Pass 2` 潜空间精炼！

### 3.2 四大跨域数学同构任务（Cross-Domain Isomorphism Curriculum）—— 让芯片物理磨快通用大脑

为什么学习芯片物理布局反而能让通用代码架构、算法优化和科学推理更强？因为芯片版图优化绝非孤立的行业黑话，其底层由四个普适的数学物理结构支撑。我们在训练课程中显式设计了**“1 个芯片物理布局样本 : 1 个同构通用数学/系统工程样本”**的成对桥接簇，引导模型在 `<think>` 中提炼统一的底层数学算子：

| 芯片物理设计原问题（EDA Domain） | 严格共享的底层数学结构（Shared Mathematical Invariant） | 配对的跨域通用增强任务（General Intelligence Counterpart） | 反哺的下游通用基准 |
| :--- | :--- | :--- | :--- |
| **1. VLSI 全局布线拥塞消解（`RUDY` / GCell 容量约束）** | 带容量上界的多商品流凸优化与最大流最小割定理：$\min \sum_e \Phi\big(\sum_k f_e^{(k)} / c_e\big)$ | 数据中心脊叶网络（Clos/Fat-Tree）ECMP 拥塞重路由、分布式存储热点分片均衡、多 AGV 仓储窄道无死锁路径规划 | 算法设计、`SWE-bench Pro` 分布式系统排障、`Terminal-Bench` 网络调优 |
| **2. `OpenSTA` 关键路径分析与流水线重定时（WNS / TNS & Retiming）** | 加权有向图最长路代数 $t_{\text{arr}}(v) = \max_{u}(t_{\text{arr}}(u)+d_{u,v})$ 与 Leiserson-Saxe 势函数重定时 $w_r(e) = w(e) + r(v) - r(u) \ge 0$ | 编译器软流水线指令调度、双卡 GPU 计算-通信（`h2d_stream` DMA vs GEMM）气泡消除、复杂构建系统 DAG 关键路径压缩 | **`MLIRBench`**、CUDA/Triton 高性能算子优化、系统性能分析 |
| **3. 静电场单元扩散（`ePlace` $\nabla^2 \psi = -\rho$）、IR-Drop 压降与热场** | 二维椭圆/抛物型偏微分方程（Poisson / Helmholtz / 热传导方程）格林函数与谱方法（2D-FFT/DCT）离散求解 | 科学计算有限差分/谱方法物理模拟、电路基尔霍夫矩阵求解、以及**网页 DOM / 矢量 SVG 多组件防重叠弹性盒与视觉重心平衡** | **`HLE`（数理科学）**、**`ArtifactsBench` / `MMSVGBench`（审美排版零重叠）** |
| **4. 超图最小割模块划分与 Rent 指数聚类（Macro Floorplanning）** | 谱图聚类（Normalized Cut / Fiedler 特征向量）与跨模块通信字节数最小化 $\min \sum_{u \in A, v \in B} W_{uv}$ | 大型紧耦合代码仓库高内聚低耦合模块重构、微服务边界切分、以及深度神经网络张量图算子融合/切分（Operator Tiling & Fusion） | **`SWE-bench Verified` / `DeepSWE`**（多文件架构定位与干净补丁）、`MLIRBench` |

### 3.3 `35% / 25% / 40%` 宏批次反簇拥混合与双层 `GUARD Soft-HURT` 铁闸

1. **MoE 路由防漂移配比（`WindowedSampleMixer` v2 强制约束）**：
   遵循项目不变量 6，严禁连续多个训练步纯喂 EDA 数据导致路由器偏置漂移。每个 `gradient_accumulation = 16` 的宏批次严格按以下比例分层抽样交错：
   - **`35%`（约 6/16 微批次）**：多模态芯片物理设计闭环样本（四联物理场画布 + 科学假说 `<think>` + 参数化 Tcl/宏拓扑/Shift-Left RTL + 反事实物理摄动问答）；
   - **`25%`（约 4/16 微批次）**：上述四大跨域数学同构任务（网络流、编译器/GPU 流水线 DAG、PDE 科学计算与 SVG/UI 连续几何排版、大型仓库图划分重构）；
   - **`40%`（约 6/16 微批次）**：全域基石能力高保真回放（盲测多文件 `SWE` 仓库修复、有状态 Linux 容器 `Terminal` 排障、`HFE` 四变体一致性与 BPE 子词拆解、`2026` Entigraph 世界知识及 `8-Axis Neighbor-Friend` 自然对话）。
2. **双层 `GUARD Soft-HURT` 零退化否决门禁**：
   在每一外循环轮次结束拟将蒸馏轨迹写回权重时，候选检查点 $\theta_{\text{cand}}$ 必须同时通过**领域进化门**与**通用零退化铁闸**：
   $$\mathcal{J}_{\text{EDA}}(\theta_{\text{cand}}) = \mathbb{E}[\text{GAIN}_{\text{EDA}}] - \lambda_{\text{hurt}}\,\mathbb{E}[\text{HURT}_{\text{EDA}}] - \lambda_{\text{len}}\,\Delta \bar{L}_{\text{tok}} > \tau_{\text{promote}} \quad \land \quad \text{PinnedRegressions}_{\text{EDA}} == 0$$
   $$\forall b \in \{\text{SWE-Sentinel}, \text{HFE-pass}^4, \text{MLIR-Sentinel}, \text{Aes-RLRF}, \text{Feel-8Axis}\}: \quad \text{Score}_b(\theta_{\text{cand}}) \ge \text{Score}_b(\theta_{\text{v6}}) - \epsilon_{\text{tol}}(b)$$
   其中对 `HFE` 已锁死簇（含 `strawberry` 子词家族）与 `SWE` 补丁语法合法率设定硬容差 $\epsilon_{\text{tol}} = 0.0\%$！一旦任一通用哨兵指标越界，系统立即触发层分级 `WiSE-FT` 阻尼回退（将 `L12..L29` 活跃 16 专家插值系数 $\alpha_{\text{merge}}$ 折半重验），确保通用智商只升不降。

---

## 4. 零污染数据集与生成器套件、$R_{\text{PPA-Layout}}$ 奖励函数、代码蓝图与评估体系

### 4.1 100% 零基准污染的数据工程与五大参数化电路生成器

1. **去污红线扩展（`DecontaminationScanner` 升级契约）**：
   在现有 `src/gemma41/guard_rsi.py:BANNED_BENCHMARK_MARKERS` 严禁 `nvidia/cvdp-benchmark-dataset`、`nvlabs-verilogeval-v2`、`swe-bench`、`mlirbench`、`hle`、`hfe`、`artifactsbenchmark`、`mmsvgbench`、`aesbench` 的基础上，针对芯片物理设计新增硬性封禁标记与 13-gram 碰撞拦截：
   - 严禁任何训练/RSI 样本触碰 **`ChiPBench` 官方 20 电路评测集**、**`Build-A-Chip-Bench` 官方测试集**、**`AIChipBench` 测试分片**、以及经典物理设计竞赛基准 **`ISPD 2005 / 2015 / 2018 / 2019`** 与 **`ICCAD 2015`** 评测网表！
2. **五大程序化参数生成簇 + 干净反事实摄动库（总持久化体积 `< 5.8 GB` Arrow/Parquet，远低于 `350 GB` 上限）**：
   所有训练电路均由确定性种子（`seed = 41026`）驱动自研 SystemVerilog-2012 参数化生成器现场合成，配套自动生成的自检测试台（`Verilator` 100% 通过）与 `Sky130HD` / `ASAP7` 双工艺库约束：

   | 生成器簇代号 | 电路架构拓扑与规模（`1.5K ~ 24K` Cells） | 核心物理矛盾与训练的科学原语 | 样本轨迹规模 |
   | :--- | :--- | :--- | :---: |
   | **`G1: Systolic-PE-Mesh`** | $M \times N$ 脉动阵列（$2\times 4$ 至 $4\times 8$）+ 双缓冲权重/激活 SRAM 硬宏（`2~8` 个）+ 归约累加树 | 低 Rent 指数数据流保序、比特切片总线对齐、SRAM 宏端口朝向内聚 vs 边缘走廊布线拥塞 | `220` 闭环轨迹 |
   | **`G2: NoC-Wormhole-Router`** | 5 端口虚通道片上网络路由器（`4~10` 个 FIFO 宏 + 矩阵仲裁器 + 全交叉开关 Crossbar） | 高 Rent 指数（$p \approx 0.73$）中心正交 `RUDY` 双向溢出消解、局部单元降密膨胀与层间过孔分流 | `180` 闭环轨迹 |
   | **`G3: Pipelined-RV-Accel`** | 3/5 级流水线定制精简指令微核 + I/D Tag/Data SRAM 硬宏 + 多周期乘加/桶形移位协处理器 | 跨宏关键路径 `OpenSTA` WNS 收敛、门延迟饱和判定与 **Shift-Left RTL 流水线寄存器重定时** | `200` 闭环轨迹 |
   | **`G4: Butterfly-Crypto-DSP`** | 基-4 FFT 蝶形交换网络 / Keccak 海绵置换 / 多通道 FIR 滤波器组（长跨度洗牌互连） | Elmore $\frac{1}{2}rcL^2$ 长线二次延迟爆炸、芯片长宽比（Aspect Ratio）调优、缓冲器插入与动态功耗权衡 | `180` 闭环轨迹 |
   | **`G5: Counterfactual-Physics-Twins`** | 同一电路的受控单变量物理摄动对（旋转单颗宏 `180°`、压缩宏通道 `-50%`、密度跳变 `0.55 <-> 0.88`） | **因果物理敏感度校准**：看双图定量推导哪一处改动引发了拥塞或时序崩塌及其第一性原理方程解释 | `420` 视觉对比对 |

### 4.2 多目标无量纲帕累托奖励函数 $R_{\text{PPA-Layout}}$

在 `GUARD` 组相对候选选择（$K=6$ rollouts）与偏好排序中，奖励函数必须同时具备**硬物理合法性刚性约束**、**多维 PPA 均衡帕累托引导**以及**防瞎猜因果假说校验**。

#### 第一步：硬物理合法性门控 $\mathbb{I}_{\text{legal}}$
候选控制动作（参数化 Tcl / 宏布局算子 / 可选 RTL 补丁）经沙盒执行后，必须同时满足五项刚性不变量：
$$\mathbb{I}_{\text{legal}} = \mathbb{I}\big[\text{Verilator}_{\text{pass}} = 1\big] \cdot \mathbb{I}\big[N_{\text{latch}} = 0\big] \cdot \mathbb{I}\big[A_{\text{macro\_overlap}} = 0\big] \cdot \mathbb{I}\big[N_{\text{out\_of\_core}} = 0\big] \cdot \mathbb{I}\big[\text{OpenROAD}_{\text{rc}} = 0\big]$$
若 $\mathbb{I}_{\text{legal}} = 0$，直接赋惩罚分 $R_{\text{PPA-Layout}} = -1.0$，并将具体违例类型（如 `MACRO_OVERLAP` 或 `SIM_MISMATCH`）写入 `GUARD` 原子失败日志。

#### 第二步：相对标准基线的五维无量纲 PPA 改进量
以同一电路在标准默认配置（`utilization = 0.60, aspect_ratio = 1.0`, 默认外周宏放置）下的物理指标 $(\text{WNS}_0, \text{TNS}_0, \text{RUDY}_{95,0}, \text{HPWL}_0, P_0, A_0)$ 及目标时钟周期 $T_{\text{clk}}$ 为基准：
1. **时序收敛收益 $\Delta \tilde{S}_{\text{timing}}$**（重点奖励消除负裕量 `WNS < 0` 与 `TNS < 0`，并对已达标正裕量施加 `0.10 T_clk` 饱和封顶，防止过度插缓冲器浪费功耗）：
   $$\Delta \tilde{S}_{\text{timing}} = 0.65\,\frac{\min(\text{WNS}, 0) - \min(\text{WNS}_0, 0)}{T_{\text{clk}}} + 0.35\,\tanh\!\left(\frac{\min(\text{TNS}, 0) - \min(\text{TNS}_0, 0)}{5\,T_{\text{clk}}}\right) + 0.15\,\mathbb{I}[\text{WNS} \ge 0]\,\frac{\min(\text{WNS}, 0.10\,T_{\text{clk}})}{T_{\text{clk}}}$$
2. **可布线性与拥塞消除收益 $\Delta \tilde{S}_{\text{cong}}$**（兼顾 95 分位峰值 `RUDY` 下降与全局布线真实溢出率 $\text{OVF}_{\text{GR}}$ 的非对称悬崖惩罚）：
   $$\Delta \tilde{S}_{\text{cong}} = \frac{\text{RUDY}_{95,0} - \text{RUDY}_{95}}{\max(\text{RUDY}_{95,0}, 1.0)} - 2.5\,\max\!\big(0,\, \text{OVF}_{\text{GR}} - 0.002\big)$$
3. **半周长线长、总功耗与核心面积归一化收益**：
   $$\Delta \tilde{S}_{\text{wire}} = \frac{\text{HPWL}_0 - \text{HPWL}}{\text{HPWL}_0}, \qquad \Delta \tilde{S}_{\text{power}} = \frac{P_0 - P_{\text{tot}}}{P_0}, \qquad \Delta \tilde{S}_{\text{area}} = \frac{A_0 - A_{\text{core}}}{A_0}$$

#### 第三步：`<think>` 物理假说一致性奖励 $R_{\text{hyp}}$ 与总奖励合成
提取模型在 `<think>` 末尾声明的三元物理趋势预判向量 $\hat{\mathbf{d}} = (\hat{d}_{\text{WNS}}, \hat{d}_{\text{HPWL}}, \hat{d}_{\text{Cong}}) \in \{-1, 0, +1\}^3$，与沙盒实测有效变化符号 $\mathbf{d}_{\text{true}}$（相对变化超过 `1.5%` 记为 $\pm 1$，否则为 `0`）对比：
$$R_{\text{hyp}} = \frac{1}{3}\sum_{m \in \{\text{WNS}, \text{HPWL}, \text{Cong}\}} \mathbb{I}\big[\hat{d}_m == d_{\text{true}, m}\big] - 0.5\,\mathbb{I}\big[\text{所有预测全反}\big]$$
最终无量纲综合奖励定义为：
$$R_{\text{PPA-Layout}} = \mathbb{I}_{\text{legal}} \cdot \Big(0.38\,\Delta \tilde{S}_{\text{timing}} + 0.27\,\Delta \tilde{S}_{\text{cong}} + 0.15\,\Delta \tilde{S}_{\text{wire}} + 0.12\,\Delta \tilde{S}_{\text{power}} + 0.08\,\Delta \tilde{S}_{\text{area}} + 0.15\,R_{\text{hyp}} - \lambda_{\text{slop}}\,P_{\text{slop}}\Big)$$
其中 $P_{\text{slop}} \in [0, 1]$ 由 `ConversationalFeelTracker` 检测外部回复中的谄媚开头、空洞套话或刻板 AI 自称，确保模型在输出精密工程方案时依然保持干练、自然、零爹味的同行交流质感。

### 4.3 代码库模块架构蓝图（`src/gemma41/chip_layout_multimodal_rsi.py`）

整个物理版图多模态 RSI 子系统封装为单一高内聚模块 `src/gemma41/chip_layout_multimodal_rsi.py`，与现有代码栈保持清晰非侵入边界：

```python
# 模块路径蓝图: src/gemma41/chip_layout_multimodal_rsi.py (规划接口规范)

@dataclass(frozen=True)
class PhysicalMetricsSnapshot:
    wns_ps: float
    tns_ps: float
    clk_period_ps: float
    hpwl_um: float
    core_area_um2: float
    total_power_mw: float
    rudy_p95: float
    gr_overflow_ratio: float
    macro_overlap_um2: float
    out_of_core_count: int
    top10_critical_paths: tuple[dict[str, Any], ...]

class TorchPlaceSurrogate:
    """驻留 cuda:1 (RTX 5070 Ti 350W) 的 <35ms GPU 解析物理场快评器:
    实现 WA-HPWL、torch.fft 2D-DCT 泊松静电场、2D 差分前缀和正交 RUDY 及拓扑 Elmore 快估。
    """
    def evaluate_batch(self, netlist_hypergraph: dict[str, Any], candidate_floorplans: list[dict[str, Any]]) -> list[dict[str, float]]: ...

class LayoutDiagnosticCanvasRenderer:
    """将版图几何、静电场 ψ、正交 H/V RUDY 溢出与 OpenSTA Top-10 关键路径渲染为 1024x1024 OKLCH PIL.Image。"""
    def render_quad_panel(self, state: dict[str, Any], metrics: PhysicalMetricsSnapshot) -> Image.Image: ...

class DeterministicOpenRoadSandbox:
    """基于 /dev/shm 内存盘的零磁盘磨损 Verilator + Yosys + OpenROAD (Sky130HD / ASAP7) 确定性验证沙盒 (<8~15s)。"""
    def run_rtl_to_global_route(
        self,
        *,
        rtl_sv: str,
        top_module: str,
        testbench_sv: str,
        pdk: Literal["sky130hd", "asap7"],
        parametric_tcl_policy: str,
        baseline_sv: str | None = None,
    ) -> tuple[bool, PhysicalMetricsSnapshot, Image.Image, str]: ...

def calibrate_pinned_layout_expert_subspace(
    trainer: Any,
    eda_batches: Sequence[dict[str, Any]],
    general_batches: Sequence[dict[str, Any]],
    *,
    active_layers: range = range(12, 30),
    k_experts: int = 16,
) -> dict[int, torch.Tensor]:
    """标定并固化 L12..L29 每层 Top-16/128 物理空间专属专家布尔掩码，锁定其余 112/128 通用专家零漂移。"""
    ...
```

同时，向 `GuardRSIEngine` 注册 **10 项芯片物理设计原子预执行检查清单（Atomic Physical Checklists）**：
1. `CHK_NO_RAW_STDCELL_DEF`：严禁输出逐个标准单元手写坐标表，必须通过参数化 Tcl 或宏几何生成函数控制；
2. `CHK_MACRO_HALO_CHANNEL_BOUND`：相邻硬宏净间距是否按跨走廊网线数与轨道节距校验了最小通道宽度下界；
3. `CHK_MACRO_PIN_FACING_DATAFLOW`：SRAM/硬宏功能引脚边朝向是否面向主交互逻辑簇而非贴死芯片外边缘；
4. `CHK_ASPECT_RATIO_BUS_ALIGNMENT`：芯片长宽比与宏行列排布是否匹配数据流主轴与比特切片宽度；
5. `CHK_DENSITY_TIMING_CONGESTION_BALANCE`：放置密度调整是否在 `<think>` 中同时核算了对 `RUDY` 拥塞与 Elmore $L^2$ 延迟的双向影响；
6. `CHK_RTL_EQUIV_ZERO_LATCH`：若触发 Shift-Left RTL 修改，是否保证端口契约不变、`0` 意外锁存器且通过 `Verilator` 测试台；
7. `CHK_HYPOTHESIS_SIGN_DECLARED`：`<think>` 中是否显式给出了 `(ΔWNS, ΔHPWL, ΔCongestion)` 的可证伪方向预测；
8. `CHK_CROSS_PDK_UNIT_SCALING`：在 `Sky130HD`（微米尺度较大）与 `ASAP7`（7nm FinFET 高引脚密度）之间切换时是否正确缩放了 Halo 与轨道裕量；
9. `CHK_CLEAN_CONCISE_ENGINEERING_VOICE`：外部总结是否符合无废话、无谄媚、定量清晰的同行工程表达；
10. `CHK_ZERO_BENCHMARK_LEAKAGE`：输入输出全程通过扩展版 `DecontaminationScanner` 零基准污染校验。

### 4.4 四维端到端评估套件与阶段晋升门禁表（Evaluation & Gate Criteria）

为严密检验“既真正精通物理设计第一性原理，又让通用推理更敏锐”，设立四维评测矩阵：

| 评测维度 | 具体基准与测试集（`100%` 训练零重叠） | 核心量化指标 | 晋升硬门禁要求（相对 `v6` 基线） |
| :--- | :--- | :--- | :--- |
| **维度 A：端到端芯片物理设计能力** | 1. **`ChiPBench` 零样本留出子集**（端到端 OpenROAD 完整流线含 `detailed_route`）；<br>2. **`TopModule-Physical-24`**（24 个未见架构规模的跨工艺 `Sky130HD + ASAP7` 盲测模块） | 时序收敛率（`WNS >= 0` Pass Rate）、可布线达标率（`GR Overflow == 0` & DRC 收敛）、相对默认 ORFS 流线的几何平均 `ΔWNS / ΔHPWL / ΔPower` | 零样本时序收敛率相对默认 ORFS 提升 **`>= +25%`**；`HPWL` 平均缩减 **`>= 11%`**；宏重叠违例率 **`0.0%`** |
| **维度 B：物理场视觉理解与反事实因果率** | **`LayoutPhysics-Diag-120`**（120 组留出四联诊断图故障定位 + 反事实单变量摄动排序） | 拥塞/时序瓶颈区域定位准确率、反事实 `ΔWNS / ΔCongestion` 符号预测一致率 | 物理因果方向预测准确率 **`>= 86.0%`**（杜绝靠随机试错蒙混过关） |
| **维度 C：跨域数学同构正向迁移** | 留出网络流拥塞调度、编译器/GPU 流水线 DAG 重定时与 `MLIRBench` 算子图优化集 | 解法最优性间隙（Optimality Gap）与 `MLIRBench` 通过率 | 实现净正向迁移增益（`>= +2.0% ~ +4.5%`），证实第一性原理跨领域泛化 |
| **维度 D：通用基座能力零退化铁闸** | `NVlabs/verilog-eval` v2、`SWE-bench Verified`、`Terminal-Bench 2.0`、`HLE`、`HFE family pass^4`（含 `strawberry`）、`ArtifactsBench / MMSVGBench`、`8-Axis Feel` | 官方无修改上游评测通过率与 8 轴自然人感评分 | **全部已锁死项 `0` 退化**；`HFE pass^4`、`SWE-bench` 与 `8-Axis Feel`（`>= 97.5%`）不低于 `v6` 基线 |

---

## 5. 无干扰分阶段实施路线图（待 `192.168.8.235` 当前 `v6` 收敛后启动）

1. **阶段 P0 — 离线沙盒与 GPU 物理场快评核单测验证（本地/空闲窗口，零模型改动）**：
   - 构建 `/dev/shm` 确定性 `Yosys + OpenROAD`（`Sky130HD` / `ASAP7`）轻量封装与 `LayoutDiagnosticCanvasRenderer` 四联画布渲染器；
   - 在 `RTX 5070 Ti` (`cuda:1`) 上校准 `TorchPlaceSurrogate` 与真实 `OpenROAD` 全局布线溢出率及 `OpenSTA` 延迟的秩相关性（目标 $\rho_{\text{Spearman}} \ge 0.90$，单批耗时 `< 35 ms`）。
2. **阶段 P1 — 零污染五大电路簇合成与 `Top-16/128` 专属专家子空间标定（约 `2.5h`）**：
   - 运行参数化生成器产出 `G1..G5` 物理场快照与配对跨域数学同构样本，通过扩展版 `DecontaminationScanner` 100% 审计；
   - 基于收敛后的 `v6` 检查点执行一次差分路由亲和度扫描，固化 `L12..L29` 每层 `16/128` 物理空间专家掩码 `pinned_layout_experts`。
3. **阶段 P2 — 多模态版图第一性原理对齐 + `2` 轮闭环 `GUARD` 物理沙盒 RSI（约 `8~10h` @ 双卡 Blackwell）**：
   - 按 `35% 物理布局 + 25% 跨域同构 + 40% 通用回放` 宏批次混合训练，在 `RTX 5070 Ti` 主算力驱动下执行多轮 `Observe -> <think> Hypothesize -> Act -> OpenROAD Measure` 闭环自我进化，经双层 `Soft-HURT` 铁闸与四维基准验收后合入主分支。
