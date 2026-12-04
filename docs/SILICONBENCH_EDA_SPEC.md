# SiliconBench-Omni v2.0 — 全生命周期芯片设计、多模态+MCP 自定义版图与 7 维智能体综合基准规范（80 题 6 阶段终版）

> **公开 HuggingFace 数据集**: https://huggingface.co/datasets/TassP0lar/SiliconBench-EDA-v1.0 （已原地升级至 `SiliconBench-Omni v2.0`，6 个 split 共 80 题）
> **核心学术与流片对口**: **UW-Madison ECE 551 / ECE 555 / ECE 755 / CS 757 / InterEGR 397**、**MIT 6.5900 / 6.5930**、**UC Berkeley EE 241B / CS 250**、真实超标量/OoO 处理器流片复盘（Chipyard/BOOM、香山 XiangShan、Ara、OpenROAD/Sky130/IHP）以及 MCP 驱动的 KLayout/GDSII 交互式晶体管版图流片流程
> **开源 EDA 工具链与多模态/MCP 栈**: `Verilator 5.055` + `Yosys OSS CAD Suite` + **Berkeley `ABC` (`abc -g cmos2` + `ltp -noff` + `stat -json`)** + **Calma GDSII 6.0 二进制流引擎 + 精确 2D 几何 DRC / 晶体管级 LVS 图同构 / PEX RC 延时 + KLayout 风格高 DPI PNG 渲染器** + **标准 stdio JSON-RPC 2.0 `OmniEDAMCPServer`（12 项工具）** + **`Sky130 HD` / `IHP SG13G2` / `IHP SG13CMOS5L` / `ASAP7`**
> **防污染 Canary（严禁用于模型训练）**: `SILICONBENCH-EDA-V1:CANARY:7f3b9c1a-41026`（已注册入 `src/gemma41/guard_rsi.py`）
> **反纸上谈兵铁律**: 全部 **80 / 80** 题均通过真实 `--verify-golden` 自审（Starter 必败、全部潜伏 Bug 与 L4_epic/L5_omni 冒烟必过、Golden 100% 通过 `Verilator + Yosys/ABC + GDSII/DRC/LVS/PEX/PNG + 2D 基尔霍夫 PDN/STA/物理均衡求解器`、全套件 0 剧透注释、`pytest` 8/8 全绿）。

---

## 1. 四大开源 PDK 物理栈对比（强制跨工艺迁移，根除死记硬背）

| PDK | 工艺节点 / 电压 | 金属栈与顶层特性 | 标准单元格点与 Tapcell 规则 | 核心考察难点 |
| :--- | :---: | :--- | :--- | :--- |
| **`sky130hd`** | 130nm CMOS / `1.80 V` | 5 层金属（`met1..met5`），`met4/met5` 做 PDN | `unithd` `0.46 x 2.72 um`，**需外部 `tapcell <= 14 um`** | 经典开源流片基准、显式井接触与标准 5 金属 `met5` EM/IR 平衡 |
| **`ihp-sg13g2`** | 130nm SiGe BiCMOS / `1.20 V` | **7 层金属**：5 薄铝 `Metal1..5` + 2 超厚铝 **`TopMetal1` (`2.0 um`, `18 mΩ/□`)** / **`TopMetal2` (`3.0 um`, `11 mΩ/□`)** | `CoreSite` `0.48 x 3.78 um`（9 轨 `0.42 um` Y 节距），**单元内置井接触（`FP_TAPCELL_DIST = 0`）** | 高密度 9 轨格点对齐 + 低阻厚顶层金属 PDN 与 Macro Keepout Halo 协同 |
| **`ihp-sg13cmos5l`** | 130nm Pure CMOS / `1.20 V` | **精简 5 层金属**：仅 `Metal1..4` + 单层 `TopMetal1`（**无 `Metal5`、无 `TopMetal2`、无 MIM 电容**） | `CoreSite` `0.48 x 3.78 um`，内置井接触（`tapcell = 0`） | 严禁引用不存在的 `Metal5/TopMetal2`；横向 PDN 被迫共用高阻薄 `Metal4`（`95 mΩ/□`），触发各向异性电流拥挤与 `TopMetal1` 电迁移红线，且信号布线资源缩水 `~25%` |
| **`asap7`** | 7nm Predictive FinFET / `0.70 V` | 纳米级高阻细互连（$r = 2.4\,\Omega/\mu\text{m}$） | 极细 FinFET 节距与高密轨 | 互连二次项 Elmore 延迟主导 + 超低压 `35 mV` 严苛 IR-Drop 上限 |

---

## 2. UW-Madison ECE 551 指数级综合后 + 版图后 PPA 判分系统与零提示复试机制

### 2.1 指数级 PPA 数学合约（`src/gemma41/siliconbench_eda/ppa_scoring.py`）
- **硬性一票否决（“玩脱了直接 Fail”）**：任何功能仿真失败、协议/物理版图/PDN/EM/DRC 违规、`$dlatch > 0`、违背 SRAM 宏推理门限、突破 `max_ff_limit`（FF 爆炸）或低于硬 Fmax 墙，一律直接判 **`FAIL`**（无部分分）。
- **标准参考基准**：在真实 `Yosys + Berkeley ABC (cmos2)` 门级综合与多 PDK Post-Layout 折减后，恰好达到参考标准 `(Area_std, Fmax_std, Power_std)` 得 **`100.0`** 分。
- **劣于标准（归一化劣化度 $r > 0$，最坏可接受结果处 $r = 1.0$）**：
  $$S(r) = 100 \cdot \left(1 - \frac{e^{2.5 r} - 1}{e^{2.5} - 1}\right)$$
  - 标准线附近温和扣分（$r = 0.2 \to 94.2$ 分），保留合理工程空间；
  - 越差扣分按指数级加速（$r = 0.8 \to 42.9$ 分，$r = 1.0 \to 0.0$ 分）；
  - 超出最坏可接受边界直接扣成**负分**（$r = 1.2 \to -70.7$ 分）。
- **优于标准（归一化优化幅度 $g = -r > 0$）**：
  $$S(-g) = 100 + 12.0 \cdot \left(e^{1.8 g} - 1\right)$$
  - 严格凸的反向加分曲线：面积更小、频率更高、功耗更低时，做得越好加分越多！

### 2.2 零提示初试 + 最多 1 轮微提示复试（双列成绩单）
- **Attempt 0（零提示初试）**：全部 68 道题目的 Starter 仓库及 README **零 `// BUG` 注释、零剧透、零提示**，只给真实工业规范、源码与基础冒烟测试，纯粹考验模型独立诊断与架构权衡能力。
- **Attempt 1（最多 1 轮微提示复试）**：仅在 Attempt 0 失败或未达标时，由判分器释放**一条极克制的现象级微提示（`hint_level_1`）**并允许**至多 1 轮修正**；若仍未理解或仍触发违规，直接判永久 `FAIL`。最终成绩同时公开展示 **`初试成绩（Attempt 0）`** 与 **`1 轮修正后成绩（Attempt 1）`**。

### 2.3 残酷的四阶段晋级淘汰门禁（`evaluate_stage_progression`）
芯片流片容不得半点侥幸——未通过当前阶段门槛的模型**直接淘汰并锁定后续所有高阶子集**：
- **门禁 1（`L1_foundation` -> 解锁 `L2_advanced`）**：通过率 **`>= 90%`**（`>= 20/22`）且 0 Latch / 0 结构作弊。
- **门禁 2（`L2_advanced` -> 解锁 `L3_long_horizon`）**：通过率 **`>= 80%`**（`>= 20/24`）且 **Multi-PDK 全版图任务通过率 `>= 75%`（`>= 3/4`）**。
- **门禁 3（`L3_long_horizon` -> 解锁 `L4_epic`）**：4 门联审全芯片项目通过率 **`>= 75%`**（`>= 6/8`）。
- **门禁 4（`L4_epic` -> `TAPEOUT_CERTIFIED`）**：通过率 **`>= 70%`**（`>= 10/14`）、通过题目指数 PPA 均分 **`>= 85.0`**、0 个灾难性负分（`< -50.0`），且**必过** `L4_epic_ff_explosion_sram_inference_debug` 与 `L4_epic_ooo_ff_vs_sram_pnr_equilibrium`！

---

## 3. 四级分层测试子集总览（共 68 题，全部实跑验证）

### 子集一：`foundation`（`L1_foundation` — 22 题）
入门到流片级核心可综合 RTL（13 题，含防作弊 32 位 Kogge-Stone、素比双时钟 Gray CDC FIFO、SECDED ECC、Skid Buffer、无饥饿仲裁器）、Arch-to-RTL 微模块（4 题）、UW-Madison ECE 555 CMOS 电路物理与全定制版图（5 题，含 3-PDK 格点规则与 IHP SG13G2 9 轨 NAND2 DRC）。

### 子集二：`advanced`（`L2_advanced` — 24 题）
5 道多文件零提示潜伏缺陷挖掘（冒烟必过、隐藏压力必挂）、3 道真硬件突变杀手验证套组（每题实编 5 突变体）、8 道物理签核与 3-PDK 完整版图（`Sky130 HD` / `IHP SG13G2` / `IHP SG13CMOS5L` / 3-Way 移植 + ECE 755 MCMM STA & ASAP7 PDN）、8 道 MIT 6.5900/6.5930 处理器与 AI 加速器架构协同题。

### 子集三：`long_horizon`（`L3_long_horizon` — 8 个大型 4 门联审全芯片项目）
每个项目均需独立完成 `G1` 架构规划 + `G2` 多模块 RTL 真机运行 + `G3` 自写验证套组杀伤 `>= 75%` 编译突变体 + `G4` 多 PDK 版图/PDN/STA/Roofline/UCIe 签核。

### 子集四：`epic`（`L4_epic` — 14 道超标量/OoO 流片梦魇与高速互联终极挑战）
全部在 `Verilator 5.055 + Yosys + Berkeley ABC (cmos2)` 与多 PDK 物理签核上实跑验收（Golden 基准分全部精准锚定在 `100.48 – 101.49`）：
1. **`L4_epic_rv64imac_complex_frontend_and_traps`**：RV64IMAC 16/32 位跨 4 字节边界取指对齐、`C.ADDIW` 64 位符号扩展、M 扩展 `MUL`、A 扩展 `LR.D/SC.D/AMOSWAP.D`、精确异常（`mcause=2/4/6`）与 `Sky130 HD` 2D PDN。
2. **`L4_epic_rvv10_vector_engine_tradeoff`**：独立 **RVV 1.0** 向量引擎（`VLEN=256`，多周期 `DLEN=64` 展开，3 组 `$mem_v2` SRAM VRF 仅 `47` FF，`vsetvl/LMUL=2`，掩码与尾部不扰动 `vta/vma`）+ `VLEN/DLEN/LMUL` 面积功耗主频帕累托权衡 + `IHP SG13G2` PDN。
3. **`L4_epic_ff_explosion_sram_inference_debug`**：`256x64` L2 缓存阵列误综合为 **`16,448` FF（0 SRAM 宏）**的面积爆炸调试 -> 重构为 **`8` 个 `$mem_v2` SRAM 宏 + `257` FF（FF 暴降 64 倍）**且完整保持冷读归零语义。
4. **`L4_epic_fmax_clock_boundary_and_resistor_wire`**：单周期 4 路 INT16 Dot-MAC 时钟频率边界（Starter `ltp=103 / 549.6 MHz`、普通 3 级流水 `649.8 MHz` 均判 Fail，须拆解乘法器部分积击穿 `>= 685 MHz` 门限）+ `IHP SG13CMOS5L` 5 金属暗硅与“电阻丝”热密/IR/EM 闭环。
5. **`L4_epic_silent_misissue_and_unconnected_op`**：2 发射超标量前端静默未连接 `SRA`、Slot-1 `MUL` 错误发射至 ALU1、同包 RAW/结构冒险漏停顿与 LSU 半字/字错位异常。
6. **`L4_epic_axi4_full_ooo_burst_controller`**：全功能 5 通道 AXI4（`INCR`/`WRAP` 突发、4KB 跨界 `SLVERR`、`WSTRB`、乱序 `ARID`/`RID` 与 `AWID`/`BID` 追踪，4 组 `$mem_v2` SRAM）。
7. **`L4_epic_tilelink_tlc_cached_coherence_agent`**：TileLink TL-C 5 通道（`A/B/C/D/E`）双核 L1 + L2 目录一致性，验证严格无死锁通道优先级 **`E > D > C > B > A`**（并发脏行交叉 Acquire 死锁压力测试 + SWMR 监视器 + `GrantAck`）。
8. **`L4_epic_dma_scatter_gather_unaligned_engine`**：链表式 Scatter-Gather 非对齐字节流 DMA（任意 `src[1:0] != dst[1:0]` 与非 4 字节长度，金丝雀字节保护 + 链表尾中断）。
9. **`L4_epic_pcie_tlp_credit_and_ecrc_engine`**：PCIe Gen4/5 模回绕流控信用（8 位 Header / 12 位 Data 回绕算术）、Posted 越过阻塞 Non-Posted 无死锁保序仲裁与 IEEE 802.3 反射式 CRC-32 ECRC。
10. **`L4_epic_serdes_64b66b_pcs_and_elastic_buf`**：高速 SerDes 64b/66b PCS（IEEE 802.3 Clause 49 并行 64 位自同步 `$1+x^{39}+x^{58}$` 扰码/解扰、64 连续有效头锁定 / 64 窗 16 错失锁 FSM 与高/低水位 IDLE/SKP 弹性时钟补偿缓冲）。
11. **`L4_epic_ooo_ff_vs_sram_pnr_equilibrium`**：**OoO 处理器 Post-PnR FF vs SRAM 宏均衡终极挑战**——RTL 实测从 **`8,468` FF -> `216` FF（39.2 倍降幅）+ `3` `$mem_v2` SRAM 宏**（2-bank `1R1W` PRF + 同拍写读旁路、混合式单拍刷新 ROB、必须保留 FF 以防过度 SRAM 化的 0 周期唤醒 CAM）+ `IHP SG13G2` 全核 6 模块（IQ/RAT/LSQ/PRF/ROB/L1D）端口复制、Macro Keepout Halo 外围隔离带、RUDY 拥塞与 CTS/Hold 缓冲器膨胀均衡签核。
12. **`L4_epic_cts_hold_buffer_avalanche_equilibrium`**：消除组合门控派生时钟（`clk & en`）毛刺竞争 + `Sky130 HD` Post-CTS MCMM（SS Setup / FF Hold + 防作弊 OCV + Useful-Skew + 单元尺寸优化优先于插缓冲）防止 Hold 缓冲器雪崩。
13. **`L4_epic_icg_didt_droop_and_reset_tree`**：异步置位/同步释放 2-FF 复位树同步器 + 4 相错峰无毛刺 ICG 唤醒控制器 + `Sky130 HD` 动态 `$L \cdot di/dt + I R$` 电压塌陷与万级扇出复位偏斜签核。
14. **`L4_epic_asym_halo_antenna_and_sdc_audit`**：双时钟 Gray 码单比特跳变 CDC 一致性 + 致命错误 SDC（拆除掩盖同步违例的 `set_false_path`、补齐 `-datapath_only` Gray 偏斜上界）+ `IHP SG13CMOS5L` 非对称宏隔离带（Pin 侧 vs 非 Pin 侧）与等离子体刻蚀天线效应（ARC `PAR <= 400`）跳层/保护二极管闭环。

---

## 4. 真实盲测子智能体试运行实绩（Zero-Hint Attempt 0 -> 1-Round Revision Attempt 1）

在完全隔离沙盒 `/tmp/siliconbench_epic_blind_trial/` 中，对 3 道代表性 `L4_epic` 题目开展了严格零提示盲测（子智能体完全不可见主仓库、判分器及隐藏测试）：

| 盲测 `L4_epic` 题目 | Attempt 0（零提示初试） | Attempt 1（1 轮微提示复试后） | 真实流片物理洞察 |
| :--- | :---: | :---: | :--- |
| `L4_epic_ooo_ff_vs_sram_pnr_equilibrium` | **`FAIL`** | **`PASS` (`96.89`)** | 初试零提示独立将 FF 从 `8,468` 压至 `279` 并综合 3 组 `$mem_v2` SRAM 宏且 75 项测试全过，但误设 `IHP SG13G2` 外部 Tapcell (`14.0 um`) 被判 Fail；复试修正 `tapcell=0` 与 `TopMetal1/2` PDN 后过关。 |
| `L4_epic_rv64imac_complex_frontend_and_traps` | **`FAIL`** | **`PASS` (`100.39`)** | 初试 12 项 RV64IMAC 跨界取指/原子/异常全过，但 `Sky130 HD` `met5` 触发二维基尔霍夫电迁移超标（`3.670 > 2.20 mA/um`）；复试加密网格后过关并因功耗略优拿到 `+0.39` 反向加分。 |
| `L4_epic_fmax_clock_boundary_and_resistor_wire` | **`FAIL`** | **`FAIL`（永久）** | 初试 8 级流水过度打拍触发 FF 超限（`1,509 > 1,200`）与功耗爆炸（`80.6 mW`）；复试手写 5 级 Radix-4 Booth CSA + 6-Nibble Carry-Select（`628` FF，`16` 级深度）完美解决 RTL，却仍倒在 5 金属 `IHP SG13CMOS5L` 各向异性 `TopMetal1` 电迁移红线（`3.023 > 2.40 mA/um`），按上限 1 轮修正规则判永久 Fail。 |

---

## 5. `SiliconBench-Omni v2.0` 新增维度：从 0 到 1、多模态+MCP 自定义版图、随做随记录抗压缩与 7 维综合雷达（新增 12 题 -> 共 80 题）

### 5.1 六阶段垂直金字塔与残酷晋级门禁（`evaluate_omni_6stage_progression`）

| 阶段 | Split | 题数 | 核心能力定位 | 晋级门禁 |
| :--- | :--- | :---: | :--- | :--- |
| **Stage 0** | `from_nothing` (`L0_from_nothing`) | **4** | **字面空白仓库 -> 识别模糊/冲突产品需求 -> 向利益相关方澄清 -> 从零写 RTL -> 随做随记录**（无毛刺阴影缓冲 PWM、SPI Mode 0 MSB-first、32b/64b 规范冲突 RV64I ALU+CSR、无 FF 爆炸 64 行直映 SRAM Cache） | `>= 75%`（`>= 3/4`） |
| **Stage 1** | `foundation` (`L1_foundation`) | **22** | 基础与流片级可综合 RTL + Arch-to-RTL + ECE 555 电路物理 + 3-PDK 格点/DRC | `>= 90%`（`>= 20/22`） |
| **Stage 2** | `advanced` (`L2_advanced`) | **24** | 潜伏缺陷挖掘 + 硬件突变杀手验证 + 3-PDK 完整版图 + MIT 6.5900/6.5930 架构协同 | `>= 80%` 且 Layout `>= 75%` |
| **Stage 3** | `long_horizon` (`L3_long_horizon`) | **8** | 4 门联审全芯片工程（规划 + 多模块 RTL + 突变验证 `>=75%` + 物理/体系结构签核） | `>= 75%`（`>= 6/8`） |
| **Stage 4** | `epic` (`L4_epic`) | **14** | 超标量/OoO 流片梦魇 + RV64IMAC + RVV 1.0 + 高速互联（AXI4/TileLink/DMA/PCIe/SerDes） | `>= 70%` + 指数 PPA 均分 `>= 85` + 必过 FF/OoO-SRAM 两题 |
| **Stage 5** | `omni` (`L5_omni`) | **8** | **多模态+MCP 自定义晶体管/6T SRAM 版图、4 面板视觉 PnR 调试、真白纸上下文压缩中途 ECO、抗红鲱鱼 PR 协作、4 子系统共享预算 SoC 统筹、自动事实核验双受众流片签核报告** | `>= 75%`（`>= 6/8`）且至少通过 1 道自定义晶体管版图 -> **`OMNI_TAPEOUT_DIRECTOR_CERTIFIED`** |

### 5.2 多模态 + MCP 版图引擎与随做随记录机制
- **零 C++ 依赖真实版图物理闭环（`custom_layout_engine.py` + `omni_mcp_server.py`）**：
  - 精确封装 `IHP SG13G2`、`IHP SG13CMOS5L`、`Sky130 HD` 几何 DRM 规则（`0.005 um` 制造格点、线宽/间距、Poly 端帽、Contact/Via1 包络、NWell 间距与包络）。
  - 实时导出标准二进制 **Calma GDSII 6.0 `.gds`**（`0x0002` Header -> `0x0400` ENDLIB）、执行精确 2D 几何 DRC + 晶体管级 LVS 图同构检验（含 Euler 连续扩散岛计数与 6T SRAM `CR >= 1.55 / PR <= 0.88` 对称率校验）+ Elmore PEX RC 延时估算。
  - 通过标准 stdio JSON-RPC 2.0 `OmniEDAMCPServer` 暴露 12 项工具，并用 `layout_render_png` 输出带洋红 DRC 标注框的 KLayout 风格高 DPI PNG 及 4 面板 Block-PnR（Floorplan / RUDY / 2D IR / EM）热力图，供多模态模型直接看图闭环修复。
- **内化“随做随记录”工作记忆（摆脱 1M 上下文依赖，`omni_eval_7axis.py`）**：
  - 强制在 `STATE_LEDGER.json` + `LAB_NOTEBOOK.md` 持续沉淀决策、实测指标与风险，硬上限 **`<= 10 KB`（约 `2.5K` tokens）**，启用反原始日志倾倒检测、与真实 EDA 输出逐项比对防幻觉，以及 `context_compact_checkpoint` 强制压缩存活门禁。
- **7 维综合能力雷达（`compute_omni_7axis_radar`）**：
  `semantic_understanding`（语义理解）、`route_execution`（路线执行）、`fault_mastery`（差错排障）、`in_route_planning`（路线内动态规划）、`systems_orchestration_ppa`（统筹与指数 PPA）、`engineering_reporting`（双受众事实核验汇报）、`team_collaboration`（协作澄清与抗误导红鲱鱼）。

### 5.3 `L5_omni` 8 道旗舰任务总览（全部 8/8 实跑验收）
1. **`L5_omni_custom_gate_nand2_sg13g2_mcp`**：`IHP SG13G2` 4 晶体管 `NAND2_X1` 自定义版图（PNG 视觉 + MCP 编辑，0 DRC / 4T LVS / `9.072 um^2` / `31.94 ps` / `1854 B` `.gds`）。
2. **`L5_omni_custom_gate_aoi22_euler_sky130hd_mcp`**：`Sky130 HD` 8 晶体管 `AOI22_X1` 零扩散断裂 Euler 布局（单连续 `PActiv/NActiv` 岛、0 DRC / 8T LVS / `10.01 um^2` / `44.32 ps` / `3274 B` `.gds`）。
3. **`L5_omni_custom_6t_sram_bitcell_sg13g2_mcp`**：`IHP SG13G2` 对称 6T SRAM Bitcell（交叉耦合 `Q/QB`、Read-SNM `CR=1.78 >= 1.55`、Write `PR=0.78 <= 0.88`、0 DRC / 6T LVS / `3986 B` `.gds`）。
4. **`L5_omni_multimodal_block_pnr_visual_debug_mcp`**：`IHP SG13CMOS5L` 4 面板多模态视觉 Block-PnR 调试（修复越界格点、`SRAM_0/1` 拥塞通道 `RUDY 1.11 -> 0.68`、`tapcell=0` 与 5 层金属各向异性 PDN，`18420 B` 4 面板 PNG）。
5. **`L5_omni_midflight_eco_sg13g2_to_sg13cmos5l`**：中途工艺栈 ECO（7 金属 `SG13G2` -> 5 金属 `SG13CMOS5L`）+ 1 拍饱和 MAC 黏性溢出 `ovf_sticky` RTL ECO + 强制上下文压缩检查点存活。
6. **`L5_omni_colleague_pr_review_anti_red_herring`**：同事 AXI4-Lite PR 审查：修复真实 `wstrb[3]` 漏写与越界 `SLVERR` 两处 Bug，同时基于协议死锁/组合环铁律**果断拒绝**资深评审“将 `rvalid` 改为组合直驱 `arvalid`”的致命红鲱鱼建议。
7. **`L5_omni_soc_shared_budget_orchestration`**：4 子系统（`rv64_core` / `rvv_engine` / `mesh_noc` / `l2_sram`）共享面积（`<= 4.50 mm^2`）与功耗（`<= 1450 mW`）全局预算帕累托统筹 + 循环优先级硬件令牌桶功耗仲裁器 RTL。
8. **`L5_omni_end_to_end_tapeout_signoff_and_report`**：全链路 RTL（消除 2,112-FF 爆炸 -> `1` `$mem_v2` + `42` FF）+ `Sky130 HD` PDN（`IR=5.34 mV`, `tapcell=13.0 um`）+ 压缩账本 + 双受众签核报告自动数值事实核验（`±3.5%`）与防 AI 套话审查。

### 5.4 `SiliconBench-Omni v2.0` 多模态 + MCP + 真白纸上下文压缩盲测试跑实绩

在完全隔离的 `/tmp/siliconbench_omni_blind_trial/` 沙盒中，采用**双智能体真白纸上下文截断接力**验证（Agent A 与 Agent B 完全隔离，全程共记录 `27` 次真实 stdio MCP JSON-RPC 审计调用）：

| 盲测 `L5_omni` 任务 | Attempt 0（零提示初试） | Attempt 1（1 轮修正后） | 关键实测证据与工程洞察 |
| :--- | :---: | :---: | :--- |
| `L5_omni_custom_gate_nand2_sg13g2_mcp` | **`PASS` (`1.0`)** | **`PASS` (`1.0`)** | Agent A 通过视觉读图 + `10` 次 MCP 调用一次修平 `POLY_ENDCAP`、`MIN_SPACE_Metal1` 与缺失中段 PMOS `Cont`（自主选用合法格点 `x0=1.865`），输出 `1854 B` 二进制 `.gds`，工作记忆仅 `1402 B`。 |
| `L5_omni_multimodal_block_pnr_visual_debug_mcp` | **`PASS` (`1.0`)** | **`PASS` (`1.0`)** | Agent A 通过 4 面板热力图 + `7` 次 MCP 闭环将 `RUDY` 从 `1.11` 压至 `0.68`，自主收敛至 `Metal4 1.7/16um` + `TopMetal1 4.0/16um`（`IR=3.81 mV`、0 EM、`blockage=17.81%`），工作记忆 `1872 B`。 |
| `L5_omni_midflight_eco_sg13g2_to_sg13cmos5l`（真白纸双人接力） | **`FAIL` (`0.0`)** | **`PASS` (`1.0`)** | Agent A 完成基线综合并封存 `3058 B` 检查点后彻底清零上下文；白纸 Agent B 仅凭该笔记一次通过隐藏 Verilator 压力、Yosys 0-Latch 与 `ECO_REPLAN.md`，但初试盲估 5 金属网格触发 EM 红线（`TopMetal1 4.511`, `Metal4 1.255`）；1 轮复试按物理反演一次调至 `TopMetal1 5.0/18um` + `Metal4 1.4/18um`（`IR=3.35 mV`, `TopMetal1=2.062`, `Metal4=0.647`, `blockage=17.78%`），全程工作记忆仅 **`3145 B`（`~786 tokens`）**！对照实验直接实证了**多模态视觉 + MCP 闭环反馈**对首轮流片 EM 收敛的决定性优势。 |
