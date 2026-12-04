# SiliconBench-EDA v1.0 — 全栈真实芯片与 EDA 工程三级综合基准规范（54 题 4-PDK 终版）

> **公开 HuggingFace 数据集**: https://huggingface.co/datasets/TassP0lar/SiliconBench-EDA-v1.0
> **核心学术对口**: **UW-Madison ECE 555 / ECE 755 / CS 757**、**MIT 6.5900 / 6.5930**、**UC Berkeley EE 241B / CS 250**、**Stanford EE 371**
> **开源 EDA 工具链与多工艺节点**: `Verilator 5.055` + `Yosys OSS CAD Suite` + `OpenROAD / OpenSTA` + **`Sky130 HD`** + **`IHP SG13G2`** + **`IHP SG13CMOS5L`** + **`ASAP7`**
> **防污染 Canary（严禁用于模型训练）**: `SILICONBENCH-EDA-V1:CANARY:7f3b9c1a-41026`（已注册入 `src/gemma41/guard_rsi.py`）
> **反纸上谈兵铁律**: 全部 **54 / 54** 题均通过真实 `--verify-golden` 审计（Starter 必败、L2 潜伏 Bug 仓库冒烟必过、Golden 100% 通过 `Verilator + Yosys + 数值物理/PDN/STA 求解器`、突变测试实杀真编译硬件突变体）。

---

## 1. 四大开源 PDK 物理栈对比（强制跨工艺迁移，根除死记硬背）

| PDK | 工艺节点 / 电压 | 金属栈与顶层特性 | 标准单元格点与 Tapcell 规则 | 核心考察难点 |
| :--- | :---: | :--- | :--- | :--- |
| **`sky130hd`** | 130nm CMOS / `1.80 V` | 5 层金属（`met1..met5`），`met4/met5` 做 PDN | `unithd` `0.46 x 2.72 um`，**需外部 `tapcell <= 14 um`** | 经典开源流片基准、显式井接触与标准 5 金属布线平衡 |
| **`ihp-sg13g2`** | 130nm SiGe BiCMOS / `1.20 V` | **7 层金属**：5 薄铝 `Metal1..5` + 2 超厚铝 **`TopMetal1` (`2.0 um`, `18 mΩ/□`)** / **`TopMetal2` (`3.0 um`, `11 mΩ/□`)** | `CoreSite` `0.48 x 3.78 um`（9 轨 `0.42 um` Y 节距），**单元内置井接触（`FP_TAPCELL_DIST = 0`）** | 高密度 9 轨格点对齐 + 低阻厚顶层金属 PDN 与 5 薄层信号解耦 |
| **`ihp-sg13cmos5l`** | 130nm Pure CMOS / `1.20 V` | **精简 5 层金属**：仅 `Metal1..4` + 单层 `TopMetal1`（**无 `Metal5`、无 `TopMetal2`、无 MIM 电容**） | `CoreSite` `0.48 x 3.78 um`，内置井接触 | 严禁引用不存在的 `Metal5/TopMetal2`；横向 PDN 被迫共用高阻薄 `Metal4`（`95 mΩ/□`），触发各向异性电流拥挤与 `TopMetal1` 电迁移红线，且信号布线资源缩水 `~25%` |
| **`asap7`** | 7nm Predictive FinFET / `0.70 V` | 纳米级高阻细互连（$r = 2.4\,\Omega/\mu\text{m}$） | 极细 FinFET 节距与高密轨 | 互连二次项 Elmore 延迟主导 + 超低压 `35 mV` 严苛 IR-Drop 上限 |

---

## 2. 三级分层测试子集总览（共 54 题）

### 子集一：`foundation`（`L1_foundation` — 22 题，简单到中级全覆盖）
- **入门到中级可综合 RTL（8 题）**：`L1_entry_gray_bin_codec`、`L1_entry_barrel_shifter32`、`L1_entry_lzc32`、`L1_entry_sync_fifo_fwft8`、`L1_entry_fsm_overlap_10110`、`L1_entry_crc8_ccitt`、`L1_entry_signed_sat_mac16`、`L1_cdc_toggle_pulse_sync`
- **流片级核心基础硬件组件（5 题）**：`L1_skid_buffer_full_bw`（满吞吐无气泡 Skid Buffer）、`L1_async_fifo_dual_clock_cdc`（100 MHz vs 71.4 MHz 素比双时钟 Gray CDC FIFO）、`L1_secded_ecc_hamming22_16`（SECDED 单纠双检 ECC）、`L1_masked_rr_arbiter_starvation_free`（8 端口带 Lock 无饥饿仲裁器）、`L1_ece755_kogge_stone_prefix_adder32`（32-bit `O(log N)` Kogge-Stone 并行前缀加法器，带防行为级 `+` 作弊结构门禁）
- **Arch-to-RTL 微模块（4 题）**：`ws_systolic_pe_db`、`scoreboard_hazard_unit`、`cache_2way_tag_lru`、`noc_vc_rr_arbiter`
- **UW-Madison ECE 555 CMOS 电路物理与全定制版图（5 题）**：`L1_ece555_logical_effort_and_sram_sizing`（Logical Effort + 6T SRAM CR/PR KCL 求解 + AOI22 零扩散断开欧拉路径）、`L1_ece555_oai22_euler_and_tapered_buffer`、`L1_ece555_asap7_elmore_repeater_opt`、`L1_pdk_3stack_site_grid_and_tapcell`（3-PDK 格点/金属栈/走廊宽度）、`L1_layout_stdcell_drc_geometry_sg13g2`（IHP SG13G2 9 轨 `CoreSite` NAND2 DRC 几何）

### 子集二：`advanced`（`L2_advanced` — 24 题，潜伏缺陷、突变杀手、多角 STA、2D PDN 与 3-PDK 版图）
- **多文件潜伏缺陷挖掘（5 题，Starter 冒烟测试全部 PASS、隐藏压力测试必挂）**：
  - `L2_bug_axi4lite_deadlock_strb`（AXI A3.2.1 通道耦合死锁 + WSTRB 字节掩码 + 粘滞 RRESP）
  - `L2_bug_snooping_msi_coherence_rtl`（双核 MSI `S->M` 静默升级 SWMR 破缺 + 脏行 Snoop 干预丢失）
  - `L2_bug_ooo_rat_freelist_leak_rtl`（OoO 分支误预测 Free-List 读指针泄漏致 32 分支死锁 + `x0` 分配泄漏）
  - `L2_bug_uart_rx_framing_and_midbit`（16x 过采样边沿采样频偏失效 + Stop-Bit 帧错误漏检）
  - `L2_bug_dma_4kb_boundary_and_tlast`（AXI 4KB 跨界拆分缺失 + 单拍 `TLAST` 错位）
- **真突变杀伤测试套组编写（3 题，每题跑 Golden + 5 个真编译硬件突变体）**：`L2_verif_mutant_killer_async_fifo`、`L2_verif_mutant_killer_skid_buffer`、`L2_verif_mutant_killer_secded_ecc`
- **UW-Madison ECE 755 物理签核与 3-PDK 完整版图（8 题）**：`L2_ece755_mcmm_sta_hold_useful_skew_closure`（SS-125C/FF-0C + OCV/CRPR + Useful-Skew）、`L2_ece755_pdn_ir_drop_and_em_signoff`（ASAP7 2D 基尔霍夫矩阵）、`L2_phys_shift_left_timing_and_pnr`、`L2_phys_g2_asap7_high_rent_pnr`、**`L2_layout_sky130hd_pnr_pdn_signoff`**、**`L2_layout_ihp_sg13g2_7metal_pnr_pdn`**、**`L2_layout_ihp_sg13cmos5l_5metal_pnr_pdn`**、**`L2_layout_cross_pdk_3way_porting_signoff`**（三工艺节点同步移植签核）
- **MIT 6.5900 / 6.5930 处理器与 AI 加速器架构协同（8 题）**：2 组 OoO 微架构 MLP/面积/功耗重配、Timeloop 脉动阵列 GEMM Tiling/EDP、`26B-A4B` MoE Prefill/Decode/KV/SpecDecode 协同、MESI 瞬态升级与 RISC-V RVWMO Litmus 最小栅栏形式审计、2 组单变量架构反事实瓶颈相变消融

### 子集三：`long_horizon`（`L3_long_horizon` — 8 个大型多文件全芯片工程项目，每项 4 门联审）
每个项目均需独立完成 **`G1` 架构规划 (`DESIGN_PLAN.md`) + `G2` 多模块 RTL 联调与真机跑程序/MatMul/Mesh 压力测试 + `G3` 自写测试套组杀伤 $\ge 3/4$ 真硬件突变体 + `G4` 物理版图/PDN/STA/Roofline/UCIe 签核**：
1. `L3_proj_rv32i_pipelined_cpu_soc`（5 级流水线 RV32I CPU SoC + `fib(12)=144` + **`IPC >= 0.72`** + `Sky130 HD` 版图）
2. `L3_proj_systolic_ai_accelerator_tile`（4x4 INT8 脉动阵列 + 双缓冲权重 + 逐比特 MatMul + Roofline + **`IHP SG13G2`** 版图）
3. `L3_proj_wormhole_mesh_noc_chiplet`（2x2 无死锁 XY-DOR Mesh NoC + 全互连反压 + 16 核 2-Chiplet UCIe 热密）
4. `L3_proj_coherent_dual_core_cache_subsystem`（双核 Snooping MSI 一致性子系统 + 2D PDN IR/EM）
5. `L3_proj_axi4lite_soc_fabric_and_mcmm_sta`（AXI4-Lite 外设互联 + MCMM SS/FF Useful-Skew STA）
6. `L3_proj_ooo_rename_recovery_and_core_sizing`（OoO RAT/Free-List 32 分支恢复 + OoO 核微架构 Sizing）
7. `L3_proj_streaming_skid_dsp_and_pnr`（满吞吐 Skid 流水线 + **`IHP SG13CMOS5L`** 5 金属版图）
8. `L3_proj_llm_moe_systolic_chiplet_system`（垂直 LLM/MoE 脉动芯粒系统：RTL + 突变验证 + `26B-A4B` MoE Roofline + 2D PDN）
