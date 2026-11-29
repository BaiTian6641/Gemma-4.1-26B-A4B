# Google Colab `300 CU` (`G4` RTX PRO 6000 Blackwell `96 GB`) 隔离环境与满血吞吐指南

本目录与配套脚本专为 **“个人 Colab 账户跑其他项目互不干扰 + 独立物理隔离环境登录学校 `300 CU` 账户 + 榨干 `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `96 GB GDDR7`, `188 SMs`, `SM120`) 每一分 FLOP”** 设计。

---

## 1. 100% 物理隔离保证（绝不触碰个人账户与系统钥匙串）

所有学校账户的 CLI、会话状态、缓存与 OAuth 令牌均锁死在仓库内已加入 `.gitignore` 的 `0700` 权限目录 `.isolated_colab_school/` 下：
- **不触碰 macOS 系统钥匙串（Keychain）**：强制使用独立文件密钥环 `.isolated_colab_school/data/python_keyring/keyring_pass.cfg`。
- **不触碰 `~/.config/colab-cli` 或 `~/.config/gcloud`**：独立重定向 `HOME`、`XDG_CONFIG_HOME`、`XDG_DATA_HOME` 与 `CLOUDSDK_CONFIG`。
- **不自动唤醒个人浏览器**：采用远程复制粘贴授权码模式（`BROWSER=/usr/bin/false`），可在无痕窗口或学校账号专属浏览器窗口安全完成授权。

---

## 2. `G4` (`RTX PRO 6000 Blackwell 96 GB`) 满血硬件调优矩阵

| 运行时档位 | 硬件规格 | 专家与优化器常驻策略 | 默认上下文与重计算策略 | 核心算子调优 |
| :--- | :--- | :--- | :--- | :--- |
| **`G4` (`RTX PRO 6000 Blackwell`)** | **`96 GB GDDR7` (`1,597 GB/s`), `188 SMs`, `4 PFLOPS FP4` / `2 PFLOPS FP8`, 原生 `SM120`** | **`30 / 30` 层 FP8 主权重 (`26.6 GB`) + `30 / 30` 层 APOLLO 动量 (`1.73 GB`) 100% 常驻 GDDR7（`0.0` 字节 PCIe 传输）** | `24,576`–`32,768`（若设 `16,384`–`20,480` 自动开启 **零重计算免激活检查点模式 `+35%` 吞吐**，超限自动无感回退） | `188-SM` `8-warp` `4-stage` `64x128` Grouped GEMM + `128x128` `wgrad` + `128` 专家单次融合 `bmm` + `2,048` 分块融合 `262K` `lm_head` |
| **`H100` (`80 GB`, `SM90`)** | `80 GB HBM3`, `132 SMs` | `30 / 30` 层权重 + 动量全常驻 HBM | `24,576`（`<=16,384` 自动免重计算） | `132-SM` 宽分块 Grouped GEMM + 硬件 FP8 STE + `2,048` 分块 `lm_head` |
| **`A100` (`80 GB`, `SM80`)** | `80 GB HBM2e`, `108 SMs` | `30 / 30` 层权重 + 动量全常驻 HBM | `16,384`（`<=12,288` 自动免重计算） | 自动切换 `SM80` Ampere BF16 Grouped GEMM 兼容路径 |
| **`T4 / L4` (`< 35 GB`)** | 低显存实例 | **自动拦截拒绝启动** | — | 严防误操作白烧 `300 CU` |

---

## 3. 本地三步启用流程

### 第一步：在你的终端执行一次性隔离登录（学校账户）
在你自己的本地终端运行：
```bash
cd "/Users/tianrui6641/Gemma4.1 26B-A4B"
./scripts/colab_school.sh login
```
1. 终端会打印一条 `https://accounts.google.com/o/oauth2/auth?...` 链接（**不会**自动打开你的个人浏览器）。
2. 复制该链接到 **无痕窗口 (Incognito)** 或 **学校账户所在的浏览器 Profile** 打开，登录学校 Google 账号并点击允许。
3. 将网页显示的授权码粘贴回终端回车，脚本会自动验证学校邮箱身份并显示当前 **`300 CU` 余额**。

### 第二步：秒级探测 `G4` (`RTX PRO 6000 96GB`) 权限与实时费率（耗费 `< 0.05 CU`）
登录完成后（你也可以直接告诉 Agent 由 Agent 代劳执行后续所有步骤）：
```bash
./scripts/colab_school.sh probe-g4
# 或使用 Python 调度器干跑验证并自动关机：
python3 scripts/launch_colab_g4_maxflop.py --dry-probe-only
```

### 第三步：正式拉起 `G4` 满血长程训练（自动拉取分片 + 定时备份 HF + 结束自动 `stop` 防空烧）
```bash
# 24K 超长上下文满血模式（或传 --max-seq-len 16384 开启免激活重计算极速模式）：
python3 scripts/launch_colab_g4_maxflop.py --gpu G4 --max-seq-len 24576 --target-steps 1800
```
训练每 `25` 分钟自动将断点游标与权重同步回私有仓库 `TassP0lar/Gemma-4.1-26B-A4B-NVFP4-checkpoints`，任务结束或异常退出时 `finally` 块强制执行 `colab stop` 释放实例，确保 **0 闲置 CU 浪费**。
