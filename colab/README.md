# Google Colab `300 CU` 全 HBM 长程接力指南 (`Gemma 4.1 26B-A4B NVFP4`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BaiTian6641/Gemma-4.1-26B-A4B/blob/main/colab/Gemma_4_1_26B_A4B_Colab_300CU_Relay.ipynb)

本目录专为 **“本地工作站免费跑沙箱/RSI/评测 + Colab `300 CU` 账户 100% 纯算力刷长程（`12K–24K` 上下文 + 全量 `36,385` 条分片 Epoch）”** 接力设计，不会动您当前浏览器已登录的其他项目账户。

---

## 1. 自适应硬件档位（拒绝在 T4/L4 上浪费 CU）

| Colab 运行时 GPU | 自动 HBM 专家常驻层数 | 默认打包序列长度 (`max_seq_len`) | 硬件兼容与 PCIe 表现 |
| :--- | :--- | :--- | :--- |
| **H100 `80 GB` (`SM90`)** | **`30 / 30` 层全常驻 HBM** | **`24,576`** (`grad_accum=2`) | **0 字节 PCIe 换入** + 原生硬件 FP8 STE + Triton Grouped GEMM |
| **A100 `80 GB` (`SM80`)** | **`30 / 30` 层全常驻 HBM** | **`16,384`** (`grad_accum=2`) | **0 字节 PCIe 换入** + 自动启用 `SM80` Ampere 兼容层 + BF16 Tensor Core Grouped GEMM |
| **A100 `40 GB` (`SM80`)** | **`18 / 30` 层常驻 HBM** + `12` 层锁页内存异步预取 | **`12,288`** (`grad_accum=2`) | 省去 `60%` PCIe 传输，兼顾 `12K` 长上下文 `DeepSWE` 补丁训练 |
| **T4 / L4 (`< 35 GB`)** | **自动拦截报错** | — | 防止误用低性价比机型白烧 `300 CU` |

---

## 2. 三步接力操作流程（随时切到 300 CU 账户即可开跑）

### 第一步（本地已自动预备）：同步 16 个零污染预洗牌分片到私有 HF 数据集仓库
本地工作站的 16 个分片（`36,385` 条已去重、去污染、四级打乱语料）通过 `scripts/colab_relay_sync.py --push-shards` 上传至私有仓库 `TassP0lar/Gemma-4.1-26B-A4B-NVFP4-shards`，让 Colab 开机 **10 秒内直接拉取训练**，省掉 45 分钟数据构建开销。

### 第二步（在您有 `300 CU` 余额的浏览器无痕窗口 / Chrome Profile 中）：
1. 打开上方的 **`Open In Colab`** 链接：`colab/Gemma_4_1_26B_A4B_Colab_300CU_Relay.ipynb`；
2. 顶部菜单选择 **`代码执行程序 (Runtime) -> 更改运行时类型 (Change runtime type) -> A100 GPU`**（若有 H100 可选 H100，建议同时勾选高内存）；
3. 在左侧钥匙图标（**Secrets**）添加 `HF_TOKEN`（或直接在 Cell 3 隐藏输入框粘贴）；
4. 依次点击运行 **Cell 1 ~ Cell 4**：
   - 自动优先拉取本地最新发布的 `TassP0lar/Gemma-4.1-26B-A4B-NVFP4` 权重热启动；
   - 每 **30 分钟** 自动将检查点与 `WindowedSampleMixer` 精确游标同步至私有仓库 `TassP0lar/Gemma-4.1-26B-A4B-NVFP4-checkpoints/colab_v3_long`（即使遇到 Colab `12h/24h` 断连或点击停止按钮，重跑 Cell 3 & Cell 4 即可从断点精确续训，0 步浪费）。

### 第三步（Colab 跑完后回本地 `192.168.8.235` 免费收官）：
回到本地工作站拉取 Colab 训练好的完整 26B 权重，用本地免费的 **Blackwell + Arc Pro B50 + Verilator/Playwright 沙箱** 跑最终多轮 Google GUARD RSI、8 大基准终评与 `ModelOpt NVFP4` 导出发布：
```bash
.venv-train/bin/python scripts/colab_relay_sync.py --local-pull-colab-ckpt
```
