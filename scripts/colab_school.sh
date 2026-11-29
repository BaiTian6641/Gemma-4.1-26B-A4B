#!/usr/bin/env bash
# Zero-Leak Isolated Google Colab CLI Wrapper for School Account (300 CU / G4 RTX PRO 6000)
#
# Guarantees 100% physical isolation from any personal Google/Colab session:
# - Isolated HOME, XDG_CONFIG_HOME, XDG_DATA_HOME, and CLOUDSDK_CONFIG inside `.isolated_colab_school/`
# - Isolated file-backed keyring (`keyrings.alt.file.PlaintextKeyring`) instead of macOS Keychain
# - Copy-paste remote OAuth2 URL flow (never auto-opens or touches personal Chrome tabs/cookies)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ISOLATED_ROOT="${REPO_ROOT}/.isolated_colab_school"
COLAB_BIN="${ISOLATED_ROOT}/.venv/bin/colab"

if [[ ! -x "${COLAB_BIN}" ]]; then
  echo "[ERROR] Isolated google-colab-cli not found at ${COLAB_BIN}" >&2
  exit 1
fi

mkdir -p \
  "${ISOLATED_ROOT}/home" \
  "${ISOLATED_ROOT}/config/colab-cli" \
  "${ISOLATED_ROOT}/data/python_keyring" \
  "${ISOLATED_ROOT}/cache" \
  "${ISOLATED_ROOT}/gcloud"
chmod 700 \
  "${ISOLATED_ROOT}" \
  "${ISOLATED_ROOT}/home" \
  "${ISOLATED_ROOT}/config" \
  "${ISOLATED_ROOT}/data" \
  "${ISOLATED_ROOT}/data/python_keyring" \
  "${ISOLATED_ROOT}/gcloud"

SESSION_CFG="${ISOLATED_ROOT}/config/colab-cli/sessions.json"

run_isolated_colab() {
  env \
    HOME="${ISOLATED_ROOT}/home" \
    XDG_CONFIG_HOME="${ISOLATED_ROOT}/config" \
    XDG_DATA_HOME="${ISOLATED_ROOT}/data" \
    XDG_CACHE_HOME="${ISOLATED_ROOT}/cache" \
    CLOUDSDK_CONFIG="${ISOLATED_ROOT}/gcloud" \
    PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring" \
    BROWSER="/usr/bin/false" \
    "${COLAB_BIN}" --auth=oauth2 --config "${SESSION_CFG}" "$@"
}

cmd="${1:-help}"

case "${cmd}" in
  login)
    echo "========================================================================"
    echo " [隔离环境] 学校 Google Colab 账户安全登录 (绝不触碰个人浏览器/钥匙串)"
    echo "========================================================================"
    echo " 1. 下方会打印出一个 https://accounts.google.com/... 授权链接（不会自动弹窗）。"
    echo " 2. 请复制该链接，粘贴到【无痕窗口 (Incognito)】或【学校账号专属浏览器窗口】打开。"
    echo " 3. 用【学校账户】登录并点击允许后，复制页面显示的授权码粘贴回下方提示符。"
    echo "========================================================================"
    run_isolated_colab whoami
    chmod 600 "${ISOLATED_ROOT}/data/python_keyring/"* 2>/dev/null || true
    echo ""
    echo "=== 验证学校账户 Compute Units (CU) 余额 ==="
    run_isolated_colab usage
    ;;
  check)
    echo "=== [1/3] 隔离目录与凭证路径检查 ==="
    echo "ISOLATED_ROOT : ${ISOLATED_ROOT}"
    echo "SESSION_CFG   : ${SESSION_CFG}"
    echo "KEYRING_FILE  : ${ISOLATED_ROOT}/data/python_keyring/keyring_pass.cfg"
    echo ""
    echo "=== [2/3] 当前隔离登录身份 (whoami) ==="
    run_isolated_colab whoami
    echo ""
    echo "=== [3/3] Compute Units 余额与活跃实例 (usage & sessions) ==="
    run_isolated_colab usage
    echo ""
    run_isolated_colab sessions
    ;;
  probe-g4)
    echo "=== 正在申请 Colab G4 (RTX PRO 6000 Blackwell 96GB) 实例做秒级连通性验证 ==="
    run_isolated_colab new -s g4-probe --gpu G4 --high-mem
    trap 'run_isolated_colab stop -s g4-probe >/dev/null 2>&1 || true' EXIT
    run_isolated_colab exec -s g4-probe -c "import subprocess, torch; print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,power.limit,compute_cap', '--format=csv,noheader'], text=True).strip()); p = torch.cuda.get_device_properties(0); print(f'PyTorch={torch.__version__} SMs={p.multi_processor_count} VRAM={p.total_memory/1024**3:.1f}GiB CC={p.major}.{p.minor}')"
    echo "=== 当前 G4 实例小时消耗率 (CU/hr) ==="
    run_isolated_colab usage
    echo "=== 验证完毕，立即释放 g4-probe 防止空烧 CU ==="
    run_isolated_colab stop -s g4-probe
    trap - EXIT
    ;;
  *)
    run_isolated_colab "$@"
    ;;
esac
