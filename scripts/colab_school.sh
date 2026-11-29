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
    COLAB_CLI_REQUEST_TIMEOUT="300" \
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
    echo "=== 正在申请 Colab G4 (RTX PRO 6000 Blackwell 96GB) 实例做连通性验证 ==="
    if ! run_isolated_colab new -s g4-probe --gpu G4 --high-mem; then
      echo "[提示] 当前账户未开启 --high-mem (Pro/Pro+)，自动切换标准形态 --gpu G4 重试..."
      run_isolated_colab new -s g4-probe --gpu G4
    fi
    trap 'run_isolated_colab stop -s g4-probe >/dev/null 2>&1 || true' EXIT
    run_isolated_colab exec -s g4-probe --timeout 0 <<'PYEOF'
import os, subprocess, torch
print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,power.limit,compute_cap', '--format=csv,noheader'], text=True).strip())
p = torch.cuda.get_device_properties(0)
ram_gb = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024**3
print(f'PyTorch={torch.__version__} SMs={p.multi_processor_count} VRAM={p.total_memory/1024**3:.1f}GiB HostRAM={ram_gb:.1f}GiB CC={p.major}.{p.minor}')
PYEOF
    echo "=== 当前 G4 实例小时消耗率 (CU/hr) ==="
    run_isolated_colab usage
    echo "=== 验证完毕，立即释放 g4-probe 防止空烧 CU ==="
    run_isolated_colab stop -s g4-probe
    trap - EXIT
    ;;
  adopt)
    TARGET_NAME="${2:-g4-rtxpro6000-max}"
    env \
      HOME="${ISOLATED_ROOT}/home" \
      XDG_CONFIG_HOME="${ISOLATED_ROOT}/config" \
      XDG_DATA_HOME="${ISOLATED_ROOT}/data" \
      PYTHON_KEYRING_BACKEND="keyrings.alt.file.PlaintextKeyring" \
      SESSION_CFG="${SESSION_CFG}" \
      TARGET_NAME="${TARGET_NAME}" \
      "${ISOLATED_ROOT}/.venv/bin/python" -c '
import os, sys
from colab_cli.auth import AuthProvider, get_credentials
from colab_cli.client import Accelerator, Client, Prod
from colab_cli.state import SessionState, StateStore

cli = Client(Prod(), get_credentials(provider=AuthProvider.OAUTH2))
assigns = cli.list_assignments()
allowed = {Accelerator.G4, Accelerator.H100}
picked = next((a for a in assigns if a.accelerator == Accelerator.G4), None) or next((a for a in assigns if a.accelerator in allowed), None)
if picked is None:
    found = [a.accelerator.value for a in assigns]
    print(f"[ERROR] 未检测到活跃的 G4 或 H100 实例（当前活跃列表: {found}）。请先在学校账号 Colab 网页端连接 G4 或 H100！", file=sys.stderr)
    sys.exit(1)

store = StateStore(os.environ["SESSION_CFG"])
st = SessionState(
    name=os.environ["TARGET_NAME"],
    token=picked.runtime_proxy_info.token,
    url=picked.runtime_proxy_info.url,
    endpoint=picked.endpoint,
    token_expires_at=picked.runtime_proxy_info.expires_at(),
    variant=picked.variant.name,
    accelerator=picked.accelerator.value,
    machine_shape=picked.machine_shape.name,
)
store.add(st)
print(f"[OK] 已成功接管云端 {picked.accelerator.value} 实例 -> 本地会话名: {st.name} (endpoint={st.endpoint}, shape={st.machine_shape})")
'
    ;;
  *)
    run_isolated_colab "$@"
    ;;
esac
