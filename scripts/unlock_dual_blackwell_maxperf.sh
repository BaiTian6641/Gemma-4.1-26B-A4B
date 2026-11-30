#!/usr/bin/env bash
# One-command wrapper for Dual-Blackwell (`RTX PRO 4000 SFF` + `RTX 5070 Ti`) Power & V-F Curve Unlock.
# Usage on `fedora-ms-02-ultra`:
#   sudo ./scripts/unlock_dual_blackwell_maxperf.sh           # Apply 350W 5070Ti + +210/+1000 VF curve on PRO 4000 SFF + ReBAR=1 + burn-in check
#   ./scripts/unlock_dual_blackwell_maxperf.sh --status       # Read-only status (no sudo required)
#   sudo ./scripts/unlock_dual_blackwell_maxperf.sh --reset   # Restore factory defaults
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_SCRIPT="${SCRIPT_DIR}/unlock_dual_blackwell_maxperf.py"

if [[ "${1:-}" == "--status" ]]; then
  exec python3 "${PY_SCRIPT}" --status
elif [[ "${1:-}" == "--reset" ]]; then
  exec python3 "${PY_SCRIPT}" --reset
else
  exec python3 "${PY_SCRIPT}" --apply --install-modprobe "$@"
fi
