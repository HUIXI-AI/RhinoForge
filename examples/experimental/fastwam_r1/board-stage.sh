#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: bash board-stage.sh STAGE {fused-text|fused-chain|roofline-probe|targeted-probe} [ARGS...]" >&2
  exit 2
fi

stage=$(cd -- "$1" && pwd)
shift
case "$1" in
  fused-text|fused-chain|targeted-probe)
    entry=${1//-/_}.py
    ;;
  roofline-probe)
    entry=roofline_probe.py
    shift
    ;;
  *)
    echo "Unknown test: $1" >&2
    exit 2
    ;;
esac

: "${RHINOFORGE_ENV:?Set RHINOFORGE_ENV to the R1 Python 3.12 environment}"
: "${RHINO_LAUNCH_ROOT:?Set RHINO_LAUNCH_ROOT to the Rhino Launch 1.2.0 SDK}"
: "${RPU_KERNEL_LIB_PATH:?Set RPU_KERNEL_LIB_PATH to the main operator asset}"
: "${RPU_KERNEL_LIB_PATH_EXPANSION:?Set RPU_KERNEL_LIB_PATH_EXPANSION to the DDR operator asset}"
: "${FASTWAM_UPSTREAM:?Set FASTWAM_UPSTREAM to the upstream FastWAM checkout}"
: "${FASTWAM_RPU_LOCK:?Set FASTWAM_RPU_LOCK to the existing shared board lock file}"
if [[ ! -r "$stage/shadow/rpu_backend/rpu_backend.so" ]]; then
  echo "Build the task-local backend in $stage before running on R1" >&2
  exit 2
fi

cd -- "$stage"
exec sudo -n env -i HOME="$HOME" PATH="$RHINOFORGE_ENV/bin:/usr/bin:/bin" \
  PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 RPU_LOG_LEVEL=2 \
  PYTHONPATH="$stage/shadow:$FASTWAM_UPSTREAM/src" \
  RHINO_LAUNCH_ROOT="$RHINO_LAUNCH_ROOT" LD_LIBRARY_PATH="$RHINOFORGE_ENV/lib:$RHINO_LAUNCH_ROOT/lib" \
  RPU_KERNEL_LIB_PATH="$RPU_KERNEL_LIB_PATH" RPU_KERNEL_LIB_PATH_EXPANSION="$RPU_KERNEL_LIB_PATH_EXPANSION" \
  LKN_KD_BUF_MB=1 LKN_INSTR_BUF_MB=4 FASTWAM_RPU_LOCK="$FASTWAM_RPU_LOCK" \
  /usr/bin/timeout 5400 "$RHINOFORGE_ENV/bin/python" -u "$entry" "$@"
