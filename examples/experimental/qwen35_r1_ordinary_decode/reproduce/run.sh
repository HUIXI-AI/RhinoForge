#!/usr/bin/env bash
set -euo pipefail
if (( $# < 4 )); then
    printf 'Usage: %s BASE_SOURCE CHECKPOINT_G128 EXPERIMENT_SO OUTPUT [benchmark flags]\n' "$0" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
source_dir=$(realpath -e "$1")
checkpoint=$(realpath -e "$2")
export RPU_BACKEND_SO
RPU_BACKEND_SO=$(realpath -e "$3")
output=$(realpath -m "$4")
shift 4
: "${RHINO_LAUNCH_ROOT:?Set the Launch runtime directory}"
: "${RPU_KERNEL_LIB_PATH:?Set the supported unified REF path}"
python_bin=${QWEN35_PYTHON:-python}
lock=${QWEN35_RPU_LOCK:-/run/lock/rpu.device}
expected_ref=2a01fc193b6304af29534c8b05a14742a85a4dd0673cfada37e33fc96d5f1b9e
printf '%s  %s\n' "$expected_ref" "$RPU_KERNEL_LIB_PATH" | sha256sum -c --status -
export PYTHONPATH="$source_dir/python:$source_dir"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export QWEN35_W4_CHECKED_REPLAY=1 QWEN35_EXISTING_GDN_MODE=1
export QWEN35_TILE_ROUTES
QWEN35_TILE_ROUTES=$(<"$here/tile-routes.txt")
mkdir -p "$output"
exec 9>"$lock"
flock -w 120 9
if fuser -s /dev/rpu; then
    printf 'RPU in use.\n' >&2
    exit 75
fi
if [[ -r /sys/kernel/debug/clk/clk_summary ]]; then
    grep -E 'RPU_CORE[0-7]_CLK' /sys/kernel/debug/clk/clk_summary >"$output/clocks-before.txt"
fi
sha256sum "$RPU_BACKEND_SO" "$RPU_KERNEL_LIB_PATH" >"$output/runtime.sha256"
cd "$source_dir"
for arm in current retain; do
    "$python_bin" "$here/bench.py" --checkpoint "$checkpoint" --output "$output/$arm.json" \
        --arm "$arm" "$@" 2>&1 | tee "$output/$arm.log"
done
"$python_bin" "$here/compare.py" "$output" | tee "$output/comparison.json"
if [[ -r /sys/kernel/debug/clk/clk_summary ]]; then
    grep -E 'RPU_CORE[0-7]_CLK' /sys/kernel/debug/clk/clk_summary >"$output/clocks-after.txt"
fi
