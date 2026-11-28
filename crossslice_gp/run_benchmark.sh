#!/bin/bash
# run_benchmark.sh — convenience wrapper for local/interactive runs
# Edit the three paths below, then: bash run_benchmark.sh
set -euo pipefail

DATA_DIR="${DATA_DIR:-/path/to/data}"
QOZ_BIN="${QOZ_BIN:-/path/to/qoz}"
OUTDIR="${OUTDIR:-./results}"

mkdir -p "$OUTDIR"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== Cross-slice GP benchmark ==="
echo "data : $DATA_DIR"
echo "qoz  : $QOZ_BIN"
echo "out  : $OUTDIR"
echo

python "$SCRIPT_DIR/benchmark_crossslice_gp.py" \
    --data-dir    "$DATA_DIR" \
    --qoz-bin     "$QOZ_BIN" \
    --output      "$OUTDIR/crossslice_results.txt" \
    --fields      "${FIELDS:-U,W,QCLOUD}" \
    --dims        "${DIMS:-100,500,500}" \
    --ebs         "${EBS:-1e-2,1e-3,1e-4}" \
    --log-fields  "${LOG_FIELDS:-QCLOUD}" \
    "$@"
