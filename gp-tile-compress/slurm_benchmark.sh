#!/usr/bin/env bash
#SBATCH --job-name=gp_tile_compress
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:1          # optional: remove if no GPU available
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

# ── Edit these paths ──────────────────────────────────────────────────────────
QOZ_BIN="/path/to/qoz"
DATA_DIR="/path/to/100x500x500"
CACHE_DIR="${SLURM_SUBMIT_DIR}/gp_adapt_2d_hps"
QOZ_SRC="/path/to/QoZ"      # only needed for the first build step
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
mkdir -p logs "${CACHE_DIR}"

# ── Build sz_entropy.so if not already built ──────────────────────────────────
LIB="${SLURM_SUBMIT_DIR}/batch_gp_pred/sz_entropy.so"
if [[ ! -f "${LIB}" ]]; then
    echo "Building sz_entropy.so ..."
    pushd "${SLURM_SUBMIT_DIR}/batch_gp_pred" > /dev/null
    QOZ_SRC="${QOZ_SRC}" bash build_sz_entropy.sh
    popd > /dev/null
fi

# ── Run ───────────────────────────────────────────────────────────────────────
TMP=$(mktemp /tmp/benchmark_${SLURM_JOB_ID}.py)
sed \
  "s|QOZ_BIN  = '.*'|QOZ_BIN  = '${QOZ_BIN}'|;
   s|DATA_DIR = Path('.*')|DATA_DIR = Path('${DATA_DIR}')|;
   s|CACHE_DIR = Path('.*')|CACHE_DIR = Path('${CACHE_DIR}')|" \
  "${SLURM_SUBMIT_DIR}/benchmark_2d_gp_adapt.py" > "${TMP}"

python "${TMP}"
rm "${TMP}"
