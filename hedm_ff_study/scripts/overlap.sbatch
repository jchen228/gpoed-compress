#!/bin/bash
#SBATCH --job-name=qoz-overlap
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/overlap_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/overlap_%j.err
export QOZ_NUM_THREADS=1 OMP_NUM_THREADS=1
export HYBRID_GP_BACKEND=jax
PY=/storage/vhebbur/github/QoZ/envs/jaxenv/bin/python
ROOT=/storage/vhebbur/github/QoZ
GE5=$ROOT/data/park_ss_ff_270MPa_000510.edf.ge5
DARK=$ROOT/data/park_ss_ff_270MPa_000510.edf.dark
cd "$ROOT"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
# Same frames every arm, so the only variable is concurrency. Page cache is
# warm for all of them equally after the first, so wall-clock comparison is
# fair between workers=1 and workers=N.
for W in 1 2 4; do
  echo ""; echo "########## workers=$W ##########"
  "$PY" -u scripts/run_chunked.py "$GE5" --dark "$DARK" --nframes 64 \
        --first-frame 0 --max-chunks 6 --eb 8 --workers $W \
        --json results/overlap_w${W}.json
  echo "  exit=$?"
done
echo ""; echo "done=$(date -Is)"
