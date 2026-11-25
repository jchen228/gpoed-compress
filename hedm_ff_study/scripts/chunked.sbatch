#!/bin/bash
#SBATCH --job-name=qoz-chunked
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/chunked_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/chunked_%j.err
export QOZ_NUM_THREADS=1 OMP_NUM_THREADS=1
export HYBRID_GP_BACKEND=jax
PY=/storage/vhebbur/github/QoZ/envs/jaxenv/bin/python
ROOT=/storage/vhebbur/github/QoZ
GE5=$ROOT/data/park_ss_ff_270MPa_000510.edf.ge5
DARK=$ROOT/data/park_ss_ff_270MPa_000510.edf.dark
cd "$ROOT"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
# 8 chunks is enough to measure steady state without burning an hour.
for ov in none io; do
  echo ""; echo "########## overlap=$ov ##########"
  "$PY" -u scripts/run_chunked.py "$GE5" --dark "$DARK" \
        --nframes 64 --max-chunks 8 --eb 8 --overlap $ov \
        --json results/chunked_${ov}.json
  echo "  exit=$?"
done
echo ""; echo "done=$(date -Is)"
