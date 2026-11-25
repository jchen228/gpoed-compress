#!/bin/bash
#SBATCH --job-name=qoz-jax
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/ge5jax_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/ge5jax_%j.err
export QOZ_NUM_THREADS=1 OMP_NUM_THREADS=1
export HYBRID_GP_BACKEND=jax          # <-- the only change vs the baseline run
PY=/storage/vhebbur/github/QoZ/envs/jaxenv/bin/python
ROOT=/storage/vhebbur/github/QoZ
GE5=$ROOT/data/park_ss_ff_270MPa_000510.edf.ge5
DARK=$ROOT/data/park_ss_ff_270MPa_000510.edf.dark
cd "$ROOT"
echo "host=$(hostname) job=$SLURM_JOB_ID backend=$HYBRID_GP_BACKEND start=$(date -Is)"
EBS="0.5 1 2 4 8 16 32"
echo ""; echo "########## jax dark_auto ##########"
/usr/bin/time -f "  [wall %e s  maxRSS %M KB]" \
  "$PY" -u scripts/run_ge5.py "$GE5" --dark "$DARK" --start 688 --nframes 64 \
        --ebs $EBS --json results/jax_dark_auto.json
echo "  exit=$?"
echo ""; echo "########## jax dark_ms32 ##########"
/usr/bin/time -f "  [wall %e s  maxRSS %M KB]" \
  "$PY" -u scripts/run_ge5.py "$GE5" --dark "$DARK" --start 688 --nframes 64 \
        --ebs $EBS --max-step 32 --json results/jax_dark_ms32.json
echo "  exit=$?"
echo ""; echo "done=$(date -Is)"
