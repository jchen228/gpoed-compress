#!/bin/bash
#SBATCH --job-name=qoz-ge5
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/ge5_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/ge5_%j.err

# Small-matrix GP: BLAS multithreading is catastrophic here (40x slower).
export QOZ_NUM_THREADS=1
export OMP_NUM_THREADS=1

PY=/home/vhebbur/yes/envs/scientific/bin/python3
ROOT=/storage/vhebbur/github/QoZ
GE5=$ROOT/data/park_ss_ff_270MPa_000510.edf.ge5
cd "$ROOT"; mkdir -p results logs

echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"

# Absolute bounds in detector counts, per the handoff README.
# 0.5 is lossless after rounding back to uint16.
EBS="0.5 1 2 4 8 16 32"

# auto max_step (what the driver picks on its own)
echo ""; echo "########## auto max_step ##########"
/usr/bin/time -f "  [wall %e s  maxRSS %M KB]" \
  "$PY" -u scripts/run_ge5.py "$GE5" --start 688 --nframes 64 \
        --ebs $EBS --json results/ge5_auto.json
echo "  exit=$?"

# max_step=32, which the README recommends: a much larger level-0 grid,
# the regime where the GP pre-pass can actually matter.
echo ""; echo "########## max_step=32 ##########"
/usr/bin/time -f "  [wall %e s  maxRSS %M KB]" \
  "$PY" -u scripts/run_ge5.py "$GE5" --start 688 --nframes 64 \
        --ebs $EBS --max-step 32 --json results/ge5_ms32.json
echo "  exit=$?"

echo ""; echo "done=$(date -Is)"
