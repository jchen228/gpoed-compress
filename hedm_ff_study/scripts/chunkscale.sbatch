#!/bin/bash
#SBATCH --job-name=qoz-chunk
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/chunk_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/chunk_%j.err
export QOZ_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/home/vhebbur/yes/envs/scientific/bin/python3
ROOT=/storage/vhebbur/github/QoZ
GE5=$ROOT/data/park_ss_ff_270MPa_000510.edf.ge5
DARK=$ROOT/data/park_ss_ff_270MPa_000510.edf.dark
cd "$ROOT"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
# Throughput vs chunk size, dark-subtracted. README suggests 64-180 frames/block.
for nf in 16 32 64 128 180; do
  echo ""; echo "########## nframes=$nf ##########"
  /usr/bin/time -f "  [wall %e s  maxRSS %M KB]" \
    "$PY" -u scripts/run_ge5.py "$GE5" --dark "$DARK" \
          --start 688 --nframes $nf --ebs 1 8 \
          --json "results/chunk_${nf}.json"
  echo "  exit=$?"
done
echo ""; echo "done=$(date -Is)"
