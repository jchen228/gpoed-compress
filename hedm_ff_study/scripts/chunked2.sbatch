#!/bin/bash
#SBATCH --job-name=qoz-chunk2
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/chunked2_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/chunked2_%j.err
export QOZ_NUM_THREADS=1 OMP_NUM_THREADS=1
export HYBRID_GP_BACKEND=jax
PY=/storage/vhebbur/github/QoZ/envs/jaxenv/bin/python
ROOT=/storage/vhebbur/github/QoZ
GE5=$ROOT/data/park_ss_ff_270MPa_000510.edf.ge5
DARK=$ROOT/data/park_ss_ff_270MPa_000510.edf.dark
cd "$ROOT"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
# Each arm gets its OWN frame range so neither reads data the other warmed
# into the page cache. io runs FIRST so any residual cache bias favours none.
echo ""; echo "########## overlap=io  (frames 512-1023) ##########"
"$PY" -u scripts/run_chunked.py "$GE5" --dark "$DARK" --nframes 64 \
      --first-frame 512 --max-chunks 8 --eb 8 --overlap io \
      --json results/chunk2_io.json
echo "  exit=$?"
echo ""; echo "########## overlap=none (frames 896-1407) ##########"
"$PY" -u scripts/run_chunked.py "$GE5" --dark "$DARK" --nframes 64 \
      --first-frame 896 --max-chunks 8 --eb 8 --overlap none \
      --json results/chunk2_none.json
echo "  exit=$?"
echo ""; echo "done=$(date -Is)"
