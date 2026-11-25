#!/bin/bash
#SBATCH --job-name=qoz-benchdec
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/benchdec_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/benchdec_%j.err
export QOZ_NUM_THREADS=1 OMP_NUM_THREADS=1
export HYBRID_GP_BACKEND=jax
PY=/storage/vhebbur/github/QoZ/envs/jaxenv/bin/python
ROOT=/storage/vhebbur/github/QoZ
cd "$ROOT"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
echo ""; echo "########## dark-subtracted, auto max_step ##########"
"$PY" -u scripts/bench_decompress.py \
      data/park_ss_ff_270MPa_000510.edf.ge5 \
      --dark data/park_ss_ff_270MPa_000510.edf.dark \
      --start 688 --nframes 64 --reps 5 \
      --json results/benchdec_auto.json
echo ""; echo "done=$(date -Is)"
