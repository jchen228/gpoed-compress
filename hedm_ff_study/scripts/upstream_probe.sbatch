#!/bin/bash
#SBATCH --job-name=up-probe
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/upprobe_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/upprobe_%j.err
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/storage/vhebbur/github/QoZ/envs/jaxenv/bin/python
R=/storage/vhebbur/github/QoZ
cd "$R/upstream"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
# ONE error bound, Isabel U (their own dataset, 100x500x500) so we can compare
# against their committed results_U.csv and confirm the harness works at all.
timeout 2400 "$PY" -u benchmark_comprehensive.py \
    --data-dir "$R/data/isabel" --fields U --dims 100,500,500 \
    --qoz-bin "$R/src/gpoed-compress/QoZ/build/test/qoz" \
    --out-dir "$R/results/upstream_probe" \
    --methods cross_slice_gp,global_slice_gp,qoz_hpez \
    --ebs 1 --eb-min 1e-3 --eb-max 1e-3
echo "  exit=$?"
echo "done=$(date -Is)"
