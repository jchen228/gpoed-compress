#!/bin/bash
#SBATCH --job-name=upstream-cmp
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=08:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/upstream_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/upstream_%j.err
# Their harness does NOT pin BLAS threads. On this 192-core node that is a
# 40x penalty on the GP (>780 s vs 19.6 s). Pin it so the comparison is fair.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/storage/vhebbur/github/QoZ/envs/jaxenv/bin/python
R=/storage/vhebbur/github/QoZ
QOZ=$R/src/gpoed-compress/QoZ/build/test/qoz
cd "$R/upstream"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"

# 1. their slicewise GP methods on OUR HEDM chunk (dark-subtracted)
echo ""; echo "########## upstream methods on HEDM ##########"
"$PY" -u benchmark_comprehensive.py \
    --data-dir "$R/data/hedm_raw" --fields HEDM --dims 16,2048,2048 \
    --qoz-bin "$QOZ" --out-dir "$R/results/upstream_hedm" \
    --methods cross_slice_gp,global_slice_gp,qoz_hpez \
    --ebs 7 --eb-min 3.4e-5 --eb-max 2.2e-3
echo "  exit=$?"

# 2. same on Isabel U, to check we reproduce their own published numbers
echo ""; echo "########## upstream methods on Isabel U ##########"
"$PY" -u benchmark_comprehensive.py \
    --data-dir "$R/data/isabel" --fields U --dims 100,500,500 \
    --qoz-bin "$QOZ" --out-dir "$R/results/upstream_isabel" \
    --methods cross_slice_gp,global_slice_gp,qoz_hpez \
    --ebs 5 --eb-min 1e-4 --eb-max 1e-2
echo "  exit=$?"
echo ""; echo "done=$(date -Is)"
