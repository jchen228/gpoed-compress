#!/bin/bash
#SBATCH --job-name=qoz-datasets
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/datasets_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/datasets_%j.err
export QOZ_NUM_THREADS=1 OMP_NUM_THREADS=1 HYBRID_GP_BACKEND=numpy
PY=/storage/vhebbur/github/QoZ/envs/jaxenv/bin/python
cd /storage/vhebbur/github/QoZ
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"

# Relative bounds: the SDRBench convention for simulation data.
EBS="1e-4 5e-4 1e-3 5e-3 1e-2"

echo ""; echo "########## Miranda density (256x384x384, f64) ##########"
"$PY" -u scripts/run_slicewise.py --raw data/miranda/density.d64 \
      --dims 256 384 384 --dtype f64 --label miranda_density \
      --start 0 --nframes 32 --eb-mode rel --ebs $EBS \
      --json results/slice_miranda.json
echo "  exit=$?"

echo ""; echo "########## Isabel Uf48 (100x500x500, f32) ##########"
"$PY" -u scripts/run_slicewise.py --raw data/isabel/Uf48.bin.f32 \
      --dims 100 500 500 --dtype f32 --label isabel_U \
      --start 0 --nframes 32 --eb-mode rel --ebs $EBS \
      --json results/slice_isabel_U.json
echo "  exit=$?"

echo ""; echo "########## Isabel CLOUDf48 (sparse, like HEDM) ##########"
"$PY" -u scripts/run_slicewise.py --raw data/isabel/CLOUDf48.bin.f32 \
      --dims 100 500 500 --dtype f32 --label isabel_CLOUD \
      --start 0 --nframes 32 --eb-mode rel --ebs $EBS \
      --json results/slice_isabel_CLOUD.json
echo "  exit=$?"

echo ""; echo "done=$(date -Is)"
