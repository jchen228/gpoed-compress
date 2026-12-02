#!/bin/bash
#SBATCH --job-name=qoz-fixds
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/fixds_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/fixds_%j.err
export QOZ_NUM_THREADS=1 OMP_NUM_THREADS=1 HYBRID_GP_BACKEND=numpy
PY=/storage/vhebbur/github/QoZ/envs/jaxenv/bin/python
cd /storage/vhebbur/github/QoZ
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
EBS="1e-4 5e-4 1e-3 5e-3 1e-2"

# Miranda: slices 0-64 are uniformly 1.0 and 200+ uniformly 3.0 (mixing layer).
# All structure is in the middle; 112:144 has range 1.99 vs 1.6e-10 at 0:32.
echo ""; echo "########## Miranda density, slices 112:144 ##########"
"$PY" -u scripts/run_slicewise.py --raw data/miranda/density.d64 \
      --dims 256 384 384 --dtype f64 --label miranda_density \
      --start 112 --nframes 32 --eb-mode rel --ebs $EBS \
      --json results/slice_miranda.json
echo "  exit=$?"
echo ""; echo "done=$(date -Is)"
