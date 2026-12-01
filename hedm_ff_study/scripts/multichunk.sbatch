#!/bin/bash
#SBATCH --job-name=qoz-multichunk
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=10:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/multichunk_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/multichunk_%j.err
export QOZ_NUM_THREADS=1 OMP_NUM_THREADS=1 HYBRID_GP_BACKEND=numpy
PY=/storage/vhebbur/github/QoZ/envs/jaxenv/bin/python
R=/storage/vhebbur/github/QoZ
GE5=$R/data/park_ss_ff_270MPa_000510.edf.ge5
DARK=$R/data/park_ss_ff_270MPa_000510.edf.dark
cd "$R"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
# ALL 22 chunks of the scan, so CR/PSNR get distributions instead of n=1.
# workers=4 (measured 95% parallel efficiency) keeps this to ~15 min.
for EB in 1 8 32; do
  echo ""; echo "########## eb=$EB counts, all chunks ##########"
  "$PY" -u scripts/run_chunked.py "$GE5" --dark "$DARK" \
        --nframes 64 --first-frame 0 --eb $EB --workers 4 \
        --json results/multichunk_eb${EB}.json
  echo "  exit=$?"
done
echo ""; echo "done=$(date -Is)"
