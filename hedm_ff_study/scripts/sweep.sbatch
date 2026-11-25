#!/bin/bash
#SBATCH --job-name=qoz-sweep
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/sweep_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/sweep_%j.err

# The GP runs on small matrices; BLAS multithreading is catastrophically
# counterproductive here (see smoke_hybrid.py header). Keep it at 1.
export QOZ_NUM_THREADS=1
export OMP_NUM_THREADS=1

PY=/home/vhebbur/yes/envs/scientific/bin/python3
ROOT=/storage/vhebbur/github/QoZ
cd "$ROOT"
mkdir -p results logs

echo "host=$(hostname)  job=$SLURM_JOB_ID  cpus=$SLURM_CPUS_PER_TASK  start=$(date -Is)"

for s in "32 256 256" "64 512 512" "64 1024 1024" "64 2048 2048"; do
    tag=$(echo "$s" | tr ' ' x)
    echo ""
    echo "########## shape $tag ##########"
    /usr/bin/time -f "  [wall %e s  maxRSS %M KB]" \
        "$PY" -u scripts/smoke_hybrid.py \
            --shape $s --kind hedm --ebs 1e-3 1e-2 \
            --json "results/sweep_${tag}.json"
    echo "  exit=$?"
done

echo ""
echo "done=$(date -Is)"
