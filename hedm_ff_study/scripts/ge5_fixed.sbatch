#!/bin/bash
#SBATCH --job-name=qoz-ge5fix
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/ge5fix_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/ge5fix_%j.err

# Small-matrix GP: BLAS multithreading is catastrophic here (40x slower).
export QOZ_NUM_THREADS=1
export OMP_NUM_THREADS=1

PY=/home/vhebbur/yes/envs/scientific/bin/python3
ROOT=/storage/vhebbur/github/QoZ
GE5=$ROOT/data/park_ss_ff_270MPa_000510.edf.ge5
DARK=$ROOT/data/park_ss_ff_270MPa_000510.edf.dark
cd "$ROOT"; mkdir -p results logs

echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"
echo "rp_cholesky fix present: $(grep -c 'sch  = max(g\[idx\], 1e-15)' \
     src/gpoed-compress/hybrid_qoz_experiment/hybrid_qoz_gp.py)"

EBS="0.5 1 2 4 8 16 32"
COMMON="--start 688 --nframes 64 --ebs $EBS"

run () {  # run <tag> <extra args...>
    tag=$1; shift
    echo ""; echo "########## $tag ##########"
    /usr/bin/time -f "  [wall %e s  maxRSS %M KB]" \
        "$PY" -u scripts/run_ge5.py "$GE5" $COMMON "$@" \
              --json "results/fix_${tag}.json"
    echo "  exit=$?"
}

# 1. raw frames, auto max_step -- directly comparable to the pre-fix run
run raw_auto

# 2. dark-subtracted, auto max_step -- the physically meaningful comparison
run dark_auto --dark "$DARK"

# 3. dark-subtracted, max_step=32 -- does a bigger level-0 grid pay off now
#    that anchor selection actually works? (pre-fix it cost 40x for nothing)
run dark_ms32 --dark "$DARK" --max-step 32

echo ""; echo "done=$(date -Is)"
