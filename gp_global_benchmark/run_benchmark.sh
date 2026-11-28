#!/bin/bash
# PBS job script for Argonne Polaris (or similar PBS Pro system).
# Submit with:  qsub run_benchmark.sh
# Interactive:  qsub -I -l select=1:ngpus=1:system=polaris -l walltime=2:00:00 -A <project>

#PBS -N gp_global_benchmark
#PBS -l select=1:ngpus=1:system=polaris
#PBS -l place=scatter
#PBS -l walltime=04:00:00
#PBS -l filesystems=home:grand
#PBS -q debug
#PBS -A <YOUR_PROJECT_HERE>

cd $PBS_O_WORKDIR

module load conda/2024-04-29
conda activate <YOUR_ENV_HERE>

# Build sz_entropy.so if not already built
if [ ! -f sz_entropy.so ]; then
    echo "Building sz_entropy.so..."
    g++ -O3 -shared -fPIC -std=c++17 -o sz_entropy.so sz_entropy.cpp
fi

export QOZ_BIN=/grand/<YOUR_PATH>/QoZ-hybrid/install/bin/qoz
export DATA_DIR=/grand/<YOUR_PATH>/100x500x500
export CACHE_DIR=$PBS_O_WORKDIR/hp_cache

mkdir -p $CACHE_DIR

OUTPUT=results_gp_global_$(date +%Y%m%d_%H%M%S).txt

python benchmark_2d_gp_global.py \
    --qoz_bin  "$QOZ_BIN"  \
    --data_dir "$DATA_DIR" \
    --cache_dir "$CACHE_DIR" \
    2>&1 | tee "$OUTPUT"

echo "Results written to $OUTPUT"
