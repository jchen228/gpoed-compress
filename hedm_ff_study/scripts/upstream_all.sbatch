#!/bin/bash
#SBATCH --job-name=up-all
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=10:00:00
#SBATCH --output=/storage/vhebbur/github/QoZ/logs/upall_%j.out
#SBATCH --error=/storage/vhebbur/github/QoZ/logs/upall_%j.err
# Their harness never pins BLAS. On 192 cores that is a 40x penalty on the GP.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/storage/vhebbur/github/QoZ/envs/jaxenv/bin/python
R=/storage/vhebbur/github/QoZ
QOZ=$R/src/gpoed-compress/QoZ/build/test/qoz
M=cross_slice_gp,global_slice_gp,qoz_hpez,sz3,zfp
SZ3=$R/src/SZ3/build/tools/sz3/sz3
ZFP=$R/src/zfp/build/bin/zfp
cd "$R/upstream"
echo "host=$(hostname) job=$SLURM_JOB_ID start=$(date -Is)"

run () {  # run <label> <data-dir> <field> <dims> <nebs> <ebmin> <ebmax>
  echo ""; echo "########## $1 ##########"
  timeout 9000 "$PY" -u benchmark_comprehensive.py \
      --data-dir "$2" --fields "$3" --dims "$4" --qoz-bin "$QOZ" \
      --sz3-bin "$SZ3" --zfp-bin "$ZFP" \
      --out-dir "$R/results/up_$1" --methods $M \
      --ebs "$5" --eb-min "$6" --eb-max "$7"
  echo "  exit=$?"
}

# Isabel U first: they published results_U.csv, so this validates the harness
# reproduces their own numbers before we trust it on anything else.
run isabel_U     "$R/data/isabel"      U        100,500,500 5 1e-4 1e-2
run isabel_CLOUD "$R/data/isabel"      CLOUD    100,500,500 5 1e-4 1e-2
run miranda      "$R/data/miranda_raw" MIRDENS  32,384,384  5 1e-4 1e-2
run hedm         "$R/data/hedm_raw"    HEDM     16,2048,2048 5 3.4e-5 2.2e-3
echo ""; echo "done=$(date -Is)"
