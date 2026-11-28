#!/usr/bin/env bash
# Convenience wrapper — set paths and run the benchmark.
# Edit the three variables below, then: bash run_benchmark.sh

# Path to the qoz binary (build QoZ: https://github.com/szcompressor/QoZ)
QOZ_BIN="${QOZ_BIN:-/path/to/qoz}"

# Directory containing 100x500x500 .dat files (U.dat, W.dat, QCLOUD.dat)
DATA_DIR="${DATA_DIR:-/path/to/100x500x500}"

# Directory to cache fitted hyperparameters across runs
CACHE_DIR="${CACHE_DIR:-./gp_adapt_2d_hps}"

mkdir -p "${CACHE_DIR}"

# Patch paths into a temp copy so we don't modify the source file
TMP=$(mktemp /tmp/benchmark_XXXX.py)
sed \
  "s|QOZ_BIN  = '.*'|QOZ_BIN  = '${QOZ_BIN}'|;
   s|DATA_DIR = Path('.*')|DATA_DIR = Path('${DATA_DIR}')|;
   s|CACHE_DIR = Path('.*')|CACHE_DIR = Path('${CACHE_DIR}')|" \
  benchmark_2d_gp_adapt.py > "${TMP}"

python "${TMP}"
rm "${TMP}"
