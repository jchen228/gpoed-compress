#!/usr/bin/env bash
# Build sz_entropy.dylib (macOS) or sz_entropy.so (Linux).
#
# Requires QoZ source tree; set QOZ_SRC to its root.
# QoZ: https://github.com/szcompressor/QoZ
#
# Usage:
#   QOZ_SRC=/path/to/QoZ ./build_sz_entropy.sh

set -euo pipefail

: "${QOZ_SRC:?Set QOZ_SRC to the QoZ source root}"

INCLUDE_FLAGS="-I${QOZ_SRC}/include -I${QOZ_SRC}/include/QoZ"

if [[ "$(uname)" == "Darwin" ]]; then
    OUT="sz_entropy.dylib"
    SHARED="-dynamiclib"
else
    OUT="sz_entropy.so"
    SHARED="-shared -fPIC"
fi

c++ -O2 -std=c++17 ${SHARED} \
    ${INCLUDE_FLAGS} \
    sz_entropy.cpp \
    -o "${OUT}" \
    -lzstd

echo "Built ${OUT}"
