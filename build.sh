#!/usr/bin/env bash
# build.sh — compile all .cu files into one executable and run it.
# Target: T4 on Colab (sm_75). Uses nvcc directly, no Makefile.

set -euo pipefail

# Fail fast if nvcc isn't on PATH (common on non-GPU Colab runtimes).
if ! command -v nvcc > /dev/null; then
    echo "ERROR: nvcc not found. Enable a GPU runtime (Runtime > Change runtime type > T4 GPU)." >&2
    exit 1
fi

# Resolve script dir so this works from any cwd.
cd "$(dirname "$0")"

OUT=gemm_bench
rm -f "$OUT"

# Compile all translation units in one nvcc invocation.
# -O3               : host + device optimizations
# -arch=sm_75       : T4 Turing ISA
# -std=c++17        : for structured bindings, range-for over initializer lists
# --expt-relaxed-constexpr : allow constexpr usage from device code where needed
# -lineinfo         : keep line info for profiling (nsight/nvprof) without hurting perf
nvcc -O3 -arch=sm_75 -std=c++17 --expt-relaxed-constexpr -lineinfo \
     main.cu \
     kernels/naive.cu \
     kernels/tiled.cu \
     autotuner/tune.cu \
     profiling/metrics.cu \
     -o "$OUT"

echo
echo "============================================================"
echo "  Build OK. Running $OUT ..."
echo "============================================================"

./"$OUT"
