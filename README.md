# cuda-gemm

CUDA GEMM benchmarking project comparing a naive kernel against tiled shared-memory kernels with an auto-tuner. Built to learn, not to beat cuBLAS.

Target hardware: NVIDIA T4 GPU (Turing, `sm_75`) on Google Colab.

## What it does

- Implements **naive GEMM** (one thread per output element, no shared memory)
- Implements **tiled GEMM** with shared memory, templated on tile size (16 and 32)
- Validates tiled output against naive baseline with `1e-3` tolerance
- Runs an **auto-tuner** sweeping `{TILE=16, 32} × {size=512, 1024, 2048}`
- Reports timing, GFLOP/s, and effective bandwidth per config

## Project structure

```
cuda-gemm/
├── common.h              # CHECK_CUDA macro, launcher prototypes
├── main.cu               # GPU info, correctness check, calls autotuner
├── kernels/
│   ├── naive.cu          # naive one-thread-per-output kernel
│   └── tiled.cu          # templated tiled kernel + launchers
├── autotuner/
│   └── tune.cu           # sweep, timing, results table
├── profiling/
│   └── metrics.cu        # GFLOP/s and bandwidth helpers
└── build.sh              # nvcc compile + run
```

## How to run on Google Colab

1. Runtime → Change runtime type → **T4 GPU**
2. Upload the `cuda-gemm/` folder (or `git clone` it)
3. In a cell:
```
   !bash cuda-gemm/build.sh
```

That's it. The script compiles all `.cu` files with `nvcc -O3 -arch=sm_75 -std=c++17 -lineinfo` and runs the executable.

## Results (Tesla T4, 40 SMs, 14.56 GB)

```
Correctness (vs naive, tol=1e-03):
  Tiled-16  max|diff| = 0.000e+00  PASS
  Tiled-32  max|diff| = 0.000e+00  PASS

Kernel        | Tile | Size | Time(ms) | GFLOP/s | BW(GB/s)
--------------|------|------|----------|---------|--------
Naive         |  -   |  512 |    0.868 |   309.1 |    3.6
Tiled         |  16  |  512 |    0.561 |   478.6 |    5.6
Tiled         |  32  |  512 |    0.534 |   502.8 |    5.9
Naive         |  -   | 1024 |    6.912 |   310.7 |    1.8
Tiled         |  16  | 1024 |    3.773 |   569.2 |    3.3
Tiled         |  32  | 1024 |    2.607 |   823.6 |    4.8
Naive         |  -   | 2048 |   40.099 |   428.4 |    1.3
Tiled         |  16  | 2048 |   25.967 |   661.6 |    1.9
Tiled         |  32  | 2048 |   19.806 |   867.4 |    2.5

=== Best config per matrix size ===
Best for 512x512:   Tiled-32 — 503 GFLOP/s (1.6x over naive)
Best for 1024x1024: Tiled-32 — 824 GFLOP/s (2.7x over naive)
Best for 2048x2048: Tiled-32 — 867 GFLOP/s (2.0x over naive)
```

**Headline:** 2.7× speedup at 1024×1024, peak 867 GFLOP/s (~10.7% of T4 FP32 peak).

## How the numbers are computed

**FLOP count:** `2 * M * N * K` (each output element does K multiply-adds = 2 flops each)

```
GFLOP/s = (2 * M * N * K / time_seconds) / 1e9
```

**Effective bandwidth:** minimum DRAM traffic to compute `C = A * B`

```
bytes = 4 * (M*K + K*N + M*N)
GB/s  = (bytes / time_seconds) / 1e9
```

This is the *lower bound* on memory traffic, not actual DRAM traffic. Higher numbers mean the kernel does more useful work per byte of necessary data.

## Why the results look the way they do

**Tiled-32 beats Tiled-16 because of higher arithmetic intensity:**

```
TILE=16 → 4 flops/byte
TILE=32 → 8 flops/byte
```

Each value loaded into shared memory is reused `TILE` times. Doubling the tile doubles reuse. The observed 1.45× gap at 1024 (instead of a full 2×) is because `TILE=32` uses 1024-thread blocks, which caps occupancy at 1–2 blocks per SM on T4.

**Naive is only 2–3× slower, not 10×.** T4's L1/L2 caches absorb much of the redundant memory traffic, so naive isn't purely DRAM-bound. Tiling still wins — but from *controlled* reuse via shared memory and higher arithmetic intensity, not from eliminating cache behavior.

**Speedup peaks at 1024 and drops at 2048** because at 2048 there's enough parallelism for naive to saturate the SMs. The naive kernel's wasted memory traffic matters less when arithmetic is the bottleneck.

## T4 reference numbers

- Peak FP32: ~8.1 TFLOP/s
- Peak DRAM bandwidth: ~320 GB/s
- Shared memory per SM: 64 KB
- SM count: 40

## What's left on the table

867 GFLOP/s is ~10.7% of T4 peak. cuBLAS hits ~80% on the same hardware. In order of impact:

1. **No register tiling.** Each thread computes one output element. Real GEMMs have each thread compute an 8×8 register micro-tile. Biggest single missing optimization.
2. **No vectorized loads** (`float4`, `__ldg`).
3. **No double-buffered shared memory** (manual prefetch).
4. **No tensor cores** (T4 has FP16 tensor cores at ~65 TFLOP/s).
5. **No cuBLAS comparison column.**

## Limitations

- Square matrices only
- FP32 only
- Single-run averages with no confidence intervals
- No profiler analysis (Nsight Compute counters not collected)

## Build flags

```
nvcc -O3 -arch=sm_75 -std=c++17 --expt-relaxed-constexpr -lineinfo
```
