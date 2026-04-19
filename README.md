cuda-gemm
CUDA GEMM (matrix multiplication) benchmark comparing a naive kernel against tiled shared-memory kernels, with an auto-tuner that sweeps tile sizes and matrix sizes on a T4 GPU.
Built as a learning project to understand GPU memory hierarchy, shared-memory tiling, and the occupancy-vs-arithmetic-intensity trade-off.
What it does

Naive kernel — one thread per output element, no shared memory.
Tiled kernel — each block loads TILE×TILE sub-tiles of A and B into shared memory. Templated on tile size, instantiated for TILE=16 and TILE=32.
Correctness check — validates tiled outputs against naive at 1024×1024 (tolerance 1e-3).
Auto-tuner — sweeps {16, 32} × {512, 1024, 2048}, averages over 10 timed runs with cudaEvent, picks the best config per size.

cuda-gemm/
├── common.h              # CHECK_CUDA macro, launcher prototypes
├── main.cu               # GPU info, correctness check, runs autotuner
├── kernels/
│   ├── naive.cu          # naive GEMM
│   └── tiled.cu          # templated tiled GEMM (TILE=16, 32)
├── autotuner/
│   └── tune.cu           # sweep, timing, results table
├── profiling/
│   └── metrics.cu        # GFLOP/s and bandwidth helpers
└── build.sh              # compile + run

How to run (Google Colab, T4)

Runtime → Change runtime type → T4 GPU.
Upload the cuda-gemm/ folder (or git clone this repo).
In a cell:

   !bash cuda-gemm/build.sh
The script compiles with nvcc -O3 -arch=sm_75 -std=c++17 and runs the benchmark.
Results (Tesla T4, 40 SMs)
Correctness (vs naive, tol=1e-03):
  Tiled-16  max|diff| = 0.000e+00  PASS
  Tiled-32  max|diff| = 0.000e+00  PASS

Kernel  | Tile | Size | Time(ms) | GFLOP/s | BW(GB/s)
--------|------|------|----------|---------|--------
Naive   |  -   |  512 |    0.868 |   309.1 |    3.6
Tiled   |  16  |  512 |    0.561 |   478.6 |    5.6
Tiled   |  32  |  512 |    0.534 |   502.8 |    5.9
Naive   |  -   | 1024 |    6.912 |   310.7 |    1.8
Tiled   |  16  | 1024 |    3.773 |   569.2 |    3.3
Tiled   |  32  | 1024 |    2.607 |   823.6 |    4.8
Naive   |  -   | 2048 |   40.099 |   428.4 |    1.3
Tiled   |  16  | 2048 |   25.967 |   661.6 |    1.9
Tiled   |  32  | 2048 |   19.806 |   867.4 |    2.5

Best for 512x512:   Tiled-32 — 503 GFLOP/s (1.6x over naive)
Best for 1024x1024: Tiled-32 — 824 GFLOP/s (2.7x over naive)
Best for 2048x2048: Tiled-32 — 867 GFLOP/s (2.0x over naive)

Headline: 2.7× speedup at 1024×1024, peak 867 GFLOP/s (~10.7% of T4's 8.1 TFLOP/s FP32 peak).
How the metrics work
GFLOP/s: 2 * M * N * K / time_seconds. Standard GEMM flop count (one multiply-add = 2 flops).
Bandwidth: 4 * (M*K + K*N + M*N) / time_seconds — the minimum DRAM traffic if every value were read/written once. This is a useful-work lower bound, not actual traffic. Higher numbers mean less wasted data movement per unit of arithmetic.
Why Tiled-32 wins
Tile size T gives each loaded value T reuses, so arithmetic intensity scales linearly:
TILE=16 → 4 flops/byte
TILE=32 → 8 flops/byte

Tiled-32 doubles arithmetic intensity over Tiled-16 at the cost of occupancy (1024 threads/block is T4's max, capping blocks/SM). The observed 1.45× speedup at 1024 means arithmetic intensity wins over the occupancy penalty on this workload.
What's not optimized
867 GFLOP/s is ~10.7% of T4 peak. cuBLAS hits ~80%. Missing optimizations in rough order of impact:

Register tiling (each thread computes 8×8 micro-tile) — biggest single win.
Vectorized loads (float4 / __ldg).
Double-buffered shared-memory loads.
Tensor cores (would require FP16).

Built with

CUDA 12.x (nvcc)
Google Colab T4 runtime
C++17
