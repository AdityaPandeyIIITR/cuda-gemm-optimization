// naive.cu — one-thread-per-output-element GEMM, no shared memory.
// Each thread reads K elements of A and K elements of B from global memory
// and accumulates one C element. No reuse => memory-bound and slow.

#include "../common.h"

// Grid: one thread per C[row,col]. Using 16x16 blocks (256 threads) which
// matches the warp-friendly shape the tiled kernel will use, so comparisons
// are apples-to-apples on launch overhead.
__global__ void naive_kernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int M, int N, int K) {
    // Global row/col this thread owns.
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check — M or N may not be multiples of the block dim.
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    // Straight dot product. Each load goes to global memory (no reuse).
    for (int k = 0; k < K; ++k) {
        acc += A[idx(row, k, K)] * B[idx(k, col, N)];
    }
    C[idx(row, col, N)] = acc;
}

void launch_naive(const float* dA, const float* dB, float* dC,
                  int M, int N, int K) {
    // 16x16 = 256 threads/block. Grid rounds up so we cover non-multiple dims.
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x,
              (M + block.y - 1) / block.y);
    naive_kernel<<<grid, block>>>(dA, dB, dC, M, N, K);
    CHECK_CUDA(cudaGetLastError());
}
