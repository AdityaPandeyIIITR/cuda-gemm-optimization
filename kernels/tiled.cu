// tiled.cu — tiled GEMM using __shared__ memory.
// Each block computes a TILE x TILE output sub-matrix of C.
// Threads cooperatively load one TILE x TILE tile of A and one of B into
// shared memory per K-step, then each thread accumulates a partial dot
// product over that tile. Reuse factor per global load is TILE, so arithmetic
// intensity scales with TILE — the whole point of the kernel.

#include "../common.h"

template <int TILE>
__global__ void tiled_kernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int M, int N, int K) {
    // Shared tiles. Two TILE*TILE float buffers => 2 * TILE * TILE * 4 bytes.
    // For TILE=32 that's 8 KB per block, well under T4's 64 KB/SM.
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    // Thread's position within the tile, and its global output coords.
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int row = blockIdx.y * TILE + ty;  // global row in C (and A)
    int col = blockIdx.x * TILE + tx;  // global col in C (and B)

    float acc = 0.0f;

    // Number of tiles along the K dimension. Ceiling division handles
    // K not divisible by TILE — the tail tile will be partially zero-padded.
    int numTiles = (K + TILE - 1) / TILE;

    for (int t = 0; t < numTiles; ++t) {
        // --- Cooperative load: each thread loads exactly one A elem and one B elem ---
        // A tile covers rows [blockIdx.y*TILE .. +TILE), cols [t*TILE .. +TILE).
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;

        // Bounds-check loads. Out-of-range reads are replaced with 0 so the
        // partial products from padded lanes contribute nothing.
        As[ty][tx] = (row < M && a_col < K) ? A[idx(row, a_col, K)] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[idx(b_row, col, N)] : 0.0f;

        // Sync #1: make sure the whole tile is loaded before anyone reads it.
        __syncthreads();

        // --- Compute: each thread walks the k-dimension of the shared tile ---
        // Unrolling helps the compiler schedule MAD pipelines on Turing.
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }

        // Sync #2: do not overwrite shared tiles in next iteration while
        // other threads in the block may still be reading them.
        __syncthreads();
    }

    // Bounds-check the output write in case M or N aren't multiples of TILE.
    if (row < M && col < N) {
        C[idx(row, col, N)] = acc;
    }
}

// --- Launchers with explicit template instantiation ---
// Keeping instantiations inside this TU avoids needing -rdc=true.

void launch_tiled_16(const float* dA, const float* dB, float* dC,
                     int M, int N, int K) {
    constexpr int TILE = 16;
    dim3 block(TILE, TILE);  // 256 threads/block = 8 warps
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    tiled_kernel<TILE><<<grid, block>>>(dA, dB, dC, M, N, K);
    CHECK_CUDA(cudaGetLastError());
}

void launch_tiled_32(const float* dA, const float* dB, float* dC,
                     int M, int N, int K) {
    constexpr int TILE = 32;
    dim3 block(TILE, TILE);  // 1024 threads/block = 32 warps (T4 max per block)
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    tiled_kernel<TILE><<<grid, block>>>(dA, dB, dC, M, N, K);
    CHECK_CUDA(cudaGetLastError());
}
