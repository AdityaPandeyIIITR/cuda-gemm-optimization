#ifndef GEMM_COMMON_H
#define GEMM_COMMON_H

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// Error check macro. Kept simple: print file/line + CUDA error string, then abort.
// Wrapping in do/while(0) so it behaves like a single statement inside if/else.
#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                          \
                    __FILE__, __LINE__, cudaGetErrorString(_e));               \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// Row-major indexing helper. All matrices in this project are row-major floats.
// A is MxK, B is KxN, C is MxN.  C[i,j] = sum_k A[i,k] * B[k,j]
static inline int idx(int row, int col, int ld) { return row * ld + col; }

// --- Kernel launchers, defined in their respective .cu files ---
// Keeping launches (not raw kernels) as the cross-TU boundary lets us keep
// templated kernels local to tiled.cu without needing relocatable device code.

// naive.cu
void launch_naive(const float* dA, const float* dB, float* dC,
                  int M, int N, int K);

// tiled.cu — one launcher per explicitly instantiated tile size
void launch_tiled_16(const float* dA, const float* dB, float* dC,
                     int M, int N, int K);
void launch_tiled_32(const float* dA, const float* dB, float* dC,
                     int M, int N, int K);

// profiling/metrics.cu
double gflops(int M, int N, int K, double time_ms);
double bandwidth_gb_s(int M, int N, int K, double time_ms);

// autotuner/tune.cu
void run_autotune();

#endif // GEMM_COMMON_H
