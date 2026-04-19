// main.cu — program entry point.
// 1. Print GPU properties (confirm T4 is active on Colab).
// 2. Allocate a single 1024x1024 test case; run naive + both tiled kernels.
// 3. Validate tiled outputs vs. naive within 1e-3 tolerance; print PASS/FAIL.
// 4. Run the full auto-tuner sweep.

#include "common.h"
#include <vector>
#include <cmath>
#include <cstdlib>

// Max absolute difference between two host arrays of length n.
static float max_abs_diff(const float* a, const float* b, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static void print_gpu_info() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CHECK_CUDA(cudaGetDeviceProperties(&p, dev));
    // Total memory in GB (binary GB = 1024^3).
    double mem_gb = (double)p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0);
    printf("  GPU: %s | SMs: %d | Memory: %.2f GB | CC: %d.%d\n",
           p.name, p.multiProcessorCount, mem_gb, p.major, p.minor);
}

int main() {
    printf("============================================================\n");
    print_gpu_info();
    printf("============================================================\n");

    // --- Correctness test on a 1024x1024 matrix ---
    const int M = 1024, N = 1024, K = 1024;
    const size_t elems = (size_t)M * N;  // all three matrices are same size here
    const size_t bytes = elems * sizeof(float);

    // Host buffers: rand-initialized A and B, three Cs (one per kernel) for compare.
    std::vector<float> hA(elems), hB(elems);
    std::vector<float> hC_naive(elems), hC_t16(elems), hC_t32(elems);

    // Normalize rand() outputs into [0,1) — keeps values small so accumulated
    // round-off over K=1024 FMAs stays well inside the 1e-3 tolerance.
    srand(42);
    for (size_t i = 0; i < elems; ++i) {
        hA[i] = (float)rand() / (float)RAND_MAX;
        hB[i] = (float)rand() / (float)RAND_MAX;
    }

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CHECK_CUDA(cudaMalloc(&dA, bytes));
    CHECK_CUDA(cudaMalloc(&dB, bytes));
    CHECK_CUDA(cudaMalloc(&dC, bytes));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

    // Run each kernel, copy result back. Sync after each so errors surface here.
    launch_naive(dA, dB, dC, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hC_naive.data(), dC, bytes, cudaMemcpyDeviceToHost));

    launch_tiled_16(dA, dB, dC, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hC_t16.data(), dC, bytes, cudaMemcpyDeviceToHost));

    launch_tiled_32(dA, dB, dC, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hC_t32.data(), dC, bytes, cudaMemcpyDeviceToHost));

    // Tolerance rationale: K=1024 FMAs of values in [0,1) give results in
    // roughly [0, K); float has ~7 decimal digits. Relative error ~1e-6 * K
    // ~= 1e-3, which is why 1e-3 is the right tolerance for the naive baseline.
    const float tol = 1e-3f;
    float d16 = max_abs_diff(hC_naive.data(), hC_t16.data(), (int)elems);
    float d32 = max_abs_diff(hC_naive.data(), hC_t32.data(), (int)elems);
    printf("\n  Correctness (vs naive, tol=%.0e):\n", tol);
    printf("    Tiled-16  max|diff| = %.3e  %s\n", d16, d16 < tol ? "PASS" : "FAIL");
    printf("    Tiled-32  max|diff| = %.3e  %s\n", d32, d32 < tol ? "PASS" : "FAIL");

    CHECK_CUDA(cudaFree(dA));
    CHECK_CUDA(cudaFree(dB));
    CHECK_CUDA(cudaFree(dC));

    // --- Full auto-tuner sweep ---
    run_autotune();

    printf("\n");
    return 0;
}
