// tune.cu — sweep { TILE in {16,32} } x { size in {512,1024,2048} }.
// For each config: 1 warm-up, then 10 timed runs with cudaEvent_t.
// Prints a table row per config, then prints the best config per size.

#include "../common.h"
#include <vector>
#include <string>
#include <algorithm>

// One measurement result. Kept as a plain struct — no classes needed.
struct Result {
    std::string kernel;  // "Naive", "Tiled"
    int tile;            // 0 => not applicable (naive)
    int size;            // square matrix: M = N = K = size
    double time_ms;
    double gflops_val;
    double bw_val;
};

// Time a kernel over `iters` runs after one warmup. Uses cudaEvent for
// device-side timing (more accurate than host-side CPU timers).
// launch_fn is a function pointer to one of our launchers.
static double time_kernel(void (*launch_fn)(const float*, const float*, float*, int, int, int),
                          const float* dA, const float* dB, float* dC,
                          int M, int N, int K, int iters) {
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // Warmup — first launch pays JIT / cache-warm / power-state costs.
    launch_fn(dA, dB, dC, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Timed window: record across `iters` launches, then average.
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        launch_fn(dA, dB, dC, M, N, K);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    return (double)ms / iters;  // average per-launch time
}

// Single entry point the autotuner exposes. main.cu calls this.
// Allocates/frees its own device buffers to keep the API trivial.
void run_autotune() {
    const std::vector<int> sizes = {512, 1024, 2048};
    const int iters = 10;

    std::vector<Result> all_results;

    // Pre-fill host A, B with random floats in [0,1). One buffer per max size
    // is enough — we re-use a slice of it for smaller sizes.
    int max_sz = *std::max_element(sizes.begin(), sizes.end());
    size_t max_elems = (size_t)max_sz * max_sz;

    std::vector<float> hA(max_elems), hB(max_elems);
    for (size_t i = 0; i < max_elems; ++i) {
        hA[i] = (float)rand() / (float)RAND_MAX;
        hB[i] = (float)rand() / (float)RAND_MAX;
    }

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CHECK_CUDA(cudaMalloc(&dA, max_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dB, max_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dC, max_elems * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), max_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), max_elems * sizeof(float), cudaMemcpyHostToDevice));

    // --- Print table header ---
    printf("\n");
    printf("  Kernel        | Tile | Size | Time(ms) | GFLOP/s | BW(GB/s)\n");
    printf("  --------------|------|------|----------|---------|--------\n");

    // --- Sweep ---
    for (int sz : sizes) {
        // Naive baseline for this size.
        double t = time_kernel(launch_naive, dA, dB, dC, sz, sz, sz, iters);
        Result r{ "Naive", 0, sz, t, gflops(sz, sz, sz, t), bandwidth_gb_s(sz, sz, sz, t) };
        all_results.push_back(r);
        printf("  %-13s |  -   | %4d | %8.3f | %7.1f | %6.1f\n",
               r.kernel.c_str(), r.size, r.time_ms, r.gflops_val, r.bw_val);

        // Tiled variants.
        for (int tile : {16, 32}) {
            auto fn = (tile == 16) ? launch_tiled_16 : launch_tiled_32;
            double tt = time_kernel(fn, dA, dB, dC, sz, sz, sz, iters);
            Result rt{ "Tiled", tile, sz, tt, gflops(sz, sz, sz, tt), bandwidth_gb_s(sz, sz, sz, tt) };
            all_results.push_back(rt);
            printf("  %-13s |  %2d  | %4d | %8.3f | %7.1f | %6.1f\n",
                   rt.kernel.c_str(), rt.tile, rt.size, rt.time_ms, rt.gflops_val, rt.bw_val);
        }
    }

    // --- Per-size best ---
    printf("\n  === Best config per matrix size ===\n");
    for (int sz : sizes) {
        // Find the fastest result at this size (ignoring naive when picking "best")
        // but compute speedup relative to the naive time at this size.
        double naive_time = 0.0;
        const Result* best = nullptr;
        for (const auto& r : all_results) {
            if (r.size != sz) continue;
            if (r.kernel == "Naive") naive_time = r.time_ms;
            if (r.kernel == "Tiled" && (!best || r.time_ms < best->time_ms)) best = &r;
        }
        if (best && naive_time > 0.0) {
            double speedup = naive_time / best->time_ms;
            printf("  Best for %dx%d: %s-%d — %.0f GFLOP/s (%.1fx over naive)\n",
                   sz, sz, best->kernel.c_str(), best->tile, best->gflops_val, speedup);
        }
    }

    CHECK_CUDA(cudaFree(dA));
    CHECK_CUDA(cudaFree(dB));
    CHECK_CUDA(cudaFree(dC));
}
