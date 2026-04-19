// metrics.cu — utility functions for converting kernel time into
// GFLOP/s and effective global-memory bandwidth.
//
// GEMM FLOP count:
//   For each of M*N output elements we do K multiply-adds = 2*K flops.
//   Total flops = 2 * M * N * K.
//
// Bandwidth model (naive / global-load-only view):
//   Reads:  A is M*K, B is K*N  =>  (M*K + K*N) floats read at least once.
//   Writes: C is M*N              =>  M*N floats written once.
//   Total bytes = 4 * (M*K + K*N + M*N)
//   NOTE: this is the *minimum* DRAM traffic assuming perfect caching.
//   The naive kernel re-reads A and B many times and will report an
//   "effective" BW far above T4's 320 GB/s peak if you were to count actual
//   loads — so this metric is deliberately the useful-work view: how close
//   are we to the theoretical lower bound on DRAM traffic. That's the
//   right number for judging kernel quality.

#include "../common.h"

double gflops(int M, int N, int K, double time_ms) {
    // 2*M*N*K flops / time_seconds, converted to giga.
    double flops = 2.0 * (double)M * (double)N * (double)K;
    double seconds = time_ms * 1e-3;
    return (flops / seconds) * 1e-9;
}

double bandwidth_gb_s(int M, int N, int K, double time_ms) {
    // Minimum DRAM traffic to compute C = A * B (see header comment).
    double bytes = 4.0 * ((double)M * K + (double)K * N + (double)M * N);
    double seconds = time_ms * 1e-3;
    return (bytes / seconds) * 1e-9;
}
