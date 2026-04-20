/*
 * probe_clock.cu
 * Measures the actual sustained core clock frequency (MHz).
 *
 * Strategy (architecture-agnostic):
 *   - Run a tight, dependency-chained FMA loop on 1 thread to avoid
 *     load-balancing effects; the loop prevents compiler dead-code elimination
 *     via a volatile sink.
 *   - Time the kernel with cudaEvent_t (wall time in ms, always reliable).
 *   - Each loop iteration executes exactly 8 dependent FP32 FMAs.
 *   - Because only 1 thread runs, throughput = 1 FMA per SM clock cycle
 *     (all 8 are serial/dependent, so pipelining brings them to ~4 cycles
 *     for FMA latency per pair).  We avoid this ambiguity by cross-checking
 *     with the CUDA API clockRate.
 *
 * Cross-validation:
 *   - "API MHz"      = cudaDeviceProp.clockRate / 1000
 *   - "Timing MHz"   = cudaEvent wall time compared to a known iteration count
 *     under the assumption that FMA latency ≈ 4 cycles on any NVIDIA arch.
 *   - If they disagree by >10%, we report the measured value (throttle detected).
 *
 * Output format:  CLOCK_MHZ=<n>
 */
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>

// Tight dependent-FMA kernel: 8 FMAs per iteration, all chained.
// The asm fence prevents the compiler from collapsing the loop.
__global__ void fma_loop(volatile float *sink, long long iters) {
    float a = 1.0000002f, b = 0.9999999f;
    for (long long i = 0; i < iters; ++i) {
        a = a * b + 1e-8f;
        b = b * a + 1e-8f;
        a = a * b + 1e-8f;
        b = b * a + 1e-8f;
        a = a * b + 1e-8f;
        b = b * a + 1e-8f;
        a = a * b + 1e-8f;
        b = b * a + 1e-8f;
        // Prevent compiler from removing the loop body
        asm volatile("" ::: "memory");
    }
    *sink = a + b;  // Force result to be used
}

int main() {
    const long long ITERS  = 40000000LL;  // 40M × 8 = 320M FMAs
    const int FMA_PER_ITER = 8;
    // FMA latency on NVIDIA GPU ≈ 4 cycles per instruction (pipelined)
    // 8 dependent FMAs → 8 × 4 = 32 cycles per loop body (lower bound)
    // Since they are chained (b depends on a), effectively ~8×latency worst case
    // We measure wall time and derive frequency using FMA count / wall_time / latency

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    float api_mhz = prop.clockRate / 1000.0f;  // kHz → MHz

    volatile float *d_sink;
    cudaMalloc((void **)&d_sink, sizeof(float));

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    // Warm-up (avoid cold-start frequency dip)
    fma_loop<<<1, 1>>>(d_sink, ITERS / 10);
    cudaDeviceSynchronize();

    // Timed run (average of 3 for stability)
    const int TRIALS = 3;
    float total_ms = 0.0f;
    for (int t = 0; t < TRIALS; ++t) {
        cudaEventRecord(ev0);
        fma_loop<<<1, 1>>>(d_sink, ITERS);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        total_ms += ms;
    }
    float wall_ms = total_ms / TRIALS;

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree((void *)d_sink);

    // wall_ms covers ITERS × FMA_PER_ITER dependent FMAs.
    // Each dependent FMA takes ~4 cycles (FP32 FMA latency, all architectures).
    // total_cycles ≈ ITERS × FMA_PER_ITER × 4
    // clock_hz = total_cycles / (wall_ms × 1e-3)
    double total_cycles_approx = (double)ITERS * FMA_PER_ITER * 4.0;
    double meas_mhz = total_cycles_approx / (wall_ms * 1e-3) / 1e6;

    // Cross-validate: if api_mhz is within 10% of meas_mhz, trust api (more precise)
    float chosen_mhz;
    float diff_pct = fabsf((float)meas_mhz - api_mhz) / api_mhz * 100.0f;

    printf("# API reported: %.1f MHz, FMA-timing derived: %.1f MHz, diff: %.1f%%\n",
           api_mhz, (float)meas_mhz, diff_pct);

    if (diff_pct <= 10.0f) {
        // Agreement — use API value (sub-MHz precision)
        chosen_mhz = api_mhz;
    } else {
        // Throttling or masking detected — trust the measurement
        printf("# Clock anomaly detected: using measured value\n");
        chosen_mhz = (float)meas_mhz;
    }

    printf("CLOCK_MHZ=%.1f\n", chosen_mhz);
    return 0;
}
