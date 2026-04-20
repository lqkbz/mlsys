/*
 * probe_dram_bandwidth.cu
 * Measures peak DRAM (global memory) read bandwidth in GB/s.
 *
 * Strategy:
 *   - Allocate a buffer much larger than L2 cache (512 MB) so every access
 *     is a cache miss and goes to DRAM.
 *   - Use vectorized 128-bit (float4) loads for maximum bus utilization.
 *   - Time multiple passes with cudaEvent, take the best (highest BW) run.
 *
 * Output format:  DRAM_BW_GBS=<n>
 */
#include <cstdio>
#include <cuda_runtime.h>

__global__ void stream_read(const float4 * __restrict__ src, float4 *sink, long long n) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)blockDim.x * gridDim.x;
    float4 acc = {0.f, 0.f, 0.f, 0.f};
    for (long long i = idx; i < n; i += stride) {
        float4 v = src[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (acc.x + acc.y + acc.z + acc.w == 1e38f) {
        sink[idx % n] = acc;  // prevent DCE
    }
}

int main() {
    const size_t BUF_BYTES = 512ULL * 1024 * 1024;  // 512 MB
    const long long N_FLOAT4 = BUF_BYTES / sizeof(float4);
    const int PASSES = 5;

    float4 *d_src, *d_sink;
    cudaMalloc(&d_src, BUF_BYTES);
    cudaMalloc(&d_sink, sizeof(float4));
    cudaMemset(d_src, 1, BUF_BYTES);

    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);

    // Launch config: saturate memory bus
    const int THREADS = 256;
    const int BLOCKS  = prop.multiProcessorCount * 8;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    // Warm-up
    stream_read<<<BLOCKS, THREADS>>>(d_src, d_sink, N_FLOAT4);
    cudaDeviceSynchronize();

    float best_ms = 1e30f;
    for (int p = 0; p < PASSES; ++p) {
        cudaEventRecord(ev0);
        stream_read<<<BLOCKS, THREADS>>>(d_src, d_sink, N_FLOAT4);
        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms;
        cudaEventElapsedTime(&ms, ev0, ev1);
        if (ms < best_ms) best_ms = ms;
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_src);
    cudaFree(d_sink);

    double bw_gbs = (double)BUF_BYTES / (best_ms * 1e-3) / 1e9;
    printf("DRAM_BW_GBS=%.2f\n", bw_gbs);
    return 0;
}
