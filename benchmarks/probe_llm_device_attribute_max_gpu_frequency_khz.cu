#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>

#define CHECK_CUDA(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::fprintf(stderr, "# CUDA error %s at %s:%d\n", cudaGetErrorString(err__), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

__global__ void warmup_kernel(float *out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float x = (float)(tid + 1) * 1.000001f;
    #pragma unroll 128
    for (int i = 0; i < 4096; ++i) {
        x = fmaf(x, 1.00000011921f, 0.99999994039f);
        x = fmaf(x, 0.99999994039f, 1.00000011921f);
    }
    if (tid == 0) out[0] = x;
}

__global__ void freq_measure_kernel(uint64_t *start_clk,
                                    uint64_t *stop_clk,
                                    float *sink,
                                    int iters_per_thread) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float a = (float)(tid + 1) * 1.000123f;
    float b = 1.000031f;
    float c = 0.999983f;
    float d = 1.000071f;

    uint64_t s = clock64();

    #pragma unroll 1
    for (int i = 0; i < iters_per_thread; ++i) {
        a = fmaf(a, b, c);
        b = fmaf(b, c, d);
        c = fmaf(c, d, a);
        d = fmaf(d, a, b);

        a = fmaf(a, c, b);
        b = fmaf(b, d, c);
        c = fmaf(c, a, d);
        d = fmaf(d, b, a);

        a = fmaf(a, 1.000001f, 0.999999f);
        b = fmaf(b, 0.999999f, 1.000001f);
        c = fmaf(c, 1.0000007f, 0.9999993f);
        d = fmaf(d, 0.9999993f, 1.0000007f);

        a = fmaf(a, b, c);
        b = fmaf(b, c, d);
        c = fmaf(c, d, a);
        d = fmaf(d, a, b);
    }

    uint64_t e = clock64();

    if (tid == 0) {
        start_clk[0] = s;
        stop_clk[0] = e;
        sink[0] = a + b + c + d;
    }
}

int main() {
    int dev = 0;
    CHECK_CUDA(cudaSetDevice(dev));

    int mp_count = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&mp_count, cudaDevAttrMultiProcessorCount, dev));

    const int threads = 256;
    int blocks = mp_count * 8;
    if (blocks < 32) blocks = 32;

    uint64_t *d_start = nullptr, *d_stop = nullptr;
    float *d_sink = nullptr;
    CHECK_CUDA(cudaMalloc(&d_start, sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_stop, sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_sink, sizeof(float)));

    warmup_kernel<<<blocks, threads>>>(d_sink);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    const int iters = 1 << 24;

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    CHECK_CUDA(cudaEventRecord(ev0));
    freq_measure_kernel<<<blocks, threads>>>(d_start, d_stop, d_sink, iters);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));

    uint64_t h_start = 0, h_stop = 0;
    float h_sink = 0.0f;
    CHECK_CUDA(cudaMemcpy(&h_start, d_start, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_stop, d_stop, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_sink, d_sink, sizeof(float), cudaMemcpyDeviceToHost));

    (void)h_sink;

    double elapsed_s = (double)ms * 1.0e-3;
    uint64_t cycles = (h_stop > h_start) ? (h_stop - h_start) : 0;

    long long khz = 0;
    if (elapsed_s > 0.0 && cycles > 0) {
        double hz = (double)cycles / elapsed_s;
        khz = (long long)llround(hz / 1.0e3);
    }

    std::printf("TARGET_VALUE=%lld\n", khz);

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaFree(d_start));
    CHECK_CUDA(cudaFree(d_stop));
    CHECK_CUDA(cudaFree(d_sink));
    return 0;
}