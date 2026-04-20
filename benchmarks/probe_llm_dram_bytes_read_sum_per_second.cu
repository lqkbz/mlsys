#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::fprintf(stderr, "# CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

__global__ void warmup_kernel(const float4* __restrict__ data, size_t n_vec4, float* out) {
    size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = tid; i < n_vec4; i += stride) {
        float4 v = data[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (tid == 0) out[0] = acc;
}

__global__ void dram_read_bw_kernel(const float4* __restrict__ data,
                                    size_t n_vec4,
                                    unsigned long long* __restrict__ start_clk,
                                    unsigned long long* __restrict__ stop_clk,
                                    float* __restrict__ sink,
                                    int iters) {
    size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;

    float acc = 0.0f;

    __syncthreads();
    unsigned long long s = 0, e = 0;
    if (tid == 0) s = clock64();

    for (int rep = 0; rep < iters; ++rep) {
        for (size_t i = tid; i < n_vec4; i += stride) {
            float4 v = data[i];
            acc = fmaf(v.x, 1.0000001f, acc);
            acc = fmaf(v.y, 1.0000001f, acc);
            acc = fmaf(v.z, 1.0000001f, acc);
            acc = fmaf(v.w, 1.0000001f, acc);
        }
    }

    __syncthreads();
    if (tid == 0) e = clock64();

    if (tid == 0) {
        start_clk[0] = s;
        stop_clk[0] = e;
    }

    if (tid < 1024) {
        sink[tid] = acc;
    }
}

int main() {
    const size_t bytes = 512ull * 1024ull * 1024ull;
    const size_t n_float4 = bytes / sizeof(float4);
    const int threads = 256;
    const int blocks = 256;
    const int iters = 8;

    float4* d_data = nullptr;
    float* d_sink = nullptr;
    unsigned long long* d_start = nullptr;
    unsigned long long* d_stop = nullptr;

    CHECK_CUDA(cudaMalloc(&d_data, n_float4 * sizeof(float4)));
    CHECK_CUDA(cudaMalloc(&d_sink, 1024 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_start, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMalloc(&d_stop, sizeof(unsigned long long)));

    std::vector<float4> h_init(n_float4);
    for (size_t i = 0; i < n_float4; ++i) {
        h_init[i].x = (float)(i & 0xFF) * 0.001f;
        h_init[i].y = (float)((i + 1) & 0xFF) * 0.002f;
        h_init[i].z = (float)((i + 2) & 0xFF) * 0.003f;
        h_init[i].w = (float)((i + 3) & 0xFF) * 0.004f;
    }
    CHECK_CUDA(cudaMemcpy(d_data, h_init.data(), n_float4 * sizeof(float4), cudaMemcpyHostToDevice));

    warmup_kernel<<<blocks, threads>>>(d_data, n_float4, d_sink);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    CHECK_CUDA(cudaEventRecord(ev_start));
    dram_read_bw_kernel<<<blocks, threads>>>(d_data, n_float4, d_start, d_stop, d_sink, iters);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(ev_stop));
    CHECK_CUDA(cudaEventSynchronize(ev_stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));

    double seconds = ms * 1.0e-3;
    double total_bytes_read = (double)bytes * (double)iters;
    double bytes_per_second = total_bytes_read / seconds;

    volatile float sink_check[1];
    CHECK_CUDA(cudaMemcpy((void*)sink_check, d_sink, sizeof(float), cudaMemcpyDeviceToHost));

    std::printf("TARGET_VALUE=%.6f\n", bytes_per_second);

    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_stop));
    CHECK_CUDA(cudaFree(d_data));
    CHECK_CUDA(cudaFree(d_sink));
    CHECK_CUDA(cudaFree(d_start));
    CHECK_CUDA(cudaFree(d_stop));
    return 0;
}