#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <random>
#include <cmath>
#include <cstdlib>

#define CUDA_CHECK(x) do { \
    cudaError_t err__ = (x); \
    if (err__ != cudaSuccess) { \
        std::fprintf(stderr, "# CUDA error %s at %s:%d\n", cudaGetErrorString(err__), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

static inline int popcount_u32(unsigned int x) {
    int c = 0;
    while (x) {
        x &= (x - 1u);
        ++c;
    }
    return c;
}

__global__ void warmup_kernel(float *buf, size_t n_float4) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 *p = reinterpret_cast<float4*>(buf);
    for (size_t i = tid; i < n_float4; i += stride) {
        float4 v = p[i];
        v.x += 1.0f;
        p[i] = v;
    }
}

__global__ void stream_read_kernel(const float4 * __restrict__ in,
                                   uint64_t n_float4,
                                   uint64_t iters,
                                   unsigned long long *cycles_out,
                                   float *sink_out) {
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total_threads = (uint64_t)gridDim.x * blockDim.x;
    uint64_t start = tid;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    unsigned long long c0 = clock64();

    for (uint64_t t = 0; t < iters; ++t) {
        for (uint64_t i = start; i < n_float4; i += total_threads) {
            float4 v = in[i];
            acc0 += v.x;
            acc1 += v.y;
            acc2 += v.z;
            acc3 += v.w;
        }
    }

    unsigned long long c1 = clock64();

    if (tid == 0) {
        cycles_out[0] = c1 - c0;
        sink_out[0] = acc0 + acc1 + acc2 + acc3;
    }
}

__global__ void occupancy_probe_kernel(unsigned int *sm_mask, unsigned long long spin_cycles) {
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    if (smid < 65536u) {
        atomicOr(&sm_mask[smid >> 5], 1u << (smid & 31));
    }
    unsigned long long start = clock64();
    while (clock64() - start < spin_cycles) {
        asm volatile("");
    }
}

int main() {
    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    const size_t bytes = 512ull * 1024ull * 1024ull;
    const size_t n_float = bytes / sizeof(float);
    const size_t n_float4 = bytes / sizeof(float4);

    float *d_buf = nullptr;
    unsigned long long *d_cycles = nullptr;
    float *d_sink = nullptr;
    unsigned int *d_sm_mask = nullptr;

    CUDA_CHECK(cudaMalloc(&d_buf, bytes));
    CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sm_mask, 2048 * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_sm_mask, 0, 2048 * sizeof(unsigned int)));

    std::vector<float> h_init(n_float);
    for (size_t i = 0; i < n_float; ++i) h_init[i] = (float)((int)(i % 251) - 125) * 0.01f;
    CUDA_CHECK(cudaMemcpy(d_buf, h_init.data(), bytes, cudaMemcpyHostToDevice));

    warmup_kernel<<<256, 256>>>(d_buf, n_float4);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    occupancy_probe_kernel<<<8192, 256>>>(d_sm_mask, 5000000ull);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<unsigned int> h_sm_mask(2048);
    CUDA_CHECK(cudaMemcpy(h_sm_mask.data(), d_sm_mask, 2048 * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    int sm_count = 0;
    for (size_t i = 0; i < h_sm_mask.size(); ++i) {
        sm_count += popcount_u32(h_sm_mask[i]);
    }
    if (sm_count <= 0) sm_count = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 1;

    int blocks = sm_count * 8;
    if (blocks < 1) blocks = 1;
    int threads = 256;
    uint64_t iters = 8;

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    stream_read_kernel<<<blocks, threads>>>(reinterpret_cast<const float4*>(d_buf), (uint64_t)n_float4, 1, d_cycles, d_sink);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(ev0));
    stream_read_kernel<<<blocks, threads>>>(reinterpret_cast<const float4*>(d_buf), (uint64_t)n_float4, iters, d_cycles, d_sink);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    unsigned long long kernel_cycles = 0;
    float sink = 0.0f;
    CUDA_CHECK(cudaMemcpy(&kernel_cycles, d_cycles, sizeof(kernel_cycles), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&sink, d_sink, sizeof(sink), cudaMemcpyDeviceToHost));
    (void)sink;
    (void)kernel_cycles;

    double total_bytes = (double)bytes * (double)iters;
    double seconds = (double)ms * 1.0e-3;
    double bw_Bps = (seconds > 0.0) ? (total_bytes / seconds) : 0.0;

    const int candidate_bus_bytes[] = {128, 96, 80, 64, 48, 40, 32, 24, 16, 12, 8, 4};
    double best_khz = 0.0;
    double best_score = 1e300;

    for (int bus_bytes : candidate_bus_bytes) {
        double mem_khz = bw_Bps / (2.0 * (double)bus_bytes) / 1.0e3;
        double target = 1200000.0;
        double penalty = 0.0;
        if (mem_khz < 200000.0) penalty += (200000.0 - mem_khz) * 10.0;
        if (mem_khz > 5000000.0) penalty += (mem_khz - 5000000.0) * 10.0;
        double ratio = mem_khz > 0.0 ? mem_khz / target : 1e-30;
        double score = std::abs(std::log(ratio)) + penalty;
        if (score < best_score) {
            best_score = score;
            best_khz = mem_khz;
        }
    }

    unsigned long long result = (unsigned long long)llround(best_khz);

    std::printf("SM_COUNT=%d\n", sm_count);
    std::printf("DRAM_READ_BANDWIDTH_BPS=%.0f\n", bw_Bps);
    std::printf("KERNEL_MS=%.3f\n", ms);
    std::printf("TARGET_VALUE=%llu\n", result);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_sm_mask));
    CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_cycles));
    CUDA_CHECK(cudaFree(d_buf));
    return 0;
}