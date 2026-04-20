#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>

#define CHECK_CUDA(call) do {                                         \
    cudaError_t _e = (call);                                          \
    if (_e != cudaSuccess) {                                          \
        fprintf(stderr, "# CUDA error %s:%d: %s\n",                   \
                __FILE__, __LINE__, cudaGetErrorString(_e));          \
        std::exit(1);                                                 \
    }                                                                 \
} while (0)

static __global__ void warmup_kernel(volatile float *out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float x = (float)(idx + 1);
    #pragma unroll 64
    for (int i = 0; i < 512; ++i) {
        x = fmaf(x, 1.00000011920928955078125f, 1.0f);
    }
    if (idx == 0) out[0] = x;
}

static __global__ void smid_probe_kernel(unsigned int *smids) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int smid = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    smids[tid] = smid;
}

static __global__ void compute_mem_throughput_kernel(const float4* __restrict__ in,
                                                     volatile float* __restrict__ out,
                                                     size_t n_float4,
                                                     unsigned long long *cycles_out) {
    unsigned long long start = clock64();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = gridDim.x * blockDim.x;

    float a0 = 1.0f + 0.001f * (float)(tid + 1);
    float a1 = 2.0f + 0.002f * (float)(tid + 3);
    float a2 = 3.0f + 0.003f * (float)(tid + 5);
    float a3 = 4.0f + 0.004f * (float)(tid + 7);
    float b0 = 0.5f;
    float b1 = 0.6f;
    float b2 = 0.7f;
    float b3 = 0.8f;
    float c0 = 1.1f;
    float c1 = 1.2f;
    float c2 = 1.3f;
    float c3 = 1.4f;

    float sink = 0.0f;

    for (size_t i = (size_t)tid; i < n_float4; i += (size_t)total_threads) {
        float4 v = in[i];

        float x0 = v.x;
        float x1 = v.y;
        float x2 = v.z;
        float x3 = v.w;

        #pragma unroll 32
        for (int it = 0; it < 128; ++it) {
            a0 = fmaf(a0, b0, c0); b0 = fmaf(b0, c1, a1);
            a1 = fmaf(a1, b1, c1); b1 = fmaf(b1, c2, a2);
            a2 = fmaf(a2, b2, c2); b2 = fmaf(b2, c3, a3);
            a3 = fmaf(a3, b3, c3); b3 = fmaf(b3, c0, a0);

            x0 = fmaf(x0, a0, b0);
            x1 = fmaf(x1, a1, b1);
            x2 = fmaf(x2, a2, b2);
            x3 = fmaf(x3, a3, b3);

            c0 = fmaf(c0, x0, 0.0001f);
            c1 = fmaf(c1, x1, 0.0002f);
            c2 = fmaf(c2, x2, 0.0003f);
            c3 = fmaf(c3, x3, 0.0004f);
        }

        sink += x0 + x1 + x2 + x3 + a0 + a1 + a2 + a3 + b0 + b1 + b2 + b3;
    }

    if (tid < 1024) {
        out[tid] = sink;
    }

    unsigned long long stop = clock64();
    if (tid == 0) {
        cycles_out[0] = stop - start;
    }
}

static __global__ void peak_compute_kernel(volatile float *out,
                                           unsigned long long *cycles_out,
                                           int iters) {
    unsigned long long start = clock64();

    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float a0 = 1.0f + 0.001f * (float)(tid + 1);
    float a1 = 2.0f + 0.002f * (float)(tid + 3);
    float a2 = 3.0f + 0.003f * (float)(tid + 5);
    float a3 = 4.0f + 0.004f * (float)(tid + 7);
    float a4 = 5.0f + 0.005f * (float)(tid + 11);
    float a5 = 6.0f + 0.006f * (float)(tid + 13);
    float a6 = 7.0f + 0.007f * (float)(tid + 17);
    float a7 = 8.0f + 0.008f * (float)(tid + 19);

    float b0 = 0.5f, b1 = 0.6f, b2 = 0.7f, b3 = 0.8f;
    float b4 = 0.9f, b5 = 1.0f, b6 = 1.1f, b7 = 1.2f;

    float c0 = 1.3f, c1 = 1.4f, c2 = 1.5f, c3 = 1.6f;
    float c4 = 1.7f, c5 = 1.8f, c6 = 1.9f, c7 = 2.0f;

    #pragma unroll 64
    for (int i = 0; i < iters; ++i) {
        a0 = fmaf(a0, b0, c0); a1 = fmaf(a1, b1, c1);
        a2 = fmaf(a2, b2, c2); a3 = fmaf(a3, b3, c3);
        a4 = fmaf(a4, b4, c4); a5 = fmaf(a5, b5, c5);
        a6 = fmaf(a6, b6, c6); a7 = fmaf(a7, b7, c7);

        b0 = fmaf(b0, c0, a0); b1 = fmaf(b1, c1, a1);
        b2 = fmaf(b2, c2, a2); b3 = fmaf(b3, c3, a3);
        b4 = fmaf(b4, c4, a4); b5 = fmaf(b5, c5, a5);
        b6 = fmaf(b6, c6, a6); b7 = fmaf(b7, c7, a7);

        c0 = fmaf(c0, a0, b0); c1 = fmaf(c1, a1, b1);
        c2 = fmaf(c2, a2, b2); c3 = fmaf(c3, a3, b3);
        c4 = fmaf(c4, a4, b4); c5 = fmaf(c5, a5, b5);
        c6 = fmaf(c6, a6, b6); c7 = fmaf(c7, a7, b7);

        a0 = fmaf(a0, b4, c4); a1 = fmaf(a1, b5, c5);
        a2 = fmaf(a2, b6, c6); a3 = fmaf(a3, b7, c7);
        a4 = fmaf(a4, b0, c0); a5 = fmaf(a5, b1, c1);
        a6 = fmaf(a6, b2, c2); a7 = fmaf(a7, b3, c3);
    }

    float s = a0+a1+a2+a3+a4+a5+a6+a7+b0+b1+b2+b3+b4+b5+b6+b7+c0+c1+c2+c3+c4+c5+c6+c7;
    if (tid < 1024) out[tid] = s;

    unsigned long long stop = clock64();
    if (tid == 0) cycles_out[0] = stop - start;
}

int main() {
    int device = 0;
    CHECK_CUDA(cudaSetDevice(device));

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));

    int sm_count = prop.multiProcessorCount;
    int max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    int clock_khz = prop.clockRate;

    const int block = 256;
    int blocks_per_sm = max_threads_per_sm / block;
    if (blocks_per_sm < 1) blocks_per_sm = 1;
    int grid = sm_count * blocks_per_sm;
    if (grid < sm_count) grid = sm_count;
    if (grid > sm_count * 8) grid = sm_count * 8;

    const size_t bytes = (size_t)512 * 1024 * 1024;
    const size_t n_float4 = bytes / sizeof(float4);

    float4 *d_in = nullptr;
    float *d_out = nullptr;
    unsigned long long *d_cycles = nullptr;
    unsigned int *d_smids = nullptr;

    CHECK_CUDA(cudaMalloc((void**)&d_in, n_float4 * sizeof(float4)));
    CHECK_CUDA(cudaMalloc((void**)&d_out, 1024 * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_cycles, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMalloc((void**)&d_smids, (size_t)grid * (size_t)block * sizeof(unsigned int)));

    std::vector<float4> h_in(n_float4);
    for (size_t i = 0; i < n_float4; ++i) {
        h_in[i].x = (float)(i & 0xFF) * 0.001f + 1.0f;
        h_in[i].y = (float)((i + 1) & 0xFF) * 0.001f + 2.0f;
        h_in[i].z = (float)((i + 2) & 0xFF) * 0.001f + 3.0f;
        h_in[i].w = (float)((i + 3) & 0xFF) * 0.001f + 4.0f;
    }
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), n_float4 * sizeof(float4), cudaMemcpyHostToDevice));

    warmup_kernel<<<grid, block>>>(d_out);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    smid_probe_kernel<<<grid, block>>>(d_smids);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<unsigned int> h_smids((size_t)grid * (size_t)block);
    CHECK_CUDA(cudaMemcpy(h_smids.data(), d_smids, h_smids.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    std::sort(h_smids.begin(), h_smids.end());
    int unique_smids = 0;
    for (size_t i = 0; i < h_smids.size(); ++i) {
        if (i == 0 || h_smids[i] != h_smids[i - 1]) unique_smids++;
    }

    cudaEvent_t e0, e1, e2, e3;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventCreate(&e2));
    CHECK_CUDA(cudaEventCreate(&e3));

    compute_mem_throughput_kernel<<<grid, block>>>(d_in, d_out, n_float4, d_cycles);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(e0));
    compute_mem_throughput_kernel<<<grid, block>>>(d_in, d_out, n_float4, d_cycles);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(e1));
    CHECK_CUDA(cudaEventSynchronize(e1));

    float ms_mix = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_mix, e0, e1));

    unsigned long long mix_cycles = 0;
    CHECK_CUDA(cudaMemcpy(&mix_cycles, d_cycles, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    const int peak_iters = 32768;

    peak_compute_kernel<<<grid, block>>>(d_out, d_cycles, peak_iters);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(e2));
    peak_compute_kernel<<<grid, block>>>(d_out, d_cycles, peak_iters);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(e3));
    CHECK_CUDA(cudaEventSynchronize(e3));

    float ms_peak = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_peak, e2, e3));

    unsigned long long peak_cycles = 0;
    CHECK_CUDA(cudaMemcpy(&peak_cycles, d_cycles, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    const double threads_total = (double)grid * (double)block;
    const double mix_fmas_per_element = 128.0 * 12.0;
    const double mix_flops = (double)n_float4 * mix_fmas_per_element * 2.0;

    const double peak_fmas_per_iter_per_thread = 32.0;
    const double peak_flops = threads_total * (double)peak_iters * peak_fmas_per_iter_per_thread * 2.0;

    double mix_gflops = (ms_mix > 0.0f) ? (mix_flops / (ms_mix * 1.0e6)) : 0.0;
    double peak_gflops = (ms_peak > 0.0f) ? (peak_flops / (ms_peak * 1.0e6)) : 0.0;

    double pct = 0.0;
    if (peak_gflops > 0.0) pct = 100.0 * mix_gflops / peak_gflops;
    if (pct < 0.0) pct = 0.0;

    printf("SM_COUNT=%d\n", sm_count);
    printf("SM_COUNT_PROBED=%d\n", unique_smids);
    printf("CLOCK_MHZ=%d\n", clock_khz / 1000);
    printf("GRID_DIM=%d\n", grid);
    printf("BLOCK_DIM=%d\n", block);
    printf("BYTES=%llu\n", (unsigned long long)bytes);
    printf("N_FLOAT4=%llu\n", (unsigned long long)n_float4);
    printf("MIX_MS=%.6f\n", ms_mix);
    printf("PEAK_MS=%.6f\n", ms_peak);
    printf("MIX_CYCLES=%llu\n", (unsigned long long)mix_cycles);
    printf("PEAK_CYCLES=%llu\n", (unsigned long long)peak_cycles);
    printf("MIX_GFLOPS=%.6f\n", mix_gflops);
    printf("PEAK_GFLOPS=%.6f\n", peak_gflops);
    printf("TARGET_VALUE=%.6f\n", pct);

    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    CHECK_CUDA(cudaEventDestroy(e2));
    CHECK_CUDA(cudaEventDestroy(e3));
    CHECK_CUDA(cudaFree(d_smids));
    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_cycles));

    return 0;
}