#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "# CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

__global__ void warmup_kernel(volatile float *out) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    float x = (float)(idx + 1) * 1.000001f;
    #pragma unroll 1
    for (int i = 0; i < 1024; ++i) {
        x = x * 1.00000011921f + 0.99999988079f;
        x = x * 0.99999994040f + 1.00000005960f;
    }
    if (idx == 0) out[0] = x;
}

__global__ void smid_probe_kernel(unsigned *smids, unsigned long long *ticks) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    unsigned long long t0 = clock64();
    unsigned long long t1 = clock64();
    smids[tid] = smid;
    ticks[tid] = (t1 - t0);
}

__global__ void fma_throughput_kernel(volatile float *out, unsigned long long *cycles_out, int iters) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;

    float a0 = 1.0f + 0.000001f * tid;
    float a1 = 2.0f + 0.000002f * tid;
    float a2 = 3.0f + 0.000003f * tid;
    float a3 = 4.0f + 0.000004f * tid;
    float a4 = 5.0f + 0.000005f * tid;
    float a5 = 6.0f + 0.000006f * tid;
    float a6 = 7.0f + 0.000007f * tid;
    float a7 = 8.0f + 0.000008f * tid;
    float a8 = 9.0f + 0.000009f * tid;
    float a9 = 10.0f + 0.000010f * tid;
    float a10 = 11.0f + 0.000011f * tid;
    float a11 = 12.0f + 0.000012f * tid;
    float a12 = 13.0f + 0.000013f * tid;
    float a13 = 14.0f + 0.000014f * tid;
    float a14 = 15.0f + 0.000015f * tid;
    float a15 = 16.0f + 0.000016f * tid;

    const float b0 = 1.000001f, b1 = 1.000003f, b2 = 0.999997f, b3 = 1.000013f;
    const float b4 = 0.999983f, b5 = 1.000021f, b6 = 0.999979f, b7 = 1.000033f;
    const float c0 = 0.999999f, c1 = 1.000007f, c2 = 1.000019f, c3 = 0.999989f;
    const float c4 = 1.000027f, c5 = 0.999971f, c6 = 1.000039f, c7 = 0.999961f;

    unsigned long long start = clock64();

    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a0  = fmaf(a0,  b0, c0);
        a1  = fmaf(a1,  b1, c1);
        a2  = fmaf(a2,  b2, c2);
        a3  = fmaf(a3,  b3, c3);
        a4  = fmaf(a4,  b4, c4);
        a5  = fmaf(a5,  b5, c5);
        a6  = fmaf(a6,  b6, c6);
        a7  = fmaf(a7,  b7, c7);
        a8  = fmaf(a8,  b0, c1);
        a9  = fmaf(a9,  b1, c2);
        a10 = fmaf(a10, b2, c3);
        a11 = fmaf(a11, b3, c4);
        a12 = fmaf(a12, b4, c5);
        a13 = fmaf(a13, b5, c6);
        a14 = fmaf(a14, b6, c7);
        a15 = fmaf(a15, b7, c0);

        a0  = fmaf(a0,  b1, c2);
        a1  = fmaf(a1,  b2, c3);
        a2  = fmaf(a2,  b3, c4);
        a3  = fmaf(a3,  b4, c5);
        a4  = fmaf(a4,  b5, c6);
        a5  = fmaf(a5,  b6, c7);
        a6  = fmaf(a6,  b7, c0);
        a7  = fmaf(a7,  b0, c1);
        a8  = fmaf(a8,  b2, c4);
        a9  = fmaf(a9,  b3, c5);
        a10 = fmaf(a10, b4, c6);
        a11 = fmaf(a11, b5, c7);
        a12 = fmaf(a12, b6, c0);
        a13 = fmaf(a13, b7, c1);
        a14 = fmaf(a14, b0, c2);
        a15 = fmaf(a15, b1, c3);

        a0  = fmaf(a0,  b2, c4);
        a1  = fmaf(a1,  b3, c5);
        a2  = fmaf(a2,  b4, c6);
        a3  = fmaf(a3,  b5, c7);
        a4  = fmaf(a4,  b6, c0);
        a5  = fmaf(a5,  b7, c1);
        a6  = fmaf(a6,  b0, c2);
        a7  = fmaf(a7,  b1, c3);
        a8  = fmaf(a8,  b3, c6);
        a9  = fmaf(a9,  b4, c7);
        a10 = fmaf(a10, b5, c0);
        a11 = fmaf(a11, b6, c1);
        a12 = fmaf(a12, b7, c2);
        a13 = fmaf(a13, b0, c3);
        a14 = fmaf(a14, b1, c4);
        a15 = fmaf(a15, b2, c5);

        a0  = fmaf(a0,  b3, c6);
        a1  = fmaf(a1,  b4, c7);
        a2  = fmaf(a2,  b5, c0);
        a3  = fmaf(a3,  b6, c1);
        a4  = fmaf(a4,  b7, c2);
        a5  = fmaf(a5,  b0, c3);
        a6  = fmaf(a6,  b1, c4);
        a7  = fmaf(a7,  b2, c5);
        a8  = fmaf(a8,  b4, c0);
        a9  = fmaf(a9,  b5, c1);
        a10 = fmaf(a10, b6, c2);
        a11 = fmaf(a11, b7, c3);
        a12 = fmaf(a12, b0, c4);
        a13 = fmaf(a13, b1, c5);
        a14 = fmaf(a14, b2, c6);
        a15 = fmaf(a15, b3, c7);
    }

    unsigned long long stop = clock64();

    float sum = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 +
                a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15;
    out[tid] = sum;
    cycles_out[tid] = stop - start;
}

static int estimate_sm_count() {
    int current_device = 0;
    CHECK_CUDA(cudaGetDevice(&current_device));

    int mp = 0;
    if (cudaDeviceGetAttribute(&mp, cudaDevAttrMultiProcessorCount, current_device) == cudaSuccess && mp > 0) {
        return mp;
    }

    const int blocks = 4096;
    const int threads = 256;
    const size_t n = (size_t)blocks * (size_t)threads;

    unsigned *d_smids = nullptr;
    unsigned long long *d_ticks = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&d_smids, n * sizeof(unsigned)));
    CHECK_CUDA(cudaMalloc((void**)&d_ticks, n * sizeof(unsigned long long)));

    smid_probe_kernel<<<blocks, threads>>>(d_smids, d_ticks);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<unsigned> h_smids(n);
    CHECK_CUDA(cudaMemcpy(h_smids.data(), d_smids, n * sizeof(unsigned), cudaMemcpyDeviceToHost));

    std::vector<unsigned char> seen(65536, 0);
    int count = 0;
    unsigned max_smid = 0;
    for (size_t i = 0; i < h_smids.size(); ++i) {
        unsigned s = h_smids[i];
        if (s < seen.size()) {
            if (!seen[s]) {
                seen[s] = 1;
                ++count;
                if (s > max_smid) max_smid = s;
            }
        }
    }

    CHECK_CUDA(cudaFree(d_smids));
    CHECK_CUDA(cudaFree(d_ticks));

    if (count > 0) return count;
    return (int)(max_smid + 1);
}

static int cores_per_sm_from_cc(int major, int minor) {
    if (major == 2) return (minor == 1) ? 48 : 32;
    if (major == 3) return 192;
    if (major == 5) return 128;
    if (major == 6) return (minor == 0) ? 64 : 128;
    if (major == 7) return 64;
    if (major == 8) return (minor == 6) ? 128 : 64;
    if (major == 9) return 128;
    return 128;
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));

    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));

    int sm_count = estimate_sm_count();
    if (sm_count <= 0) {
        fprintf(stderr, "# failed to estimate SM count\n");
        return 1;
    }

    const int threads = 256;
    const int blocks_per_sm = 32;
    const int blocks = sm_count * blocks_per_sm;
    const int total_threads = blocks * threads;
    const int iters = 32768;

    float *d_out = nullptr;
    unsigned long long *d_cycles = nullptr;
    CHECK_CUDA(cudaMalloc((void**)&d_out, (size_t)total_threads * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void**)&d_cycles, (size_t)total_threads * sizeof(unsigned long long)));

    warmup_kernel<<<blocks, threads>>>((volatile float*)d_out);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    fma_throughput_kernel<<<blocks, threads>>>((volatile float*)d_out, d_cycles, 2048);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    CHECK_CUDA(cudaEventRecord(ev_start));
    fma_throughput_kernel<<<blocks, threads>>>((volatile float*)d_out, d_cycles, iters);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(ev_stop));
    CHECK_CUDA(cudaEventSynchronize(ev_stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));

    std::vector<unsigned long long> h_cycles((size_t)total_threads);
    CHECK_CUDA(cudaMemcpy(h_cycles.data(), d_cycles, (size_t)total_threads * sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    unsigned long long max_cycles = 0;
    double sum_cycles = 0.0;
    size_t nonzero = 0;
    for (int i = 0; i < total_threads; ++i) {
        unsigned long long c = h_cycles[(size_t)i];
        if (c > max_cycles) max_cycles = c;
        if (c > 0) {
            sum_cycles += (double)c;
            ++nonzero;
        }
    }

    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_stop));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_cycles));

    const double fma_per_iter_per_thread = 64.0;
    const double total_fma = (double)total_threads * (double)iters * fma_per_iter_per_thread;
    const double total_fp32_ops = total_fma * 2.0;
    const double sustained_gflops = (ms > 0.0f) ? (total_fp32_ops / (double(ms) * 1.0e6)) : 0.0;

    const int cores_per_sm = cores_per_sm_from_cc(prop.major, prop.minor);
    const double clock_mhz = (double)prop.clockRate / 1000.0;
    const double peak_gflops = 2.0 * (double)sm_count * (double)cores_per_sm * clock_mhz / 1000.0;
    double pct = (peak_gflops > 0.0) ? (100.0 * sustained_gflops / peak_gflops) : 0.0;
    if (pct < 0.0) pct = 0.0;

    const double avg_cycles = nonzero ? (sum_cycles / (double)nonzero) : 0.0;
    const double active_warps_per_sm = (double)blocks_per_sm * (double)(threads / 32);
    const double warp_fma_per_cycle_avg = (avg_cycles > 0.0) ? ((double)iters * fma_per_iter_per_thread / avg_cycles) : 0.0;
    const double fp32_ops_per_cycle_per_sm_avg = warp_fma_per_cycle_avg * active_warps_per_sm * 2.0;

    printf("SM_COUNT=%d\n", sm_count);
    printf("CLOCK_MHZ=%.3f\n", clock_mhz);
    printf("BLOCKS=%d\n", blocks);
    printf("THREADS_PER_BLOCK=%d\n", threads);
    printf("TOTAL_THREADS=%d\n", total_threads);
    printf("ITERS=%d\n", iters);
    printf("ELAPSED_MS=%.6f\n", ms);
    printf("MAX_CYCLES=%llu\n", (unsigned long long)max_cycles);
    printf("AVG_CYCLES=%.3f\n", avg_cycles);
    printf("ACTIVE_WARPS_PER_SM=%.3f\n", active_warps_per_sm);
    printf("MEASURED_GFLOPS=%.3f\n", sustained_gflops);
    printf("PEAK_GFLOPS_EST=%.3f\n", peak_gflops);
    printf("FP32_OPS_PER_CYCLE_PER_SM_AVG=%.6f\n", fp32_ops_per_cycle_per_sm_avg);
    printf("TARGET_VALUE=%.6f\n", pct);

    return 0;
}