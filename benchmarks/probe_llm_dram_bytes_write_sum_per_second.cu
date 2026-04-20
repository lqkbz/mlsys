#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <algorithm>

#define CHECK_CUDA(call) do {                                         \
    cudaError_t _e = (call);                                          \
    if (_e != cudaSuccess) {                                          \
        fprintf(stderr, "# CUDA error %s:%d: %s\n",                   \
                __FILE__, __LINE__, cudaGetErrorString(_e));          \
        std::exit(1);                                                 \
    }                                                                 \
} while (0)

static __device__ __forceinline__ void store_float4_volatile(float4* ptr, const float4& v) {
    volatile float* p = reinterpret_cast<volatile float*>(ptr);
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
    p[3] = v.w;
}

static __global__ void warmup_kernel(float *buf, size_t n_float4) {
    size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * (size_t)blockDim.x;
    float4 *p = reinterpret_cast<float4*>(buf);
    for (size_t i = tid; i < n_float4; i += stride) {
        float4 v;
        v.x = (float)i;
        v.y = (float)(i + 1);
        v.z = (float)(i + 2);
        v.w = (float)(i + 3);
        store_float4_volatile(&p[i], v);
    }
}

static __global__ void dram_write_bw_kernel(float *buf, size_t n_float4, unsigned long long *cycle_out) {
    size_t gtid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * (size_t)blockDim.x;

    float4 v0, v1, v2, v3;
    float seed = (float)(gtid + 1);
    v0.x = seed;        v0.y = seed + 1.0f;   v0.z = seed + 2.0f;   v0.w = seed + 3.0f;
    v1.x = seed + 4.0f; v1.y = seed + 5.0f;   v1.z = seed + 6.0f;   v1.w = seed + 7.0f;
    v2.x = seed + 8.0f; v2.y = seed + 9.0f;   v2.z = seed + 10.0f;  v2.w = seed + 11.0f;
    v3.x = seed + 12.0f;v3.y = seed + 13.0f;  v3.z = seed + 14.0f;  v3.w = seed + 15.0f;

    float4 *p = reinterpret_cast<float4*>(buf);

    __shared__ unsigned long long s_start;
    __shared__ unsigned long long s_stop;

    __syncthreads();
    if (threadIdx.x == 0) s_start = clock64();
    __syncthreads();

    for (size_t base = gtid * 4; base + 3 < n_float4; base += stride * 4) {
        v0.x = fmaf(v0.x, 1.00000012f, 0.000001f);
        v1.y = fmaf(v1.y, 1.00000012f, 0.000001f);
        v2.z = fmaf(v2.z, 1.00000012f, 0.000001f);
        v3.w = fmaf(v3.w, 1.00000012f, 0.000001f);

        store_float4_volatile(&p[base + 0], v0);
        store_float4_volatile(&p[base + 1], v1);
        store_float4_volatile(&p[base + 2], v2);
        store_float4_volatile(&p[base + 3], v3);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        s_stop = clock64();
        if (blockIdx.x == 0) cycle_out[0] = s_stop - s_start;
    }
}

static __global__ void smid_probe_kernel(unsigned int *smids, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        unsigned int smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        smids[tid] = smid;
    }
}

int main() {
    int device = 0;
    CHECK_CUDA(cudaSetDevice(device));

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));

    int sm_count = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));

    const size_t bytes = size_t(512) << 20;
    const size_t n_float4 = bytes / sizeof(float4);

    float *d_buf = nullptr;
    unsigned long long *d_cycles = nullptr;
    unsigned int *d_smids = nullptr;

    CHECK_CUDA(cudaMalloc(&d_buf, bytes));
    CHECK_CUDA(cudaMalloc(&d_cycles, sizeof(unsigned long long)));

    const int probe_threads = 256;
    const int probe_blocks = std::min(sm_count * 8, 65535);
    const int probe_n = probe_threads * probe_blocks;
    CHECK_CUDA(cudaMalloc(&d_smids, sizeof(unsigned int) * (size_t)probe_n));

    int blocks_per_sm = 0;
    int threads = 256;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, dram_write_bw_kernel, threads, 0));
    int blocks = std::max(blocks_per_sm * sm_count, sm_count);
    blocks = std::min(blocks, 65535);

    warmup_kernel<<<blocks, threads>>>(d_buf, n_float4);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    dram_write_bw_kernel<<<blocks, threads>>>(d_buf, n_float4, d_cycles);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    CHECK_CUDA(cudaEventRecord(ev_start));
    dram_write_bw_kernel<<<blocks, threads>>>(d_buf, n_float4, d_cycles);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(ev_stop));
    CHECK_CUDA(cudaEventSynchronize(ev_stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));

    unsigned long long cycles = 0;
    CHECK_CUDA(cudaMemcpy(&cycles, d_cycles, sizeof(unsigned long long), cudaMemcpyDeviceToHost));

    smid_probe_kernel<<<probe_blocks, probe_threads>>>(d_smids, probe_n);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    unsigned int *h_smids = (unsigned int*)std::malloc(sizeof(unsigned int) * (size_t)probe_n);
    if (!h_smids) {
        fprintf(stderr, "# host allocation failed\n");
        CHECK_CUDA(cudaFree(d_smids));
        CHECK_CUDA(cudaEventDestroy(ev_start));
        CHECK_CUDA(cudaEventDestroy(ev_stop));
        CHECK_CUDA(cudaFree(d_cycles));
        CHECK_CUDA(cudaFree(d_buf));
        return 1;
    }
    CHECK_CUDA(cudaMemcpy(h_smids, d_smids, sizeof(unsigned int) * (size_t)probe_n, cudaMemcpyDeviceToHost));

    int observed_sms = 0;
    {
        bool *seen = (bool*)std::calloc((size_t)std::max(sm_count, 1), sizeof(bool));
        if (seen) {
            for (int i = 0; i < probe_n; ++i) {
                unsigned int s = h_smids[i];
                if ((int)s >= 0 && (int)s < sm_count && !seen[s]) {
                    seen[s] = true;
                    ++observed_sms;
                }
            }
            std::free(seen);
        }
    }

    const double seconds = ms * 1.0e-3;
    const double bw = (seconds > 0.0) ? ((double)bytes / seconds) : 0.0;
    const double clock_mhz = (ms > 0.0) ? ((double)cycles / (ms * 1000.0)) : 0.0;

    printf("SM_COUNT=%d\n", sm_count);
    printf("SM_COUNT_OBSERVED=%d\n", observed_sms);
    printf("CLOCK_MHZ=%.3f\n", clock_mhz);
    printf("BYTES=%llu\n", (unsigned long long)bytes);
    printf("FLOAT4_COUNT=%llu\n", (unsigned long long)n_float4);
    printf("THREADS=%d\n", threads);
    printf("BLOCKS=%d\n", blocks);
    printf("WALL_TIME_MS=%.6f\n", ms);
    printf("KERNEL_CYCLES=%llu\n", cycles);
    printf("TARGET_VALUE=%.10g\n", bw);

    std::free(h_smids);
    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_stop));
    CHECK_CUDA(cudaFree(d_smids));
    CHECK_CUDA(cudaFree(d_cycles));
    CHECK_CUDA(cudaFree(d_buf));
    return 0;
}