#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::printf("# CUDA error: %s\n", cudaGetErrorString(err__)); \
        return 1; \
    } \
} while (0)

__global__ void warmup_kernel() {
    unsigned long long t0 = clock64();
    unsigned long long acc = 0;
    #pragma unroll 64
    for (int i = 0; i < 1024; ++i) {
        acc += clock64() - t0 + (unsigned long long)i;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0 && acc == 0xdeadbeefULL) {
        asm volatile("" ::: "memory");
    }
}

__global__ void smid_probe_kernel(unsigned int *seen, unsigned int max_blocks_per_wave) {
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));

    if (threadIdx.x == 0) {
        seen[smid] = 1;
    }

    unsigned long long start = clock64();
    unsigned long long now;
    const unsigned long long hold_cycles = 200000ULL;
    do {
        now = clock64();
    } while (now - start < hold_cycles);

    if (threadIdx.x == 0 && blockIdx.x < max_blocks_per_wave) {
        asm volatile("" ::: "memory");
    }
}

int main() {
    CUDA_CHECK(cudaSetDevice(0));

    int device = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    const int max_sms_to_track = (prop.multiProcessorCount > 4096) ? prop.multiProcessorCount : 4096;

    unsigned int *d_seen = nullptr;
    CUDA_CHECK(cudaMalloc(&d_seen, max_sms_to_track * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_seen, 0, max_sms_to_track * sizeof(unsigned int)));

    warmup_kernel<<<64, 256>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    const int blocks = 65536;
    const int threads = 256;

    CUDA_CHECK(cudaEventRecord(ev_start));
    smid_probe_kernel<<<blocks, threads>>>(d_seen, 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    std::vector<unsigned int> h_seen(max_sms_to_track, 0);
    CUDA_CHECK(cudaMemcpy(h_seen.data(), d_seen, max_sms_to_track * sizeof(unsigned int), cudaMemcpyDeviceToHost));

    int sm_count = 0;
    for (int i = 0; i < max_sms_to_track; ++i) {
        if (h_seen[i]) ++sm_count;
    }

    std::printf("TARGET_VALUE=%d\n", sm_count);

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_seen));
    return 0;
}