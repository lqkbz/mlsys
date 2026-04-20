/*
 * probe_sm_count.cu
 * Measures the actual number of active SMs by having every thread block
 * record its SM ID via PTX, then counting unique IDs.
 *
 * Output format:  SM_COUNT=<n>
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

// Each block atomically sets a flag for its SM ID.
__global__ void record_smid(unsigned int *sm_flags, int n_flags) {
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    if (smid < (unsigned int)n_flags) {
        atomicOr(&sm_flags[smid], 1u);
    }
}

int main() {
    // Max known SM ID on any current GPU is < 256
    const int MAX_SMS = 256;
    const int BLOCKS  = 4096;   // far more blocks than SMs to ensure coverage
    const int THREADS = 32;

    unsigned int *d_flags = nullptr;
    cudaMalloc(&d_flags, MAX_SMS * sizeof(unsigned int));
    cudaMemset(d_flags, 0, MAX_SMS * sizeof(unsigned int));

    record_smid<<<BLOCKS, THREADS>>>(d_flags, MAX_SMS);
    cudaDeviceSynchronize();

    unsigned int h_flags[MAX_SMS];
    cudaMemcpy(h_flags, d_flags, MAX_SMS * sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaFree(d_flags);

    int count = 0;
    for (int i = 0; i < MAX_SMS; ++i) {
        if (h_flags[i]) ++count;
    }

    printf("SM_COUNT=%d\n", count);
    return 0;
}
