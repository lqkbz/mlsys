/*
 * probe_latency.cu
 * Measures L1 cache and L2 cache access latency using pointer-chasing.
 *
 * Pointer chasing forces sequential dependent loads: the address of the next
 * load depends on the result of the current load, defeating hardware
 * prefetchers and ensuring each access goes to the target cache level.
 *
 * Sizes used:
 *   L1 probe : 32 KB  (fits in L1 per SM on most architectures)
 *   L2 probe : 4 MB   (exceeds L1 but fits in L2 on most GPUs)
 *
 * Output format:
 *   L1_LATENCY_CYCLES=<n>
 *   L2_LATENCY_CYCLES=<n>
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

// Build a random pointer-chase chain over `n_elements` integers.
// Each element stores the index of the next element to visit.
void build_chain(int *h_arr, int n) {
    // Fisher-Yates shuffle to create a random permutation, then link as chain
    int *perm = new int[n];
    for (int i = 0; i < n; ++i) perm[i] = i;
    for (int i = n - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    // Build circular chain: perm[0] → perm[1] → ... → perm[n-1] → perm[0]
    for (int i = 0; i < n - 1; ++i) h_arr[perm[i]] = perm[i + 1];
    h_arr[perm[n - 1]] = perm[0];
    delete[] perm;
}

// Single-thread pointer-chase kernel.
// `iters` must be >> n_elements to amortize launch overhead.
// Returns total elapsed clock64 cycles in out[0], result in out[1].
__global__ void pointer_chase(const int * __restrict__ arr, long long iters,
                               long long *out) {
    long long idx = 0;
    long long t0 = clock64();
    for (long long i = 0; i < iters; ++i) {
        idx = arr[idx];  // dependent load
    }
    long long t1 = clock64();
    out[0] = t1 - t0;
    out[1] = idx;  // prevent DCE
}

float measure_latency(int size_bytes, int iters_per_elem) {
    const int ELEM_SIZE = sizeof(int);
    int n = size_bytes / ELEM_SIZE;
    long long iters = (long long)n * iters_per_elem;

    int *h_arr = new int[n];
    build_chain(h_arr, n);

    int *d_arr;
    cudaMalloc(&d_arr, size_bytes);
    cudaMemcpy(d_arr, h_arr, size_bytes, cudaMemcpyHostToDevice);
    delete[] h_arr;

    long long *d_out;
    cudaMalloc(&d_out, 2 * sizeof(long long));

    // Warm-up
    pointer_chase<<<1, 1>>>(d_arr, iters / 10, d_out);
    cudaDeviceSynchronize();

    // Measured run (average of 3)
    const int RUNS = 3;
    double total_cycles = 0.0;
    for (int r = 0; r < RUNS; ++r) {
        pointer_chase<<<1, 1>>>(d_arr, iters, d_out);
        cudaDeviceSynchronize();
        long long h_out[2];
        cudaMemcpy(h_out, d_out, 2 * sizeof(long long), cudaMemcpyDeviceToHost);
        total_cycles += (double)h_out[0];
    }

    cudaFree(d_arr);
    cudaFree(d_out);

    double avg_cycles = total_cycles / RUNS;
    return (float)(avg_cycles / iters);  // cycles per access
}

int main() {
    srand(42);

    // L1: 32 KB, many iterations so timing is stable
    float l1_lat = measure_latency(32 * 1024, 512);

    // L2: 4 MB (well above L1, well below typical L2 of 20–80 MB)
    float l2_lat = measure_latency(4 * 1024 * 1024, 64);

    printf("L1_LATENCY_CYCLES=%.1f\n", l1_lat);
    printf("L2_LATENCY_CYCLES=%.1f\n", l2_lat);
    return 0;
}
