/*
 * probe_l2_size.cu
 * Identifies L2 cache capacity by scanning the latency-vs-working-set curve.
 *
 * The working set is doubled from 64 KB up to 128 MB.  When the working set
 * exceeds the L2 cache, latency jumps sharply (DRAM latency >> L2 latency).
 * The last size before the jump is the L2 capacity.
 *
 * Output format:  L2_SIZE_KB=<n>
 */
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

void build_chain(int *h_arr, int n) {
    int *perm = new int[n];
    for (int i = 0; i < n; ++i) perm[i] = i;
    for (int i = n - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    for (int i = 0; i < n - 1; ++i) h_arr[perm[i]] = perm[i + 1];
    h_arr[perm[n - 1]] = perm[0];
    delete[] perm;
}

__global__ void pointer_chase(const int * __restrict__ arr, long long iters, long long *out) {
    long long idx = 0;
    long long t0 = clock64();
    for (long long i = 0; i < iters; ++i) idx = arr[idx];
    long long t1 = clock64();
    out[0] = t1 - t0;
    out[1] = idx;
}

float measure_latency(int size_bytes) {
    int n = size_bytes / (int)sizeof(int);
    long long iters = 200000LL;
    if (iters < n * 4LL) iters = (long long)n * 4;
    if (iters > 20000000LL) iters = 20000000LL;

    int *h = new int[n];
    build_chain(h, n);
    int *d; cudaMalloc(&d, size_bytes);
    cudaMemcpy(d, h, size_bytes, cudaMemcpyHostToDevice);
    delete[] h;

    long long *d_out; cudaMalloc(&d_out, 2 * sizeof(long long));

    // warm-up
    pointer_chase<<<1, 1>>>(d, iters / 4, d_out);
    cudaDeviceSynchronize();

    pointer_chase<<<1, 1>>>(d, iters, d_out);
    cudaDeviceSynchronize();
    long long h_out[2];
    cudaMemcpy(h_out, d_out, 2 * sizeof(long long), cudaMemcpyDeviceToHost);
    cudaFree(d); cudaFree(d_out);
    return (float)h_out[0] / (float)iters;
}

int main() {
    srand(42);

    // Scan from 64 KB to 128 MB (doubling each step)
    const int MIN_KB  = 64;
    const int MAX_KB  = 128 * 1024;

    int prev_kb  = MIN_KB;
    float prev_lat = measure_latency(prev_kb * 1024);

    int l2_kb = -1;  // -1 means cliff not found yet
    const float JUMP_FACTOR = 1.5f;

    printf("# size_kb, latency_cycles\n");
    printf("# %d, %.1f\n", prev_kb, prev_lat);

    // Skip the first cliff (L1→L2 boundary) — we want the L2→DRAM cliff.
    // Track all latency values, then find the LAST cliff.
    bool first_cliff_passed = false;
    float stable_l2_lat = prev_lat;  // latency once we're in L2 region

    for (int kb = MIN_KB * 2; kb <= MAX_KB; kb *= 2) {
        float lat = measure_latency(kb * 1024);
        printf("# %d, %.1f\n", kb, lat);

        if (!first_cliff_passed && lat > prev_lat * JUMP_FACTOR) {
            // This is the L1→L2 cliff; record the "inside L2" latency
            first_cliff_passed = true;
            stable_l2_lat = lat;
            prev_kb  = kb;
            prev_lat = lat;
            continue;
        }

        if (first_cliff_passed) {
            // After the first cliff, detect the second cliff (L2→DRAM)
            if (lat > stable_l2_lat * JUMP_FACTOR) {
                l2_kb = prev_kb;  // prev_kb is the last size that fit in L2
            }
            // Keep updating stable_l2_lat as a running average inside L2
            if (lat < stable_l2_lat * 1.2f)
                stable_l2_lat = (stable_l2_lat + lat) * 0.5f;
        }

        prev_kb  = kb;
        prev_lat = lat;
    }

    // If no second cliff found, L2 is larger than our scan range
    if (l2_kb < 0) {
        l2_kb = prev_kb;  // lower bound: at least this large
        printf("# No L2->DRAM cliff detected in scan range; L2 >= %d KB\n", l2_kb);
    }
    printf("L2_SIZE_KB=%d\n", l2_kb);
    return 0;
}
