#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int tile = 1024;
static_assert(sizeof(int) == 4, "32-bit int is required");

#ifndef CPU_ONLY
#include <cuda_runtime.h>

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__device__ static void exchange(int* values, int first, int distance, bool ascending) {
    int a = values[first], b = values[first + distance];
    if (ascending ? a > b : a < b) {
        values[first] = b;
        values[first + distance] = a;
    }
}

__global__ void sort_tiles(int* data, int count) {
    __shared__ int values[tile];
    for (int t = blockIdx.x; t < count; t += gridDim.x) {
        int* base = data + t * tile;
        for (int i = threadIdx.x; i < tile; i += blockDim.x) values[i] = base[i];
        __syncthreads();
        for (int width = 2; width <= tile; width *= 2) {
            for (int distance = width / 2; distance; distance /= 2) {
                for (int pair = threadIdx.x; pair < tile / 2; pair += blockDim.x) {
                    int first = 2 * pair - (pair & (distance - 1));
                    exchange(values, first, distance, (first & width) == 0);
                }
                __syncthreads();
            }
        }
        for (int i = threadIdx.x; i < tile; i += blockDim.x) base[i] = values[i];
        __syncthreads();
    }
}

__global__ void merge_neighbors(int* data, int count, int parity, int* changed) {
    __shared__ int values[2 * tile];
    __shared__ bool disorder;
    for (int t = 2 * blockIdx.x + parity; t + 1 < count; t += 2 * gridDim.x) {
        int* base = data + t * tile;
        if (threadIdx.x == 0) disorder = base[tile - 1] > base[tile];
        __syncthreads();
        if (disorder) {
            if (threadIdx.x == 0) atomicExch(changed, 1);
            // Ascending left run + descending right run is bitonic.
            for (int i = threadIdx.x; i < tile; i += blockDim.x) {
                values[i] = base[i];
                values[2 * tile - 1 - i] = base[tile + i];
            }
            __syncthreads();
            for (int distance = tile; distance; distance /= 2) {
                for (int pair = threadIdx.x; pair < tile; pair += blockDim.x) {
                    int first = 2 * pair - (pair & (distance - 1));
                    exchange(values, first, distance, true);
                }
                __syncthreads();
            }
            for (int i = threadIdx.x; i < 2 * tile; i += blockDim.x) base[i] = values[i];
        }
        __syncthreads();
    }
}

static double sort_numbers(std::vector<int>& data, int blocks, int threads) {
    int count = int(data.size()) / tile;
    if (!count) return 0;
    int *device, *changed;
    size_t bytes = data.size() * sizeof(int);
    check(cudaMalloc(&device, bytes));
    check(cudaMalloc(&changed, sizeof(int)));
    check(cudaMemcpy(device, data.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t start, finish;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&finish));
    check(cudaEventRecord(start));
    sort_tiles<<<blocks, threads>>>(device, count);
    check(cudaGetLastError());
    for (int phase = 0; count > 1 && phase < count; phase += 2) {
        check(cudaMemset(changed, 0, sizeof(int)));
        merge_neighbors<<<blocks, threads>>>(device, count, 0, changed);
        if (phase + 1 < count) merge_neighbors<<<blocks, threads>>>(device, count, 1, changed);
        int any = 0;
        check(cudaGetLastError());
        check(cudaMemcpy(&any, changed, sizeof(int), cudaMemcpyDeviceToHost));
        if (!any) break;
    }
    check(cudaEventRecord(finish));
    check(cudaEventSynchronize(finish));
    float ms;
    check(cudaEventElapsedTime(&ms, start, finish));
    check(cudaMemcpy(data.data(), device, bytes, cudaMemcpyDeviceToHost));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(finish));
    check(cudaFree(changed));
    check(cudaFree(device));
    return ms;
}
#else
// The sequential comparator network is identical to the one run by CUDA threads.
static void stage(int* a, int length, int distance, int width) {
    for (int p = 0; p < length / 2; ++p) {
        int first = 2 * p - (p & (distance - 1));
        int left = a[first], right = a[first + distance];
        if ((first & width) ? left < right : left > right) {
            a[first] = right;
            a[first + distance] = left;
        }
    }
}

static double sort_numbers(std::vector<int>& data, int, int) {
    auto start = std::chrono::steady_clock::now();
    int count = int(data.size()) / tile;
    for (int t = 0; t < count; ++t) {
        int* base = data.data() + t * tile;
        for (int width = 2; width <= tile; width *= 2)
            for (int distance = width / 2; distance; distance /= 2)
                stage(base, tile, distance, width);
    }
    int workspace[2 * tile];
    for (int phase = 0; count > 1 && phase < count; phase += 2) {
        bool changed = false;
        for (int parity = 0; parity < 2 && phase + parity < count; ++parity) {
            for (int t = parity; t + 1 < count; t += 2) {
                int* base = data.data() + t * tile;
                if (base[tile - 1] <= base[tile]) continue;
                changed = true;
                for (int i = 0; i < tile; ++i) {
                    workspace[i] = base[i];
                    workspace[2 * tile - 1 - i] = base[tile + i];
                }
                for (int distance = tile; distance; distance /= 2)
                    stage(workspace, 2 * tile, distance, 2 * tile);
                for (int i = 0; i < 2 * tile; ++i) base[i] = workspace[i];
            }
        }
        if (!changed) break;
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
#endif

int main(int argc, char** argv) {
    try {
        bool timed = argc == 4 && std::string(argv[1]) == "--time";
        if (!timed && argc != 1) throw std::runtime_error("usage: main [--time blocks threads]");
        int blocks = timed ? std::stoi(argv[2]) : 128;
        int threads = timed ? std::stoi(argv[3]) : 256;
        if (blocks < 1 || blocks > 1024 || threads < 1 || threads > 1024)
            throw std::runtime_error("invalid launch configuration");
        int n;
        if (std::fread(&n, sizeof(n), 1, stdin) != 1 || n < 0 || n > 16000000)
            throw std::runtime_error("expected 0 <= n <= 16000000");
        std::vector<int> data(size_t((n + tile - 1) / tile) * tile, INT_MAX);
        if (n && std::fread(data.data(), sizeof(int), n, stdin) != size_t(n))
            throw std::runtime_error("incomplete int32 array");
        double ms = sort_numbers(data, blocks, threads);
        if (timed) std::fprintf(stderr, "%.6f ms\n", ms);
        if (n && std::fwrite(data.data(), sizeof(int), n, stdout) != size_t(n))
            throw std::runtime_error("failed to write result");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
    }
    return 0;
}
