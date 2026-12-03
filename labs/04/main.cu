#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef CPU_ONLY
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/extrema.h>

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct SmallerMagnitude {
    __host__ __device__ bool operator()(double a, double b) const {
        return fabs(a) < fabs(b);
    }
};

__global__ void swap_rows(double* a, int n, int k, int pivot) {
    for (int c = k + blockIdx.x * blockDim.x + threadIdx.x; c < 2 * n;
         c += gridDim.x * blockDim.x) {
        double* column = a + size_t(c) * n;
        double tmp = column[k];
        column[k] = column[pivot];
        column[pivot] = tmp;
    }
}

__global__ void normalize_row(double* a, int n, int k, double divisor) {
    for (int c = k + 1 + blockIdx.x * blockDim.x + threadIdx.x; c < 2 * n;
         c += gridDim.x * blockDim.x) {
        a[size_t(c) * n + k] /= divisor;
    }
}

__global__ void eliminate(double* a, int n, int k) {
    for (int c = k + 1 + blockIdx.y * blockDim.y + threadIdx.y;
         c < 2 * n; c += gridDim.y * blockDim.y) {
        double* column = a + size_t(c) * n;
        const double pivot_value = column[k];
        if (pivot_value == 0.0) continue;
        for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < n;
             r += gridDim.x * blockDim.x) {
            if (r != k) column[r] -= a[size_t(k) * n + r] * pivot_value;
        }
    }
}

static double invert(std::vector<double>& a, int n, int blocks, int threads) {
    double* device;
    size_t bytes = a.size() * sizeof(double);
    check(cudaMalloc(&device, bytes));
    check(cudaMemcpy(device, a.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t start, finish;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&finish));
    check(cudaEventRecord(start));

    // The x coordinate traverses adjacent rows of a column.
    int rows = 1;
    while ((rows * 2) * (rows * 2) <= blocks && blocks % (rows * 2) == 0) rows *= 2;
    dim3 grid(rows, blocks / rows), block(32, threads / 32);
    for (int k = 0; k < n; ++k) {
        auto col = thrust::device_pointer_cast(device + size_t(k) * n);
        auto best = thrust::max_element(col + k, col + n, SmallerMagnitude{});
        int pivot = int(best - col);
        double divisor = *best;
        if (divisor == 0.0) throw std::runtime_error("singular matrix");
        if (pivot != k) swap_rows<<<blocks, threads>>>(device, n, k, pivot);
        normalize_row<<<blocks, threads>>>(device, n, k, divisor);
        eliminate<<<grid, block>>>(device, n, k);
        check(cudaGetLastError());
    }
    check(cudaEventRecord(finish));
    check(cudaEventSynchronize(finish));
    float ms;
    check(cudaEventElapsedTime(&ms, start, finish));
    check(cudaMemcpy(a.data() + size_t(n) * n, device + size_t(n) * n,
                     bytes / 2, cudaMemcpyDeviceToHost));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(finish));
    check(cudaFree(device));
    return ms;
}
#else
static double invert(std::vector<double>& a, int n, int, int) {
    auto start = std::chrono::steady_clock::now();
    for (int k = 0; k < n; ++k) {
        const double* factors = &a[size_t(k) * n];
        int pivot = k;
        for (int r = k + 1; r < n; ++r)
            if (std::abs(factors[pivot]) < std::abs(factors[r])) pivot = r;
        double divisor = factors[pivot];
        if (divisor == 0.0) throw std::runtime_error("singular matrix");
        if (k != pivot) {
            for (int c = k; c < 2 * n; ++c)
                std::swap(a[size_t(c) * n + k], a[size_t(c) * n + pivot]);
        }
        for (int c = k + 1; c < 2 * n; ++c) {
            double* column = &a[size_t(c) * n];
            double v = column[k] /= divisor;
            if (v == 0.0) continue;
            for (int r = 0; r < k; ++r) column[r] -= factors[r] * v;
            for (int r = k + 1; r < n; ++r) column[r] -= factors[r] * v;
        }
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}
#endif

int main(int argc, char** argv) {
    try {
        bool timed = argc == 4 && std::string(argv[1]) == "--time";
        if (!timed && argc != 1) throw std::runtime_error("usage: main [--time blocks threads]");
        int blocks = timed ? std::stoi(argv[2]) : 128;
        int threads = timed ? std::stoi(argv[3]) : 128;
        if (blocks < 1 || blocks > 1024 || threads < 32 || threads > 1024 || threads % 32)
            throw std::runtime_error("invalid launch configuration");
        int n;
        if (std::scanf("%d", &n) != 1 || n < 1 || n > 10000)
            throw std::runtime_error("expected 1 <= n <= 10000");
        std::vector<double> a(size_t(2) * n * n);
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                double& value = a[size_t(c) * n + r];
                if (std::scanf("%lf", &value) != 1 || !std::isfinite(value))
                    throw std::runtime_error("expected finite matrix entries");
            }
            a[size_t(n + r) * n + r] = 1;
        }
        double ms = invert(a, n, blocks, threads);
        if (timed) std::fprintf(stderr, "%.6f ms\n", ms);
        for (int r = 0; r < n; ++r) {
            for (int c = n; c < 2 * n; ++c)
                std::printf(c == 2 * n - 1 ? "%.16e\n" : "%.16e ", a[size_t(c) * n + r]);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
    }
    return 0;
}
