#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void add_vectors(double* a, const double* b, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        a[i] += b[i];
}

#ifndef BENCHMARK
int main() {
    try {
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        int n;
        if (!(std::cin >> n) || n < 0 || n >= (1 << 25)) throw std::runtime_error("invalid vector length");
        std::vector<double> a(n), b(n);
        for (auto& x : a) if (!(std::cin >> x)) throw std::runtime_error("invalid first vector");
        for (auto& x : b) if (!(std::cin >> x)) throw std::runtime_error("invalid second vector");
        if (n) {
            double *da, *db;
            const size_t bytes = a.size() * sizeof(double);
            check(cudaMalloc(&da, bytes));
            check(cudaMalloc(&db, bytes));
            check(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
            check(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
            add_vectors<<<256, 256>>>(da, db, n);
            check(cudaGetLastError());
            check(cudaMemcpy(a.data(), da, bytes, cudaMemcpyDeviceToHost));
            check(cudaFree(db));
            check(cudaFree(da));
        }
        std::cout << std::scientific << std::setprecision(16);
        for (int i = 0; i < n; ++i) std::cout << (i ? " " : "") << a[i];
        std::cout << '\n';
        if (!std::cout) throw std::runtime_error("cannot write result");
    } catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << '\n'; }
    return 0;
}
#endif
