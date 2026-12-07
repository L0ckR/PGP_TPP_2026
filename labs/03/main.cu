#include <cuda_runtime.h>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

using U64 = unsigned long long;
struct ClassSamples {
    int r, g, b, count;
    U64 denominator;
};
__constant__ ClassSamples classes[32];

// The distance to the exact sample mean is numerator / count².
__host__ __device__ static inline U64 numerator(uchar4 p, const ClassSamples& c) {
    const long long dr = p.x * c.count - c.r;
    const long long dg = p.y * c.count - c.g;
    const long long db = p.z * c.count - c.b;
    return dr * dr + dg * dg + db * db;
}

__device__ static bool nearer(U64 num, U64 den, U64 best_num, U64 best_den) {
    const U64 left_high = __umul64hi(num, best_den);
    const U64 right_high = __umul64hi(best_num, den);
    if (left_high != right_high) return left_high < right_high;
    return num * best_den < best_num * den;
}

__global__ void classify(uchar4* pixels, int n, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uchar4 p = pixels[i];
        U64 best_num = numerator(p, classes[0]);
        U64 best_den = classes[0].denominator;
        int best = 0;
        for (int j = 1; j < count; ++j) {
            const U64 num = numerator(p, classes[j]);
            const U64 den = classes[j].denominator;
            if (nearer(num, den, best_num, best_den)) {
                best_num = num;
                best_den = den;
                best = j;
            }
        }
        p.w = static_cast<unsigned char>(best);
        pixels[i] = p;
    }
}

#ifndef BENCHMARK
int main() {
    try {
        std::string source, destination;
        if (!std::getline(std::cin, source) || !std::getline(std::cin, destination))
            throw std::runtime_error("missing image path");
        if (!source.empty() && source.back() == '\r') source.pop_back();
        if (!destination.empty() && destination.back() == '\r') destination.pop_back();
        int nc;
        if (!(std::cin >> nc) || nc < 1 || nc > 32)
            throw std::runtime_error("invalid class count");
        int32_t w, h;
        std::ifstream in(source, std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(&w), 4) || !in.read(reinterpret_cast<char*>(&h), 4))
            throw std::runtime_error("cannot read image header");
        if (w <= 0 || h <= 0 || int64_t(w) * h > 400000000) throw std::runtime_error("invalid image dimensions");
        std::vector<uchar4> data(size_t(w) * h);
        const size_t bytes = data.size() * sizeof(uchar4);
        if (!in.read(reinterpret_cast<char*>(data.data()), bytes)) throw std::runtime_error("truncated image");
        in.close();
        std::vector<ClassSamples> samples(nc);
        for (auto& c : samples) {
            if (!(std::cin >> c.count) || c.count < 1 || c.count > (1 << 19))
                throw std::runtime_error("invalid sample size");
            c.denominator = U64(c.count) * c.count;
            for (int i = 0; i < c.count; ++i) {
                int x, y;
                if (!(std::cin >> x >> y) || x < 0 || x >= w || y < 0 || y >= h)
                    throw std::runtime_error("invalid sample coordinate");
                const uchar4 p = data[y * w + x];
                c.r += p.x;
                c.g += p.y;
                c.b += p.z;
            }
        }
        check(cudaMemcpyToSymbol(classes, samples.data(), samples.size() * sizeof(ClassSamples)));
        uchar4* pixels;
        check(cudaMalloc(&pixels, bytes));
        check(cudaMemcpy(pixels, data.data(), bytes, cudaMemcpyHostToDevice));
        classify<<<256, 256>>>(pixels, int(data.size()), nc);
        check(cudaGetLastError());
        check(cudaMemcpy(data.data(), pixels, bytes, cudaMemcpyDeviceToHost));
        check(cudaFree(pixels));
        std::ofstream out(destination, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&w), 4);
        out.write(reinterpret_cast<const char*>(&h), 4);
        out.write(reinterpret_cast<const char*>(data.data()), bytes);
        out.close();
        if (!out) throw std::runtime_error("cannot write result image");
    } catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << '\n'; }
    return 0;
}
#endif
