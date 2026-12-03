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

__global__ void downsample(cudaTextureObject_t texture, uchar4* out, int width, int height, int sx, int sy) {
    const unsigned long long area = static_cast<unsigned long long>(sx) * sy;
    for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < height; y += gridDim.y * blockDim.y) {
        for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < width; x += gridDim.x * blockDim.x) {
            unsigned long long r = 0, g = 0, b = 0;
            for (int dy = 0; dy < sy; ++dy) {
                for (int dx = 0; dx < sx; ++dx) {
                    const uchar4 p = tex2D<uchar4>(texture, x * sx + dx + 0.5f, y * sy + dy + 0.5f);
                    r += p.x;
                    g += p.y;
                    b += p.z;
                }
            }
            out[y * width + x] = make_uchar4(r / area, g / area, b / area, 0);
        }
    }
}

// A very small output would leave almost every thread idle. Split a large
// sampling rectangle into independent tiles with at most 1024 texels each.
constexpr int tile_samples = 1024;
__global__ void sum_tiles(cudaTextureObject_t texture, uint3* partial, int out_w, int sx,
                          int sy, int tiles_per_pixel, int count) {
    __shared__ uint3 sums[1024];
    const int lane = threadIdx.y * blockDim.x + threadIdx.x;
    const int lanes = blockDim.x * blockDim.y;
    const int area = sx * sy;
    for (int tile = blockIdx.y * gridDim.x + blockIdx.x; tile < count; tile += gridDim.x * gridDim.y) {
        const int pixel = tile / tiles_per_pixel;
        const int start = (tile % tiles_per_pixel) * tile_samples;
        const int end = min(start + tile_samples, area);
        const int x0 = (pixel % out_w) * sx, y0 = (pixel / out_w) * sy;
        uint3 sum = make_uint3(0, 0, 0);
        for (int i = start + lane; i < end; i += lanes) {
            const uchar4 p = tex2D<uchar4>(texture, x0 + i % sx + 0.5f, y0 + i / sx + 0.5f);
            sum.x += p.x; sum.y += p.y; sum.z += p.z;
        }
        sums[lane] = sum;
        __syncthreads();
        for (int step = lanes / 2; step; step /= 2) {
            if (lane < step) {
                sums[lane].x += sums[lane + step].x;
                sums[lane].y += sums[lane + step].y;
                sums[lane].z += sums[lane + step].z;
            }
            __syncthreads();
        }
        if (lane == 0) partial[tile] = sums[0];
        __syncthreads();
    }
}

__global__ void average_tiles(const uint3* partial, uchar4* out, int width, int height, int tiles, int area) {
    for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < height; y += gridDim.y * blockDim.y) {
        for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < width; x += gridDim.x * blockDim.x) {
            const int pixel = y * width + x;
            unsigned long long r = 0, g = 0, b = 0;
            for (int t = 0; t < tiles; ++t) {
                const uint3 sum = partial[pixel * tiles + t];
                r += sum.x; g += sum.y; b += sum.z;
            }
            out[pixel] = make_uchar4(r / area, g / area, b / area, 0);
        }
    }
}

struct Texture {
    cudaArray_t array;
    cudaTextureObject_t handle;
};

static Texture upload_texture(const uchar4* data, int width, int height) {
    Texture texture{};
    const auto format = cudaCreateChannelDesc<uchar4>();
    check(cudaMallocArray(&texture.array, &format, width, height));
    const size_t row = static_cast<size_t>(width) * sizeof(uchar4);
    check(cudaMemcpy2DToArray(texture.array, 0, 0, data, row, row, height, cudaMemcpyHostToDevice));
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = texture.array;
    cudaTextureDesc descriptor{};
    descriptor.addressMode[0] = descriptor.addressMode[1] = cudaAddressModeClamp;
    descriptor.filterMode = cudaFilterModePoint;
    descriptor.readMode = cudaReadModeElementType;
    check(cudaCreateTextureObject(&texture.handle, &resource, &descriptor, nullptr));
    return texture;
}

#ifndef BENCHMARK
int main() {
    try {
        std::string source, destination;
        if (!std::getline(std::cin, source) || !std::getline(std::cin, destination))
            throw std::runtime_error("missing image path");
        if (!source.empty() && source.back() == '\r') source.pop_back();
        if (!destination.empty() && destination.back() == '\r') destination.pop_back();
        int32_t w, h, out_w, out_h;
        if (!(std::cin >> out_w >> out_h)) throw std::runtime_error("invalid parameters");
        std::ifstream in(source, std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(&w), 4) || !in.read(reinterpret_cast<char*>(&h), 4))
            throw std::runtime_error("cannot read image header");
        if (w <= 0 || h <= 0 || w >= 65536 || h >= 65536 || int64_t(w) * h > 400000000 ||
            out_w <= 0 || out_h <= 0 || w % out_w || h % out_h) throw std::runtime_error("invalid image dimensions");
        std::vector<uchar4> data(size_t(w) * h);
        if (!in.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(uchar4)))
            throw std::runtime_error("truncated image");
        in.close();
        auto texture = upload_texture(data.data(), w, h);
        data.resize(size_t(out_w) * out_h);
        const size_t bytes = data.size() * sizeof(uchar4);
        uchar4* result;
        check(cudaMalloc(&result, bytes));
        const int sx = w / out_w, sy = h / out_h, area = sx * sy;
        const dim3 grid(16, 16), block(32, 8);
        if (area <= tile_samples) {
            downsample<<<grid, block>>>(texture.handle, result, out_w, out_h, sx, sy);
            check(cudaGetLastError());
        } else {
            const int tiles = (area + tile_samples - 1) / tile_samples;
            const int count = out_w * out_h * tiles;
            uint3* partial;
            check(cudaMalloc(&partial, size_t(count) * sizeof(uint3)));
            sum_tiles<<<grid, block>>>(texture.handle, partial, out_w, sx, sy, tiles, count);
            check(cudaGetLastError());
            average_tiles<<<grid, block>>>(partial, result, out_w, out_h, tiles, area);
            check(cudaGetLastError());
            check(cudaFree(partial));
        }
        check(cudaMemcpy(data.data(), result, bytes, cudaMemcpyDeviceToHost));
        check(cudaDestroyTextureObject(texture.handle));
        check(cudaFreeArray(texture.array));
        check(cudaFree(result));
        std::ofstream out(destination, std::ios::binary);
        out.write(reinterpret_cast<const char*>(&out_w), 4);
        out.write(reinterpret_cast<const char*>(&out_h), 4);
        out.write(reinterpret_cast<const char*>(data.data()), bytes);
        out.close();
        if (!out) throw std::runtime_error("cannot write result image");
    } catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << '\n'; }
    return 0;
}
#endif
