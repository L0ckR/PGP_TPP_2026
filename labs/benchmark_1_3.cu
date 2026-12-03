// Build with -DLAB=1, 2 or 3. Each measurement uses the submitted CUDA kernel.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#define BENCHMARK
#if LAB == 1
#include "01/main.cu"
#elif LAB == 2
#include "02/main.cu"
#elif LAB == 3
#include "03/main.cu"
#else
#error "Set -DLAB=1, 2 or 3"
#endif

struct Launch { dim3 grid, block; };
#if LAB == 2
const Launch launches[] = {{{1,1}, {8,4}}, {{4,4}, {16,8}}, {{16,16}, {32,8}}, {{32,32}, {32,32}}};
#else
const Launch launches[] = {{1,32}, {16,128}, {256,256}, {1024,1024}};
#endif

template <class Function>
static double cpu_time(Function run) {
    double times[3];
    for (double& value : times) {
        const auto start = std::chrono::steady_clock::now();
        run();
        value = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    std::sort(times, times + 3);
    return times[1];
}

template <class Prepare, class Run>
static double gpu_time(Prepare prepare, Run run) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    prepare();
    run();
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    float times[3];
    for (float& value : times) {
        prepare();
        check(cudaEventRecord(start));
        run();
        check(cudaGetLastError());
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        check(cudaEventElapsedTime(&value, start, stop));
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    std::sort(times, times + 3);
    return times[1];
}

static void run_benchmark(int size, bool full) {
#if LAB == 1
    const int lengths[] = {256, 1 << 20, (1 << 25) - 1};
    const int n = lengths[size];
    std::vector<double> a(n), b(n), reference(n), result(n);
    for (int i = 0; i < n; ++i) { a[i] = i % 101 - 50; b[i] = i % 29 - 14; }
    const double cpu = cpu_time([&] { for (int i = 0; i < n; ++i) reference[i] = a[i] + b[i]; });
    const size_t bytes = a.size() * sizeof(double);
    double *da, *db, *original;
    check(cudaMalloc(&da, bytes));
    check(cudaMalloc(&db, bytes));
    check(cudaMalloc(&original, bytes));
    check(cudaMemcpy(original, a.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
#elif LAB == 2 || LAB == 3
    const int widths[] = {32, 1024, 20000, 1024};
    const int w = widths[size];
    const int h = w, n = w * h;
    std::vector<uchar4> data(n);
    for (int i = 0; i < n; ++i) data[i] = make_uchar4(i % 251, (i / 7) % 253, (i / 23) % 247, i % 256);
#if LAB == 2
    const int scale = size == 3 ? 64 : 2;
    const int ow = w / scale, oh = h / scale;
    const int area = scale * scale;
    const int tiles = (area + tile_samples - 1) / tile_samples;
    std::vector<uchar4> reference(ow * oh), result(reference.size());
    const double cpu = cpu_time([&] {
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                int r = 0, g = 0, b = 0;
                for (int dy = 0; dy < scale; ++dy) {
                    for (int dx = 0; dx < scale; ++dx) {
                        const uchar4 p = data[(scale * y + dy) * w + scale * x + dx];
                        r += p.x; g += p.y; b += p.z;
                    }
                }
                reference[y * ow + x] = make_uchar4(r / area, g / area, b / area, 0);
            }
        }
    });
    const Texture texture = upload_texture(data.data(), w, h);
    const size_t bytes = result.size() * sizeof(uchar4);
    uchar4* device;
    check(cudaMalloc(&device, bytes));
    uint3* partial = nullptr;
    if (tiles > 1) check(cudaMalloc(&partial, size_t(ow) * oh * tiles * sizeof(uint3)));
#else
    const ClassSamples samples[] = {{200,60,30,1,1}, {10,450,45,2,4}, {15,16,600,3,9}};
    constexpr int nc = 3;
    std::vector<unsigned char> reference(n);
    const double cpu = cpu_time([&] {
        for (int i = 0; i < n; ++i) {
            int best = 0;
            U64 best_num = numerator(data[i], samples[0]);
            for (int j = 1; j < nc; ++j) {
                const U64 num = numerator(data[i], samples[j]);
                using Wide = unsigned __int128;
                if (Wide(num) * samples[best].denominator < Wide(best_num) * samples[j].denominator) {
                    best = j;
                    best_num = num;
                }
            }
            reference[i] = best;
        }
    });
    const size_t bytes = data.size() * sizeof(uchar4);
    uchar4* device;
    check(cudaMalloc(&device, bytes));
    check(cudaMemcpy(device, data.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpyToSymbol(classes, samples, sizeof(samples)));
#endif
#endif
    for (const Launch& cfg : launches) {
        const unsigned int blocks = cfg.grid.x * cfg.grid.y;
        const unsigned int threads = cfg.block.x * cfg.block.y;
        // A single warp processing the entire maximum image can hit a display watchdog.
        if (size == 2 && !full && blocks < 256) continue;
#if LAB == 1
        const double gpu = gpu_time([&] { check(cudaMemcpy(da, original, bytes, cudaMemcpyDeviceToDevice)); },
            [&] { add_vectors<<<cfg.grid, cfg.block>>>(da, db, n); });
        check(cudaMemcpy(result.data(), da, bytes, cudaMemcpyDeviceToHost));
        if (reference != result) throw std::runtime_error("incorrect sum");
#elif LAB == 2
        const double gpu = gpu_time([] {}, [&] {
            if (tiles == 1) downsample<<<cfg.grid, cfg.block>>>(texture.handle, device, ow, oh, scale, scale);
            else {
                sum_tiles<<<cfg.grid, cfg.block>>>(texture.handle, partial, ow, scale, scale, tiles, ow * oh * tiles);
                average_tiles<<<cfg.grid, cfg.block>>>(partial, device, ow, oh, tiles, area);
            }
        });
        check(cudaMemcpy(result.data(), device, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(reference.data(), result.data(), bytes)) throw std::runtime_error("incorrect SSAA");
#else
        const double gpu = gpu_time([] {}, [&] { classify<<<cfg.grid, cfg.block>>>(device, n, nc); });
        check(cudaMemcpy(data.data(), device, bytes, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) if (data[i].w != reference[i]) throw std::runtime_error("incorrect class");
#endif
        std::cout << n << ',' << blocks << ',' << threads << ',' << std::fixed << std::setprecision(6)
                  << cpu << ',' << gpu << std::endl;
    }
#if LAB == 1
    check(cudaFree(original)); check(cudaFree(db)); check(cudaFree(da));
#elif LAB == 2
    if (partial) check(cudaFree(partial));
    check(cudaDestroyTextureObject(texture.handle)); check(cudaFreeArray(texture.array)); check(cudaFree(device));
#else
    check(cudaFree(device));
#endif
}

int main(int argc, char** argv) {
    try {
        if (argc != 2 && argc != 3) throw std::runtime_error("usage: bench small|medium|limit [--full] (lab 2 also accepts tiles)");
        const std::string input = argv[1];
        int size = input == "small" ? 0 : input == "medium" ? 1 : input == "limit" ? 2 : -1;
#if LAB == 2
        if (input == "tiles") size = 3;
#endif
        if (size == -1 || (argc == 3 && std::string(argv[2]) != "--full")) throw std::runtime_error("invalid benchmark options");
        run_benchmark(size, argc == 3);
    } catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << '\n'; return 1; }
}
