// Standalone experiment reusing the actual submission kernels.
#define main submission_main
#include "main.cu"
#undef main
#include <algorithm>
#include <array>
#include <random>

template <class Operation>
static float time_stage(Operation run, cudaEvent_t start, cudaEvent_t end) {
    check(cudaEventRecord(start));
    run();
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, start, end));
    return ms;
}

int main() {
    try {
        constexpr int n = 256;
        std::vector<double> matrix(size_t(2) * n * n);
        std::mt19937 rng(42);
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < n; ++r)
                matrix[c*n+r] = r == (c+1)%n ? 1536 : int(rng()%11) - 5;
            matrix[(n+c)*n+c] = 1;
        }
        auto bytes = matrix.size() * sizeof(double);
        double* device;
        check(cudaMalloc(&device, bytes));
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        std::puts("blocks,threads,max_element_ms,swap_rows_ms,normalize_row_ms,eliminate_ms");
        for (auto shape : std::initializer_list<std::pair<int,int>>{{1,32},{16,64},{128,128},{256,256},{1024,1024}}) {
            int b = shape.first, t = shape.second, x = 1;
            while ((2*x)*(2*x) <= b) x *= 2;
            dim3 grid(x,b/x), block(32,t/32);
            std::array<std::array<float,5>,4> times{};
            for (int trial = -1; trial < 5; ++trial) {
                check(cudaMemcpy(device, matrix.data(), bytes, cudaMemcpyHostToDevice));
                int pivot = 0;
                double divisor = 0;
                float search = time_stage([&]{
                    auto col = thrust::device_pointer_cast(device);
                    auto best = thrust::max_element(col, col+n, SmallerMagnitude{});
                    pivot = int(best - col);
                    divisor = *best;
                },start,end);
                float swap = time_stage([&]{swap_rows<<<b,t>>>(device,n,0,pivot);},start,end);
                float norm = time_stage([&]{normalize_row<<<b,t>>>(device,n,0,divisor);},start,end);
                float elim = time_stage([&]{eliminate<<<grid,block>>>(device,n,0);},start,end);
                if (trial >= 0) {
                    times[0][trial] = search; times[1][trial] = swap;
                    times[2][trial] = norm; times[3][trial] = elim;
                }
            }
            std::printf("%d,%d",b,t);
            for (auto& values : times) {
                std::sort(values.begin(),values.end());
                std::printf(",%.6f",values[2]);
            }
            std::puts("");
        }
        check(cudaFree(device));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
    } catch (const std::exception& e) {
        std::fprintf(stderr,"ERROR: %s\n",e.what());
        return 1;
    }
}
