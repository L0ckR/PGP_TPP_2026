// Standalone event timing of the actual first two sorting stages.
#define main submission_main
#include "main.cu"
#undef main
#include <algorithm>
#include <array>
#include <random>

int main() {
    try {
        constexpr int count = 128;
        std::vector<int> data(tile * count);
        std::mt19937 rng(42);
        for (int& v : data) v = int(rng() % 1000001) - 500000;
        int *device, *changed;
        size_t bytes = data.size() * sizeof(int);
        check(cudaMalloc(&device,bytes));
        check(cudaMalloc(&changed,sizeof(int)));
        cudaEvent_t start, middle, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&middle));
        check(cudaEventCreate(&end));
        std::puts("blocks,threads,sort_tiles_ms,merge_neighbors_ms");
        for (auto shape : std::initializer_list<std::pair<int,int>>{{1,32},{16,64},{128,256},{256,512},{1024,1024}}) {
            int b = shape.first, t = shape.second;
            std::array<float,5> initial{}, merge{};
            for (int trial = -1; trial < 5; ++trial) {
                check(cudaMemcpy(device,data.data(),bytes,cudaMemcpyHostToDevice));
                check(cudaMemset(changed,0,sizeof(int)));
                check(cudaEventRecord(start));
                sort_tiles<<<b,t>>>(device,count);
                check(cudaEventRecord(middle));
                merge_neighbors<<<b,t>>>(device,count,0,changed);
                check(cudaEventRecord(end));
                check(cudaEventSynchronize(end));
                if (trial >= 0) {
                    check(cudaEventElapsedTime(&initial[trial],start,middle));
                    check(cudaEventElapsedTime(&merge[trial],middle,end));
                }
            }
            std::sort(initial.begin(),initial.end());
            std::sort(merge.begin(),merge.end());
            std::printf("%d,%d,%.6f,%.6f\n",b,t,initial[2],merge[2]);
        }
        check(cudaFree(device));
        check(cudaFree(changed));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(middle));
        check(cudaEventDestroy(end));
    } catch (const std::exception& e) {
        std::fprintf(stderr,"ERROR: %s\n",e.what());
        return 1;
    }
}
