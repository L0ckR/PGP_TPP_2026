NVCC ?= nvcc
CXX ?= g++
NVCC_HOST ?= g++-12
CUDAFLAGS ?= -O3 -Werror cross-execution-space-call
OUT ?= build

.PHONY: all cpu test bench
all: $(OUT)/gpu
cpu: $(OUT)/cpu
$(OUT)/gpu: main.cu
	mkdir -p $(OUT)
	$(NVCC) -ccbin $(NVCC_HOST) $(CUDAFLAGS) $< -o $@
$(OUT)/cpu: main.cu
	mkdir -p $(OUT)
	$(CXX) -O3 -std=c++14 -DCPU_ONLY -x c++ $< -o $@
test: all cpu
	python3 verify.py
bench: all cpu
	python3 bench.py

.PHONY: profile
profile: $(OUT)/profile
	$(OUT)/profile
$(OUT)/profile: profile.cu main.cu
	mkdir -p $(OUT)
	$(NVCC) -ccbin $(NVCC_HOST) $(CUDAFLAGS) $< -o $@

.PHONY: test-max
test-max: $(OUT)/verify_limit
	CUDA_MODULE_LOADING=EAGER $(OUT)/verify_limit
$(OUT)/verify_limit: verify_limit.cu main.cu
	mkdir -p $(OUT)
	$(NVCC) -ccbin $(NVCC_HOST) $(CUDAFLAGS) $< -o $@
