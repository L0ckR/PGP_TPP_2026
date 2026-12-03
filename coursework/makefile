NVCC = /usr/bin/nvcc
NVCCFLAGS = -O3 -Werror cross-execution-space-call

coursework: tracing.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	$(RM) coursework
