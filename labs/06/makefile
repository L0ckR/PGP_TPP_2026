NVCC = /usr/bin/nvcc
NVCCFLAGS = -O2 -Werror cross-execution-space-call
LDLIBS = -lglut -lGLU -lGL
lab6: main.cu
	$(NVCC) $(NVCCFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@
clean:
	$(RM) lab6
.PHONY: clean
