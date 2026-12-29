# Muse Glimmer 1.5 30B on Radeon: RDNA2 (gfx1030, gfx1031, gfx1032), RDNA3 (gfx1100, gfx1101, gfx1102), RDNA4 (gfx1200, gfx1201).  Included by the Makefile.
#   make radeon-glimmer ROCM_ARCH=gfx1100        ds4-server (this model only) and glimmer-amd-check for that card, or for several: gfx1100,gfx1201
#   make test-glimmer-amd [GGML_LIB=<directory of libggml-base.so>]      the kernels on the processor: no card, no ROCm
#   make test-glimmer-amd-code                   the instructions of the eight targets: ROCm, no card
ROCM_GLIMMER_ARCHS := $(ROCM_RADEON_ARCHS)
glimmer_comma := ,
# The objects of Glimmer when ROCM_ARCH (one, or several with commas) has only cards that its kernels know; none otherwise.
ROCM_GLIMMER_OBJS = $(if $(filter-out $(ROCM_GLIMMER_ARCHS),$(subst $(glimmer_comma), ,$(ROCM_ARCH))),,ds4_glimmer.rocm.o $(filter-out ds4_glimmer_cuda.o,$(GLIMMER_OBJS)))
# No fast math: the few-row products count on the order of their additions.  Loops of kernels are unrolled whole, as they ask.
# gfx1102, built alone: with the other count of the registers in use, half as many of them go to memory in the loops.
ROCM_GLIMMER_FLAGS_gfx1102 = -mllvm -amdgpu-use-amdgpu-trackers=1
ROCM_GLIMMER_FLAGS = -O3 -std=c++17 -D__HIP_PLATFORM_AMD__ -Wall -Wno-unused-function -Wno-unused-value -Wno-unused-command-line-argument -mllvm -pragma-unroll-threshold=1000000 -Irocm/glimmer/include -DDS4_ROCM_ARCHS=$(ROCM_ARCH) $(ROCM_GLIMMER_FLAGS_$(ROCM_ARCH))
ROCM_GLIMMER_SRCS = ds4_glimmer_cuda.cu ds4_glimmer.h cuda/mmq/ggml-common.h $(wildcard cuda/glimmer/*.cuh cuda/glimmer/*.h rocm/glimmer/*.cuh rocm/glimmer/include/*.h) rocm/ds4_amd_chips.h

ds4_glimmer.rocm.o: rocm/ds4_glimmer_rocm.cu $(ROCM_GLIMMER_SRCS)
	$(HIPCC) -x hip $(ROCM_GLIMMER_FLAGS) --offload-arch=$(ROCM_ARCH) -c -o $@ $<
glimmer-amd-check: tests/glimmer_amd_check.cu tests/glimmer_amd_gold.h $(ROCM_GLIMMER_SRCS)
	$(HIPCC) -x hip $(ROCM_GLIMMER_FLAGS) --offload-arch=$(ROCM_ARCH) -o $@ $<
# Whole passes over two layers: see tests/test_glimmer_amd_pass.py.  The numbers of layers and tokens are changed in a copy of the sources.
glimmer-amd-pass: tests/glimmer_amd_pass.cpp tests/test_glimmer_amd_pass.py ds4_glimmer.o ds4_glimmer_guide.o ds4_glimmer_text.o $(ROCM_GLIMMER_SRCS)
	python3 -I tests/test_glimmer_amd_pass.py --tree glimmer-amd-pass.src
	$(HIPCC) -x hip $(ROCM_GLIMMER_FLAGS) -Iglimmer-amd-pass.src --offload-arch=$(ROCM_ARCH) -c -o glimmer-amd-pass.o glimmer-amd-pass.src/pass.cpp
	$(HIPCC) -o $@ glimmer-amd-pass.o ds4_glimmer.o ds4_glimmer_guide.o ds4_glimmer_text.o -lm -pthread
	rm -r glimmer-amd-pass.src glimmer-amd-pass.o

.PHONY: radeon-glimmer test-glimmer-amd test-glimmer-amd-code
radeon-glimmer:
	@test -n "$(ROCM_GLIMMER_OBJS)" || { echo "error: Glimmer runs on $(ROCM_GLIMMER_ARCHS); for example: make radeon-glimmer ROCM_ARCH=gfx1100"; exit 2; }
	$(MAKE) -B ds4-server-glimmer glimmer-amd-check ROCM_ARCH=$(ROCM_ARCH)
	mv ds4-server-glimmer ds4-server
# ds4-server for this model only: the rest of ds4 stays on the processor, so that nothing else of ROCm has to build.
ds4-server-glimmer: rocm/glimmer/server_only.o ds4_server_cpu.o ds4_help.o ds4_kvstore.o rax.o ds4_gpu_args_cpu.o $(ROCM_GLIMMER_OBJS) $(CPU_CORE_OBJS)
	$(HIPCC) -o $@ $^ -lm -pthread -lamdhip64
test-glimmer-amd:
	GGML_LIB=$(GGML_LIB) python3 -I tests/test_glimmer_amd.py
	python3 -I tests/test_glimmer_amd.py --mutate
test-glimmer-amd-code:
	HIPCC=$(HIPCC) python3 -I tests/test_glimmer_amd_code.py
rocm/glimmer/server_only.o: rocm/glimmer/server_only.c
	$(CC) $(CFLAGS) -c -o $@ $<
