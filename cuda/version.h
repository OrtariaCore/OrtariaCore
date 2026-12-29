// The oldest CUDA the engine compiles with: cudaMemcpyBatchAsync has its present form since CUDA 13.0.
#pragma once
#if defined(CUDART_VERSION) && CUDART_VERSION < 13000
#error "CUDA 13 or later is needed: this toolkit is too old (make ... CUDA_HOME=/usr/local/cuda-13.3 gives the place of another one)"
#endif
