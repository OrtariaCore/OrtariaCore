// The state of a conversation between the card and host memory, by ranges of positions, and the
// fingerprint of the weights.  Included by ds4_glimmer_cuda.cu.
static_assert(GLM_RING == GL_RING && GLM_WINDOW == GL_WINDOW && GLM_RING % GLM_RING_PART == 0, "state layout");

struct glm_io { glm_engine *e; cudaStream_t st; uint8_t *buf; };

// Bytes of one position: of the global layers, or of the rings of the local layers and of the draft.
extern "C" size_t glm_state_bytes(const glm_engine *e, int rings) {
    if (!rings) return (size_t)(GL_NL/4)*2*(2*GL_Q4V);
    return (size_t)(GL_NL - GL_NL/4)*2*(2*GL_F16V) + (e->has_draft ? (size_t)GL_DL*2*(GL_DNKV*GL_F16V) : 0);
}
extern "C" size_t glm_io_size(const glm_engine *e) {
    return std::max((size_t)GLM_SEG*glm_state_bytes(e, 0), (size_t)GLM_RING_PART*glm_state_bytes(e, 1));
}
extern "C" void glm_io_close(glm_io *io) {
    if (!io) return;
    if (io->st) { cudaStreamSynchronize(io->st); cudaStreamDestroy(io->st); }
    if (io->buf) cudaFreeHost(io->buf);
    delete io;
}
extern "C" glm_io *glm_io_open(glm_engine *e) {
    glm_io *io = new glm_io();
    io->e = e;
    void *b = nullptr;
    if (cudaStreamCreateWithFlags(&io->st, cudaStreamNonBlocking) != cudaSuccess || cudaHostAlloc(&b, glm_io_size(e), cudaHostAllocDefault) != cudaSuccess) { glm_io_close(io); return nullptr; }
    io->buf = (uint8_t *)b;
    return io;
}
extern "C" uint8_t *glm_io_buf(glm_io *io) { return io->buf; }

// Positions [from, to) between the caches and the buffer: layer by layer, keys then values.
static int gl_state_copy(glm_io *io, int rings, int from, int to, bool put) {
    const glm_engine *e = io->e;
    if (from < 0 || to <= from || to > e->ctx || (size_t)(to - from)*glm_state_bytes(e, rings) > glm_io_size(e) || (rings && to - from > GL_RING)) return -1;
    uint8_t *b = io->buf;
    const auto range = [&](const gl_kv &c, size_t cell) -> cudaError_t {
        for (char *base : {(char *)c.k, (char *)c.v}) for (int p = from; p < to; ) {
            const int at = p & c.mask, n = c.mask < 0 ? to - p : std::min(to - p, c.mask + 1 - at);
            char *d = base + (size_t)at*cell;
            const cudaError_t r = put ? cudaMemcpyAsync(d, b, n*cell, cudaMemcpyHostToDevice, io->st) : cudaMemcpyAsync(b, d, n*cell, cudaMemcpyDeviceToHost, io->st);
            if (r != cudaSuccess) return r;
            b += n*cell; p += n;
        }
        return cudaSuccess;
    };
    for (int i = 0; i < GL_NL; ++i) if ((i % 4 == 3) == !rings) GL_CK(range(e->l[i].kv, 2*(rings ? GL_F16V : GL_Q4V)));
    if (rings && e->has_draft) for (const gl_dlayer &y : e->d) GL_CK(range(y.kv, GL_DNKV*GL_F16V));
    GL_CK(cudaStreamSynchronize(io->st));
    return 0;
}
extern "C" int glm_state_get(glm_io *io, int rings, int from, int to) { return gl_state_copy(io, rings, from, to, false); }
extern "C" int glm_state_put(glm_io *io, int rings, int from, int to) { return gl_state_copy(io, rings, from, to, true); }

// Two sums of mixed words, each word mixed with its index.
static __device__ __forceinline__ uint64_t gl_mix64(uint64_t x) {
    x ^= x >> 33; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33; x *= 0xC4CEB9FE1A85EC53ull;
    return x ^ x >> 33;
}
static __global__ void gl_print(const uint64_t *__restrict__ w, uint64_t n, uint64_t tag, unsigned long long *out) {
    const uint64_t step = (uint64_t)gridDim.x*blockDim.x;
    uint64_t a = 0, b = 0;
    for (uint64_t i = (uint64_t)blockIdx.x*blockDim.x + threadIdx.x; i < n; i += step) {
        const uint64_t m = gl_mix64(w[i] + (i + 1)*0x9E3779B97F4A7C15ull + tag);
        a += m; b += gl_mix64(m ^ w[i]);
    }
    atomicAdd(out, (unsigned long long)a); atomicAdd(out + 1, (unsigned long long)b);
}
// out[0..1]: the weights of the model and of the draft as they lie on the card; out[2..3]: those of the image encoder, or 0.
extern "C" int glm_fingerprint(glm_engine *e, uint64_t out[4]) {
    unsigned long long *d = nullptr;
    GL_CK(cudaMalloc(&d, 4*sizeof(*d)));
    cudaError_t r = cudaMemsetAsync(d, 0, 4*sizeof(*d), e->st);     // on the stream of the sums, which add to it
    gl_print<<<8192, 256, 0, e->st>>>((const uint64_t *)e->weights, e->weights_size/8, (uint64_t)e->has_draft, d);
    if (e->embd_host) gl_print<<<8192, 256, 0, e->st>>>((const uint64_t *)e->embd_host, e->embd_size/8, 4, d);
    if (e->vis) {
        gl_print<<<8192, 256, 0, e->st>>>((const uint64_t *)e->arena, e->arena_size/8, 2, d + 2);
        gl_print<<<256, 256, 0, e->st>>>((const uint64_t *)e->vis->patch, (uint64_t)GL_VE*GL_VPX/2, 3, d + 2);
        if (e->small) gl_print<<<8192, 256, 0, e->st>>>((const uint64_t *)e->vis->host, e->vis->host_size/8, 5, d + 2);
    }
    for (const cudaError_t x : {cudaGetLastError(), cudaStreamSynchronize(e->st)}) if (r == cudaSuccess) r = x;
    if (r == cudaSuccess) r = cudaMemcpy(out, d, 4*sizeof(*d), cudaMemcpyDeviceToHost);
    cudaFree(d);
    GL_CK(r);
    return 0;
}
