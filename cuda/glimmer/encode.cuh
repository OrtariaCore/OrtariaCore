// Image encoder, host side: loading, patches and the sequence of kernels.  Part of ds4_glimmer_cuda.cu.
//
// The encoder runs between two reads of text, when the buffers of the text model hold nothing that lasts: it works in them.
// With an encoder loaded, a card only needs its weights and one image of vectors more.
// Small buffers: the matrices stay in pinned memory of the host and cross the bus one at a time, 1.5 GB per image.
struct gl_vroom {                       // where they work, in the memory of the captured features (gl_buffers)
    static constexpr size_t ACT = (size_t)GL_VMAX*GL_VE*2, MAT = (size_t)GL_VM*GL_EMBD*2, SIZE = 2*ACT + 2*MAT;
};
static const size_t GL_VPATCH = (size_t)GL_VE*GL_VPX*4, GL_VGRID = (size_t)GL_VE*GL_VSIDE*GL_VSIDE*4;
static_assert(gl_vroom::SIZE <= (size_t)5*GL_MAXB_LOW*GL_EMBD*4 && GL_MAXB_LOW <= GL_MAXB_SMALL, "feature buffer");

static size_t gl_v_bytes(int type, int nin, int nout) { return (size_t)nout*(type == GLF_Q4_1 ? nin/32*20 : type == GLF_Q8_0 ? nin/32*34 : 2*nin); }
static void gl_v_expand(glm_engine *e, const uint8_t *w, uint4 *o, int type, int nin, int nout) {
    if (e->small) {                     // the copies and the kernels follow the order of the stream
        uint8_t *const stage = (uint8_t *)e->vis->room + 2*gl_vroom::ACT + gl_vroom::MAT;
        cudaMemcpyAsync(stage, w, gl_v_bytes(type, nin, nout), cudaMemcpyHostToDevice, e->st);
        w = stage;
    }
    if (type == GLF_Q4_1)      gl_v_unpack<GLF_Q4_1><<<nout/16, 256, 0, e->st>>>(w, o, nin);
    else if (type == GLF_Q8_0) gl_v_unpack<GLF_Q8_0><<<nout/16, 256, 0, e->st>>>(w, o, nin);
    else                       gl_v_unpack<GLF_BF16><<<nout/16, 256, 0, e->st>>>(w, o, nin);
}
static void gl_v_matmul(glm_engine *e, const uint4 *w, const uint2 *x, const float *bias, float *out, uint2 *act, int nin, int nout, int n) {
    const dim3 grid(nout/128, (n + 127)/128);
    if (act) gl_v_mul<true><<<grid, 256, 0, e->st>>>(w, x, bias, act, nin/16, nout);
    else     gl_v_mul<false><<<grid, 256, 0, e->st>>>(w, x, bias, out, nin/16, nout);
}

static bool gl_load_vision(gl_loader &l, gl_vision *v) {
    glm_engine *e = l.e;
    char n[96];
    const auto f = [&](const char *s, int64_t a, int64_t b) { return (const float *)gl_load(l, s, GLF_F32, a, b); };
    v->pre = f("v.pre_ln.weight", GL_VE, 1); v->preb = f("v.pre_ln.bias", GL_VE, 1);
    v->post = f("v.post_ln.weight", GL_VE, 1); v->postb = f("v.post_ln.bias", GL_VE, 1);
    // Matrices: on the card, or with small buffers one after the other in pinned memory.
    size_t at = 0;
    const auto mat = [&](const char *s, int type, int64_t a, int64_t b) -> const uint8_t * {
        if (!e->small) return (const uint8_t *)gl_load(l, s, type, a, b);
        const glf_tensor *t = gl_want(l, s, a, b);
        if (!t) return nullptr;
        uint8_t *const p = v->host + at;
        if (t->type != type || at + t->size > v->host_size) { gl_load_err(l, s, "unexpected type"); return nullptr; }
        if (glf_read(l.f, t->data, p, t->size)) { gl_load_err(l, s, "cannot read the file"); return nullptr; }
        at += (t->size + 255) & ~(size_t)255;
        return p;
    };
    v->grid = (const float *)mat("v.position_embd.weight", GLF_F32, GL_VE, GL_VSIDE*GL_VSIDE);
    v->mm[0] = mat("mm.0.weight", GLF_BF16, 4*GL_VE, GL_VM);
    v->mm[1] = mat("mm.1.weight", GLF_BF16, GL_VM, GL_VM);
    v->mm[2] = mat("mm.2.weight", GLF_BF16, GL_VM, GL_EMBD);
    for (int i = 0; i < GL_VNL && l.ok; ++i) {
        gl_vlayer &y = v->l[i];
        const auto nm = [&](const char *s) { snprintf(n, sizeof(n), "v.blk.%d.%s", i, s); return n; };
        const auto m = [&](const char *s, int type, int64_t a, int64_t b) { return mat(nm(s), type, a, b); };
        y.q = m("attn_q.weight", GLF_Q4_1, GL_VE, GL_VE);    y.qb = f(nm("attn_q.bias"), GL_VE, 1);
        y.k = m("attn_k.weight", GLF_Q4_1, GL_VE, GL_VE);    y.kb = f(nm("attn_k.bias"), GL_VE, 1);
        y.v = m("attn_v.weight", GLF_Q8_0, GL_VE, GL_VE);    y.vb = f(nm("attn_v.bias"), GL_VE, 1);
        y.o = m("attn_out.weight", GLF_Q4_1, GL_VE, GL_VE);  y.ob = f(nm("attn_out.bias"), GL_VE, 1);
        y.up = m("ffn_up.weight", GLF_Q4_1, GL_VE, GL_VF);   y.upb = f(nm("ffn_up.bias"), GL_VF, 1);
        y.down = m("ffn_down.weight", GLF_Q8_0, GL_VF, GL_VE); y.downb = f(nm("ffn_down.bias"), GL_VE, 1);
        y.n1 = f(nm("ln1.weight"), GL_VE, 1); y.n1b = f(nm("ln1.bias"), GL_VE, 1);
        y.n2 = f(nm("ln2.weight"), GL_VE, 1); y.n2b = f(nm("ln2.bias"), GL_VE, 1);
    }
    if (!l.ok) return false;
    // Patch matrix.  The file has one for each of two frames; a still image fills both, so their sum does the same.
    const glf_tensor *a = glf_find(l.f, "v.patch_embd.weight"), *b = glf_find(l.f, "v.patch_embd.weight.1");
    for (const glf_tensor *t : {a, b})
        if (!t || t->type != GLF_F32 || t->dims[0] != 14 || t->dims[1] != 14 || t->dims[2] != 3 || t->dims[3] != GL_VE) {
            snprintf(e->err, sizeof(e->err), "tensor v.patch_embd: missing, or unexpected type or shape"); return false;
        }
    const float *pa = (const float *)a->data, *pb = (const float *)b->data;
    float *h = (float *)l.stage;
    for (int r = 0; r < GL_VE; ++r) for (int k = 0; k < GL_VPX; ++k) h[k*GL_VE + r] = pa[(size_t)r*GL_VPX + k] + pb[(size_t)r*GL_VPX + k];
#ifdef GLV_PX16      // checks only, as llama.cpp
    for (int r = 0; r < GL_VE; ++r) for (int k = 0; k < GL_VPX; ++k) h[k*GL_VE + r] = __half2float(__float2half_rn(pa[(size_t)r*GL_VPX + k])) + __half2float(__float2half_rn(pb[(size_t)r*GL_VPX + k]));
#endif
    if (e->small) memcpy(v->patch = (float *)(v->host + at), h, GL_VPATCH);
    else if (cudaMemcpy(v->patch, h, GL_VPATCH, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    float2 *rot = (float2 *)l.stage;
    for (int p = 0; p < GL_VPOS; ++p) for (int i = 0; i < GL_VD/4; ++i) {
        const double x = p*std::pow(10000.0, -2.0*i/(GL_VD/2));
        rot[p*(GL_VD/4) + i] = make_float2((float)std::cos(x), (float)std::sin(x));
    }
    return cudaMemcpy(v->rot, l.stage, (size_t)GL_VPOS*(GL_VD/4)*sizeof(float2), cudaMemcpyHostToDevice) == cudaSuccess;
}

// Weights of the encoder on the card, and in the memory of the host.
static void gl_v_sizes(const glf_file *f, bool small, size_t &card, size_t &host) {
    card = 0; host = GL_VPATCH;
    for (int i = 0; i < f->nt; ++i) {
        const glf_tensor *t = &f->t[i];
        if (strncmp(t->name, "v.patch_embd.", 13)) (small && (t->type != GLF_F32 || !strcmp(t->name, "v.position_embd.weight")) ? host : card) += gl_packed_size(f, t);
    }
}
// Its other memory on the card.  The draft lends its captured features to small buffers: without one, they are taken here.
static bool gl_v_buffers(glm_engine *e) {
    gl_vision *v = e->vis;
    if (e->small && e->has_draft) v->room = (char *)e->cap[0];
    else if (e->small && !gl_new(e, v->room, gl_vroom::SIZE)) return false;
    return (e->small || gl_new(e, v->patch, (size_t)GL_VE*GL_VPX)) && gl_new(e, v->rot, (size_t)GL_VPOS*(GL_VD/4)) &&
        gl_new(e, v->aux, 1) && gl_pin(e, v->haux, 1) && gl_new(e, v->out, (size_t)GL_VTOK*GL_EMBD);
}

static bool gl_v_warm(glm_engine *e);
extern "C" int glm_open_vision(glm_engine *e, const char *path, char *err, size_t nerr) {
    glf_file *f = glf_open(path, err, nerr);
    if (!f) return -1;
    static const char kind[] = "muse-glimmer-1.5";
    const glf_kv *k = glf_key(f, "clip.vision.projector_type");
    uint64_t len = 0;
    if (k && k->type == 8) memcpy(&len, k->data, 8);
    if (len != sizeof(kind) - 1 || memcmp(k->data + 8, kind, len)) {
        snprintf(err, nerr, "%s: not an image encoder for Muse Glimmer 1.5", path);
        glf_close(f); return -1;
    }
    size_t total = 0, host = 0;
    gl_v_sizes(f, e->small, total, host);
    gl_loader l = {e, f, nullptr, nullptr, nullptr, nullptr, true};
    void *stage = nullptr;
    e->err[0] = 0;
    e->vis = new gl_vision();
    e->vis->host_size = host;
    if (e->small) {
        void *p = nullptr;
        if (cudaHostAlloc(&p, host, cudaHostAllocWriteCombined) != cudaSuccess) { snprintf(err, nerr, "out of pinned memory (%zu MiB)", host >> 20); glf_close(f); return -1; }
        memset(p, 0, host);                                                 // padding included in the fingerprint
        e->host.push_back(p); e->vis->host = (uint8_t *)p;
    }
    bool ok = gl_v_buffers(e) && gl_new(e, e->arena, total) && cudaHostAlloc(&stage, GL_STAGE, cudaHostAllocDefault) == cudaSuccess;
    e->arena_size = total; e->arena_used = 0;
    ok = ok && gl_zero(e, e->arena, total);
    l.stage = (char *)stage;
    ok = ok && gl_load_vision(l, e->vis);
    if (stage) cudaFreeHost(stage);
    glf_close(f);
    ok = ok && gl_v_warm(e) && (gl_fit_on || gl_spare(e));
    if (!ok) { snprintf(err, nerr, "%s", e->err[0] ? e->err : cudaGetErrorString(cudaGetLastError())); return -1; }
    return 0;
}

// Patches of the image, their order and positions.  Returns the number of local work items.
static int gl_v_prepare(gl_vaux *a, const uint8_t *rgb, int cols, int rows) {
    const int w = 2*cols, h = 2*rows, n = w*h, stride = w*14*3;
    std::vector<int> at((size_t)n);
    const auto cell = [](int i, int size, int (&c)[2], float &d) {          // bilinear, half-pixel centres
        const float x = ((float)i + 0.5f)/((float)size/(float)GL_VSIDE) - 0.5f;
        const int x0 = (int)floorf(x);
        c[0] = std::max(0, std::min(x0, GL_VSIDE - 1)); c[1] = std::max(0, std::min(x0 + 1, GL_VSIDE - 1));
        d = std::max(0.0f, std::min(x - (float)c[0], 1.0f));
    };
    int m = 0, nl = 0;
    for (int wy = 0; wy < h; wy += GL_VSIDE) for (int wx = 0; wx < w; wx += GL_VSIDE) {
        const int m0 = m;
        for (int y = wy; y < std::min(wy + GL_VSIDE, h); ++y) for (int x = wx; x < std::min(wx + GL_VSIDE, w); ++x, ++m) {
            at[(size_t)y*w + x] = m;
            a->pos[m] = make_ushort2((unsigned short)(x + 1), (unsigned short)(y + 1));
            int cx[2], cy[2]; float dx, dy;
            cell(x, w, cx, dx); cell(y, h, cy, dy);
            a->lerp[m] = {{cy[0]*GL_VSIDE + cx[0], cy[0]*GL_VSIDE + cx[1], cy[1]*GL_VSIDE + cx[0], cy[1]*GL_VSIDE + cx[1]},
                          {(1 - dx)*(1 - dy), dx*(1 - dy), (1 - dx)*dy, dx*dy}};
            uint8_t *o = a->px + (size_t)m*GL_VPX;
            for (int c = 0; c < 3; ++c) for (int j = 0; j < 14; ++j) {
                const uint8_t *s = rgb + (size_t)(y*14 + j)*stride + x*42 + c;
                for (int i = 0; i < 14; ++i) *o++ = s[3*i];
            }
        }
        for (int q = m0; q < m; q += 128) a->local[nl++] = {q, std::min(128, m - q), m0, m};
    }
    for (int q = 0, i = 0; q < n; q += 128) a->global[i++] = {q, std::min(128, n - q), 0, n};
    for (int y = 0; y < rows; ++y) for (int x = 0; x < cols; ++x) {
        const int *p = &at[(size_t)(2*y)*w + 2*x];
        a->from[y*cols + x] = make_int4(p[0], p[1], p[w], p[w + 1]);
    }
    return nl;
}

#ifdef GLM_DEBUG
static void gl_v_dump(glm_engine *e, int n) {
    if (!getenv("GLV_DUMP")) return;
    static FILE *f = fopen(getenv("GLV_DUMP"), "wb");
    std::vector<float> b((size_t)n*GL_VE);
    cudaStreamSynchronize(e->st); cudaMemcpy(b.data(), e->x, b.size()*4, cudaMemcpyDeviceToHost); fwrite(b.data(), 4, b.size(), f); fflush(f);
}
#else
#define gl_v_dump(e, n) (void)0
#endif

extern "C" int glm_encode(glm_engine *e, const uint8_t *rgb, int cols, int rows) {
    gl_vision *v = e->vis;
    if (!v || cols < 1 || rows < 1 || cols > GL_VTOK || rows > GL_VTOK || cols*rows > GL_VTOK) return -1;
    GL_CK(cudaStreamSynchronize(e->st));
    v->n = 0;
    const int nl = gl_v_prepare(v->haux, rgb, cols, rows), n = 4*cols*rows, ng = (n + 127)/128;
    const cudaStream_t st = e->st;
    const size_t used = offsetof(gl_vaux, px) + (size_t)n*GL_VPX;
    GL_CK(cudaMemcpyAsync(v->aux, v->haux, used, cudaMemcpyHostToDevice, st));

    constexpr size_t B = GL_MAXB_LOW;                                         // x, h, q, g and ff do with the small buffers
    static_assert(GL_VMAX*GL_VE <= B*GL_EMBD && GL_VMAX*GL_VE/2 <= B*GL_QDIM && (size_t)GL_VMAX*GL_VF*2 <= B*GL_FF*4 && GL_VTOK <= B, "buffers");
    static_assert(GL_VMAX*GL_VE/2 <= GL_MAXB*GL_QDIM/2 && ((size_t)GL_VMAX*GL_VF*2 + gl_vroom::MAT) <= (size_t)GL_MAXB*GL_FF*4, "large buffers");
    float *x = e->x, *h = e->h;                                             // [patch][1536]
    uint2 *af = (uint2 *)e->ff;                                             // activations of the wide matrices
    uint32_t *q = (uint32_t *)e->q, *k = (uint32_t *)e->g;                  // [patch][16][96] FP16
    uint2 *a = (uint2 *)(e->small ? v->room : (char *)e->part);             // activations
    uint32_t *vv = e->small ? (uint32_t *)(v->room + gl_vroom::ACT) : e->qf;
    uint4 *w = (uint4 *)(e->small ? v->room + 2*gl_vroom::ACT : (char *)e->ff + (size_t)GL_VMAX*GL_VF*2);     // the matrix in use

    const float *patch = v->patch, *grid = v->grid;
    if (e->small) {
        float *const p = (float *)w, *const g = p + GL_VPATCH/4;
        cudaMemcpyAsync(p, patch, GL_VPATCH, cudaMemcpyHostToDevice, st); cudaMemcpyAsync(g, grid, GL_VGRID, cudaMemcpyHostToDevice, st);
        patch = p; grid = g;
    }
    gl_v_patch<<<(n + 7)/8, 192, 0, st>>>(v->aux->px, patch, h);
    gl_v_norm<<<n, 192, 0, st>>>({h, nullptr, v->pre, v->preb, grid, v->aux->lerp, nullptr, x, nullptr});
    gl_v_dump(e, n);
    const float *res = nullptr;
    for (int i = 0; i < GL_VNL; ++i) {
        const gl_vlayer &y = v->l[i];
        const bool global = i % 4 == 3 || i == GL_VNL - 1;
        const auto mul = [&](const uint8_t *m, int type, const uint2 *in, const float *bias, uint2 *act, int nin, int nout) {
            gl_v_expand(e, m, w, type, nin, nout); gl_v_matmul(e, w, in, bias, act ? nullptr : h, act, nin, nout, n); };

        gl_v_norm<<<n, 192, 0, st>>>({x, res, y.n1, y.n1b, nullptr, nullptr, x, nullptr, a});
        mul(y.q, GLF_Q4_1, a, y.qb, nullptr, GL_VE, GL_VE); gl_v_heads<<<n, 192, 0, st>>>(h, q, v->rot, v->aux->pos);
        mul(y.k, GLF_Q4_1, a, y.kb, nullptr, GL_VE, GL_VE); gl_v_heads<<<n, 192, 0, st>>>(h, k, v->rot, v->aux->pos);
        mul(y.v, GLF_Q8_0, a, y.vb, nullptr, GL_VE, GL_VE); gl_v_heads<<<n, 192, 0, st>>>(h, vv, nullptr, nullptr);
#ifdef GL_AMD
        gla_v_attend(st, dim3(GL_VH, global ? ng : nl), q, k, vv, a, global ? v->aux->global : v->aux->local);
#else
        gl_v_attn<<<dim3(GL_VH, global ? ng : nl), 256, 0, st>>>(q, k, vv, a, global ? v->aux->global : v->aux->local);
#endif
        mul(y.o, GLF_Q4_1, a, y.ob, nullptr, GL_VE, GL_VE);
        gl_v_norm<<<n, 192, 0, st>>>({x, h, y.n2, y.n2b, nullptr, nullptr, x, nullptr, a});
        gl_v_dump(e, n);
        mul(y.up, GLF_Q4_1, a, y.upb, af, GL_VE, GL_VF);
        mul(y.down, GLF_Q8_0, af, y.downb, nullptr, GL_VF, GL_VE);
        res = h;
    }
    gl_v_norm<<<n, 192, 0, st>>>({x, h, v->post, v->postb, nullptr, nullptr, nullptr, x, nullptr});
    const int m = cols*rows;
    gl_v_merge<<<m, 256, 0, st>>>(x, v->aux->from, a);
    gl_v_expand(e, v->mm[0], w, GLF_BF16, 4*GL_VE, GL_VM); gl_v_matmul(e, w, a, nullptr, nullptr, af, 4*GL_VE, GL_VM, m);
    gl_v_expand(e, v->mm[1], w, GLF_BF16, GL_VM, GL_VM);   gl_v_matmul(e, w, af, nullptr, nullptr, a, GL_VM, GL_VM, m);
    gl_v_expand(e, v->mm[2], w, GLF_BF16, GL_VM, GL_EMBD); gl_v_matmul(e, w, a, nullptr, v->out, nullptr, GL_VM, GL_EMBD, m);
    GL_CK(cudaGetLastError());
    GL_CK(cudaStreamSynchronize(st));
    v->n = m;
    return 0;
}
extern "C" int glm_image_rows(glm_engine *e, float *out) {
    if (!e->vis || !e->vis->n) return -1;
    GL_CK(cudaMemcpy(out, e->vis->out, (size_t)e->vis->n*GL_EMBD*sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int glm_prefill_image(glm_engine *e, int pos) {
    if (!e->vis || !e->vis->n || pos < 0 || pos + e->vis->n > e->ctx) return -1;
    if (gl_read(e, nullptr, e->vis->n, pos, false, e->has_draft)) return -1;
    GL_CK(cudaStreamSynchronize(e->st));
    return 0;
}

// One image, for what CUDA takes at the first use: gl_warm.
static bool gl_v_warm(glm_engine *e) {
    const std::vector<uint8_t> grey((size_t)GL_VTOK*28*28*3, 128);
    const int side = 32, rows = GL_VTOK/side;
    const bool ok = !glm_encode(e, grey.data(), side, rows) && !(GL_VTOK <= e->ctx && glm_prefill_image(e, 0));
    e->vis->n = 0;
    return gl_first(e, ok, "a first image");
}
