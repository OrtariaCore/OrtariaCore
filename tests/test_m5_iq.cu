// The packed low-bit kernels against ggml's own dequantization, in double precision, on random blocks: no model file.
#include "../cuda/mistral5/cpu.h"
#include "../cuda/mistral5/iq.h"
#include "../cuda/mistral5/pack.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
extern "C" {
#define DEQ(X) X(8, q8_0) X(11, q3_K) X(12, q4_K) X(13, q5_K) X(14, q6_K) X(16, iq2_xxs) X(17, iq2_xs) X(18, iq3_xxs) X(21, iq3_s) X(22, iq2_s) X(23, iq4_xs) X(19, iq1_s) X(29, iq1_m)
#define X(t, n) void dequantize_row_##n(const void *, float *, int64_t);
DEQ(X)
#undef X
void ggml_quantize_init(int);
struct ggml_init_params { size_t size; void *mem; bool no_alloc; };
void *ggml_init(ggml_init_params);
}
#define CK(x) do { const cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)
enum { LD = 768, FE = 4096, UNIT = 24576 };
static uint32_t rnd() { static uint32_t s = 2463534242u; s ^= s << 13; s ^= s >> 17; return s ^= s << 5; }
static uint16_t half_of() { const uint32_t e = 15 - 7 + rnd()%3; return (uint16_t)(e << 10 | (rnd() & 1023)); }   // 2^-7 .. 2^-4
template <class T> static T *dev(const std::vector<T> &v) { T *p; CK(cudaMalloc(&p, v.size()*sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice)); return p; }

struct matrix {
    int type, rows, cols; std::vector<uint8_t> raw, rec;
    matrix(int ty, int r, int c) : type(ty), rows(r), cols(c) {
        const size_t bb = m5r_block_bytes(ty), n = (size_t)r*(c/256);
        raw.resize(n*bb); rec.resize(n*bb);
        for (auto &b : raw) b = (uint8_t)(rnd() >> 11);
        for (size_t i = 0; i < n; ++i) {               // only the scales must be sane numbers
            uint8_t *b = raw.data() + i*bb; uint16_t h;
            if (ty == M5R_Q4_K) { h = half_of(); memcpy(b, &h, 2); h = half_of(); memcpy(b + 2, &h, 2); }
            else if (ty == M5R_Q8_0) for (int k = 0; k < 8; ++k) { h = half_of(); memcpy(b + 34*k, &h, 2); }
            else if (ty == M5R_BF16) for (int k = 0; k < 256; ++k) { h = (uint16_t)((rnd() & 1) << 15 | (118 + rnd()%8) << 7 | (rnd() & 127)); memcpy(b + 2*k, &h, 2); }
            else if (ty == M5R_Q5_K) { h = half_of(); memcpy(b, &h, 2); h = half_of(); memcpy(b + 2, &h, 2); }
            else if (ty == M5R_Q6_K) { h = half_of(); memcpy(b + 208, &h, 2); }
            else if (ty == M5R_Q3_K) { h = half_of(); memcpy(b + 108, &h, 2); }
            else if (ty != M5R_IQ1_M) { h = half_of(); memcpy(b, &h, 2); }
            else for (int k = 0; k < 4; ++k) { h = half_of(); b[49 + 2*k] = (uint8_t)((b[49 + 2*k] & 15) | ((h >> (4*k)) & 15) << 4); }
        }
        m5r_pack_matrix(ty, raw.data(), r, c, rec.data());
    }
    void row(int r, float *y) const {
        const uint8_t *p = raw.data() + (size_t)r*(cols/256)*m5r_block_bytes(type);
        switch (type) {
#define X(t, n) case t: dequantize_row_##n(p, y, cols); return;
        DEQ(X)
#undef X
        }
        for (int i = 0; i < cols; ++i) { const uint32_t v = (uint32_t)(p[2*i] | p[2*i + 1] << 8) << 16; memcpy(y + i, &v, 4); }
    }
};
// integers -127..127 over 16 with a 127 in each block of 32: quantizing them on 8 bits loses nothing
static std::vector<float> input(size_t n) {
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) x[i] = (i % 32 == 7 ? 127.0f : (float)((int)(rnd()%255) - 127))/16.0f;
    return x;
}
static double dot(const std::vector<float> &y, const float *x) { double a = 0; for (size_t i = 0; i < y.size(); ++i) a += (double)y[i]*x[i]; return a; }
static int failed;
static void verdict(const char *what, int type, int extra, double e, double limit, bool same) {
    const bool ok = e <= limit && same; failed += !ok;
    printf("%-8s type %2d %4d  error %.1e%s %s\n", what, type, extra, e, same ? "" : "  ROW 0 DIFFERS WITH THE BATCH", ok ? "ok" : "FAILED");
}

static void dense(int type, int rows, int cols) {
    const matrix m(type, rows, cols); const auto x = input((size_t)12*cols);
    uint8_t *w = dev(m.rec); float *X = dev(x), *O = dev(std::vector<float>((size_t)12*rows));
    std::vector<double> ref((size_t)12*rows); std::vector<float> y(cols); double top = 0;
    for (int r = 0; r < rows; ++r) { m.row(r, y.data()); for (int t = 0; t < 12; ++t) top = fmax(top, fabs(ref[(size_t)t*rows + r] = dot(y, &x[(size_t)t*cols]))); }
    std::vector<float> first;
    for (int T : {1, 2, 3, 4, 12}) {
        const m5iq_part p = {w, O, type, rows}; std::vector<float> o((size_t)T*rows); double e = 0;
        if (!m5iq_dense(1, &p, X, T, cols, 0)) { printf("dense type %d: no kernel\n", type); failed++; break; }
        CK(cudaMemcpy(o.data(), O, o.size()*4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < o.size(); ++i) e = fmax(e, fabs(o[i] - ref[i]));
        if (T == 1) first = o;
        verdict("dense", type, T, e/top, 2e-6, (T > 4 && type != M5R_BF16) || !memcmp(first.data(), o.data(), rows*4));   // prompts have their own kernels, with other bits but for BF16
    }
    cudaFree(w); cudaFree(X); cudaFree(O);
}

// Prompts, 128 columns a block instead of 64, and the blocks in the other order: the same bits.
static void wide(int type, int cols) {
    enum { T = 120, R = 256 };
    const matrix m(type, R, cols); const auto x = input((size_t)T*cols);
    uint8_t *w = dev(m.rec); float *X = dev(x), *O = dev(std::vector<float>((size_t)T*R)); std::vector<float> o[4]; bool same = true;
    for (int k = 0; k < 4; ++k) {
        const m5iq_part p = {w, O, type, R}; o[k].resize((size_t)T*R); m5iq_wide(k & 1 ? 64 : 0); m5iq_across(k >> 1);
        CK(cudaMemset(O, 0, o[k].size()*4));
        if (!m5iq_dense(1, &p, X, T, cols, 0)) { printf("wide type %d: no kernel\n", type); failed++; }
        CK(cudaMemcpy(o[k].data(), O, o[k].size()*4, cudaMemcpyDeviceToHost));
        same = same && !memcmp(o[0].data(), o[k].data(), o[0].size()*4);
    }
    m5iq_wide(0); m5iq_across(0);
    verdict("wide", type, cols, 0, 0, same);
    cudaFree(w); cudaFree(X); cudaFree(O);
}

// Blocks of a draft: 1 to 8 tokens together, two matrices of the same input; each token has the bits it has alone.
static void together(int type, int cols) {
    const int R = 512; const matrix m(type, R, cols), z(M5R_BF16, 64, cols); const auto x = input((size_t)8*cols);
    uint8_t *w = dev(m.rec), *v = dev(z.rec); float *X = dev(x), *O = dev(std::vector<float>((size_t)8*(R + 64)));
    std::vector<float> alone, y(cols); double top = 0, e = 0; bool same = true;
    const auto run = [&](const float *in, int T) {
        const m5iq_part p[2] = {{w, O, type, R}, {v, O + 8*R, M5R_BF16, 64}}; std::vector<float> o((size_t)8*(R + 64));
        if (!m5iq_dense_rows(2, p, in, T, cols, 0)) { printf("rows type %d: no kernel\n", type); failed++; }
        CK(cudaMemcpy(o.data(), O, o.size()*4, cudaMemcpyDeviceToHost)); return o;
    };
    std::vector<std::vector<float>> one; for (int t = 0; t < 8; ++t) one.push_back(run(X + (size_t)t*cols, 1));
    for (int r = 0; r < R; ++r) { m.row(r, y.data()); for (int t = 0; t < 8; ++t) { const double ref = dot(y, &x[(size_t)t*cols]); top = fmax(top, fabs(ref)); e = fmax(e, fabs(one[t][r] - ref)); } }
    for (int T = 2; T <= 8; ++T) { const auto o = run(X, T); for (int t = 0; t < T; ++t) same = same && !memcmp(&o[(size_t)t*R], one[t].data(), R*4) && !memcmp(&o[(size_t)8*R + t*64], &one[t][(size_t)8*R], 64*4); }
    verdict("rows", type, cols, e/top, 2e-6, same);
    cudaFree(w); cudaFree(v); cudaFree(X); cudaFree(O);
}

// 2048 rows of 6144 columns, 8 tokens: DS4_IQ_TALL=0 gives the time by 4 columns
static void tall_time(int type) {
    enum { R = 2048, C = 6144, N = 200 };
    const matrix m(type, R, C); uint8_t *w = dev(m.rec); float *X = dev(input((size_t)8*C)), *O = dev(std::vector<float>((size_t)8*R));
    const m5iq_part p = {w, O, type, R}; cudaEvent_t a, b; float ms = 0; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < N + 10; ++i) { if (i == 10) CK(cudaEventRecord(a)); if (!m5iq_dense_rows(1, &p, X, 8, C, 0)) { failed++; break; } }
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b));
    printf("rows     type %2d 6144 columns, 8 tokens, int8 included: %.1f us\n", type, 1e3f*ms/N);
    cudaEventDestroy(a); cudaEventDestroy(b); cudaFree(w); cudaFree(X); cudaFree(O);
}

// `h` as the kernels keep it: 8 bits, one scale for 32 activations
static void squash(std::vector<double> &h) {
    for (size_t b = 0; b < h.size(); b += 32) {
        double m = 0; for (int i = 0; i < 32; ++i) m = fmax(m, h[b + i]);
        if (m > 0) for (int i = 0; i < 32; ++i) h[b + i] = rint(h[b + i]*127/m)*m/127;
    }
}
static void experts(int ut, int dt) {
    enum { NE = 6, K = 4 };
    const matrix u(ut, NE*FE, LD), d(dt, NE*LD, FE); const float clamp = 16.0f;
    const size_t ub = u.rec.size()/NE, db = d.rec.size()/NE; if (ub % UNIT || db % UNIT) { failed++; return; }
    uint8_t *U = dev(u.rec), *D = dev(d.rec); auto x = input((size_t)4*LD); for (auto &v : x) v /= 64;
    float *X = dev(x), *O = dev(std::vector<float>((size_t)4*K*LD)); uint8_t *H = dev(std::vector<uint8_t>((size_t)4*K*(FE + 1024)));
    std::vector<double> ref((size_t)4*K*LD); std::vector<float> yu(LD), first; double top = 0;
    const auto expert = [](int t, int k) { return k < 2 ? k : 2 + (t + k) % (NE - 2); };       // two shared, two of their own
    std::vector<float> W((size_t)NE*FE*LD), V((size_t)NE*LD*FE);
    for (int r = 0; r < NE*FE; ++r) u.row(r, &W[(size_t)r*LD]);
    for (int r = 0; r < NE*LD; ++r) d.row(r, &V[(size_t)r*FE]);
    for (int t = 0; t < 4; ++t) for (int k = 0; k < K; ++k) {
        const int e = expert(t, k); std::vector<double> h(FE);
        for (int r = 0; r < FE; ++r) { double a = 0; for (int i = 0; i < LD; ++i) a += (double)W[((size_t)e*FE + r)*LD + i]*x[(size_t)t*LD + i]; a = clamp*tanh(a/clamp); h[r] = a > 0 ? a*a : 0; }
        squash(h);
        for (int r = 0; r < LD; ++r) { double a = 0; for (int i = 0; i < FE; ++i) a += (double)V[((size_t)e*LD + r)*FE + i]*h[i]; top = fmax(top, fabs(ref[((size_t)t*K + k)*LD + r] = a)); }
    }
    for (int T : {1, 2, 3, 4}) {
        const int mj = T*K; std::vector<int> J(4 + mj*4 + T*K, 0); int nj = 0, np = 0;
        for (int e = 0; e < NE; ++e) {
            int n = 0; for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) if (expert(t, k) == e) J[4 + mj*4 + np + n++] = t*K + k;
            if (!n) continue;
            int *j = &J[4 + nj++*4]; j[0] = (int)(e*(ub/UNIT)); j[1] = (int)(e*(db/UNIT)); j[2] = n; j[3] = np; np += n;
        }
        J[0] = nj; int *jd = dev(J); std::vector<float> o((size_t)T*K*LD); double e = 0;
        if (!m5iq_experts(jd, mj, U, D, ut, dt, X, H, O, T, K, clamp, 0)) { printf("experts %d %d: no kernel\n", ut, dt); failed++; break; }
        CK(cudaMemcpy(o.data(), O, o.size()*4, cudaMemcpyDeviceToHost)); cudaFree(jd);
        for (size_t i = 0; i < o.size(); ++i) e = fmax(e, fabs(o[i] - ref[i]));
        if (T == 1) first = o;
        verdict("experts", ut, dt*10 + T, e/top, 2e-3, !memcmp(first.data(), o.data(), first.size()*4));   // a tie may round the other way in h
        if (!m5cpu_known(ut) || !m5cpu_known(dt)) continue;
        // the processor, against the card with the clamp both compute alike
        jd = dev(J);
        if (!m5iq_experts(jd, mj, U, D, ut, dt, X, H, O, T, K, -clamp, 0)) { failed++; break; }
        CK(cudaMemcpy(o.data(), O, o.size()*4, cudaMemcpyDeviceToHost)); cudaFree(jd);
        std::vector<int8_t> q((size_t)T*LD); std::vector<float> s((size_t)T*(LD/32)*2, 0.0f), y((size_t)T*K*LD);
        for (size_t b = 0; b < q.size(); b += 32) {
            float m = 0; for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(x[b + i]));
            s[b/16] = m*(1.0f/127.0f); for (int i = 0; i < 32; ++i) q[b + i] = (int8_t)rintf(x[b + i]*(127.0f/m));
        }
        std::vector<m5cpu_job> c(nj); volatile int done = 0; static int turn; ++turn;
        for (int i = 0; i < nj; ++i) { const int *j = &J[4 + i*4]; c[i] = {u.rec.data() + (size_t)j[0]*UNIT, d.rec.data() + (size_t)j[1]*UNIT, j[2], &J[4 + mj*4 + j[3]]}; }
        m5cpu_start(3); m5cpu_go(c.data(), nj, ut, dt, q.data(), s.data(), K, clamp, y.data(), &done, turn); m5cpu_wait();
        size_t bad = done != turn; double worst = 0;
        for (size_t i = 0; i < y.size(); ++i) { bad += !!memcmp(&y[i], &o[i], 4); worst = fmax(worst, fabs(y[i] - o[i])/top); }
        printf("cpu      type %2d %4d  %zu values differ from the card's, by %.1e %s\n", ut, dt*10 + T, bad, worst, bad ? "FAILED" : "ok"); failed += !!bad;
    }
    for (void *p : {(void *)U, (void *)D, (void *)X, (void *)O, (void *)H}) cudaFree(p);
}

// The experts of a prompt: NE of them, of 1 to 70 pairs each, in a scattered order, with a map of slots.
static void prompt_experts(int ut, int dt) {
    enum { NE = 5, T = 60 };
    const matrix u(ut, NE*FE, LD), d(dt, NE*LD, FE); const float clamp = 16.0f;
    const std::vector<int> bounds = {0, 1, 10, 49, 49, 119}, xmap = {3, 0, 4, 1, 2}; const int n = bounds.back();
    auto x = input((size_t)T*LD); for (auto &v : x) v /= 64;
    std::vector<int> src(n), dst(n); for (int i = 0; i < n; ++i) { src[i] = (int)(rnd() % T); dst[i] = (int)((i*37 + 5) % n); }
    std::vector<double> ref((size_t)n*LD); std::vector<float> y(LD), z(FE); double top = 0, e = 0;
    std::vector<std::vector<double>> h(n, std::vector<double>(FE));
    for (int s = 0; s < NE; ++s) {
        for (int r = 0; r < FE; ++r) { u.row(xmap[s]*FE + r, y.data()); for (int i = bounds[s]; i < bounds[s + 1]; ++i) { const double a = clamp*tanh(dot(y, &x[(size_t)src[i]*LD])/clamp); h[i][r] = a > 0 ? a*a : 0; } }
        for (int i = bounds[s]; i < bounds[s + 1]; ++i) squash(h[i]);
        for (int r = 0; r < LD; ++r) { d.row(xmap[s]*LD + r, z.data()); for (int i = bounds[s]; i < bounds[s + 1]; ++i) { double a = 0; for (int k = 0; k < FE; ++k) a += (double)z[k]*h[i][k]; top = fmax(top, fabs(ref[(size_t)dst[i]*LD + r] = a)); } }
    }
    uint8_t *U = dev(u.rec), *D = dev(d.rec), *H = dev(std::vector<uint8_t>((size_t)(n + 7)*(FE + 1024))); float *X = dev(x), *O = dev(std::vector<float>((size_t)n*LD));
    int *S = dev(src), *G = dev(dst), *B = dev(bounds), *M = dev(xmap); std::vector<float> o((size_t)n*LD);
    if (!m5iq_batch_begin(X, T, 0) || !m5iq_batch(U, D, ut, dt, S, G, B, M, n, NE, 70, H, O, clamp, 0)) { printf("prompt experts %d %d: no kernel\n", ut, dt); failed++; }
    CK(cudaMemcpy(o.data(), O, o.size()*4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < o.size(); ++i) e = fmax(e, fabs(o[i] - ref[i]));
    std::vector<float> again(o.size()); m5iq_wide(64); m5iq_across(1);
    CK(cudaMemset(O, 0, o.size()*4));
    if (!m5iq_batch_begin(X, T, 0) || !m5iq_batch(U, D, ut, dt, S, G, B, M, n, NE, 70, H, O, clamp, 0)) failed++;
    CK(cudaMemcpy(again.data(), O, o.size()*4, cudaMemcpyDeviceToHost)); m5iq_wide(0); m5iq_across(0);
    verdict("prompt", ut, dt, e/top, 2e-3, !memcmp(o.data(), again.data(), o.size()*4));
    for (void *p : {(void *)U, (void *)D, (void *)X, (void *)O, (void *)H, (void *)S, (void *)G, (void *)B, (void *)M}) cudaFree(p);
}

// Experts that are all on the card: the table made there, against that of m5_packed_jobs() in ds4.c.
static void places() {
    std::vector<int> at(1024), pick(60), J(364); for (int i = 0; i < 1024; ++i) at[i] = i*7 + 3;
    int *P = dev(at), *I = dev(pick), *D = dev(J), *R = dev(std::vector<int>(4, 0)); int bad = 0, n = 0;
    m5iq_route r = {}; r.idx = I; r.places = P;
    for (int K : {1, 7, 8, 15}) for (int T = 1; T <= 4; ++T) for (int turn = 0; turn < 25; ++turn, ++n) {
        const int total = T*K, among = turn < 5 ? 15 : turn < 15 ? 24 : 512;
        for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) {       // a token never has the same expert twice
            int e; bool again; do { e = (int)(rnd() % among); again = false; for (int j = 0; j < k; ++j) again |= pick[t*K + j] == e; } while (again);
            pick[t*K + k] = e;
        }
        std::vector<int> want(4 + 5*total, 0), got(want.size()); int jobs = 0, pairs = 0;
        for (int i = 0; i < total; ++i) {
            int j = 0; while (pick[j] != pick[i]) ++j;
            if (j < i) continue;
            int *w = &want[4 + 4*jobs++]; w[0] = at[2*pick[i]]; w[1] = at[2*pick[i] + 1]; w[3] = pairs;
            for (j = i; j < total; ++j) if (pick[j] == pick[i]) want[4 + 4*total + pairs++] = j;
            w[2] = pairs - w[3];
        }
        want[0] = jobs; r.K = K;
        CK(cudaMemcpy(I, pick.data(), total*4, cudaMemcpyHostToDevice)); CK(cudaMemset(D, 0, J.size()*4));
        if (!m5iq_order(&r, M5R_Q8_0, T, false, I, D, 4 + 5*total, R, 0)) { bad++; break; }
        CK(cudaMemcpy(got.data(), D, got.size()*4, cudaMemcpyDeviceToHost)); bad += got != want;
    }
    printf("places   %d tables made on the card, %d differ %s\n", n, bad, bad ? "FAILED" : "ok"); failed += bad;
    cudaFree(P); cudaFree(I); cudaFree(D); cudaFree(R);
}

int main() {
    const int low[] = {M5R_Q3_K, M5R_IQ1_S, M5R_IQ1_M, M5R_IQ2_XXS, M5R_IQ2_XS, M5R_IQ2_S, M5R_IQ3_XXS, M5R_IQ3_S};
    ggml_init({1 << 20, 0, false});                    // fills the half to float table
    for (int t : low) ggml_quantize_init(t);
    size_t b; if (!m5iq_reserve(1024, 4096, &b)) return 1;       // the slots of a decoded layer too
    places();
    for (int t : low) dense(t, 512, 1024);
    for (int t : {M5R_IQ4_XS, M5R_Q4_K, M5R_Q5_K, M5R_Q6_K, M5R_Q8_0, M5R_BF16}) for (int c : {1024, 3072}) dense(t, 512, c);
    for (int t : {M5R_IQ4_XS, M5R_Q4_K, M5R_Q5_K, M5R_Q6_K, M5R_Q8_0}) for (int c : {1024, 2048, 4096}) together(t, c);
    for (int t : {M5R_Q4_K, M5R_Q8_0}) { together(t, 6144); tall_time(t); }
    for (int t : low) wide(t, 1024);
    for (int t : {M5R_IQ4_XS, M5R_Q4_K, M5R_Q5_K, M5R_Q6_K, M5R_Q8_0}) wide(t, 2048);
    for (int i = 0; i < 8; ++i) experts(low[i], low[(i + 1) % 8]);
    experts(M5R_Q3_K, M5R_Q3_K);
    for (int i = 0; i < 8; ++i) prompt_experts(low[i], low[(i + 1) % 8]);
    printf(failed ? "%d FAILED\n" : "all good\n", failed);
    return failed != 0;
}
