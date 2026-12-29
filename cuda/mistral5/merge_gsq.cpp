// Builds a Mistral 5 GGUF for the packed low-bit kernels from two files of the same model:
//   ours   metadata, names, norms and gates, token embedding, MTP draft (its matrices repacked too)
//   gsq    every other quantized matrix of a GSQ GGUF (llama.cpp names), repacked by pack.h without any loss
//
//   g++ -O3 -fopenmp -std=c++17 -o merge_gsq cuda/mistral5/merge_gsq.cpp && ./merge_gsq ours.gguf gsq.gguf out.gguf
//
// The rows of the GDP keys, values and betas go from [set][head][n] to [head][set][n].
#include "pack.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static void die(const std::string &s) { fprintf(stderr, "merge_gsq: %s\n", s.c_str()); exit(1); }
struct tensor { std::string name; std::vector<uint64_t> ne; uint32_t type; uint64_t off, rows; };
struct gguf {
    const uint8_t *p; uint64_t size, pos = 0, kv0, kv1, data, align = 32, nkv; std::vector<tensor> t; std::map<std::string, int> by;
    template <class T> T get() { if (pos + sizeof(T) > size) die("truncated header"); T v; memcpy(&v, p + pos, sizeof v); pos += sizeof v; return v; }
    std::string str() { const uint64_t n = get<uint64_t>(); if (n > size - pos) die("truncated string"); std::string s((const char *)p + pos, n); pos += n; return s; }
    void skip(uint32_t type) {
        static const int w[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (type == 8) { str(); return; }
        if (type == 9) { const uint32_t e = get<uint32_t>(); const uint64_t n = get<uint64_t>(); for (uint64_t i = 0; i < n; ++i) skip(e); return; }
        if (type > 12) die("unknown metadata type");
        pos += w[type];
    }
    explicit gguf(const char *path) {
        const int fd = open(path, O_RDONLY); struct stat st; if (fd < 0 || fstat(fd, &st)) die(std::string("cannot open ") + path);
        size = st.st_size; p = (const uint8_t *)mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0); if (p == MAP_FAILED) die("mmap");
        if (memcmp(p, "GGUF", 4)) die("not a GGUF file");
        pos = 8;
        const uint64_t nt = get<uint64_t>(); nkv = get<uint64_t>(); kv0 = pos;
        for (uint64_t i = 0; i < nkv; ++i) { const std::string k = str(); const uint32_t ty = get<uint32_t>(); if (k == "general.alignment" && ty == 4) { memcpy(&align, p + pos, 4); } skip(ty); }
        kv1 = pos;
        for (uint64_t i = 0; i < nt; ++i) { tensor x; x.name = str(); x.ne.resize(get<uint32_t>()); x.rows = 1; for (size_t d = 0; d < x.ne.size(); ++d) { x.ne[d] = get<uint64_t>(); if (d) x.rows *= x.ne[d]; } x.type = get<uint32_t>(); x.off = get<uint64_t>(); by[x.name] = (int)t.size(); t.push_back(x); }
        data = (pos + align - 1)/align*align;
    }
};
// bytes of a row
static uint64_t row_bytes(const tensor &t) {
    const uint64_t n = t.ne[0];
    if (t.type == 0) return 4*n;
    if (t.type == 30) return 2*n;
    if (t.type == 11) return n/256*110;
    if (t.type == 8) return n/32*34;
    if (n % 256 || !m5r_block_bytes(t.type)) die("unsupported type for " + t.name);
    return n/256*m5r_block_bytes(t.type);
}
static std::string gsq_name(const std::string &n) {
    static const std::map<std::string, std::string> own = {{"gdp_q", "attn_q"}, {"gdp_k", "attn_k"}, {"gdp_v", "attn_v"}, {"gdp_gate", "attn_gate"}, {"gdp_out", "attn_output"}, {"gdp_decay", "ssm_alpha"},
        {"gdp_beta", "ssm_beta"}, {"moe_down_proj", "ffn_latent_down"}, {"moe_up_proj", "ffn_latent_up"}, {"idx_wq_b", "indexer.attn_q_b"}, {"idx_wk", "indexer.attn_k"}, {"idx_weights", "indexer.proj"}};
    if (n.compare(0, 4, "blk.")) return n;
    const size_t a = n.find('.', 4), b = n.find('.', a + 1);
    const int l = atoi(n.c_str() + 4), g = l < 2 ? 0 : l < 4 ? 1 : l < 40 ? l - 2 : l < 42 ? 38 : 39;   // blocks 0-3 and 40-43 are two by two one layer
    const std::string k = n.substr(a + 1, b - a - 1); const auto it = own.find(k);
    return "blk." + std::to_string(g) + "." + (it == own.end() ? k : it->second) + n.substr(b);
}

int main(int argc, char **argv) {
    if (argc != 4) die("usage: merge_gsq ours.gguf gsq.gguf out.gguf");
    gguf A(argv[1]), B(argv[2]);
    struct plan { const tensor *src; const gguf *g; uint32_t type; uint64_t off, bytes; int group; uint64_t pad; };   // pad: rows of zeros at the end
    std::vector<plan> P; uint64_t off = 0, moved = 0;
    for (const tensor &a : A.t) {
        plan p{&a, &A, a.type, 0, 0, 0, 0};
        const bool draft = !a.name.compare(0, 4, "mtp.");
        if (a.type != 0 && !draft && a.name != "token_embd.weight") {
            const auto it = B.by.find(gsq_name(a.name)); if (it == B.by.end()) die("missing " + gsq_name(a.name));
            const tensor &b = B.t[it->second]; if (b.ne != a.ne) die("shape of " + a.name);
            p.src = &b; p.g = &B; p.type = M5R_BASE + (b.type == 0 ? 30 : b.type); ++moved;
            p.group = a.name.find("gdp_k.") != std::string::npos ? 128 : a.name.find("gdp_v.") != std::string::npos ? 64 : a.name.find("gdp_beta.") != std::string::npos ? 1 : 0;
            if (p.type != M5R_BASE + 30 && b.rows % 32) die("rows of " + a.name);
        }
        if (draft && a.type != 0) {
            if (!m5r_block_bytes(a.type) || a.ne[0] % 256) die("unsupported type for " + a.name);
            p.type = M5R_BASE + a.type; p.pad = (32 - a.rows % 32) % 32;
            if (p.pad && a.ne.size() != 2) die("rows of " + a.name);
        }
        p.bytes = row_bytes(*p.src)*(p.src->rows + p.pad)/(p.src->type == 0 && p.type != 0 ? 2 : 1);
        p.off = off; off = (off + p.bytes + A.align - 1)/A.align*A.align; P.push_back(p);
    }
    std::string h((const char *)A.p, 8); const auto put = [&](const void *v, size_t n) { h.append((const char *)v, n); };
    const uint64_t nt = A.t.size(); put(&nt, 8); put(&A.nkv, 8); h.append((const char *)A.p + A.kv0, A.kv1 - A.kv0);
    for (size_t i = 0; i < nt; ++i) {
        const tensor &a = A.t[i]; const uint64_t n = a.name.size(); put(&n, 8); h += a.name; const uint32_t nd = a.ne.size(); put(&nd, 4); std::vector<uint64_t> ne = a.ne; if (P[i].pad) ne[1] += P[i].pad; put(ne.data(), 8*nd); put(&P[i].type, 4); put(&P[i].off, 8);
    }
    h.resize((h.size() + A.align - 1)/A.align*A.align);
    const int fd = open(argv[3], O_RDWR | O_CREAT | O_EXCL, 0644); if (fd < 0) die("cannot create the output (it must not exist)");
    if (posix_fallocate(fd, 0, h.size() + off)) die("no room on the disk");
    if (pwrite(fd, h.data(), h.size(), 0) != (ssize_t)h.size()) die("write");
    const uint64_t base = h.size(); bool bad = false;
    for (const plan &p : P) {
        const tensor &t = *p.src; const uint8_t *s = p.g->p + p.g->data + t.off; const uint64_t rb = row_bytes(t);
        const uint64_t chunk = 1024, nc = (t.rows + chunk - 1)/chunk;                    // 1024 rows at a time
        #pragma omp parallel for schedule(dynamic) reduction(|| : bad)
        for (uint64_t c = 0; c < nc; ++c) {
            const uint64_t r0 = c*chunk; uint64_t n = std::min(chunk, t.rows - r0); std::vector<uint8_t> in, out; const uint8_t *q = s + r0*rb;
            if (p.group) {
                in.resize(n*rb); q = in.data(); const uint64_t g = p.group, H = t.rows/(3*g);
                for (uint64_t i = 0; i < n; ++i) { const uint64_t r = r0 + i, src = ((r/g) % 3)*H*g + r/(3*g)*g + r % g; memcpy(&in[i*rb], s + src*rb, rb); }
            }
            uint64_t ob = rb;
            if (p.pad && c == nc - 1) { in.assign((n + p.pad)*rb, 0); memcpy(in.data(), q, n*rb); q = in.data(); n += p.pad; }
            if (p.type >= M5R_BASE && t.type == 0) {                                      // F32 holding BF16 numbers
                ob = rb/2; out.resize(n*ob);
                for (uint64_t i = 0; i < n*t.ne[0]; ++i) { if (q[4*i] || q[4*i + 1]) bad = true; memcpy(&out[2*i], q + 4*i + 2, 2); }
                in.swap(out); q = in.data();
            }
            if (p.type >= M5R_BASE) { out.resize(n*ob); m5r_pack_matrix(p.type - M5R_BASE, q, n, t.ne[0], out.data()); q = out.data(); }
            for (uint64_t d = 0; d < n*ob;) { const ssize_t w = pwrite(fd, q + d, n*ob - d, base + p.off + r0*ob + d); if (w <= 0) { bad = true; break; } d += w; }
        }
        if (bad) die("failed on " + t.name);
        if (t.rows*rb >= 1 << 20) madvise((void *)((uintptr_t)s & ~4095ull), t.rows*rb, MADV_DONTNEED);
    }
    if (fsync(fd) || close(fd)) die("write");
    printf("%s: %zu tensors, %zu from %s, %.2f GB\n", argv[3], (size_t)nt, (size_t)moved, argv[2], (base + off)/1e9);
}
