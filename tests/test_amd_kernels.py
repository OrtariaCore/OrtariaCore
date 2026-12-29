#!/usr/bin/env python3
"""The packed kernels of Radeon cards, without a card: test_amd_kernels.py <directory of libggml-base.so> [part ...]

The text of cuda/mistral5, cuda/qwen4 and rocm is compiled for the processor, for RDNA2, RDNA3 and RDNA4 (tests/amd_on_cpu), and
tests/test_amd_kernels.cpp runs it.  Then faults are put in a copy of that text, one at a time: each must make the test fail.
"""
import concurrent.futures, os, re, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATIONS = {"RDNA2": [], "RDNA3": ["-D__GFX11__"], "RDNA4": ["-D__GFX12__"]}
PARTS = ["unpack", "others", "experts", "prompt", "floats", "dense", "attention", "nemo_experts", "nemo_keys", "nemo_attention", "products"]
TILES_ONLY = ("dense", "attention", "nemo_attention")        # nothing to run on RDNA2


def cut_nemo(to):
    s = open(os.path.join(ROOT, "ds4_mistral5_cuda.cuh")).read()                # what tests/amd_nemo.h needs of that file
    cut = lambda a, b: s[s.index(a):s.index(b, s.index(a))]
    open(to, "w").write(cut("#define M5_ATTN_DEC_SPLIT", "\n") + "\n" + cut("template<typename KVT>\n__device__ __forceinline__ float m5_kv_ld(", "\n\n") +
        "\n" + cut("__global__ void __launch_bounds__(256) attn_mqa_dec_reduce_kernel(", "\n}\n") + "\n}\n")


def tree(to):
    for d in ("cuda/mistral5", "cuda/qwen4", "rocm", "tests/amd_on_cpu", "tests/cuda_on_cpu"):
        shutil.copytree(os.path.join(ROOT, d), os.path.join(to, d), ignore=shutil.ignore_patterns("*.o", "*.cu"))
    os.makedirs(os.path.join(to, "cuda/mmq"))
    for f in ("cuda/mmq/ggml-common.h", "tests/test_amd_kernels.cpp", "tests/amd_experts.h", "tests/amd_attention.h", "tests/amd_nemo.h"):
        shutil.copy(os.path.join(ROOT, f), os.path.join(to, f))
    cut_nemo(os.path.join(to, "tests/nemo_cut.cuh"))
    for d in ("cuda/mistral5", "cuda/qwen4", "rocm"):       # a launch is not C++; the test launches by itself
        for f in os.listdir(os.path.join(to, d)):
            p = os.path.join(to, d, f)
            if p.endswith(".cuh") and (d != "rocm" or f in ("qx_amd.cuh", "m5_dsa_amd.cuh")):
                s = open(p).read()                          # and the memory of a block that a launch sizes gets a size
                s = re.sub(r"extern __shared__ ([^;]*?)\[\];", r"__shared__ \1[1 << 16];", s)
                open(p, "w").write(re.sub(r"<<<.*?>>>", "", s, flags=re.S))


def build(d, flags, lib):
    out = os.path.join(d, "run")
    r = subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-mavx2", "-mfma", "-mf16c", "-ffp-contract=off", "-w", "-fpermissive", "-U_FORTIFY_SOURCE", *flags,
                        "-Itests/amd_on_cpu", "-I.", "-o", out, "tests/test_amd_kernels.cpp", "-L" + lib, "-lggml-base", "-Wl,-rpath," + lib], cwd=d, capture_output=True, text=True)
    if r.returncode:
        sys.exit("does not compile:\n" + r.stderr[:6000])
    return out


def change(path, find, by, count=1):
    def f(d):
        p = os.path.join(d, path); s = open(p).read(); assert find in s, (path, find)
        open(p, "w").write(s.replace(find, by, count))
    return f


def both(*faults):
    return lambda d: [f(d) for f in faults]


def table(name, entry):                                     # one bit of one entry of a grid
    def f(d):
        p = os.path.join(d, "cuda/mmq/ggml-common.h"); s = open(p).read()
        at = re.search(r"GGML_TABLE_BEGIN\(\w+, " + name + r",", s).end(); n = list(re.finditer(r"0x[0-9a-fA-F]+", s[at:at + 60000]))[entry]
        v = int(n.group(), 16) ^ 2
        open(p, "w").write(s[:at + n.start()] + hex(v) + s[at + n.end():])
    return f


MATH, IQ, QX, TILES, BATCH = "rocm/ds4_amd_math.cuh", "cuda/mistral5/iq.cuh", "rocm/qx_amd.cuh", "rocm/ds4_amd_tiles.cuh", "rocm/iq_batch_amd.cuh"
ATTENTION = "rocm/qwen4_attention_amd.cuh"
NEMO, KEYS, NEAR = "rocm/m5_attention_amd.cuh", "rocm/m5_dsa_amd.cuh", "cuda/mistral5/dsa_half.cuh"
OWN = "rocm/ds4_amd_products.cuh"
ROWS = "cuda/mistral5/iq_batch.cuh"
FAULTS = [("a bit of the table of IQ2_XXS", table("iq2xxs_grid", 201), [], "unpack"), ("a bit of the table of IQ2_S", table("iq2s_grid", 777), [], "unpack"),
          ("a bit of the table of IQ3_XXS", table("iq3xxs_grid", 99), [], "unpack"),
          ("a sign in the wrong place", change(IQ, "0x00204081u", "0x00204101u"), [], "unpack"), ("the eighth sign", change(IQ, "__popc(k & 127u) << 3", "__popc(k & 63u) << 3"), [], "unpack"),
          ("a negative weight one too small", change(IQ, "g.y += f.y & 0x01010101u;", "g.y += f.y & 0x01010100u;"), [], "unpack"),
          ("a sum left out by blocks of 4 waves", change(QX, "for (int r = warp; r < 8; r += NW)", "for (int r = warp; r < (NW == 4 ? 7 : 8); r += NW)"), [], "experts"),
          ("the rows of RDNA3", change(TILES, "return 2*l + (lane >> 4);", "return l + 8*(lane >> 4);"), ["-D__GFX11__"], "prompt"),
          ("the rows of RDNA4", change(TILES, "return l + 8*(lane >> 4);", "return 2*l + (lane >> 4);"), ["-D__GFX12__"], "prompt"),
          ("the halves a lane gives on RDNA4", change(TILES, "? (lane >> 4)*4 : 0", "? 0 : 0"), ["-D__GFX12__"], "dense"),
          ("the halves a lane gives in attention", change(TILES, "? (lane >> 4)*4 : 0", "? 0 : 0"), ["-D__GFX12__"], "attention"),
          ("the values of two keys exchanged", change(ATTENTION, "(w[0][m] & 0xFFFFu) | w[1][m] << 16", "(w[1][m] & 0xFFFFu) | w[0][m] << 16"), ["-D__GFX11__"], "attention"),
          ("a neighbour's key read by both", change(ATTENTION, "seen[i] = on[key] >> who & 1;", "seen[i] = on[key];"), ["-D__GFX11__"], "attention"),
          ("BF16: a kept row read twice", change("cuda/mistral5/iq_batch.cuh", "mine + min(row + i, rows - 1)*32", "mine + min(row + (i & 6), rows - 1)*32"), [], "floats"),
          ("the late experts never run", change(IQ, "return turn && (turn == 2) != (J->j[i].cnt >= JOB_LATE);", "return turn && J->j[i].cnt >= JOB_LATE;"), [], "nemo_experts"),
          ("the mark of a late expert left in its count", change(IQ, "j.cnt &= JOB_LATE - 1;", ";"), [], "nemo_experts"),
          ("NemoChonk: two values exchanged", change(NEMO, "(x & 0xFFFFu) | y << 16;", "(y & 0xFFFFu) | x << 16;"), ["-D__GFX11__"], "nemo_attention"),
          ("NemoChonk: sums not brought to the new peak", change(NEMO, "result[i].x[l]*was", "result[i].x[l]"), ["-D__GFX12__"], "nemo_attention"),
          ("NemoChonk: half of the numbers of a key", change(NEMO, "const uint32_t half = warp >> 1,", "const uint32_t half = 0,"), ["-D__GFX11__"], "nemo_attention"),
          ("NemoChonk: a part starts at the wrong key", change(NEMO, "split*32u, M5_ATTN_DEC_SPLIT*32u", "split*32u, M5_ATTN_DEC_SPLIT*16u"), ["-D__GFX11__"], "nemo_attention"),
          ("a key near the threshold keeps the score of the tiles", change(NEAR, "cand[i].x = f32_to_ord(s);", "cand[i].x = f32_to_ord(sc[cand[i].y]);"), ["-D__GFX11__"], "nemo_keys"),
          ("the scales of the keys one tile off", change(KEYS, "acc[l] * ss[at]", "acc[l] * ss[at ^ 16u]"), ["-D__GFX12__"], "nemo_keys"),
          # a value that is not a number, the same bits for every shape of launch: only the comparison with double precision can see it
          ("a result of an expert that is not a number", change(QX, "= acc[k] + f[(k*NW + warp + 1)*32 + lane];", "= tile == 5 && lane == 7 ? __uint_as_float(0x7FC00000u) : acc[k] + f[(k*NW + warp + 1)*32 + lane];"), [], "experts"),
          ("a scale of an expert that is not a number", change("cuda/mistral5/put.cuh", "s[i >> 5] = make_float2(d, d*(float)t);", "s[i >> 5] = make_float2((i >> 5 & 7) == 3 ? __uint_as_float(0x7FC00000u) : d, d*(float)t);"), [], "experts"),
          ("NemoChonk: a result that is not a number", change(IQ, "        out[(int64_t)col[at + warp]*IQ_LD + tile*32 + lane] = v;", "        out[(int64_t)col[at + warp]*IQ_LD + tile*32 + lane] = tile == 2 && lane == 9 ? __uint_as_float(0x7FC00000u) : v;"), [], "nemo_experts"),
          ("halves: a result that is not a number", change("rocm/iq_half_amd.cuh", "= acc[i].x[l]*u;", "= l == 3 && lane == 9 ? __uint_as_float(0x7FC00000u) : acc[i].x[l]*u;"), ["-D__GFX11__"], "dense"),
          ("a prompt: a result that is not a number", change(BATCH, "o[row(l)] = acc[i][l];", "o[row(l)] = tile == 1 && row(l) == 1 ? __uint_as_float(0x7FC00000u) : acc[i][l];"), [], "prompt"),
          ("BF16: a sum that is not a number", both(change(ROWS, "+ tile + row + i] = x;", "+ tile + row + i] = tile + row + i == 5 ? __uint_as_float(0x7FC00000u) : x;"),
                                                    change(ROWS, "+ first + row + g] = x;", "+ first + row + g] = first + row + g == 5 ? __uint_as_float(0x7FC00000u) : x;")), [], "floats"),
          ("products: the last terms left out", change(OWN, "min((int)DEPTH, g.k - first)", "min((int)DEPTH, (g.k - first) & ~7)"), [], "products"),
          ("products: what was in the result forgotten", change(OWN, "g.beta*value(o))", "0.0f)"), [], "products"),
          ("products: what was there read with beta 0", change(OWN, "g.beta == 0.0f ? g.alpha*s[j][i] :", ""), [], "products"),
          ("products: the first matrix never transposed", change(OWN, "g.row_a = ta ? lda : 1; g.term_a = ta ? 1 : lda;", "g.row_a = 1; g.term_a = lda;"), [], "products"),
          ("products: the second matrix never transposed", change(OWN, "g.col_b = tb ? 1 : ldb; g.term_b = tb ? ldb : 1;", "g.col_b = ldb; g.term_b = 1;"), [], "products"),
          ("products: every product of a batch reads the first", change(OWN, "blockIdx.z*g.next_b", "0*g.next_b"), [], "products"),
          ("products: a result past the last row", change(OWN, "if (r >= g.m || c >= g.n) continue;", "if (r > g.m || c >= g.n) continue;"), [], "products"),
          ("products: a row of a block read from the next", change(OWN, "a[l][my_row]", "a[l][my_row ^ 1]"), [], "products")]


def main():
    if sys.argv[1] == "--cut":                              # for tests/amd_nemo_probe.cu, on a card
        return cut_nemo(sys.argv[2])
    lib = os.path.abspath(sys.argv[1]); parts = sys.argv[2:] or PARTS; env = dict(os.environ); bad = 0
    with tempfile.TemporaryDirectory() as top, concurrent.futures.ThreadPoolExecutor(int(os.environ.get("JOBS", "8"))) as pool:
        def copy(name, flags, fault=None):
            d = os.path.join(top, name); os.makedirs(d); tree(d)
            if fault: fault(d)
            return build(d, flags, lib)
        run = lambda exe, part: subprocess.run([exe, part], capture_output=True, text=True, env=env, timeout=900)
        made = {g: pool.submit(copy, g, f) for g, f in GENERATIONS.items()}
        faulty = [(n, pool.submit(lambda i=i, f=f, c=c: copy("fault%d" % i, f, c)), part) for i, (n, c, f, part) in enumerate(FAULTS) if part in parts]
        exe = {g: m.result() for g, m in made.items()}
        jobs = [(g, p, pool.submit(run, exe[g], p)) for p in parts for g in exe if not (p in TILES_ONLY and g == "RDNA2")]
        sums = {}
        for g, p, j in jobs:
            r = j.result(); print("== %s, %s" % (g, p)); print(r.stdout.rstrip()); bad += r.returncode != 0
            m = re.search(r"sum (\w+)", r.stdout); sums.setdefault(p, set()).add(m.group(1) if m else g)
        for p, s in sums.items():
            print("== %s: %s" % (p, "the same bits on the three generations" if len(s) == 1 else "THE GENERATIONS DIFFER")); bad += len(s) != 1
        for n, m, part in [(n, m, p) for n, m, p in faulty]:
            r = run(m.result(), part); seen = r.returncode != 0
            print("fault: %-40s %s" % (n, "seen" if r.returncode == 1 else "seen, it stops the program" if seen else "NOT SEEN")); bad += not seen
    print("FAILED" if bad else "all good")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
