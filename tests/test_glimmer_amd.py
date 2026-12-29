#!/usr/bin/env python3
# The kernels of rocm/glimmer on the processor, for the three generations of Radeon, against sums in double: no card.
# GGML_LIB=<directory of libggml-base.so>: also the decoding against ggml's.  GENS=11: one generation.  --mutate: changes a table, a sign, a
# place of the code at a time and asks for a failure each time.
import os, re, subprocess, sys, tempfile, ctypes, struct, array
from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
JOBS = int(os.environ.get('JOBS', '4'))
def launches(s):            # kernel<..><<<blocks, threads, smem, stream>>>(args)  ->  shim_go(blocks, threads, smem, [&] { kernel<..>(args); })
    out, at = '', 0
    while (i := s.find('<<<', at)) >= 0:
        j = i                                                   # the name of the kernel, before
        if s[j - 1] == '>':
            d = 0
            while True:
                j -= 1; d += (s[j] == '>') - (s[j] == '<')
                if d == 0: break
        while re.match(r'[\w:]', s[j - 1]): j -= 1
        e = s.index('>>>', i); k = e + 3; d = 0; assert s[k] == '('
        while True:
            d += (s[k] in '({') - (s[k] in ')}'); k += 1
            if d == 0: break
        a, depth = [''], 0
        for c in s[i + 3:e]:
            depth += (c in '(<') - (c in ')>')
            if c == ',' and depth == 0: a.append('')
            else: a[-1] += c
        out += s[at:j] + f'shim_go({a[0]}, {a[1]}, {a[2] if len(a) > 2 else 0}, [&] {{ {s[j:i]}{s[e + 3:k]}; }})'
        at = k
    return out + s[at:]
def tree(d, change=None):   # the sources as a compiler for the processor takes them
    os.makedirs(d, exist_ok=True); open(f'{d}/ds4_glimmer.h', 'w').write(open(f'{root}/ds4_glimmer.h').read())
    for sub in ('cuda/glimmer', 'cuda/mmq', 'rocm/glimmer', 'tests', 'tests/radeon_on_cpu', 'tests/cuda_on_cpu'):
        os.makedirs(f'{d}/{sub}', exist_ok=True)
        for f in os.listdir(f'{root}/{sub}'):
            if sub == 'cuda/mmq' and f != 'ggml-common.h' or sub == 'tests' and not f.startswith('glimmer_amd') or not os.path.isfile(f'{root}/{sub}/{f}'): continue
            s = open(f'{root}/{sub}/{f}').read()
            if change and change[0] == f'{sub}/{f}':
                assert s.count(change[1]) >= 1, change; s = s.replace(change[1], change[2], 1)
            s = s.replace('extern __shared__ __align__(16) char smem[];', 'char *const smem = shim_smem;')
            if f in ('launch.cuh', 'glimmer_amd_check.cu'): s = launches(s)
            open(f'{d}/{sub}/{f}', 'w').write(s)
def build(d, gen, opt='-O2'):
    exe = f'{d}/t{gen}'
    subprocess.check_call([os.environ.get('CXX', 'g++'), '-std=gnu++17', opt, *(['-fsanitize=address', '-g'] if os.environ.get('ASAN') else []), f'-DGLA_GEN={gen}', '-mfma', '-mf16c', '-mavx2', '-w', '-fpermissive', '-U_FORTIFY_SOURCE', '-fno-stack-protector',
                           f'-I{d}/tests/radeon_on_cpu', f'-I{d}', '-x', 'c++', f'{d}/tests/glimmer_amd_check.cu', '-o', exe])
    return exe
def run(exe, part, order, dump=None):
    return subprocess.run([exe, 'exact', str(part), order] + ([dump] if dump else []), capture_output=True, text=True, env=dict(os.environ, ASAN_OPTIONS='detect_stack_use_after_return=0'))
def ggml(dump, lib):        # blocks and values of the check -> those of ggml
    g = ctypes.CDLL(lib + '/libggml-base.so'); names = {12: 'q4_K', 13: 'q5_K', 16: 'iq2_xxs', 17: 'iq2_xs', 18: 'iq3_xxs', 19: 'iq1_s', 21: 'iq3_s', 22: 'iq2_s', 23: 'iq4_xs'}
    f = open(dump, 'rb').read(); at = 0; bad = 0
    while at < len(f):
        t, nb = struct.unpack_from('ii', f, at); at += 8
        x = f[at:at + 1024*nb]; at += 1024*nb; v = array.array('f', f[at:at + 1024*1024]); at += 1024*1024
        o = (ctypes.c_float*(1024*256))(); getattr(g, 'dequantize_row_' + names[t])(ctypes.c_char_p(x), o, ctypes.c_int64(1024*256))
        far = max(abs(a - b) for a, b in zip(v, o)); top = max(map(abs, o)); ok = far <= (1e-6*top if t in (12, 13) else 0); bad |= not ok
        print('ok  ' if ok else 'FAIL', 'values of', names[t], 'against ggml', far)
    return bad
gens = os.environ.get('GENS', '10,11,12').split(',') if __name__ == '__main__' else []
if __name__ == '__main__' and '--mutate' not in sys.argv:
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(JOBS) as pool:
        tree(d); exes = dict(zip(gens, pool.map(lambda g: build(d, g), gens)))
        jobs = [(g, o, p) for g in gens for o in (['dot'] if g == '10' else ['best', 'dot']) for p in range(13)]
        bad = 0; n = 0
        for (g, o, p), r in zip(jobs, pool.map(lambda j: run(exes[j[0]], j[2], j[1], f'{d}/dump' if j[2] == 12 and j[0] == gens[0] and j[1] in ('dot', 'best') else None), jobs)):
            lines = [l for l in r.stdout.splitlines() if p == 0 or not re.search('tables and decoding|^PASS', l)]; n += sum(l.startswith('ok') for l in lines)
            if os.environ.get('V') or r.returncode: print(f'-- gfx{g} {o} {p}: {r.returncode}', *lines, r.stderr[-300:], sep='\n')
            bad |= r.returncode != 0
        lib = os.environ.get('GGML_LIB')
        if lib: bad |= ggml(f'{d}/dump', lib)
        print(n, 'checks'); print('FAIL' if bad else 'PASS'); sys.exit(bool(bad))

# What a mistake of a table, of a sign or of a place would look like; the part of the checks that has to see it, and on which generation.
T, W, H, P, M, X = 'cuda/mmq/ggml-common.h', 'rocm/glimmer/weights.cuh', 'rocm/glimmer/heads.cuh', 'rocm/glimmer/prims.cuh', 'rocm/glimmer/mul.cuh', 'rocm/glimmer/tensor.cuh'
def entry(table, n):        # a change of the n-th number of a table
    s = open(f'{root}/{T}').read(); i = s.index(table + ','); i = s.index('\n', i)
    for k, m in enumerate(re.finditer(r'0x[0-9a-fA-F]+', s[i:])):
        if k == n: a, b = i + m.start(), i + m.end(); break
    v = int(s[a:b], 16); lo = s.rfind('\n', 0, i) + 1
    return s[lo:b], s[lo:a] + hex(v ^ (0x10 if table.endswith('gpu') else 0x22))
CHANGES = [(T, *entry(t, 77), 0, '10') for t in ('iq1s_grid_gpu', 'iq2xxs_grid', 'iq2xs_grid', 'iq2s_grid', 'iq3xxs_grid', 'iq3s_grid')] + [
    (P, 'return GLA_GEN == 11 ? (a >> 1) + 8*(a & 1) : a;', 'return a;', 0, '11'),
    (P, 'return GLA_GEN == 11 ? (a >> 1) + 8*(a & 1) : a;', 'return GLA_GEN == 11 ? a : (a >> 1) + 8*(a & 1);', 0, '12'),
    (P, '0x32103210u + 0x44444444u*', '0x23013210u + 0x44444444u*', 10, '10'),
    (P, 'gla_dot4(uint32_t a, uint32_t b, int c) {', 'gla_dot4(uint32_t b, uint32_t a, int c) { a ^= 0x80u;', 0, '10'),
    (P, 'sudot4(false, (int)a', 'sudot4(true, (int)a', 10, '11'),
    (P, '0, false)*128)', '0, false)*64)', 10, '10'),
    (P, 'wmma_i32_16x16x16_iu8_w32_gfx12(true, x, true, y', 'wmma_i32_16x16x16_iu8_w32_gfx12(false, x, true, y', 0, '12'),
    (P, 'wmma_i32_16x16x16_iu8_w32(true, x, true, y', 'wmma_i32_16x16x16_iu8_w32(true, x, false, y', 0, '11'),
    (W, '((v >> 15) & 1u)*0xFF000000u', '((v >> 15) & 1u)*0x00FF0000u', 5, '12'),
    (W, '*0x00810000u) & 0x01010000u', '*0x01800000u) & 0x01010000u', 6, '11'),
    (W, '((hd.h[0] >> (4*s + 3)) & 1u) << 11', '((hd.h[0] >> (4*s + 2)) & 1u) << 11', 3, '12'),
    (W, 'o[k] = h ? other : w[k];', 'o[k] = h ? w[k] : other;', 0, '11'),
    (W, '((h[2] >> 2) & 0x30303030u)', '((h[2] >> 1) & 0x30303030u)', 2, '10'),
    (W, 'v.y*(float)(h[0] >> 8)', '-v.y*(float)(h[0] >> 8)', 0, '10'),
    (M, 'o = fmaf(-ab.y, n.y, o);', 'o = fmaf(ab.y, n.y, o);', 0, '12'),
    (M, '64*gla_dot4(m1, p.w, gla_dot4(m0, p.y, 0))', '64*gla_dot4(m0, p.w, gla_dot4(m1, p.y, 0))', 2, '11'),
    (M, '0)*(t & 1 ? 64 : 1)', '0)*(t & 1 ? 32 : 1)', 2, '10'),
    (M, 'constexpr int TY = decltype(ty)::value;\n            const int64_t row', 'constexpr int TY = decltype(ty)::value == GL_3XXS ? GL_4XS : decltype(ty)::value;\n            const int64_t row', 7, '12'),
    (M, 'a.s[sg + (a.glu ? share & 1 : 0)]', 'a.s[sg + (a.glu ? !(share & 1) : 0)]', 0, '10'),
    (H, 'constexpr int NS = D ? 32 : 16;', 'constexpr int NS = D ? 30 : 16;', 11, '10'),
    (H, 'key[8*kt + j] = 16*kt + 8*h + j;', 'key[8*kt + j] = 16*kt + 8*(h ^ 1) + j;', 11, '11'),
    (H, 'const int pair = 8*kt + (GLA_HALVES == 2 ? e : 4*h + e)', 'const int pair = 8*kt + (GLA_HALVES == 2 ? e : 4*(h ^ 1) + e)', 11, '12'),
    ('cuda/glimmer/low.h', '0xBFAD9881u', '0xBFAD8198u', 8, '11'),
    # not a number, in a result of the tiles and in a value written to the cache
    (X, '{ return gla_dot2(x, y, s); }', '{ return (x & 0x3Fu) == 21u ? __uint_as_float(0x7FC00000u) : gla_dot2(x, y, s); }', 10, '10'),
    ('tests/glimmer_amd_check.cu', 'v[e] = i < n ? x[(int64_t)i*128 + (threadIdx.x & 15)*8 + e] : 0.0f;', 'v[e] = i == 77 && e == 3 ? __uint_as_float(0x7FC00000u) : i < n ? x[(int64_t)i*128 + (threadIdx.x & 15)*8 + e] : 0.0f;', 11, '12'),
    ('tests/glimmer_amd_check.cu', 'return ((round*waves + wave)*4 + k)*32 + lane;', 'return (round*waves*4 + wave + k)*32 + lane;', 10, '12'),
    (X, 'c[2*i] += y[0]; c[2*i + 1] += y[1];', 'c[2*i] += y[1]; c[2*i + 1] += y[0];', 10, '10'),
]
def broken(d, k):           # what the checks say of the change k: True when they fail
    f, a, b, part, gen = CHANGES[k]; t = f'{d}/m{k}'
    tree(t, (f, a, b)); r = run(build(t, gen, '-O1'), part, 'best'); return r.returncode == 1 and 'FAIL' in r.stdout
if __name__ == '__main__' and '--mutate' in sys.argv:
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(JOBS) as pool:
        seen = list(pool.map(lambda k: broken(d, k), range(len(CHANGES))))
        for (f, a, b, part, gen), r in zip(CHANGES, seen): print('ok  ' if r else 'MISSED', f'gfx{gen}', f, '|', b.strip().splitlines()[-1][-90:])
        print('PASS' if all(seen) else 'FAIL', sum(seen), 'mistakes seen of', len(seen)); sys.exit(not all(seen))
