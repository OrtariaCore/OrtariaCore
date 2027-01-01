#!/usr/bin/env python3
# Whole passes of the engine on the processor, with the code of a GeForce and with that of each generation of Radeon: same tokens, the
# results have to agree.  Real weights: two layers of the model (a local and a global one), one of the draft, two of the image encoder, 4096
# tokens of vocabulary.
#   python3 -I tests/test_glimmer_amd_pass.py --tree <directory>             the sources of glimmer-amd-pass: the same, on a card (rocm.mk)
#   KEEP=directory: leaves there the small model and the results that glimmer-amd-pass reads
#   python3 -I tests/test_glimmer_amd_pass.py <model.gguf> [draft.gguf [mmproj.gguf]]      GENS=11,12: some generations; JOBS: processes; V=1: each part of a layer
# Two layers of rounded values enlarge any difference, so the limit is a witness: the code of a GeForce against itself, with values changed by a
# thousandth at most at the input of its first layer.  A Radeon has to differ less, and by less than 0.0005 where the witness does not differ.
# No card.  It takes minutes: a pass is billions of products, with imitated instructions.
import array, importlib.util, math, os, re, shutil, struct, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
spec = importlib.util.spec_from_file_location('kernels', here + '/test_glimmer_amd.py'); kernels = importlib.util.module_from_spec(spec);
spec.loader.exec_module(kernels); argv = sys.argv; V = os.environ.get('V')
VOCAB, JOBS = 4096, int(os.environ.get('JOBS', '8'))

def cut(src, dst, layers, names):       # a GGUF file with some of the layers, and the first rows of the matrices of the vocabulary
    f = open(src, 'rb'); u = lambda c: struct.unpack('<' + c, f.read(struct.calcsize(c)))[0]; s = lambda: f.read(u('Q'))
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}; align = 32
    f.read(4); version, nt, nk = u('I'), u('Q'), u('Q'); start = f.tell()
    for _ in range(nk):
        key, t, n = s(), u('I'), 1
        if t == 9: t, n = u('I'), u('Q')
        if key == b'general.alignment': align = u('I'); continue
        if t == 8:
            for _ in range(n): f.seek(u('Q'), 1)
        else: f.seek(size[t]*n, 1)
    end = f.tell(); ts = []
    for _ in range(nt): name = s().decode(); dims = [u('Q') for _ in range(u('I'))]; ts.append([name, dims, u('I'), u('Q')])
    data = -(-f.tell()//align)*align; rows = {0: (1, 4), 1: (1, 2), 30: (1, 2), 3: (32, 20), 8: (32, 34), 10: (256, 84), 12: (256, 144), 13: (256, 176), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 21: (256, 110), 22: (256, 82), 23: (256, 136)}
    out = []; at = 0
    for name, dims, t, o in ts:
        m = re.match(r'((?:v\.)?blk)\.(\d+)\.(.*)', name)
        if m:
            if int(m[2]) not in layers: continue
            name = f'{m[1]}.{layers.index(int(m[2]))}.{m[3]}'
        if name in names: dims = [dims[0], VOCAB]
        n = math.prod(dims); b, bytes_ = rows[t]; n = n//b*bytes_; out.append((name, dims, t, at, o, n)); at += -(-n//align)*align
    with open(dst, 'wb') as g:
        f.seek(start); g.write(b'GGUF' + struct.pack('<IQQ', version, len(out), nk)); g.write(f.read(end - start))
        for name, dims, t, a, _, _ in out: g.write(struct.pack('<Q', len(name)) + name.encode() + struct.pack(f'<I{len(dims)}QIQ', len(dims), *dims, t, a))
        base = -(-g.tell()//align)*align
        for _, _, _, a, o, n in out: g.seek(base + a); f.seek(data + o); g.write(f.read(n))

def geforce(s):                         # the instructions of a GeForce -> functions of tests/radeon_on_cpu
    def one(m):
        code, args = m[1], re.findall(r'"[=+&]*[a-z]"\s*\(((?:[^()]|\((?:[^()]|\([^()]*\))*\))*)\)', m[2])
        if code.startswith(('cp.async.commit', 'cp.async.wait', 'barrier', 'prmt')): return ';'      # prmt: GeForce 5000 only, not run here
        if code.startswith('cp.async'): return f'shim_cp16({args[0]}, {args[1]});'
        if code.startswith('ex2'): return f'{args[0]} = exp2f({args[1]});'
        if code.startswith('ldmatrix'): return f'shim_ldmatrix(r, {args[4]}, {"true" if ".trans" in code else "false"});'
        o, i = args[:4], args[4:]; old = ', '.join(o if '{%0, %1, %2, %3};' in code else [i[-1]]*4)
        if 'k16.row.col.s32' in code: call = f'shim_core8<int8_t>(t_, {i[0]}, {i[1]}, 0, 0, {i[2]}, 0)'
        elif 's32' in code: call = f'shim_core8<{"uint8_t" if "s32.u8" in code else "int8_t"}>(t_, {", ".join(i[:6])})'
        else: call = f'shim_core16(t_, {", ".join(i[:6])}, {"true" if "bf16" in code else "false"})'
        return f'{{ {"int" if "s32" in code else "float"} t_[4] = {{{old}}}; {call}; ' + ' '.join(f'{x} = t_[{k}];' for k, x in enumerate(o)) + ' }'
    return re.sub(r'\basm(?: volatile)?\s*\("([^"]*)"((?:[^;"]|"[^"]*")*)\);', one, s)

def tree(d, gen, draft):         # gen None: the sources of glimmer-amd-pass, for a card
    card = gen is None
    if card:
        for f in ('cuda/glimmer', 'cuda/mmq', 'rocm/glimmer'): shutil.copytree(f'{root}/{f}', f'{d}/{f}', dirs_exist_ok=True)
        shutil.copy(root + '/ds4_glimmer.h', d)
    else: kernels.tree(d)
    for f in ('ds4_ram_watch.h', 'ds4_linux_memory.h'): shutil.copy(f'{root}/{f}', d)
    os.makedirs(d + '/rocm', exist_ok=True); shutil.copy(root + '/rocm/ds4_amd_chips.h', d + '/rocm')
    for f in os.listdir(root + '/cuda/glimmer') + ['../../ds4_glimmer_cuda.cu', '../../rocm/glimmer/passes.cuh', '../../rocm/glimmer/launch.cuh']:
        p = os.path.normpath('cuda/glimmer/' + f); s = open(f'{root}/{p}').read()
        if gen == 0: s = geforce(s)
        if not card: s = s.replace('extern __shared__ __align__(16) char smem[];', 'char *const smem = shim_smem;').replace('extern __shared__ __align__(16) uint32_t lut[];', 'uint32_t *const lut = (uint32_t *)shim_smem;')
        s = s.replace('#define GL_VOCAB  202048', f'#define GL_VOCAB  {VOCAB}').replace('#define GL_MASK_TOKEN 201818', '#define GL_MASK_TOKEN 4001').replace('#define GL_NL 52', '#define GL_NL 2')
        s = s.replace('#define GL_DL 5', '#define GL_DL 1').replace('gl_capture[5] = {2, 14, 26, 38, 50}', 'gl_capture[5] = {1, 98, 98, 98, 98}').replace('i % 4 == 3', 'i % 2 == 1').replace('|| !gl_warm(e)', '').replace('ok && gl_v_warm(e) &&', 'ok &&')
        s = s.replace('gl_mats m = {{}, 10,', 'gl_mats m = {{}, 2*GL_DL,').replace('{s(0), s(1), s(2), s(3), s(4), s(5), s(6), s(7), s(8), s(9)}', '{s(0), s(1)}').replace('4, NC><<<320,', '4, NC><<<64*GL_DL,')
        s = re.sub(r'(#define GL_VNL +)\d+', r'\g<1>2', s).replace('GL_VNL = 32', 'GL_VNL = 2').replace('    const float *res = nullptr;\n', '    const float *res = nullptr; shim_noise(x, (size_t)n*GL_VE); shim_stage("patches", 9, x, (size_t)n*GL_VE);\n')
        # what each part of a layer leaves, and a small noise at its input (the witness)
        s = s.replace('        x = xo;\n', '        x = xo; if (!i) shim_noise(xo, n*GL_EMBD); shim_stage("in", i, x, n*GL_EMBD);\n').replace('gl_qkv<<<dim3(3, n), 192, 0, st>>>(qa);', 'shim_stage("q", i, e->q, n*GL_QDIM); shim_stage("v", i, e->v, n*256); gl_qkv<<<dim3(3, n), 192, 0, st>>>(qa);')
        s = re.sub(r'\n( *)(resid\(x, e->h, y.pan)', r'\n\1shim_stage("attention", i, e->h, n*GL_EMBD); \2', s).replace('        x = e->x;\n', '        x = e->x; shim_stage("middle", i, x, n*GL_EMBD);\n')
        open(f'{d}/{p}', 'w').write(s if card else kernels.launches(re.sub(r'//[^\n]*', '', s)))
    open(d + '/pass.cpp', 'w').write(open(here + '/glimmer_amd_pass.cpp').read())
    if card: return
    exe = d + '/pass'
    c = [os.environ.get('CC', 'cc'), '-std=gnu11', '-O1', '-w', '-D_GNU_SOURCE', '-c']
    subprocess.check_call([os.environ.get('CXX', 'g++'), '-std=gnu++17', '-O2', f'-DGLA_GEN={gen}', '-mfma', '-mf16c', '-mavx2', '-w', '-fpermissive', '-U_FORTIFY_SOURCE', '-fno-stack-protector', *([] if gen else ['-D__CUDACC__=1', '-D__CUDA_ARCH__=860']),
                           f'-I{d}/tests/radeon_on_cpu', f'-I{d}', '-c', d + '/pass.cpp', '-o', d + '/pass.o'])
    for f in ('ds4_glimmer', 'ds4_glimmer_guide', 'ds4_glimmer_text'): subprocess.check_call([*c, f'{root}/{f}.c', '-o', f'{d}/{f}.o'])
    subprocess.check_call(['g++', '-o', exe, d + '/pass.o', *[f'{d}/{f}.o' for f in ('ds4_glimmer', 'ds4_glimmer_guide', 'ds4_glimmer_text')], '-lm', '-lpthread'])
    return exe

def read(path):
    f = open(path, 'rb').read(); at = 0; r = {}
    while at < len(f): n, k = struct.unpack_from('<16sQ', f, at); at += 24; r[n.rstrip(b'\0').decode()] = array.array('f', f[at:at + 4*k]); at += 4*k
    return r
def main():
    gens = [-1, 0] + [int(g) for g in os.environ.get('GENS', '10,11,12').split(',')]; model = argv[1]; draft, vision = (argv[2:] + ['', ''])[:2]; bad = 0
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as d:
        cut(model, d + '/m.gguf', [0, 3], ('token_embd.weight', 'output.weight'))
        if draft: cut(draft, d + '/d.gguf', [0], ('selector_predecessor.weight', 'selector_successor.weight'))
        if vision: cut(vision, d + '/v.gguf', [0, 1], ())
        with ThreadPoolExecutor(4) as pool: exes = dict(zip(gens[1:], pool.map(lambda g: tree(f'{d}/g{g}', g, draft), gens[1:])))
        res = {}
        def run(g):             # -1: the witness, the code of a GeForce whose first layer reads values changed by a thousandth at most
            t = time.time(); env = dict(os.environ, SHIM_NOISE='0.001' if g < 0 else '0'); ps = []; n = max(1, JOBS//len(gens)//(2 if vision else 1))
            ps.append(subprocess.Popen([exes[max(g, 0)], d + '/m.gguf', d + '/d.gguf' if draft else '', '', f'{d}/out{g}'], env=dict(env, SHIM_JOBS=str(n)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
            if vision: ps.append(subprocess.Popen([exes[max(g, 0)], d + '/m.gguf', '', d + '/v.gguf', f'{d}/image{g}'], env=dict(env, SHIM_JOBS=str(max(n, JOBS//3) if g > 0 else 1), ONLY_IMAGE='1'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
            out = [p.communicate()[0].strip() + (f' STOPPED, code {p.returncode}' if p.returncode else '') for p in ps]
            if vision: open(f'{d}/out{g}', 'ab').write(open(f'{d}/image{g}', 'rb').read())
            print(f'gfx{g}' if g > 0 else 'witness' if g else 'GeForce', f'{time.time() - t:.0f} s', *out, flush=True); return not any(p.returncode for p in ps) and read(f'{d}/out{g}')
        with ThreadPoolExecutor(len(gens)) as pool: res = dict(zip(gens, pool.map(run, gens)))
        if os.environ.get('KEEP'):      # for glimmer-amd-pass on a card: the small models, and what to find
            for f, t in (('m.gguf', 'model.gguf'), ('d.gguf', 'draft.gguf'), ('v.gguf', 'vision.gguf'), ('out0', 'reference'), ('out-1', 'witness')):
                if os.path.exists(f'{d}/{f}'): shutil.copy(f'{d}/{f}', os.environ['KEEP'] + '/' + t)
        ref = res[0]; off = {}
        for g in [-1] + gens[2:]:
            if not ref or not res[g]: bad = 1; continue
            ref = {n: a for n, a in ref.items() if len(a)}        # no "rows h" where the reference makes its last product in parts
            for n, a in ref.items(): b = res[g][n]; off[g, n] = math.sqrt(sum((x - y)**2 for x, y in zip(a, b))/max(1e-30, sum(x*x for x in a))) if len(a) == len(b) else math.inf
        for g in gens[2:] if not bad else []:
            for n in ref:
                e, w = off[g, n], off[-1, n]; ok = e <= max(0.0005, w); bad |= not ok
                if not ok or V or n[1] != '.': print('ok  ' if ok else 'FAIL', f'gfx{g} {n:16} {len(ref[n]):8} values, off by {e:.2g}, the witness by {w:.2g}')
    print('FAIL' if bad else 'PASS'); return bad
sys.exit(tree(argv[2], None, True) if argv[1] == '--tree' else main())
