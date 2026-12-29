#!/usr/bin/env python3
# The code of the Glimmer kernels for the targets of `make radeon`, without a card: each generation has its instructions, waves of 32 lanes, blocks
# within 64 KiB of shared memory, registers that suffice.  HIPCC=<path>; arguments: only these targets; or CODE=<directory with <target>.s>, already compiled.
# It says that the instructions are there, not that a card computes well: that is for glimmer-amd-check.
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mk = open(f'{root}/rocm/glimmer/rocm.mk').read()
archs = re.search(r'^ROCM_RADEON_ARCHS := (.*)$', open(f'{root}/Makefile').read(), re.M)[1].split(); archs = sys.argv[1:] or archs; own = dict(re.findall(r'^ROCM_GLIMMER_FLAGS_(gfx\w+) = (.*)$', mk, re.M)); flags = re.search(r'^ROCM_GLIMMER_FLAGS = (.*)$', mk, re.M)[1].split()
bad = 0
def check(ok, what):
    global bad
    if not ok or os.environ.get('V'): print('ok  ' if ok else 'FAIL', what)
    bad += not ok
def compile_(a, d):
    subprocess.run([os.environ.get('HIPCC', '/opt/rocm/bin/hipcc'), '-x', 'hip', *' '.join(flags).replace('$(ROCM_GLIMMER_FLAGS_$(ROCM_ARCH))', own.get(a, '')).replace('$(ROCM_ARCH)', a).split(), f'--offload-arch={a}', '--cuda-device-only', '-S', '-o', f'{d}/{a}.s', 'rocm/ds4_glimmer_rocm.cu'], cwd=root, check=True)
def one(a, s):
    gen = int(a[3:-2]); names = re.findall(r'^\t\.amdhsa_kernel (\S+)$', s, re.M)
    plain = dict(zip(names, subprocess.run(['c++filt'], input='\n'.join(names), text=True, capture_output=True).stdout.split('\n')))
    check(set(re.findall(r'\.amdhsa_wavefront_size32 (\d)', s)) == {'1'}, f'{a}: waves of 32')
    check(re.search(r'amdhsa_target: .*' + a + r'\b', s) or a in s[:400], f'{a}: the target of the file')
    meta = {}
    for k in re.split(r'\n  - ', s[s.index('amdhsa.kernels:'):])[1:]:
        g = lambda n: (re.search(r'\.' + n + r':\s*(\S+)', k) or [0, '0'])[1]
        if g('name') in plain: meta[g('name')] = {n: int(g(n)) for n in ('vgpr_count', 'vgpr_spill_count', 'group_segment_fixed_size')}
    count = lambda t, i: len(re.findall(r'^\t' + i + r'\b', t, re.M))
    DOT4 = 'v_dot4c?_i32_(?:i8|iu8)(?:_e32|_e64|_dpp)?'; DOT2 = 'v_dot2(?:c|acc)?_f32_f16(?:_e32|_e64|_dpp)?'; WI = 'v_wmma_i32_16x16x16_iu8'; WF = 'v_wmma_f32_16x16x16_f16'
    seen = {}; worst = []
    for n in names:
        i = s.index(f'\n{n}:'); t = s[i:s.index('.end_amdhsa_kernel', i)]; p = plain[n].replace('void ', '').split('(')[0]
        c = {'dot4': count(t, DOT4), 'dot2': count(t, DOT2), 'wi': count(t, WI), 'wf': count(t, WF)}; seen[p] = c; m = meta[n]
        if gen < 11: check(c['wi'] == c['wf'] == 0, f'{a}: {p} has no matrix instruction')
        check(m['group_segment_fixed_size'] <= 65536, f'{a}: {p}: {m["group_segment_fixed_size"]} bytes of shared memory')
        idle = gen < 11 and re.match(r'(gla_mul<\d, 1,|gla_\w*attn<.*1>)', p)            # never launched there
        if idle or not m['vgpr_spill_count']: continue
        for b in re.split(r'^\.LBB', t, flags=re.M)[1:]:           # registers kept in memory: few of the instructions of a loop
            if not re.search(r'Depth[ =]\d', b[:400]): continue
            all_, kept = len(re.findall(r'^\t[a-z]', b, re.M)), len(re.findall(r'Folded (?:Spill|Reload)', b))
            if kept and all_ > 300: worst.append((kept/all_, p, kept, all_))
    # gla_mul<family, order, batch, tiles, groups of 8 columns>: 8 sub-blocks x columns x 2 rows x 2 words; WMMA of 16 columns
    for cg in (1, 2, 3):
        check(seen[f'gla_mul<0, 0, false, 1, {cg}>']['dot4'] == 256*cg, f'{a}: dot4 of the rows of a pass, {8*cg} columns: {seen[f"gla_mul<0, 0, false, 1, {cg}>"]["dot4"]}')
        if gen > 10: check(seen[f'gla_mul<0, 1, false, 2, {cg}>']['wi'] == 32*((cg + 1)//2), f'{a}: WMMA of the rows of a pass, {8*cg} columns')
    check(seen['gla_mul<0, 0, true, 1, 2>']['dot4'] == 512, f'{a}: dot4 of a batch')
    if gen > 10: check(seen['gla_mul<0, 1, true, 2, 4>']['wi'] == 64, f'{a}: WMMA of a batch')
    for f in (1, 2, 3):
        for k, i in (('0, false, 1, 3', 'dot4'), ('0, true, 1, 2', 'dot4')) + ((('1, false, 2, 3', 'wi'), ('1, true, 2, 4', 'wi')) if gen > 10 else ()): check(seen[f'gla_mul<{f}, {k}>'][i] > 100, f'{a}: products of family {f}, {k}')
    for k in ('gla_attn<true, 16', 'gla_attn<false, 16', 'gla_attn<false, 4', 'gla_v_attn<'):
        o = lambda n: k + (', ' if ',' in k else '') + f'{n}>'
        check(seen[o(0)]['dot2'] >= 256, f'{a}: dot2 of {k}'); check(gen < 11 or seen[o(1)]['wf'] >= 16, f'{a}: WMMA of {k}')
    check(seen['gl_long_attn']['dot4'] > 0, f'{a}: dot4 of the long reads')
    signs = set(re.findall(r'^\tv_wmma_i32.*?(neg_lo:\[[01,]+\]|$)', s, re.M))
    if gen > 10: check(signs == {'neg_lo:[1,1,0]'}, f'{a}: WMMA of signed bytes: {signs}')
    worst.sort(reverse=True)
    for w, p, kept, all_ in worst[:3]: check(w < 0.04, f'{a}: {p}: {kept} of the {all_} instructions of a loop move registers to memory')
    print(f'{a}: {len(names)} kernels, {sum(c["dot4"] for c in seen.values())} dot4, {sum(c["dot2"] for c in seen.values())} dot2, {sum(c["wi"] + c["wf"] for c in seen.values())} WMMA')
with tempfile.TemporaryDirectory() as d:
    if os.environ.get('CODE'): d = os.environ['CODE']
    else:
        with ThreadPoolExecutor(int(os.environ.get('JOBS', '4'))) as pool: list(pool.map(lambda a: compile_(a, d), archs))
    for a in archs: one(a, open(f'{d}/{a}.s').read())
print('FAIL' if bad else 'PASS'); sys.exit(bool(bad))
