#!/usr/bin/env python3
# The products of cuda/glimmer/low.cuh run on the processor (tests/cuda_on_cpu) against sums in double: no card.
# ASAN=1: also reads and writes out of the matrices.  LOW5=1: those of cuda/glimmer/low32.cuh, for GeForce 5000.
import os, re, subprocess, sys, tempfile
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
asm = {     # the functions that are one instruction of the card
 'gl_mma_i8': 'shim_product(c, a0, a1, a2, a3, b0, b1);', 'gl_cp16': 'shim_copy16(dst, src);', 'gl_cp_commit': '', 'gl_cp_wait': '',
 'gl_mma_i8_base': 'for (int &v : c) v = GL_MBASE; shim_product(c, a0, a1, a2, a3, b0, b1);',
 'gl_mma16': 'for (int &v : c) v = base; shim_product(c, a0, a1, 0, 0, b, 0);'}
with tempfile.TemporaryDirectory() as d:
    os.makedirs(d + '/cuda/glimmer'); os.makedirs(d + '/cuda/mmq')
    seen = set()
    for f in os.listdir(root + '/cuda/glimmer'):
        s = open(root + '/cuda/glimmer/' + f).read()
        for n, body in asm.items():
            s, k = re.subn(r'(\bvoid ' + n + r'\([^)]*(?:\(&c\)[^)]*)?\) \{)(?: asm[^\n]*\}(?=\n)|\s*asm.*?\n\})', lambda m: m[1] + ' ' + body + ' }', s, flags=re.S)
            if k: seen.add(n)
        s = re.sub(r'(?<!extern )__shared__ __align__\(16\) char smem\[[^\n]*\];', 'extern __align__(16) char smem[];', s)      # the only shared memory here
        open(d + '/cuda/glimmer/' + f, 'w').write(s)
    assert seen == set(asm), seen
    open(d + '/cuda/mmq/ggml-common.h', 'w').write(open(root + '/cuda/mmq/ggml-common.h').read())
    exe = d + '/t'
    subprocess.check_call([os.environ.get('CXX', 'g++'), '-std=gnu++17', *(['-O1', '-fsanitize=address'] if os.environ.get('ASAN') else ['-O2']), '-DGL_LOW5=' + os.environ.get('LOW5', '0'), '-mfma', '-mf16c', '-mavx2', '-w', '-U_FORTIFY_SOURCE', '-fno-stack-protector', '-I' + here + '/cuda_on_cpu', '-I' + d,
                           '-o', exe, here + '/test_glimmer_kernels.cpp'])
    parts = [subprocess.Popen([exe, str(i)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=dict(os.environ, ASAN_OPTIONS='detect_stack_use_after_return=0')) for i in range(6)]
    bad = 0
    for p in parts: out = p.communicate()[0]; print(out, end=''); bad |= p.returncode != 0; p.returncode < 0 and print('FAIL: signal', -p.returncode)
    print('FAIL' if bad else 'PASS'); sys.exit(1 if bad else 0)
