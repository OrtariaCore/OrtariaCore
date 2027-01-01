#!/usr/bin/env python3
"""The host code of the Windows version, compiled by mingw-w64 and run under Wine: no Windows, no card, no model.

    python3 tests/test_windows.py [--out folder] [--jobs n] [--only name,name] [--keep]

What it proves: the C and C++ files of ds4-server compile and link for Windows, and the tests that need no card pass there, os/windows
under them.  What it does not: that cl.exe, clang and nvcc on Windows take the same files, nor that Windows itself answers as Wine does.
The functions of the card are replaced by empty ones, made here from what the linker lacks: whoever calls them gets 0."""
import argparse, concurrent.futures as cf, glob, os, re, shutil, subprocess, sys, tempfile, time

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CC, CXX = 'x86_64-w64-mingw32-gcc-posix', 'x86_64-w64-mingw32-g++-posix'
INC = ['-I' + TOP, '-Ios/windows/include', '-Ios/windows', '-D_GNU_SOURCE', '-D__USE_MINGW_ANSI_STDIO=1', '-DDS4_TEST_WINE=1']
SHIM = ['-include', 'ds4_win.h']
C = ['-std=c99', '-march=x86-64-v3', '-Wall', '-Wextra', '-Wno-unused-function', '-fno-finite-math-only']
LIBS = ['-lws2_32', '-lpsapi', '-lshell32', '-ladvapi32', '-lm']
SYS = ['os/windows/ds4_win.c', 'os/windows/ds4_win_uring.c', 'os/windows/ds4_win_main.c']
HOST = ['ds4.c', 'ds4_image.c', 'ds4_ssd.c', 'ds4_layer_pack.c', 'ds4_engram.c', 'os/windows/ds4_win_no_network.c']
GLIMMER = ['ds4_glimmer.c', 'ds4_glimmer_guide.c', 'ds4_glimmer_image.c', 'ds4_glimmer_text.c', 'ds4_glimmer_store.c', 'ds4_glimmer_server.c']
SERVER = ['ds4_server.c', 'ds4_help.c', 'ds4_kvstore.c', 'rax.c', 'ds4_gpu_args.c'] + HOST + GLIMMER
CPP = ['cuda/qwen4/ngram.cpp']
CPU = ['cuda/mistral5/cpu.cpp']
FAKE = ['tests/glimmer_fake_engine.c']
SMALL = ['ds4_glimmer.c', 'ds4_glimmer_guide.c', 'ds4_glimmer_text.c']
GNU = ['-std=gnu11']
NOT_FAST = ['-fno-fast-math']
# posix_memalign: only the kernels' tests of ds4_test want it, and what it gives could not go to free() there.
# name: (sources, flags of the first one, [arguments of each run], limit in seconds)
PROGRAMS = {
    'ds4-server':        (SERVER + CPP + CPU, [], [], 0),
    'ds4-bench':         (['ds4_bench.c', 'ds4_help.c', 'ds4_gpu_args.c'] + HOST + CPP, [], [], 0),
    'test_os':           (['tests/test_os.c'], GNU, [[]], 60),
    'test_qwen4_ngram':  (['tests/test_qwen4_ngram.cpp'] + CPP, [], [[str(i)] for i in range(5)], 300),
    'test_linux_memory': (['tests/test_linux_memory.c'], [], [[]], 60),
    'test_m5_memory':    (['tests/test_m5_memory.c'], [], [[]], 60),
    'test_m5_rule':      (['tests/test_m5_rule.c'], [], [[]], 120),
    'test_engram':       (['tests/test_engram.c', 'ds4_engram.c'], [], [[]], 120),
    'test_layer_pack':   (['tests/test_layer_pack.c', 'ds4_layer_pack.c'], [], [[]], 60),
    'test_gpu_args':     (['tests/test_gpu_args.c', 'ds4_gpu_args.c:-DDS4_NO_GPU'], ['-DDS4_NO_GPU'], [[]], 60),
    'test_prompt_prefix': (['tests/test_prompt_prefix.c', 'ds4_prompt_prefix.c'], [], [[]], 60),
    'test_image_decode': (['tests/test_image_decode.c', 'ds4_image.c'], [], [[]], 60),
    'test_deepseek4_vision_image': (['tests/test_deepseek4_vision_image.c', 'ds4_image.c'], [], [[]], 60),
    'test_qwen4_suffix': (['tests/test_qwen4_suffix.c'], [], [[]], 60),
    'test_glimmer_split': (['tests/test_glimmer_split.cpp'], [], [[]], 60),
    'test_glimmer_copy': (['tests/test_glimmer_copy.c'] + SMALL, GNU, [[]], 300),
    'test_glimmer_sample': (['tests/test_glimmer_sample.c'] + FAKE + SMALL, GNU, [[]], 300),
    'test_glimmer_guide': (['tests/test_glimmer_guide.c'] + FAKE + SMALL, GNU, [[]], 300),
    'test_glimmer_store': (['tests/test_glimmer_store.c'] + FAKE, GNU, [[]], 300),
    'glimmer_fake_server': (['tests/glimmer_fake_server.c'] + FAKE + GLIMMER + ['ds4_image.c'], GNU, [], 0),
    'ds4_test':          (['tests/ds4_test.c', 'ds4_help.c', 'ds4_kvstore.c', 'rax.c'] + HOST + GLIMMER + CPP, ['-Dposix_memalign(p,a,n)=(*(p)=NULL,ENOMEM)'], [['--server']], 300),
    'test_m5_sample':    (['tests/test_m5_sample.c'] + HOST + CPP, [], None, 0),
    'test_qwen4_state':  (['tests/test_qwen4_state.c'] + HOST[1:] + CPP, NOT_FAST, [[]], 120),
    'test_qwen4_ngrams': (['tests/test_qwen4_ngrams.c'] + HOST[1:] + CPP, NOT_FAST, [[]], 120),
    'test_qwen4_memory': (['tests/test_qwen4_memory.c'] + HOST[1:] + CPP, NOT_FAST, [[]], 120),
    'test_qwen4_mtp_policy': (['tests/test_qwen4_mtp_policy.c'] + HOST[1:] + CPP, NOT_FAST, [[]], 120),
    'test_session_state': (['tests/test_session_state.c'] + HOST[1:], ['-DDS4_NO_GPU'], [[]], 120),
}
# Not run: test_glimmer_memory lives on fork(); test_m5_sample draws on the card.
PROGRAMS.pop('test_m5_sample')
PYTHON = {'http of Glimmer': 'tests/test_glimmer_http.py', 'contexts of Glimmer': 'tests/test_glimmer_context.py'}


def run(cmd, **kw):
    return subprocess.run(cmd, cwd=TOP, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', **kw)


def main():
    a = argparse.ArgumentParser(); a.add_argument('--out'); a.add_argument('--jobs', type=int, default=min(10, os.cpu_count() or 4)); a.add_argument('--only', default=''); a.add_argument('--keep', action='store_true')
    a = a.parse_args()
    out = os.path.abspath(a.out) if a.out else tempfile.mkdtemp(prefix='ds4-windows-')
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, LC_ALL='C.UTF-8', GLIMMER_TEST_WINDOWS='1', WINEDEBUG='-all', WINEPREFIX=os.environ.get('WINEPREFIX', os.path.join(out, 'wine')))
    only = [x for x in a.only.split(',') if x]
    programs = {k: v for k, v in PROGRAMS.items() if not only or k in only}
    failed = []
    newest = max(os.path.getmtime(f) for f in glob.glob(TOP + '/*.h') + glob.glob(TOP + '/os/windows/**/*.h', recursive=True) + glob.glob(TOP + '/cuda/*/*.h') + glob.glob(TOP + '/ds4*.c') + glob.glob(TOP + '/*.inc'))

    def compile_one(job):
        src, flags, obj = job
        path = os.path.join(TOP, src)
        if os.path.exists(obj) and os.path.getmtime(obj) > max(os.path.getmtime(path), newest if not src.startswith('ds4') else max(newest, 0)): return src, True, ''
        if src.endswith('.cpp'): cmd = [CXX, '-O2', '-std=c++17', '-march=x86-64-v3', '-Wall'] + INC + SHIM
        elif src in SYS: cmd = [CC, '-O2', '-std=c11', '-march=x86-64-v3', '-Wall', '-Wextra'] + INC
        else: cmd = [CC, '-O1' if src.startswith('tests/') else '-O3'] + ([] if src.startswith(('ds4_glimmer', 'tests/', 'ds4_engram')) else ['-ffast-math']) + C + INC + SHIM + (['-std=gnu11'] if src.startswith('ds4_glimmer') else [])
        r = run(cmd + flags + ['-c', '-o', obj, src], env=dict(env, LC_ALL='C'))
        return src, r.returncode == 0, r.stdout
    jobs, objs = {}, {}
    for name, (srcs, flags, _, _) in programs.items():
        objs[name] = []
        for i, s in enumerate(srcs + (SYS[:2] if srcs[0].endswith('.cpp') else SYS)):
            s, _, extra = s.partition(':')
            f = (flags if i == 0 else []) + ([extra] if extra else [])
            obj = os.path.join(out, re.sub(r'\W+', '_', s + ' '.join(f)) + '.o')
            jobs[obj] = (s, f, obj); objs[name].append(obj)
    t = time.time()
    with cf.ThreadPoolExecutor(a.jobs) as pool:
        for src, ok, said in pool.map(compile_one, sorted(jobs.values(), key=lambda j: 'ds4.c' not in j[0] and 'tests/' not in j[0])):
            if not ok: failed.append('compile ' + src); print('NOT COMPILED', src + '\n' + '\n'.join(l for l in said.split('\n') if 'error' in l)[:3000])
    print(f'{len(jobs)} files compiled for Windows in {time.time() - t:.0f} s'); sys.stdout.flush()

    def link(name):
        exe, fake = os.path.join(out, name + '.exe'), os.path.join(out, name + '.fake')
        cmd = [CXX, '-static', '-o', exe] + objs[name]
        r = run(cmd + LIBS, env=dict(env, LC_ALL='C'))
        lacks = sorted(set(re.findall(r"undefined reference to `(\w+)'", r.stdout)))
        other = [x for x in lacks if not re.match(r'ds4_gpu_|qx_|qd_|glm_|g_gpu|g_n_gpus|ds4_m5_|ds4_v|ds4_rocm|mm', x)]
        if lacks and not other:
            open(fake + '.c', 'w').write(''.join(f'long long {x}(void) {{ return 0; }}\n' for x in lacks))
            run([CC, '-w', '-c', '-o', fake + '.o', fake + '.c'])
            r = run(cmd + [fake + '.o'] + LIBS, env=dict(env, LC_ALL='C'))
        return name, r.returncode == 0, len(lacks), other or r.stdout[-1500:]
    with cf.ThreadPoolExecutor(a.jobs) as pool:
        for name, ok, lacks, said in pool.map(link, programs):
            if not ok: failed.append('link ' + name); print('NOT LINKED', name, said)
            elif lacks: print(f'{name}: linked, {lacks} functions of the card replaced by empty ones')
    print('all linked' if not failed else 'failed so far: ' + ', '.join(failed)); sys.stdout.flush()
    run(['wineboot', '-i'], env=env, timeout=120)

    def test(job):
        name, args, limit = job
        exe = os.path.join(out, name + '.exe'); t = time.time()
        if not os.path.exists(exe): return name, False, 'not there', 0
        # to a file: a process of wine that outlives the test would keep a pipe open
        with tempfile.TemporaryFile() as said:
            read = lambda: (said.seek(0), said.read().decode('utf-8', 'replace'))[1]
            try: r = subprocess.run(['wine', exe] + args, cwd=TOP, env=env, stdout=said, stderr=subprocess.STDOUT, timeout=limit)
            except subprocess.TimeoutExpired: return name, False, 'more than %d s\n' % limit + read()[-1500:], limit
            return ' '.join([name] + args), r.returncode == 0, read(), time.time() - t
    def http(job):
        what, script = job; t = time.time(); shell = os.path.join(out, 'glimmer_fake_server')
        with open(shell, 'w') as f: f.write('#!/bin/bash\n# the folders of the test are those of Linux\nexec wine "%s.exe" "${@/#\\//Z:/}"\n' % shell)
        os.chmod(shell, 0o755)
        control = shell + '.' + re.sub(r'\W', '', script); open(control, 'w').close()
        # signals do not reach a program under Wine: a letter in a file stands for them
        again = ('import runpy, signal, subprocess, sys\nc = %r\ndef send(self, s):\n'
                 '    open(c, "w").write({signal.SIGUSR1: "h", signal.SIGUSR2: "f", signal.SIGTERM: "t"}[s])\n'
                 'def Popen(*a, start=subprocess.Popen, **k):\n    open(c, "w").close(); return start(*a, **k)\n'
                 'subprocess.Popen.send_signal = send; subprocess.Popen.terminate = lambda self: send(self, signal.SIGTERM)\n'
                 'subprocess.Popen = Popen\nsys.argv = [%r, %r]; runpy.run_path(sys.argv[0], run_name="__main__")\n') % (control, script, shell)
        try: r = subprocess.run([sys.executable, '-c', again], cwd=TOP, env=dict(env, DS4_TEST_CONTROL='Z:' + control), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=400)
        except subprocess.TimeoutExpired as e: return what, False, 'more than 400 s\n' + (e.stdout or b'').decode('utf-8', 'replace')[-1500:], 400
        return what, r.returncode == 0, r.stdout.decode('utf-8', 'replace'), time.time() - t
    runs = [(n, args, limit) for n, (_, _, all_args, limit) in programs.items() for args in all_args]
    with cf.ThreadPoolExecutor(max(2, a.jobs * 2 // 3)) as pool:
        waits = [pool.submit(test, r) for r in runs] + ([pool.submit(http, p) for p in PYTHON.items()] if 'glimmer_fake_server' in programs else [])
        for w in cf.as_completed(waits):
            name, ok, said, took = w.result()
            print('%-34s %s  %.0f s' % (name, 'ok' if ok else 'FAILED', took)); sys.stdout.flush()
            if not ok: failed.append(name); print('    ' + '\n    '.join(said.replace('\r', '').strip().split('\n')[-15:]))
    subprocess.run(['wineserver', '-k'], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not a.out and not a.keep: shutil.rmtree(out, ignore_errors=True)
    print('all good under Wine' if not failed else '%d FAILED: %s' % (len(failed), ', '.join(failed)))
    return 1 if failed else 0


if __name__ == '__main__': sys.exit(main())
