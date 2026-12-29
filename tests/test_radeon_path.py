#!/usr/bin/env python3
"""Which kernels does the real program for Radeon launch for the experts of a real Qwen4 or NemoChonk file?  No card: the runtime is tests/hip_none.cpp.
Every type of the file must come to its own kernel, as many times as there are layers of that type.  Nothing is proved about the values.
  g++ -O2 -std=c++17 -shared -fPIC -I/opt/rocm/include -Wl,-soname,libamdhip64.so.7 -o DIR/libamdhip64.so.7 tests/hip_none.cpp
  python3 tests/test_radeon_path.py DIR ./ds4 model-00001-of-00002.gguf [gfx1100]
HIP_NONE_SIZES=file (see tests/hip_none.cpp) also checks local memory and sizes of blocks.
NemoChonk goes through its launcher and ds4-server, beside ds4: all the experts on a card of 32 GB, then part of them in the RAM behind one of
24 GB (about 9 GB of RAM with the IQ2_XXS weights); then with a runtime that refuses the local memory a launch would like, and what is asked
of the streams, in order.  Qwen4 goes through its launcher too, for what stays free on small cards: SIZES="7800 9900" (MiB), DRAFT=file."""
import collections, json, os, re, shutil, signal, struct, subprocess, sys, tempfile, time, urllib.request

refused = set()
# a launch asks for 72 KiB for the draft of Qwen4 (dense_tall) and takes another kernel when that is refused, as a Radeon does: the runtime notes it if it is launched all the same
def note(text): refused.update(l for l in text.splitlines() if l.startswith('hip_none: ') and not ('dense_tall' in l and 'may not have' in l))
def fits():
    """HIP_NONE_SIZES, a file for tests/hip_none.cpp: a kernel that a card would refuse was noted by the runtime"""
    if not os.environ.get('HIP_NONE_SIZES'): return True
    for l in sorted(refused): print('     ' + l)
    print(f"{'FAIL' if refused else 'ok  '} local memory and blocks are within what a card gives"); return not refused

def libraries(program, gfx, seen):
    """no program for these cards needs hipBLASLt, which has nothing for RDNA2; one for gfx1031 or gfx1032 needs no library of products at all"""
    tool = next((t for t in ('/opt/rocm/llvm/bin/llvm-readelf', 'readelf') if shutil.which(t)))
    text = subprocess.run([tool, '-d', '--dyn-syms', '-W', program], capture_output=True, text=True, check=True).stdout
    own = gfx in ('1031', '1032'); asked = sorted({w for w in re.findall(r'(?:lib)?(?:hip|roc)blas\w*', text) if own or 'lt' in w.lower()})
    called = {k: n for k, n in seen.items() if 'blas' in k}; ours = sum(n for k, n in seen.items() if 'ds4_products' in k)
    good = not asked and (not called and ours > 0 if own else ours == 0)
    print(f"{'ok  ' if good else 'FAIL'} libraries of products: {asked or 'none that this chip lacks'}, calls {called}, kernels of our own {ours}"); return good

def experts(path):
    """type of the gate and of the down matrix of each layer"""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        _, tensors, keys = struct.unpack('<IQQ', f.read(20))
        text = lambda: f.read(struct.unpack('<Q', f.read(8))[0])
        def skip(t):
            if t == 8: text()
            elif t == 9:
                of, n = struct.unpack('<IQ', f.read(12))
                if of == 8:
                    for _ in range(n): text()
                else: f.seek(sizes[of]*n, 1)
            else: f.seek(sizes[t], 1)
        family = None
        for _ in range(keys):
            key = text(); t, = struct.unpack('<I', f.read(4))
            if key == b'general.architecture': family = text().decode()
            else: skip(t)
        found = {}
        for _ in range(tensors):
            name = text().decode(); d, = struct.unpack('<I', f.read(4)); f.seek(8*d, 1); t, _ = struct.unpack('<IQ', f.read(12))
            m = re.fullmatch(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight', name)
            if m and int(m[1]) < 40: found[m[2], int(m[1])] = t % 1000   # blk.40: the predictor.  1000 and more: packed (NemoChonk)
    return [family] + [collections.Counter(t for (k, _), t in found.items() if k == kind) for kind in ('up' if family == 'mistral5' else 'gate', 'down')]

def server(none, program, d, launcher, args, port, questions, env):
    """a launcher with the made up runtime: what each question gives (tokens), the code at the end, the log of the runtime, what was printed"""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); log = os.path.join(d, 'log'); wrap = os.path.join(d, 'server')
    with open(wrap, 'w') as f:                       # only the program gets the made up runtime, not the shell of the launcher
        f.write(f'#!/bin/sh\nLD_PRELOAD={none}/libamdhip64.so.7 LD_LIBRARY_PATH={none}:$LD_LIBRARY_PATH exec {os.path.dirname(program)}/ds4-server "$@"\n')
    os.chmod(wrap, 0o755)
    p = subprocess.Popen(['bash', f'{here}/scripts/{launcher}', *args], env={**os.environ, 'CARD': 'amd', 'BIN': wrap, 'MEMCAP': 'off', 'HIP_NONE_LOG': log, 'HIP_NONE_BIG': '200000', **env}, stdout=open(os.path.join(d, 'out'), 'w'), stderr=subprocess.STDOUT)
    def ask(more, text):
        q = {'model': 'x', 'messages': [{'role': 'user', 'content': text}], 'max_tokens': 24, **more}
        r = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(q).encode(), {'Content-Type': 'application/json'})
        return json.loads(urllib.request.urlopen(r, timeout=60).read().decode('utf-8', 'replace'))['usage']['completion_tokens']
    try:
        for _ in range(90):
            if p.poll() is not None: break
            try: urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=2); break
            except OSError: time.sleep(1)
        n = [ask(more, text) for more, text in questions]; own = int(re.search(r'RssAnon:\s+(\d+)', open(f'/proc/{p.pid}/status').read())[1]) >> 10
    except OSError: n = None
    finally:
        p.send_signal(signal.SIGTERM); code = p.wait(60)
    out = open(os.path.join(d, 'out'), errors='replace').read()
    if n is None or code: print(out[-4000:]); sys.exit(f'FAIL: answers {n}, code {code}')
    return n, {'(MiB of the server itself)': own, **{k: int(c) for c, k in (l.rstrip('\n').split('\t') for l in open(log))}}, out

def nemo(none, program, model, gfx, ups, downs):
    """three answers of the server for each card: greedy, and at temperature 1 with top_p 1 and 0.95"""
    bad = 0; matrix = gfx[:2] in ('11', '12')
    def verdict(good, what):
        nonlocal bad
        bad += not good; print(f"{'ok  ' if good else 'FAIL'} {what}")
    with tempfile.TemporaryDirectory() as d:
        def run(mib, port, words, **env):
            n, seen, out = server(none, program, d, 'serve-auto.sh', [model, str(port), '32768'], port, [({'temperature': 0}, 'mot '*words), ({'temperature': 1, 'top_p': 1}, 'Bonjour.'), ({'temperature': 1, 'top_p': 0.95}, 'Bonjour.')],
                                  {'VRAM_FREE_MIB': str(mib - 460), 'HIP_NONE_MIB': str(mib), 'HIP_NONE_GFX': gfx, **env})
            if 'HIP_NONE_NARROW' not in env: note(out)
            if n != [24, 24, 24]: print(out[-4000:]); sys.exit(f'FAIL: answers {n}')
            return seen
        # every expert on the card, more than a Radeon has for IQ2_S: each layer is then launched once a pass; and few of them on it
        full, some = run(48000, 8091, 9000, DS4_M5_DRAFT_DRAW='0', DS4_M5_T1_DEPTH='2'), run(24560, 8092, 20, DS4_M5_SHADOW_GIB='1', DS4_M5_POOL_MIB='4000', HIP_NONE_SAME='1', HIP_NONE_RAM='60000', HIP_NONE_ORDER=os.path.join(d, 'order'))
        streams(os.path.join(d, 'order'), verdict)
        narrow = run(24560, 8094, 9000, DS4_M5_SHADOW_GIB='1', DS4_M5_POOL_MIB='4000', HIP_NONE_SAME='1', HIP_NONE_RAM='60000', HIP_NONE_NARROW='1')
        verdict(not any('dsa_scores_wide' in k for k in narrow) or matrix, 'a runtime that refuses 40 KiB of local memory: the same three answers, by the narrower kernels')
        count = lambda seen, what: sum(n for k, n in seen.items() if what in k)
        for what, wanted in (('expert_up', ups), ('expert_down', downs)):
            for name, seen in (('all here', full), ('few here', some)):
                got = collections.Counter()
                for k, n in seen.items():
                    m = re.search(what + r'ILi(\d+)E', k)
                    if m: got[int(m[1])] += n
                passes = min(got[t]//n for t, n in wanted.items())
                # the draft has a layer of its own: one of the types has a bit more, or a type of its own
                own = sum(got.values()) - passes*sum(wanted.values())
                verdict(passes > 0 and (name == 'few here' or own >= 0 and sum(got[t] != n*passes for t, n in wanted.items()) + len(set(got) - set(wanted)) <= 1), f"{what:11} {name} layers by type {dict(sorted(wanted.items()))}, launches {dict(sorted(got.items()))}")
        batches = {int(m[1]) for k in full for m in [re.search(r'5batchILi(\d+)E', k)] if m}
        verdict(set(ups) | set(downs) <= batches, f'prompts: products of the types {sorted(batches)}')
        verdict(count(some, 'expert_up') > count(some, '6gatherE'), f"late experts have their own launches: {count(some, 'expert_up')} for {count(some, '6gatherE')} passes of a layer")
        verdict(any('expert_upILi' in k and 'ELi4E' in k and n > 24 for k, n in full.items()), 'drafts are checked together with the word before them')
        # 24 words, at most three for one pass (the word and two drafts)
        drawn = count(full, 'sample_putILb0'), count(full, 'sample_putILb1')
        verdict(min(drawn) >= 8, f'words drawn on the card: {drawn[0]} passes at top_p 1, {drawn[1]} at 0.95')
        tiles, plain = ('attn_mqa_prefill_tc', 'attn_mqa_dec_splitk_tc', 'dsa_scores_half', 'dsa_near'), ('attn_mqa_fast', 'attn_dec_scores3', 'dsa_scores_wide')
        for k in tiles if matrix else plain: verdict(count(full, k) > 0, f'{k}: {count(full, k)}')
        for k in () if matrix else tiles: verdict(count(full, k) == 0, f'{k} is not launched without matrix instructions')
        verdict(full.get('(graphs)') == 0 and some.get('(graphs)') == 0, 'no graph')
    bad += not libraries(program + '-server', gfx, full)
    bad += not fits()
    print('path of NemoChonk on Radeon:', 'FAIL' if bad else 'PASS'); return bad != 0

def streams(path, verdict):
    """HIP_NONE_ORDER: the experts that come late, and how often the processor waits for the whole card"""
    rows = [l.rstrip('\n').split('\t') for l in open(path)]; made = {}; stale = 0; asked = collections.defaultdict(list)
    for k, (what, stream, event, name) in enumerate(rows):
        if what == 'record': made[event] = stream
        elif what == 'wait': stale += event not in made; asked[stream].append(('w', made.get(event)))
        elif what == 'launch': asked[stream].append(('u' if 'expert_up' in name else 'd' if 'expert_down' in name else '.', None))
    late = other = 0
    for stream, steps in asked.items():         # those that are there; the weights of the others arrive; they run, and never before
        for m in re.finditer('(?<=[ud])w(?=[uw])w*u', ''.join(s for s, _ in steps)):
            late += 1; other += any(s == 'w' and by not in (None, stream) for s, by in steps[m.start():m.end()])
    verdict(stale == 0, f"no wait for an event that nobody recorded ({sum(r[0] == 'wait' for r in rows)} waits)")
    verdict(late > 0 and late == other, f'late experts: {late} launches wait for the event of a copy stream, after those that are there')
    n = sum(r[0] == 'sync all' for r in rows); verdict(n <= 10, f"the processor waits {n} times for the whole card, {sum(r[0] == 'sync' for r in rows)} times for a stream")

def reserve(none, program, model, gfx):
    """what stays free of a small card at the worst moment: 512 MiB at least, unless DS4_QWEN4_SPARE_MIB says otherwise; and what that takes in RAM"""
    bad = 0; drafts = ['off'] + ([os.environ['DRAFT']] if os.environ.get('DRAFT', 'off') != 'off' else [])
    with tempfile.TemporaryDirectory() as d:
        def peak(mib, draft, **env):
            n, seen, out = server(none, program, d, 'serve-qwen4-auto.sh', [model, '8095'], 8095, [({'temperature': 0}, 'mot '*6000), ({'temperature': 0}, 'Bonjour.')],
                                  {'VRAM_FREE_MIB': str(mib), 'HIP_NONE_MIB': str(mib), 'HIP_NONE_GFX': gfx, 'HIP_NONE_SAME': '1', 'HIP_NONE_RAM': '30000', 'DRAFT': draft, **env})
            note(out); held = re.findall(r'packed: experts.*', out); return mib - seen['(MiB of the card at most)'], seen['(MiB of the host at most)'], (held or ['?'])[0][:150], n
        for mib in map(int, os.environ.get('SIZES', '7800 9900 11900').split()):
            for draft in drafts:
                left, host, held, n = peak(mib, draft); good = left >= 512; bad += not good
                print(f"{'ok  ' if good else 'FAIL'} {mib} MiB, {'no draft' if draft == 'off' else 'a draft'}: {left} MiB stay free at the worst moment, {host} MiB of RAM for the card; {held}; answers {n}", flush=True)
                if mib < 14000:
                    was, before, _, _ = peak(mib, draft, DS4_QWEN4_SPARE_MIB='384'); good = was < left and host - before <= 128; bad += not good
                    print(f"{'ok  ' if good else 'FAIL'} {mib} MiB, DS4_QWEN4_SPARE_MIB=384: {was} MiB stay free; the reserve of a Radeon takes {host - before} MiB more of RAM, 128 counted by the launcher", flush=True)
            # as little RAM as the launcher accepts, which a control group sets: what the card reads and what the server takes stay under it
            if mib < 14000:
                group = os.path.join(d, 'group'); os.makedirs(group, exist_ok=True)
                def limit(ram):
                    for f, text in (('max', ram << 20), ('current', 0), ('stat', 'active_file 0')): open(f'{group}/memory.{f}', 'w').write(str(text))
                limit(1000); said = subprocess.run(['bash', os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/scripts/serve-qwen4-auto.sh', model], capture_output=True, text=True, env={**os.environ, 'CARD': 'amd', 'VRAM_FREE_MIB': str(mib), 'CGROUP_TOP': group, 'CGROUP_AT': ''}).stderr
                ram = int(re.search(r'(\d+) needed', said)[1]); limit(ram); n, seen, out = server(none, program, d, 'serve-qwen4-auto.sh', [model, '8095'], 8095, [({'temperature': 0}, 'mot '*6000), ({'temperature': 0}, 'Bonjour.')],
                    {'VRAM_FREE_MIB': str(mib), 'HIP_NONE_MIB': str(mib), 'HIP_NONE_GFX': gfx, 'HIP_NONE_SAME': '1', 'HIP_NONE_RAM': str(ram), 'DRAFT': drafts[-1], 'CGROUP_TOP': group, 'CGROUP_AT': ''})
                note(out); left, host, own = mib - seen['(MiB of the card at most)'], seen['(MiB of the host asked from the runtime)'], seen['(MiB of the server itself)']; good = left >= 512 and host + own <= ram; bad += not good
                print(f"{'ok  ' if good else 'FAIL'} {mib} MiB, the least RAM accepted, {ram} MiB: {own} taken by the server, copies of experts included, and {host} asked from the runtime; {left} MiB of the card stay free; answers {n}", flush=True)
    return bad

def main():
    none, program, model = (os.path.abspath(p) for p in sys.argv[1:4]); gfx = (sys.argv[4] if len(sys.argv) > 4 else 'gfx1100')[3:]
    family, gates, downs = experts(model); bad = 0
    if family == 'mistral5': return nemo(none, program, model, gfx, gates, downs)
    with tempfile.TemporaryDirectory() as d:
        def run(mib, *args, prompt=('-p', 'Bonjour, raconte une histoire.'), **env):
            log = os.path.join(d, 'log')
            r = subprocess.run([program, '--rocm', '-m', model, '-c', '16384', *prompt, '-n', '9', '--temp', '0', *args], capture_output=True, text=True, timeout=110,
                               env={**os.environ, 'LD_PRELOAD': none + '/libamdhip64.so.7', 'LD_LIBRARY_PATH': none + ':/opt/rocm/lib', 'HIP_NONE_LOG': log, 'HIP_NONE_MIB': str(mib), 'HIP_NONE_GFX': gfx, **env})
            note(r.stderr)
            if r.returncode: print(r.stderr[-4000:]); sys.exit(1)
            return {n: int(k) for k, n in (l.rstrip('\n').split('\t') for l in open(log))}
        full, some = run(24560), run(8176, DS4_QWEN4_LEND='1')
        # a prompt long enough for a choice of keys: 5000 words
        long = os.path.join(d, 'long'); open(long, 'w').write('un mot de plus, '*1250)
        read = run(24560, prompt=('--prompt-file', long))
        good = any('attention_union' in k for k in read) == (gfx[:2] in ('11', '12')); bad += not good      # RDNA2 has no tiles for two tokens at a time
        print(f"{'ok  ' if good else 'FAIL'} a long prompt: the keys of two tokens together with matrix instructions, not without")
        for what, wanted in (('glu', gates), ('down', downs)):
            for name, seen, exact in (('all on the card', full, True), ('8 GB', some, False)):
                got = collections.Counter()
                for k, n in seen.items():
                    m = re.search(r'\d%s_amdILi(\d+)E' % what, k)
                    if m: got[int(m[1])] += n
                # a decoded pass launches one product a layer when everything is there; with a cache of experts, one or more
                passes = sum(got.values())//40 if exact else 1
                good = passes > 0 and set(got) == set(wanted) and all(got[t] == n*passes if exact else got[t] >= n for t, n in wanted.items())
                bad += not good
                print(f"{'ok  ' if good else 'FAIL'} {what:4} {name:15} layers by type {dict(sorted(wanted.items()))}, launches {dict(sorted(got.items()))}")
        batches = {int(m[1]) for k in full for m in [re.search(r'5batchILi(\d+)E', k)] if m}
        good = set(gates) | set(downs) <= batches; bad += not good
        print(f"{'ok  ' if good else 'FAIL'} prompts: products of the types {sorted(batches)}")
        bad += not libraries(program, gfx, full)
        good = full.get('(graphs)') == 0; bad += not good; print(f"{'ok  ' if good else 'FAIL'} no graph unless it is asked for")
        recorded = run(24560, DS4_QWEN4_GRAPHS='1'); good = recorded.get('(graphs)', 0) > 0; bad += not good
        print(f"{'ok  ' if good else 'FAIL'} DS4_QWEN4_GRAPHS=1: {recorded.get('(graphs)')} passes come from a graph")
    bad += reserve(none, program, model, gfx)
    bad += not fits()
    print('path of the experts on Radeon:', 'FAIL' if bad else 'PASS'); return bad != 0
sys.exit(main())
