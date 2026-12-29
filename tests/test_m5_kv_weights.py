#!/usr/bin/env python3
"""Two models, one folder of saved prompts: each must read its own checkpoints only.

Usage: tests/test_m5_kv_weights.py A.gguf B.gguf [root of the build]     (needs the card; about four minutes)

At T=0 every answer must be the one of a cold reading by the same model, no file of the other model may go, and the last
two starts must find their own checkpoints again."""
import json, os, re, shutil, signal, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

A, B = sys.argv[1:3]
root = Path(sys.argv[3] if len(sys.argv) > 3 else Path(__file__).resolve().parent.parent)
port = int(os.environ.get('PORT', 18467))
url = f'http://127.0.0.1:{port}/v1'
src = (Path(__file__).resolve().parent.parent / 'ds4_mistral5_cuda.cuh').read_text()
asks = [(src[20000:45000], 'Résume ce fichier en français, en cinq phrases.'),
        (src[90000:115000], 'Which three functions of this file would you test first, and why?')]
work = Path(tempfile.mkdtemp(prefix='ds4-kv-weights.'))


def answer(text):
    body = dict(model='m', messages=[dict(role='user', content=text)], max_tokens=600, temperature=0, reasoning_effort='none')
    r = urllib.request.Request(url + '/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=600) as f:
        return json.load(f)['choices'][0]['message']['content']


def run(name, model, folder):
    log = work / f'{name}.log'
    t = time.monotonic()
    with log.open('w') as f:
        p = subprocess.Popen([root / 'scripts/serve-auto.sh', model, str(port)], stdout=f, stderr=f,
                             env=dict(os.environ, KV_DIR=str(work / folder)))
    try:
        while True:
            if p.poll() is not None or time.monotonic() - t > 300:
                sys.exit(f'{name}: no server\n' + log.read_text()[-2000:])
            try:
                urllib.request.urlopen(url + '/models', timeout=2).close()
                break
            except OSError:
                time.sleep(.5)
        up = time.monotonic() - t
        out = [answer(d + '\n\n' + q) for d, q in asks]
    finally:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    s = log.read_text()
    got = dict(hits=s.count('kv cache hit text'), ignored=len(re.findall('kv cache (?:ignored|load failed)', s)),
               files={f.name for f in (work / folder).glob('*.kv')}, out=out)
    print(f"{name}: up in {up:.1f} s, {got['hits']} read back, {got['ignored']} ignored, {len(got['files'])} files", flush=True)
    return got


bad = 0


def same(got, cold):
    for g, c in zip(got['out'], cold['out']):
        if g != c:
            n = next((i for i, (x, y) in enumerate(zip(g, c)) if x != y), min(len(g), len(c)))
            print(f'       other text from character {n}: {g[n:n + 40]!r}, cold {c[n:n + 40]!r}')
    return got['out'] == cold['out']


def check(ok, what):
    global bad
    bad += not ok
    print('  ', 'ok ' if ok else 'BAD', what, flush=True)


try:
    a1 = run('A cold', A, '1')
    b2 = run('B cold', B, '2')
    check(a1['out'] != b2['out'], 'the two models write different texts')
    b1 = run('B after A', B, '1')
    check(same(b1, b2), 'answers of B = cold')
    check(b1['hits'] == 0 and b1['ignored'] > 0, 'nothing of A read, and it is said')
    check(a1['files'] and a1['files'] < b1['files'], 'files of A kept, those of B added')
    a2 = run('A after B', A, '2')
    check(same(a2, a1), 'answers of A = cold')
    check(a2['hits'] == 0 and a2['ignored'] > 0, 'nothing of B read, and it is said')
    check(b2['files'] and b2['files'] < a2['files'], 'files of B kept, those of A added')
    a3 = run('A again', A, '1')
    check(same(a3, a1) and a3['hits'] >= len(asks), 'A finds its own again, same answers')
    b3 = run('B again', B, '1')
    check(same(b3, b2) and b3['hits'] >= len(asks), 'B finds its own again, same answers')
    check(b3['files'] >= b1['files'], 'no file lost')
finally:
    if os.environ.get('KEEP'):
        print(work)
    else:
        shutil.rmtree(work)
print('FAILED' if bad else 'passed')
sys.exit(bool(bad))
