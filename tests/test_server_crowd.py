#!/usr/bin/env python3
"""64 requests of 32 MB and 200 silent connections at once, during a normal conversation.

Usage: tests/test_server_crowd.py [URL [pid of the server]]     (needs a server with a model; about two minutes)

The server must stay up, answer each large request (a clear refusal is an answer), cut the silent connections, and give
the normal conversation the same answers during and after as before.  With the pid (Linux, cgroup v2): the RAM."""
import collections, http.client, json, socket, sys, threading, time
from pathlib import Path
from urllib.parse import urlparse

url = urlparse(sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8080')
pid = int(sys.argv[2]) if len(sys.argv) > 2 else 0
SIZE, LARGE, SILENT = 32_000_000, 64, 200
bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print(('ok      ' if ok else 'FAILED  ') + what, flush=True)


def ram():
    if not pid: return {}
    try:
        g = Path('/sys/fs/cgroup' + Path(f'/proc/{pid}/cgroup').read_text().strip().split(':', 2)[2])
        stat = dict(l.split() for l in (g / 'memory.stat').read_text().splitlines())
        events = dict(l.split() for l in (g / 'memory.events').read_text().splitlines())
        return dict(peak=int((g / 'memory.peak').read_text()) / 2**30, now=int((g / 'memory.current').read_text()) / 2**30,
                    files=int(stat['file']) / 2**30, killed=int(events['oom_kill']))
    except OSError:
        return dict(gone=True)


def post(body, timeout=300):
    """(code, answer); the answer can come before the body is taken whole"""
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)
    try:
        try: c.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        except (BrokenPipeError, ConnectionResetError): pass
        r = c.getresponse()
        return r.status, r.read().decode('utf-8', 'replace')
    except (OSError, http.client.HTTPException) as e:
        return type(e).__name__, ''
    finally: c.close()


def chat(messages, n):
    code, text = post(json.dumps(dict(model='m', messages=messages, max_tokens=n, temperature=0, reasoning_effort='none')))
    if code != 200: return code, text[:200]
    m = json.loads(text)['choices'][0]['message']
    return code, (m.get('reasoning_content') or '') + (m['content'] or '')


def talk():
    m, out = [dict(role='user', content='Give the first eight prime numbers, then explain in two sentences why 1 is not one.')], []
    for q in ('Et en français ?', None):
        code, text = chat(m, 90)
        out.append((code, text))
        if code != 200: break
        m += [dict(role='assistant', content=text), dict(role='user', content=q)]
    return out


def body(kind):
    head, tail = b'{"model":"m","max_tokens":8,"messages":[', b']}'
    room = SIZE - len(head) - len(tail)
    if kind == 'words': return head + b'{"role":"user","content":"' + (b'the red fox reads line 42, ' * (room // 27 + 1))[:room - 28] + b'"}' + tail
    if kind == 'letters': return head + b'{"role":"user","content":"' + b'a' * (room - 28) + b'"}' + tail
    one = b'{"role":"user","content":"a"},'
    return head + (one * (room // len(one)))[:-1] + tail


ref = talk()
check(all(c == 200 and t for c, t in ref) and len(ref) == 2, f'conversation before: {ref[0][1][:60]!r}')
start = ram()
bodies = {k: body(k) for k in ('words', 'letters', 'messages')}
codes, during, silent, stop = [], [], [], threading.Event()


def large(i):
    kind = ('words', 'messages', 'words', 'letters')[i % 4]
    t = time.monotonic()
    code, text = post(bodies[kind])
    try: why = json.loads(text)['error']['message'][:70]
    except (ValueError, KeyError, TypeError): why = text[:70]
    codes.append((kind, code, why, time.monotonic() - t))


def mute(i):
    t = time.monotonic()
    try:
        s = socket.create_connection((url.hostname, url.port), 60)
        if i % 2: s.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nContent-Le')
        while s.recv(4096): pass
        silent.append(time.monotonic() - t)
        s.close()
    except OSError as e: silent.append(type(e).__name__)


def normal():
    while not stop.is_set(): during.append(talk())


t0 = time.monotonic()
others = [threading.Thread(target=mute, args=(i,)) for i in range(SILENT)] + [threading.Thread(target=large, args=(i,)) for i in range(LARGE)]
n = threading.Thread(target=normal)
for t in others[:SILENT]: t.start()
n.start()
for t in others[SILENT:]: t.start()
for t in others: t.join()
took = time.monotonic() - t0
stop.set()
n.join()

for (code, why), k in sorted(collections.Counter((str(c), w) for _, c, w, _ in codes).items()): print(f'        {k:2} x {code} {why}')
check(len(codes) == LARGE and all(c in (400, 413, 503) for _, c, _, _ in codes), f'{LARGE} requests of 32 MB: a clear refusal each, the last after {max(s for *_, s in codes):.1f} s')
cuts = [s for s in silent if isinstance(s, float)]
check(len(cuts) == SILENT and max(cuts) < 30, f'{SILENT} silent connections: {len(cuts)} closed by the server, the last after {max(cuts, default=0):.1f} s')
check(during and all(d == ref for d in during), f'conversation during the {took:.0f} s of it: {sum(d == ref for d in during)} of {len(during)} as before')
for d in during:
    if d != ref: print('       ', d); break
after = talk()
check(after == ref, 'conversation after' + ('' if after == ref else f': {after}'))

# a document that nearly fills the context is taken: it is being read when the client leaves
try:
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=30)
    c.request('GET', '/v1/models')
    ctx = json.load(c.getresponse())['data'][0]['context_length']
    line = 'Commande 1042 : client Garnier, ville Dijon, prix 375 EUR, livrée mardi. '
    doc = line * int(ctx * .86 / 27)
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=8)
    c.request('POST', '/v1/chat/completions', json.dumps(dict(model='m', messages=[dict(role='user', content=doc)], max_tokens=4)), {'Content-Type': 'application/json'})
    try: r = c.getresponse(); answer = f'{r.status} {r.read()[:200]!r}'
    except TimeoutError: answer = 'being read'
    c.close()
    check(answer == 'being read' or answer.startswith('200'), f'document of {len(doc.encode()) / 1e6:.2f} MB, context {ctx}: {answer}')
    time.sleep(2)
    check(talk() == ref, 'conversation after the document')
except (OSError, ValueError, KeyError) as e: check(False, f'document: {type(e).__name__} {e}')
end = ram()
if pid:
    print('RAM before', {k: round(v, 2) for k, v in start.items()}, 'after', {k: round(v, 2) for k, v in end.items()}, '(GiB)')
    check(not end.get('gone') and end['killed'] == 0, 'the server is alive')
print('FAILED' if bad else 'PASS')
sys.exit(bad != 0)
