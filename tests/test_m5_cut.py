#!/usr/bin/env python3
"""A prompt whose reading was cut, then sent again: at T=0 the answers must be those of a cold reading.

Usage: tests/test_m5_cut.py [URL]     a Mistral 5 server with nothing else to do (needs the card; about two minutes)

At two places: the reading of a conversation is cut right after its first question, which is then asked alone (the state
is there, its logits were never computed), and a whole text is cut then sent again."""
import http.client, json, sys, time
from pathlib import Path
from urllib.parse import urlparse

url = urlparse(sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8080')
src = (Path(__file__).resolve().parent.parent / 'ds4_server.c').read_text()
assert len(src) > 600000
CHUNK = 2048


def user(text): return dict(role='user', content=text)


def send(messages, n):
    c = http.client.HTTPConnection(url.hostname, url.port, timeout=600)
    c.request('POST', '/v1/chat/completions', json.dumps(dict(model='m', messages=messages, max_tokens=n, temperature=0, reasoning_effort='none')),
              {'Content-Type': 'application/json'})
    return c


def ask(messages, n=120):
    t = time.monotonic()
    c = send(messages, n)
    r = json.load(c.getresponse())
    c.close()
    u, m = r['usage'], r['choices'][0]['message']
    text = (m.get('reasoning_content') or '') + (m['content'] or '')
    assert text or n < 9
    return dict(text=text, thought=bool(m.get('reasoning_content')), prompt=u['prompt_tokens'], kept=u['prompt_tokens_details']['cached_tokens'], s=time.monotonic() - t)


def cut(messages, after):
    c = send(messages, 120)
    time.sleep(after)
    c.close()
    time.sleep(.5)


# Another text: nothing is left of the one before, except its logits in a server that is wrong.  Every answer to a
# question starts with the same [THINK], so those would not show: the first of these that starts
# another way is taken.
OTHERS = [[dict(role='system', content='One, two, three, four, five, six,')],
          [user('Say yes.'), dict(role='assistant', content='Yes.'), dict(role='tool', content='ok')],
          [user('Count to three.'), dict(role='assistant', content='One, two, three.')]]
OTHER = OTHERS[0]


def other(): return ask(OTHER, 8)


def compare(name, messages, got):
    global bad
    other()
    cold = ask(messages)
    same, read = got['text'] == cold['text'], cold['kept'] < CHUNK
    bad += not (same and read)
    print(f"{name}: {got['kept']} of {got['prompt']} tokens kept, {'same answer as cold' if same else 'NOT THE COLD ANSWER'}"
          + ('' if read else ', THE REFERENCE WAS NOT COLD'), flush=True)
    if not same: print(f"  after the cut: {got['text'][:150]!r}\n  cold:          {cold['text'][:150]!r}")


bad = 0
for OTHER in OTHERS:
    try:
        if not other()['thought']: break
    except KeyError: pass                   # refused
else: print('every text starts with [THINK]: a wrong first word would not show')
for k, chunks in enumerate((2, 5)):
    # a first question that ends exactly with a chunk
    want, pad = chunks * CHUNK, 0
    body = src[50000 + 30000 * k:][:int(want * 2.2)]
    question = lambda: [user(f'File {k}.\n{body}\n{" a" * pad}\nWhich functions are defined here? Three lines.')]
    for _ in range(8):
        r = ask(question(), 1)
        if r['prompt'] == want: break
        pad += want - r['prompt']
        if pad < 0: body, pad = body[:len(body) + 3 * pad - 60], 0
    else: sys.exit(f"no question of {want} tokens ({r['prompt']})")
    talk = question() + [dict(role='assistant', content='Which ones do you mean?'), user(src[200000:260000] + '\nAnd here? Three lines.')]
    other()
    whole_time = ask(question(), 1)['s']
    for early in (.4, .55, .25, .7, .1):    # the cut must fall in the last chunk of the question
        other()
        cut(talk, max(whole_time - early, .05))
        got = ask(question())
        if got['kept'] == want: break
    else:
        bad += 1
        print(f'exact prefix, {want} tokens: never cut there, NOT TESTED')
    compare(f'exact prefix, {want} tokens', question(), got)
    whole = [user(f'Text {k}.\n{src[300000 + 40000 * k:][:50000]}\nSummarise this file in five sentences.')]
    other()
    cut(whole, 1.5 + 2.5 * k)
    got = ask(whole)
    if not 0 < got['kept'] < got['prompt']:
        bad += 1
        print('the whole text was not cut on the way: NOT TESTED')
    compare('whole text', whole, got)
print('FAILED' if bad else 'PASS')
sys.exit(bad != 0)
