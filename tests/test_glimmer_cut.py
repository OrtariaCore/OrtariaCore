#!/usr/bin/env python3
"""A reply of Glimmer cut by max_tokens inside a character, on the fake engine, where one token is one byte: SERVER is
tests/glimmer_fake_server.  The JSON stays valid, and the first bytes of the character are dropped, not replaced."""
import json, os, socket, subprocess, sys, time, urllib.request

server, bad = os.path.abspath(sys.argv[1]), 0


def check(ok, what):
    global bad
    bad += not ok
    if not ok:
        print("FAIL", what, flush=True)


def run(reply, ask):
    """ask(post) on a server whose model says these bytes"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([server, str(port), "8192"], stderr=subprocess.DEVNULL, env={**os.environb, b"GLIMMER_FAKE_REPLY": reply})

    def post(**more):
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], **more}).encode()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout=20) as r:
            return r.read()
    try:
        for _ in range(200):
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                break
            except OSError:
                time.sleep(0.02)
        ask(post)
    finally:
        proc.terminate()
        proc.wait(30)


def read(raw, stream, key):
    raw.decode()  # strict
    if not stream:
        c = json.loads(raw)["choices"][0]
        return c["message"].get(key) or "", c["finish_reason"]
    text, why = "", None
    for line in raw.split(b"\n"):
        if line.startswith(b"data: {"):
            c = json.loads(line[6:])["choices"][0]
            text, why = text + (c["delta"].get(key) or ""), c["finish_reason"] or why
    return text, why


text = "a\u2014\u00e9 \U0001F600 fin"
data = text.encode()
for to, key in ((b" to=user|", "content"), (b" to=self|", "reasoning_content")):
    def cuts(post):
        for n in range(1, len(data) + 1):
            for stream in (False, True):
                got, why = read(post(max_tokens=len(to) + n, stream=stream), stream, key)
                check(got == data[:n].decode(errors="ignore") and why == "length", f"{key} cut after {n} bytes, stream {stream}: {got!r} {why}")
    run(to + data, cuts)


def broken(post):
    for stream in (False, True):
        got, why = read(post(max_tokens=50, stream=stream), stream, "content")
        check(got == "a\ufffdb\ufffd(c" and why == "stop", f"bytes that are no UTF-8, stream {stream}: {got!r} {why}")


run(b" to=user|a\xffb\xc3(c", broken)
print("glimmer cut:", "FAILED" if bad else "ok")
sys.exit(bad > 0)
