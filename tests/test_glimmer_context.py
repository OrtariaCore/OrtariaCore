#!/usr/bin/env python3
"""The context chosen for the free memory (-c auto), on the fake engine: SERVER is tests/glimmer_fake_server.  Also what becomes
of a long conversation, kept on disk, when the next start has room for less."""
import json, os, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request

server = os.path.abspath(sys.argv[1])
bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", what, flush=True)


class Server:
    def __init__(self, free, ctx=0, cache=None, **env):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = tempfile.TemporaryFile("w+")
        self.proc = subprocess.Popen([server, str(self.port), str(ctx)] + ([cache, "4096"] if cache else []), stderr=self.log, env={**os.environ, "GLIMMER_FAKE_FREE": str(free), **env})
        for _ in range(200):
            if self.proc.poll() is not None or "ready in" in self.said():
                break
            time.sleep(0.05)

    def said(self):
        self.log.flush()
        self.log.seek(0)
        return self.log.read()

    def ask(self, path, body=None):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", None if body is None else json.dumps(body).encode()), timeout=60) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    def stop(self):
        self.proc.terminate()
        return self.proc.wait(30)


def chat(s, text):
    return s.ask("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 50})


need = lambda ctx: 1500 + ctx // 512
for ctx in (1048576, 524288, 262144, 131072, 65536, 32768):
    for free, want in ((need(ctx) + 256, ctx), (need(ctx) + 255, ctx // 2 if ctx > 32768 else None)):
        s = Server(free)
        if want is None:
            check(s.proc.wait(30) == 1 and f"for 32768 tokens: {need(32768)} MiB needed, {free} free" in s.said(), f"{free} MiB free: refused, with the figures")
            continue
        code, got = s.ask("/v1/models")
        check(code == 200 and got["data"][0]["context_length"] == want and f"context {want}: the largest that fits" in s.said(), f"{free} MiB free: {want} tokens, said at the start and by /v1/models")
        s.stop()
s = Server(need(65536), 65536)
check(s.ask("/v1/models")[1]["data"][0]["context_length"] == 65536, "a given context takes no margin")
s.stop()
s = Server(need(65536) - 1, 65536)
check(s.proc.wait(30) == 1 and "for 65536 tokens" in s.said(), "a given context that does not fit is refused, not lowered")

s = Server(need(1048576) + 256, -262144)
check(s.ask("/v1/models")[1]["data"][0]["context_length"] == 262144 and "context 262144: the one wanted fits" in s.said(), "automatic, 262144 at most: no more, whatever is free")
s.stop()
s = Server(need(65536) + 256, -262144)
check(s.ask("/v1/models")[1]["data"][0]["context_length"] == 65536, "automatic, 262144 at most: less when less is free")
s.stop()

s = Server(need(16384) + 256, -16384)
check(s.ask("/v1/models")[1]["data"][0]["context_length"] == 16384, "automatic, 16384 at most: a limit under the smallest step")
s.stop()
s = Server(need(32768) + 255, -262144)
check(s.proc.wait(30) == 1 and "for 32768 tokens" in s.said(), "automatic, with room for less than 32768: refused")
# The memory moves while the model loads: asked again then on Windows, here because the variable says so.
def moved(free, taken, ctx=0, on="1"):
    return Server(free, ctx, GLIMMER_FAKE_TAKEN=str(taken), DS4_GLIMMER_VRAM_RECHECK=on)
context = lambda s: s.ask("/v1/models")[1]["data"][0]["context_length"]
s = moved(need(262144) + 256, 0, -262144)
check(context(s) == 262144 and "256 MiB left on the card once loaded with 262144 tokens" in s.said() and "WARNING" not in s.said(), "nothing was taken meanwhile: the same context")
s.stop()
for taken, want in ((1, 131072), (256, 131072), (257, 65536), (448, 32768)):
    s = moved(need(262144) + 256, taken, -262144)
    check(context(s) == want and f"the context goes from 262144 to {want} tokens" in s.said(), f"{taken} MiB taken meanwhile: {want} tokens, and it says so")
    code, got = chat(s, "hi")
    check(code == 200 and got["choices"][0]["message"]["content"] == "ok", "and it answers")
    s.stop()
s = moved(need(262144) + 256, 449, -262144)
check(s.proc.wait(30) == 1 and "once loaded with 32768 tokens, 255 MiB left: no context fits" in s.said() and "ready in" not in s.said(), "449 MiB taken: refused, with the figures")
s = moved(need(65536) + 10, 5, 65536)
check(context(s) == 65536 and "WARNING: 5 MiB left on the card with the context asked for, 65536 tokens" in s.said(), "a context that was asked for stays, with a warning")
s.stop()
s = Server(need(262144) + 256, -262144, GLIMMER_FAKE_TAKEN="300")
windows = os.environ.get("GLIMMER_TEST_WINDOWS") == "1"                          # set by tests/test_windows.py
check(context(s) == (65536 if windows else 262144) and ("WARNING" in s.said()) == windows, "without the variable: looked at again on Windows" if windows else "without the variable: not looked at again on Linux")
s.stop()

with tempfile.TemporaryDirectory() as cache:
    long = "".join(f"line {i:06d}\n" for i in range(3500))                    # 42,000 tokens
    s = Server(need(65536) + 256, cache=cache)
    code, got = chat(s, long)
    check(code == 200 and got["usage"]["prompt_tokens"] > 42000, f"a conversation of {got['usage']['prompt_tokens'] if code == 200 else got} tokens in 65536")
    s.stop()
    kept = {f: os.path.getsize(os.path.join(cache, f)) for f in os.listdir(cache)}
    s = Server(need(32768) + 256, cache=cache)
    code, got = chat(s, long)
    check(code == 400 and got["error"]["type"] == "exceed_context_size_error" and "the prompt has 42" in got["error"]["message"], f"started again with 32768: {code} {got.get('error', {}).get('message')}")
    code, got = chat(s, "hi")
    check(code == 200 and got["choices"][0]["message"]["content"] == "ok", "a short one is answered")
    s.stop()
    check(all(os.path.getsize(os.path.join(cache, f)) == n for f, n in kept.items() if n > 1 << 20), "the long one is still on the disk")
    s = Server(need(65536) + 256, cache=cache)
    code, got = chat(s, long)
    n = got["usage"]["prompt_tokens_details"]["cached_tokens"] if code == 200 else 0
    check(n > 40000, f"with 65536 again it comes back from the disk: {n} tokens not read again")
    s.stop()
with tempfile.TemporaryDirectory() as cache:                                    # a cache that cannot be opened: the server does without
    os.mkdir(os.path.join(cache, "no")); open(os.path.join(cache, "no", "glimmer"), "w").close()
    s = Server(need(32768) + 256, cache=os.path.join(cache, "no"))
    code, got = chat(s, "hi")
    check(code == 200 and got["choices"][0]["message"]["content"] == "ok" and "conversations are not kept on disk: " in s.said(), "no cache folder: it answers, and says that it keeps nothing")
    s.stop()
print(f"glimmer context: {bad} failures" if bad else "glimmer context: ok")
sys.exit(bool(bad))
