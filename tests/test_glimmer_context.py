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
    def __init__(self, free, ctx=0, cache=None):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = tempfile.TemporaryFile("w+")
        self.proc = subprocess.Popen([server, str(self.port), str(ctx)] + ([cache, "4096"] if cache else []), stderr=self.log, env={**os.environ, "GLIMMER_FAKE_FREE": str(free)})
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
