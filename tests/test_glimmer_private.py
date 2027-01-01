#!/usr/bin/env python3
"""Conversations of Glimmer on disk, on the fake engine where one token is one byte: SERVER is tests/glimmer_fake_server.
What is ephemeral is never written, what is written is private, everything goes away on request and does not come back."""
import json, os, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request

server, bad = os.path.abspath(sys.argv[1]), 0


def check(ok, what):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", what, flush=True)


class Server:
    def __init__(self, folder):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.proc = subprocess.Popen([server, str(self.port), "65536"] + ([folder, "1024"] if folder else []), stderr=subprocess.DEVNULL)
        for _ in range(400):
            try:
                self.ask("GET", "/health")
                break
            except OSError:
                time.sleep(0.02)

    def ask(self, method, path, body=None):
        q = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", None if body is None else json.dumps(body).encode(), method=method)
        try:
            with urllib.request.urlopen(q, timeout=30) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    def chat(self, text, **more):
        code, got = self.ask("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 50, **more})
        return got["usage"]["prompt_tokens_details"]["cached_tokens"] if code == 200 else code

    def usage(self):
        return self.ask("GET", "/v1/kv-cache")[1]

    def settled(self, some=False):
        """what is there once the save under way has ended; some: it may not have begun, files are awaited"""
        was = None
        for _ in range(100):
            now = self.usage()
            if now == was and (now["files"] or not some):
                return now
            was = now
            time.sleep(0.1)

    def stop(self):
        self.proc.terminate()
        return self.proc.wait(40)


def files(folder):
    return [os.path.join(folder, "glimmer", f) for f in os.listdir(os.path.join(folder, "glimmer")) if f.endswith((".glc", ".tmp"))]


text = lambda c: c * 9000
with tempfile.TemporaryDirectory() as home:
    s = Server(home)
    check(s.usage() == {"object": "kv_cache", "enabled": True, "files": 0, "bytes": 0, "limit_bytes": 1 << 30}, "an empty folder")
    check(s.chat(text("a"), ephemeral=True) == 0 and not files(home), "an ephemeral conversation is not written after its prompt")
    check(s.chat(text("a") + "a", ephemeral=True) > 8000, "it still continues from memory")
    check(s.chat(text("b"), ephemeral=True) == 0 and s.settled()["files"] == 0, "nor when another one takes its place")
    check(s.stop() == 0 and not files(home), "nor at the stop")
    for v in ("yes", 1, []):
        s = Server(home) if v == "yes" else s
        check(s.chat("hi", ephemeral=v) == 400, f"ephemeral {v!r}: refused")
    check(s.chat(text("c"), ephemeral=False) == 0 and s.settled(some=True)["files"] > 0, "an ordinary one is written")
    check(all(os.stat(f).st_mode & 0o777 == 0o600 for f in files(home)) and os.stat(os.path.join(home, "glimmer")).st_mode & 0o777 == 0o700, "for its owner only")
    s.stop()
    s = Server(home)
    check(s.chat(text("c") + "c") > 8000, "it comes back after a restart")
    kept = s.settled()
    check(s.chat(text("d"), ephemeral=True) == 0 and s.settled() == kept, "an ephemeral one after it adds nothing")
    check(s.chat(text("c") + "cc") > 8000, "and does not lose it")
    s.settled()
    was = len(files(home))
    code, got = s.ask("DELETE", "/v1/kv-cache")
    check(code == 200 and got["deleted"] is True and got["files"] == was > 0 and got["bytes"] > 0 and not files(home), f"all deleted on request: {got}")
    check(s.stop() == 0 and not files(home), "the live conversation does not come back at the stop")
    s = Server(home)
    check(s.chat(text("c") + "cc") == 0, "nothing is left of it")
    check(s.settled()["files"] > 0, "it is written again once a request continues it")
    s.stop()
s = Server(None)
check(s.ask("DELETE", "/v1/kv-cache")[1] == {"object": "kv_cache", "enabled": False, "deleted": True, "files": 0, "bytes": 0, "limit_bytes": 0}, "without a folder")
s.stop()
print("glimmer private:", "FAILED" if bad else "ok")
sys.exit(bad > 0)
