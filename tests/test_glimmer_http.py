#!/usr/bin/env python3
"""What requests can do to the server of Glimmer: SERVER [MEMORY_MAX [MIB]].  SERVER is tests/glimmer_fake_server; it runs in a
unit of systemd with this much memory (2G) and no swap, when there is one.  MIB is the
size of the large bodies, 32: less for a server built with a sanitizer, which is many times slower and larger."""
import base64, json, os, re, shutil, signal, socket, struct, subprocess, sys, threading, time, zlib

server, limit = os.path.abspath(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "2G"
MIB = float(sys.argv[3]) if len(sys.argv) > 3 else 32
bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print("ok  " if ok else "FAIL", what, flush=True)


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


P = port()
unit = f"glimmer-test-{os.getpid()}"
can = shutil.which("systemd-run") and not subprocess.run(["systemd-run", "--user", "--scope", "-q", "true"], capture_output=True).returncode
wrap = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", f"MemoryMax={limit}", "-p", "MemorySwapMax=0"] if can else []
log = open(f"/tmp/glimmer-http-test-{P}.log", "w")
proc = subprocess.Popen(wrap + [server, str(P), "131072"], stderr=log)
print("log in", log.name)
print("memory limited to " + limit if can else "no systemd unit: the memory is not limited")


def raw(head, body=b"", wait=80):
    """status and body of a reply, (0, reason) if there is none"""
    try:
        with socket.create_connection(("127.0.0.1", P), timeout=wait) as s:
            try:
                s.sendall(head + b"\r\n\r\n")
                s.sendall(body)
            except OSError:
                pass  # refused before the end of the body: the reply is there
            got = b""
            while chunk := s.recv(65536):
                got += chunk
    except OSError as e:
        return 0, str(e).encode()
    m = re.match(rb"HTTP/1.1 (\d+)", got)
    return (int(m[1]), got.split(b"\r\n\r\n", 1)[-1]) if m else (0, got)


def post(path, body, extra=b""):
    body = body if isinstance(body, bytes) else json.dumps(body).encode()
    return raw(b"POST %s HTTP/1.1\r\nHost: x\r\nContent-Length: %d%s" % (path.encode(), len(body), extra), body)


def chat(**more):
    return post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 50, **more})


def alive():
    code, body = chat()
    return code == 200 and json.loads(body)["choices"][0]["message"]["content"] == "ok" and proc.poll() is None


def crowd(name, bodies, path="/v1/chat/completions", allowed=(400, 413, 503) if MIB >= 1 else (200, 400, 413, 503)):
    got = [None] * len(bodies)

    def one(i):
        got[i] = post(path, bodies[i])[0]
    t0 = time.time()
    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(bodies))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    count = {c: got.count(c) for c in sorted(set(got))}
    peak = ""
    if can:
        try:
            where = subprocess.run(["systemctl", "--user", "show", "-P", "ControlGroup", unit + ".scope"], capture_output=True, text=True).stdout.strip()
            peak = f", peak {int(open('/sys/fs/cgroup' + where + '/memory.peak').read()) >> 20} MiB"
        except (OSError, ValueError):
            pass
    check(set(got) <= set(allowed) and alive(), f"{name}: {count} in {time.time() - t0:.1f} s{peak}")


def png(side, grey):
    """a real image of one colour: large once decoded, a few KB as a file"""
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = (b"\0" + bytes([grey]) * side) * side
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows, 9)) + part(b"IEND", b"")


def ticks():
    """processor time the server has used"""
    try:
        f = open(f"/proc/{proc.pid}/stat").read().rsplit(")", 1)[1].split()
        return int(f[11]) + int(f[12])
    except OSError:
        return -1


def waiting_images():
    """One request holds the engine, 63 others wait for it with 16 images each, in bodies too small to be counted."""
    url = "data:image/png;base64," + base64.b64encode(png(896, 90)).decode()
    body = json.dumps({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}] * 16}], "max_tokens": 4}).encode()
    check(len(body) < 65536, f"16 images of 896x896 in {len(body)} bytes")
    proc.send_signal(signal.SIGUSR1)
    slow = []
    first = threading.Thread(target=lambda: slow.append(chat()[0]))
    first.start()
    time.sleep(0.5)

    def let_go():                                                # once the others have done all they can before their turn
        seen, still, t0 = -2, 0, time.time()
        while still < 8 and time.time() - t0 < 70 and proc.poll() is None:
            time.sleep(0.25)
            now = ticks()
            still, seen = still + 1 if now - seen < 2 else 0, now
        proc.send_signal(signal.SIGUSR2)
    go = threading.Thread(target=let_go)
    go.start()
    crowd("63 requests of 16 images wait for the engine", [body] * 63, allowed=(200, 413, 503))
    go.join()
    first.join()
    check(slow == [200], f"the request that held it: {slow}")


for _ in range(100):
    try:
        socket.create_connection(("127.0.0.1", P), timeout=1).close()
        break
    except OSError:
        time.sleep(0.1)
try:
    check(alive(), "a plain request")
    code, body = chat(stream=True)
    check(code == 200 and body.endswith(b"data: [DONE]\n\n") and b'"content":"o' in body, "a stream")

    ok = json.dumps({"content": "abc"}).encode()
    for name, head, want in [
            ("one length", b"Content-Length: %d" % len(ok), 200), ("spaces around it", b"Content-Length:  %d \t" % len(ok), 200),
            ("not a number", b"Content-Length: abc", 400), ("empty", b"Content-Length:", 400), ("digits then letters", b"Content-Length: %dabc" % len(ok), 400),
            ("plus sign", b"Content-Length: +%d" % len(ok), 400), ("minus sign", b"Content-Length: -1", 400), ("hexadecimal", b"Content-Length: 0x11", 400),
            ("a list", b"Content-Length: %d, %d" % (len(ok), len(ok)), 400),
            ("given twice, different", b"Content-Length: 5\r\nContent-Length: %d" % len(ok), 400), ("given twice, equal", b"Content-Length: %d\r\ncontent-length: %d" % (len(ok), len(ok)), 400),
            ("folded line", b"X: a\r\n b\r\nContent-Length: %d" % len(ok), 400), ("bare line feed", b"X: a\nContent-Length: 3\r\nContent-Length: %d" % len(ok), 400),
            ("huge", b"Content-Length: 99999999999999999999999999", 413), ("none", b"X: y", 411), ("chunked", b"Transfer-Encoding: chunked", 411)]:
        code, body = raw(b"POST /tokenize HTTP/1.1\r\nHost: x\r\n" + head, ok)
        check(code == want, f"Content-Length, {name}: {code}, expected {want}")

    code, body = chat(response_format={"type": "json_schema", "json_schema": {"strict": True, "schema": {"type": "array", "minItems": 10**9}}})
    check(code == 400 and b"minItems" in body, f"minItems of a billion: {code}")
    any3 = [{"type": "array", "minItems": 2, "items": {"anyOf": [{"type": "object", "additionalProperties": False, "properties": {f"k{k}": v, f"k{i + 3}": {"const": i}}}
             for k, v in enumerate([{"const": 7}, {"type": "integer"}, {"type": "string"}])]}} for i in range(256)]
    code, body = chat(response_format={"type": "json_schema", "json_schema": {"strict": True, "schema": {"anyOf": any3}}})
    check(code == 400 and b"too ambiguous" in body, f"a schema with too many readings: {code} {body[:120]!r}")
    check(alive(), "alive after them")

    M = int(MIB * (1 << 20))
    pad = lambda head, unit, tail: head + unit * ((M - len(head) - len(tail)) // len(unit)) + tail
    crowd(f"64 bodies of {MIB:g} MiB, zeros", [pad(b"[0", b",0", b"]")] * 64)
    crowd(f"64 of {MIB:g} MiB, objects", [pad(b'{"messages":[{}', b',{"role":"user","content":""}', b"]}")] * 64)
    crowd(f"64 of {MIB:g} MiB, one text", [pad(b'{"messages":[{"role":"user","content":"', b"word ", b'"}]}')] * 64)
    crowd(f"64 of {MIB:g} MiB, text to escape", [pad(b'{"messages":[{"role":"user","content":"', b"<|<|\\u0001", b'"}]}')] * 64)
    crowd(f"64 of {MIB:g} MiB, to cut in tokens", [pad(b'{"content":"', b"a b", b'"}')] * 64, "/tokenize", (200, 400, 413, 503))
    crowd(f"64 of {MIB:g} MiB, an image that is none", [pad(b'{"messages":[{"role":"user","content":[{"type":"image_url","image_url":"data:image/png;base64,', b"AAAA", b'"}]}]}')] * 64)
    waiting_images()
    crowd("64 smaller ones, zeros", [b"[0" + b",0" * (min(M, 1 << 20) // 2) + b"]"] * 64)
    big = {"type": "object", "additionalProperties": False, "properties": {f"p{i}": {"type": "array", "items": {"enum": [f"v{i}-{k}" for k in range(60)]}} for i in range(150)}}
    crowd("64 large schemas", [json.dumps({"messages": [{"role": "user", "content": "x"}], "max_tokens": 4, "response_format": {"type": "json_schema", "json_schema": {"strict": True, "schema": big}}}).encode()] * 64,
          allowed=(200, 400, 503))
    idle = [socket.create_connection(("127.0.0.1", P)) for _ in range(64)]
    time.sleep(0.5)
    codes = [post("/tokenize", b"[0" + b",0" * (1 << 19) + b"]")[0] for _ in range(4)]
    [s.close() for s in idle]
    time.sleep(0.5)
    check(codes == [503] * 4 and alive(), f"one connection too many is told so: {codes}")
    check(proc.poll() is None, "the server is alive")
finally:
    proc.terminate()
    try:
        check(proc.wait(30) == 0, "a clean stop")
    except subprocess.TimeoutExpired:
        proc.kill()
        check(False, "a clean stop")
print(f"glimmer http: {bad} failures" if bad else "glimmer http: ok")
sys.exit(bool(bad))
