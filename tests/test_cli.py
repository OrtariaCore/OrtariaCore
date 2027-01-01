#!/usr/bin/env python3
"""The commands and the screens of ortariacore: advice, download, start, one question, memory, performance mode, update, removal.  No card,
no model, no network: small false files, a server that cuts each first download in the middle, a false engine that answers, computers that
are described (ORTARIA_SIMULATE, ORTARIA_PC), and only applications that the test itself has started.

  tests/test_cli.py                       builds cli/ and tries it
  tests/test_cli.py --program FILE        tries that program
  tests/test_cli.py --wine FILE.exe       tries that one under wine: commands only, without the update
  tests/test_cli.py --show FOLDER         keeps what the commands and the screens gave, to read it"""
import argparse, fcntl, hashlib, http.server, json, os, pty, re, select, shutil, signal, struct, subprocess, sys, tarfile, tempfile, termios, threading, time, traceback, unicodedata
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from test_ortariacore import FAKE_CURL, L, Site, old_wine, wine_env

# The engine: loads for an instant, answers /v1/models and a chat in pieces, ends when it is told.
ENGINE = r'''
#ifdef _WIN32
#include <winsock2.h>
#define nap(ms) Sleep(ms)
#else
#include <arpa/inet.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>
#define closesocket close
#define nap(ms) usleep((ms) * 1000)
typedef int SOCKET;
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void say(SOCKET s, const char *t) { send(s, t, (int)strlen(t), 0); }
int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--help")) return 0;
    const char *port = "8080", *ctx = "0", *name = "false-model", *bad = getenv("FALSE_ENGINE");
    for (int i = 1; i + 1 < argc; ++i) {
        if (!strcmp(argv[i], "--port")) port = argv[i + 1];
        if (!strcmp(argv[i], "-c")) ctx = argv[i + 1];
        if (!strcmp(argv[i], "--model-name")) name = argv[i + 1];
    }
    for (int i = 1; i < argc; ++i) fprintf(stderr, "arg %s\n", argv[i]);
    if (bad && !strcmp(bad, "ram")) { fprintf(stderr, "ds4-error: {\"code\":\"ram_short\",\"limit\":\"machine\",\"missing_mib\":2048}\nds4: 2048 MiB of RAM are missing\n"); return 1; }
    if (bad && !strcmp(bad, "broken") || BROKEN) { fprintf(stderr, "ds4: cannot read the model\n"); return 1; }
#ifdef _WIN32
    WSADATA w; WSAStartup(0x202, &w);
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    fprintf(stderr, "ds4: loading\n"); nap(300);
    SOCKET l = socket(AF_INET, SOCK_STREAM, 0); int one = 1;
    setsockopt(l, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof one);
    struct sockaddr_in a; memset(&a, 0, sizeof a);
    a.sin_family = AF_INET; a.sin_port = htons((unsigned short)atoi(port)); a.sin_addr.s_addr = htonl(0x7f000001);
    if (bind(l, (struct sockaddr *)&a, sizeof a) || listen(l, 8)) { fprintf(stderr, "ds4: cannot listen\n"); return 1; }
    for (;;) {
        SOCKET s = accept(l, 0, 0); static char b[65536]; int n = 0, k;
        while (n < (int)sizeof b - 1 && (k = recv(s, b + n, (int)sizeof b - 1 - n, 0)) > 0) {
            b[n += k] = 0; char *e = strstr(b, "\r\n\r\n"), *c = strstr(b, "ontent-"); long want = 0;
            for (char *p = b; (p = strstr(p, "ength:")); p += 6) { want = atol(p + 6); break; }
            (void)c; if (e && n >= e + 4 - b + want) break;
        }
        if (!strncmp(b, "GET /v1/models", 14)) {
            static char j[1024], h[2048];
            snprintf(j, sizeof j, "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"context_length\":%d}]}", name, atoi(ctx) ? atoi(ctx) : 65536);
            snprintf(h, sizeof h, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s", (int)strlen(j), j); say(s, h);
        } else if (!strncmp(b, "POST /v1/chat/completions", 25)) {
            const char *w[] = {"Bonjour", " ! Je", " suis", " le", " faux", " mod\xc3\xa8le", ", et", " je", " r\xc3\xa9ponds", " bien", "."}; static char h[512];
            fprintf(stderr, "ephemeral %s\n", strstr(b, "\"ephemeral\":true") ? "yes" : "no");
            if (strstr(b, "\"max_tokens\":1024")) w[1] = " 42";      /* the question of the installation */
            say(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
            for (int i = 0; i < 11; ++i) { snprintf(h, sizeof h, "data: {\"choices\":[{\"delta\":{\"content\":\"%s\"}}]}\n\n", w[i]); say(s, h); nap(40); }
            say(s, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"completion_tokens\":11}}\n\ndata: [DONE]\n\n");
        } else say(s, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        closesocket(s);
    }
}
'''
# An application: it says that it is open, and ends when it is asked to, unless it is stubborn.
APPLICATION = r'''
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
int main(int n, char **a) { if (n > 1 && !strcmp(a[1], "--stubborn")) signal(SIGTERM, SIG_IGN); puts("open"); fflush(stdout); for (;;) pause(); }
'''
# The same for Windows: a window of its own, that the cross closes.
WINDOW = r'''
#include <windows.h>
#include <stdio.h>
static LRESULT CALLBACK f(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == WM_CLOSE && strstr(GetCommandLineA(), "--stubborn")) return 0;
    if (m == WM_DESTROY) PostQuitMessage(0);
    return DefWindowProcA(h, m, w, l);
}
int main(void) {
    WNDCLASSA c = {0}; c.lpfnWndProc = f; c.hInstance = GetModuleHandleA(0); c.lpszClassName = "false"; RegisterClassA(&c);
    HWND h = CreateWindowA("false", "An open document", WS_OVERLAPPEDWINDOW, 0, 0, 300, 200, 0, 0, c.hInstance, 0);
    if (!h) { puts("no window"); return 1; }
    ShowWindow(h, SW_SHOW); puts("open"); fflush(stdout);
    for (MSG m; GetMessageA(&m, 0, 0, 0) > 0;) DispatchMessageA(&m);
    return 0;
}
'''
CARD = "name=RTX_5070_Ti total=16303 driver=600.1 compute=12.0 ram_total=32600 "
DESK = CARD + "free=15825 ram=17920 disk=400 windows=1"


class Releases(Site):
    """The files, and the page of the releases: latest leads to the tag."""
    latest = "1.2.4"
    def do_GET(self):
        if self.path == "/releases/latest":
            self.send_response(302); self.send_header("Location", f"/releases/tag/moteur-{self.latest}"); self.send_header("Content-Length", "0"); self.end_headers(); return
        if self.path.startswith("/releases/download/"):
            _, _, _, tag, name = self.path.split("/")
            p = os.path.join(self.top, tag, name)
            if not os.path.isfile(p): self.send_error(404); return
            data = open(p, "rb").read(); at = int((re.match(r"bytes=(\d+)-", self.headers.get("Range") or "") or [0, 0])[1])
            self.send_response(206 if at else 200)
            if at: self.send_header("Content-Range", f"bytes {at}-{len(data) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(data) - at)); self.end_headers()
            if self.command == "HEAD": return
            with self.lock: n = self.seen[self.path] = self.seen.get(self.path, 0) + 1
            cut = n == 1 and name == L
            self.wfile.write(data[at:at + (len(data) - at) // 2] if cut else data[at:]); return
        super().do_GET()
    do_HEAD = do_GET


class Screen:
    """A terminal: what the program writes, as somebody sees it."""
    def __init__(self, cmd, env, wide, high=30):
        self.wide, self.high, self.pid = wide, high, None
        self.cells, self.x, self.y, self.rest, self.raw = [[" "] * wide for _ in range(high)], 0, 0, "", b""
        self.pid, self.fd = pty.fork()
        if not self.pid:
            os.execve(cmd[0], cmd, env)
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", high, wide, 0, 0))
        self.status, self.over = None, []
    def read(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            if not select.select([self.fd], [], [], .05)[0]: continue
            try: b = os.read(self.fd, 65536)
            except OSError: b = b""
            if not b: return False
            self.raw += b
            if b"\x1b[6n" in b: os.write(self.fd, b"\x1b[1;1R")
            self.feed(b.decode("utf-8", "replace"))
        return True
    def feed(self, s):
        s = self.rest + s; self.rest = ""; i = 0
        while i < len(s):
            c = s[i]
            if c == "\x1b":
                m = re.compile(r"\x1b(?:\[([?<>=]*)([\d;:]*)[ !$]*([@-~])|\][^\x07\x1b]*(?:\x07|\x1b\\)|[()][A-Z0-9]|[=>78M])").match(s, i)
                if not m:
                    if len(s) - i < 64: self.rest = s[i:]; return
                    i += 1; continue
                if m[3] and not m[1]:
                    n = [int(x) if x.isdigit() else 0 for x in m[2].split(";")] if m[2] else [0]
                    k = m[3]
                    if k in "Hf": self.y, self.x = max(n[0], 1) - 1, max(n[1] if len(n) > 1 else 1, 1) - 1
                    elif k == "A": self.y = max(0, self.y - max(n[0], 1))
                    elif k == "B": self.y = min(self.high - 1, self.y + max(n[0], 1))
                    elif k == "C": self.x += max(n[0], 1)
                    elif k == "D": self.x = max(0, self.x - max(n[0], 1))
                    elif k == "G": self.x = max(n[0], 1) - 1
                    elif k == "J":
                        for y in range(self.y if n[0] == 0 else 0, self.high): self.cells[y][self.x if n[0] == 0 and y == self.y else 0:] = [" "] * (self.wide - (self.x if n[0] == 0 and y == self.y else 0))
                    elif k == "K": self.cells[self.y][self.x:] = [" "] * (self.wide - self.x)
                    elif k == "X":
                        for x in range(self.x, min(self.wide, self.x + max(n[0], 1))): self.cells[self.y][x] = " "
                i = m.end(); continue
            i += 1
            if c == "\r": self.x = 0
            elif c == "\n": self.y = min(self.high - 1, self.y + 1)
            elif c == "\b": self.x = max(0, self.x - 1)
            elif c >= " ":
                w = 2 if unicodedata.east_asian_width(c) in "WF" else 0 if unicodedata.combining(c) else 1
                if self.x + w > self.wide: self.over.append((self.y, c)); continue
                if w: self.cells[self.y][self.x] = c
                self.x += w
    def text(self): return "\n".join("".join(l).rstrip() for l in self.cells).rstrip()
    def wait(self, what, seconds=15):
        """Until that is seen, and what is drawn no longer moves."""
        end = time.time() + seconds
        while time.time() < end:
            alive = self.read(.15)
            if re.search(what, self.text()): self.read(.25); return self.text()
            if not alive: break
        raise AssertionError(f"{what!r} is not seen on:\n{self.text()}")
    def key(self, k):
        os.write(self.fd, {"enter": b"\r", "esc": b"\x1b", "up": b"\x1b[A", "down": b"\x1b[B", "right": b"\x1b[C", "left": b"\x1b[D", "ctrl-c": b"\x03", "tab": b"\t", "space": b" "}.get(k) or k.encode()); self.read(.25)
    def end(self, seconds=15):
        t = time.time() + seconds
        while time.time() < t:
            if os.waitpid(self.pid, os.WNOHANG)[0]: return True
            self.read(.1)
        os.kill(self.pid, signal.SIGKILL); os.waitpid(self.pid, 0); return False


class Bench:
    def __init__(self, tmp, program, show):
        self.tmp, self.site, self.show, self.program, self.n, self.procs = tmp, tmp + "/site", show, program, 0, []
        for d in (self.site, tmp + "/bin", tmp + "/programs/service"): os.makedirs(d)
        self.models = []                       # the true list, with small files
        for r in open(ROOT + "/os/models.txt", encoding="utf-8"):
            w = r.split()
            if w and w[0] == "file":
                p = f"{self.site}/{w[6].rsplit('/', 1)[1]}"
                if not os.path.exists(p): open(p, "wb").write((w[3] * 9000).encode())
                data = open(p, "rb").read(); w[4], w[5] = str(len(data)), hashlib.sha256(data).hexdigest(); r = " ".join(w) + "\n"
            self.models.append(r)
        self.cc(ENGINE, tmp + "/ds4-server", "-DBROKEN=0"); self.cc(ENGINE, tmp + "/ds4-broken", "-DBROKEN=1"); self.cc(APPLICATION, tmp + "/application")
        Releases.top = self.site
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Releases)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
    @staticmethod
    def cc(text, out, *a): subprocess.run(["gcc", "-O1", "-w", "-x", "c", "-", "-o", out, *a], input=text.encode(), check=True)
    def engine(self, d, server="ds4-server", program=None):
        os.makedirs(d + "/assets"); shutil.copy2(program or self.program, d + "/ortariacore"); shutil.copy2(f"{self.tmp}/{server}", d + "/ds4-server")
        open(d + "/assets/models.txt", "w", encoding="utf-8").write("".join(self.models))
    def home(self, pc=DESK, **more):
        self.n += 1; h = Home(self, f"{self.tmp}/home{self.n}", pc, more); return h
    def release(self, version, server="ds4-server"):
        """That version online: this same program, whose number is changed in its bytes."""
        d = f"{self.site}/moteur-{version}"; stage = f"{self.tmp}/stage-{version}"; os.makedirs(d)
        self.engine(stage + "/ortaria-moteur", server)
        sh = stage + "/ortaria-moteur/ortariacore"; os.rename(sh, sh + "-true")
        open(sh, "w").write(f'#!/bin/sh\n[ "$1" = version ] && [ $# = 1 ] && {{ echo "OrtariaCore {version}"; exit; }}\nexec "$(dirname "$(readlink -f "$0")")/ortariacore-true" "$@"\n'); os.chmod(sh, 0o755)
        with tarfile.open(f"{d}/{L}", "w:gz") as t: t.add(stage + "/ortaria-moteur", "ortaria-moteur")
        open(d + "/SHA256SUMS", "w").write(f"{hashlib.sha256(open(f'{d}/{L}', 'rb').read()).hexdigest()}  {L}\n")
    def close(self):
        for p in self.procs: p.kill(); p.wait()
        self.server.shutdown()


class Home:
    """An installation of its own, on a computer that is described."""
    port = 20000
    def __init__(self, b, d, pc, more):
        self.b, self.dir, self.root = b, d, d + "/.local/share/ortariacore"
        os.makedirs(self.root); open(self.root + "/.ortariacore", "w").close(); b.engine(self.root + "/ortaria-moteur")
        self.exe = self.root + "/ortaria-moteur/ortariacore"; Home.port += 60
        self.env = {"HOME": d, "PATH": "/usr/bin:/bin", "TERM": "xterm-256color", "LANG": "fr_FR.UTF-8", "ORTARIACORE_HOST": b.url + f"/cut/{b.n}", "ORTARIACORE_RELEASES": b.url + "/releases", "ORTARIA_APPS_ONLY": b.tmp + "/programs",
                    "XDG_DATA_HOME": d + "/desk", "XDG_DATA_DIRS": d + "/none", "XDG_CONFIG_HOME": d + "/config", "ORTARIA_CALM": "1", **more}
        if isinstance(pc, dict): json.dump(pc, open(d + "/pc.json", "w")); self.env["ORTARIA_PC"] = d + "/pc.json"
        else: self.env["ORTARIA_SIMULATE"] = pc
        self.change(port=Home.port)
    def change(self, **k):
        p = self.root + "/config.json"; c = json.load(open(p)) if os.path.exists(p) else {}
        c.update(k); json.dump(c, open(p, "w"))
    def run(self, *a, code=0, text=None, **more):
        r = subprocess.run([self.exe, *a], env={**self.env, **more}, input=text, stdin=None if text else subprocess.DEVNULL, capture_output=True, encoding="utf-8", timeout=120)
        self.b.log(" ".join(a), r)
        assert r.returncode == code, f"{' '.join(a)}: code {r.returncode}, not {code}\n{r.stdout}{r.stderr}"
        return r
    def json(self, *a, code=0, **more):
        l = [json.loads(x) for x in self.run(*a, "--json", code=code, **more).stdout.replace("\n}\n", "\n}\0").split("\0") if x.strip()] if a[0] not in ("get", "update", "ask") else [json.loads(x) for x in self.run(*a, "--json", code=code, **more).stdout.splitlines()]
        assert l and all(x["format"] == 1 for x in l), l
        return l if a[0] in ("get", "update", "ask") else l[-1]
    def get(self, *ids):
        for i in ids: self.run("get", i, "--yes", "--json")
    def app(self, name, fr, *args, kind="Network;"):
        p = f"{self.b.tmp}/programs/{name}"
        if not os.path.exists(p): os.link(self.b.tmp + "/application", p)
        d = self.env["XDG_DATA_HOME"] + "/applications"; os.makedirs(d, exist_ok=True)
        open(f"{d}/{name}.desktop", "w").write(f'[Desktop Entry]\nType=Application\nName={name.title()}\nName[fr]={fr}\nExec="{p}" %U\nCategories={kind}\n')
        x = subprocess.Popen([p, *args], stdout=subprocess.PIPE); assert x.stdout.readline() == b"open\n"; self.b.procs.append(x); return x
    def screen(self, wide=80, high=30, **more): return Screen([self.exe], {**self.env, "COLORTERM": "truecolor", **more}, wide, high)


TESTS = []
def test(f): TESTS.append(f); return f

def has(s, *l):
    for w in l: assert w in s, f"{w!r} is not in:\n{s}"

@test
def advice(b):
    h = b.home(); shutil.copy(ROOT + "/os/models.txt", h.root + "/ortaria-moteur/assets/"); r = h.json("recommend")      # the true sizes
    assert (r["best"]["id"], r["best"]["ok"]) == ("glimmer-16", True), r["best"]
    assert r["best"]["speed"]["text"] > 0 and r["pc"]["gpus"][0]["name"] == "RTX 5070 Ti"
    s = h.json("recommend", ORTARIA_SIMULATE=DESK.replace("RTX_5070_Ti", "RTX_5060_Ti"))
    assert s["best"]["id"] == "glimmer-16" and not s["best"].get("speed"), "a speed that nobody measured on this card"
    lack = [x for x in r["others"] if x["code"] == "lack_ram"]
    assert lack and lack[0]["id"] == "nemochonk-s" and lack[0]["possible"] and "17,5" in lack[0]["why"], lack
    has(h.run("recommend").stdout, "RTX 5070 Ti", "glimmer-16", "Mémoire", "ortariacore get glimmer-16", "nos mesures sur une RTX 5070 Ti, sous Linux", "Pas encore mesuré sous Windows")
    assert "nos mesures" not in h.run("recommend", ORTARIA_SIMULATE=DESK.replace("RTX_5070_Ti", "RTX_5060_Ti")).stdout
    has(h.run("recommend", ORTARIA_LANG="en").stdout, "Recommended", "glimmer-16")
    for pc, problem in (("kind=none ram=20000 ram_total=32600", "card"), (CARD.replace("600.1", "551.2") + "free=15000 ram=20000", "551.2"), ("kind=amd name=Radeon_RX_6800 total=16304 free=15000 ram=25000 gfx=100300 windows=1", "")):
        r = h.json("recommend", code=9, ORTARIA_SIMULATE=pc); assert r["best"] is None and r["problem"] and r["help"], r
    r = h.json("recommend", code=9, ORTARIA_SIMULATE=DESK.replace("disk=400", "disk=5")); assert {x["code"] for x in r["others"]} == {"small_card", "lack_disk"}, r
    assert h.json("recommend", ORTARIA_SIMULATE="kind=amd name=Radeon_RX_7900_XTX total=24560 free=23000 ram=25000 ram_total=32600 disk=400 gfx=110000")["best"]["id"] == "glimmer-24"

@test
def nothing_without_yes(b):
    h = b.home()
    has(h.run("get", code=5).stdout, "Conseillé")
    assert h.json("get", code=5)[-1]["error"]["code"] == "needs_yes"
    assert not os.path.exists(h.root + "/models") or not os.listdir(h.root + "/models")
    has(h.run().stdout, "ortariacore recommend")           # no terminal: the help, and no screen
    assert h.json("start", code=1)["error"]["code"] == "not_installed"
    assert h.json("status", code=3)["running"] is False
    assert h.json("ask", "x", code=3)[-1]["error"]["code"] == "off"
    for bad in (("nothing",), ("recommend", "--wrong"), ("config", "nothing"), ("config", "port", "12"), ("start", "nothing"), ("logs", "-n", "0"), ("remove",), ("perf", "maybe")):
        r = h.json(*bad, code=2)["error"] if bad[0] != "get" else None; assert r["title"], r

@test
def download_start_ask_stop_remove(b):
    h = b.home(); l = h.json("get", "glimmer-16")
    steps = [x["step"] for x in l]; assert steps[-1] == "ready" and "model" in steps and "check" in steps, steps
    assert l[-1] == {"format": 1, "step": "ready", "model": "glimmer-16", "already": False}, l[-1]
    size = [x for x in l if x["step"] == "model"][-1]; assert size["done"] == size["total"] > 0, size
    assert any(p.startswith(f"/cut/{b.n}/") and at for p, at in Site.seen["ranges"]), "it did not go on from the middle"
    assert not [f for _, _, l in os.walk(h.root) for f in l if f.endswith(".part")]
    x = {m["id"]: m for m in h.json("list")["models"]}; assert x["glimmer-16"]["installed"] and x["glimmer-16"]["whole"] and not x["qwen4"]["installed"]
    assert h.json("get")[-1] == {"format": 1, "step": "ready", "model": "glimmer-16", "already": True}
    has(h.run("list").stdout, "glimmer")                    # the words of 1.2.1
    s = h.json("start"); assert s["running"] and s["model"] == "glimmer-16" and s["url"].endswith("/v1") and s["pid"] > 0 and s["context"] > 0, s
    assert h.json("status") == h.json("start")              # already there: the same one
    r = h.run("ask", "Tu", "es", "là ?"); has(r.stdout, "Bonjour ! Je suis le faux modèle, et je réponds bien."); has(r.stderr, "jetons")
    l = h.json("ask", "-", text="Bonjour\n"); assert "".join(x.get("text", "") for x in l[:-1]) == l[-1]["answer"] and l[-1]["speed"]["rate"] > 0, l
    log = h.json("logs", "-n", "400"); assert "ephemeral yes" in log["lines"] and "ephemeral no" not in log["lines"]; has("\n".join(log["lines"]), "Ortaria-16GB.gguf", "conversations")
    assert h.json("remove", "glimmer-16", code=5)["error"]["code"] == "running"
    has(h.run("uninstall", code=5).stderr, "modèle")        # not under a model that runs
    h.run("get", "qwen4"); h.run("start", "qwen4"); s = h.json("status"); assert s["model"] == "qwen4", s
    pid = s["pid"]; s = h.json("stop"); assert not s["running"]; assert not os.path.exists(f"/proc/{pid}")
    h.run("stop")                                           # twice is no mistake
    assert h.json("remove", "glimmer-16", code=5)["error"]["code"] == "needs_yes"
    assert h.json("remove", "glimmer-16", "--yes")["freed"] > 0
    x = {m["id"]: m for m in h.json("list")["models"]}; assert not x["glimmer-16"]["installed"] and x["qwen4"]["installed"]
    h.env["ORTARIACORE_HOST"] = b.url + "/bad"; assert h.json("get", "nemochonk-xxs", code=1)[-1]["error"]["code"] == "sum"
    h.env["ORTARIACORE_HOST"] = "http://127.0.0.1:9"; assert h.json("get", "glimmer-12", code=8)[-1]["error"]["retry"]

def cmdline(pid):
    try: return open(f"/proc/{pid}/cmdline", "rb").read()
    except OSError: return b""

@test
def a_download_goes_on_after_a_stop(b):
    h = b.home(); slow = threading.Event()
    class Slow(Releases):
        def do_GET(self):
            data = open(os.path.join(self.top, os.path.basename(self.path)), "rb").read(); at = int((re.match(r"bytes=(\d+)-", self.headers.get("Range") or "") or [0, 0])[1]); h.at = max(at, getattr(h, 'at', 0))
            self.send_response(206 if at else 200)
            if at: self.send_header("Content-Range", f"bytes {at}-{len(data) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(data) - at)); self.end_headers()
            self.wfile.write(data[at:at + 5000]); self.wfile.flush(); slow.wait(30 if not at else 0); self.wfile.write(data[at + 5000:])
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow); threading.Thread(target=s.serve_forever, daemon=True).start()
    h.env["ORTARIACORE_HOST"] = f"http://127.0.0.1:{s.server_port}"
    p = subprocess.Popen([h.exe, "get", "glimmer-16", "--json"], env=h.env, stdout=subprocess.PIPE, text=True)
    end = time.time() + 20
    while not [f for _, _, l in os.walk(h.root) for f in l if f.endswith(".part") and f] and time.time() < end: time.sleep(.05)
    time.sleep(.5)
    assert h.json("get", "glimmer-16", code=4)[-1]["error"]["code"] == "busy"; has(h.run("get", "qwen4", code=4).stderr, "ortariacore")      # the words of 1.2.1 have the same lock
    p.send_signal(signal.SIGINT); out = p.communicate(timeout=20)[0]; assert p.returncode == 130, (p.returncode, out)
    assert json.loads(out.splitlines()[-1])["error"]["code"] == "cancelled", out
    # killed: curl does not go on behind, and nobody holds the lock
    p = subprocess.Popen([h.exe, "get", "qwen4", "--json"], env=h.env, stdout=subprocess.PIPE, text=True); time.sleep(1); curl = lambda: [x for x in os.listdir("/proc") if x.isdigit() and b"curl\0" in cmdline(x) and h.root.encode() in cmdline(x)]
    assert curl(); p.kill(); p.wait(); end = time.time() + 5
    while curl() and time.time() < end: time.sleep(.05)
    assert not curl(), "curl went on alone"
    slow.set(); l = h.json("get", "glimmer-16"); assert l[-1]["step"] == "ready" and h.at > 0, (h.at, l[-1]); s.shutdown()

@test
def models_of_1_2_1(b):
    """What `get` of 1.2.1 left is there, whole, and nothing is asked to the network."""
    h = b.home(); d = h.root + "/models"; old = {}
    for r in b.models:
        w = r.split()
        if w and w[0] == "file" and (w[1], w[2]) in (("glimmer", "16"), ("qwen4", "-")) or w and w[0] == "file" and w[1] == "glimmer": old[w[3]] = (w[1], w[6].rsplit("/", 1)[1])
    for n, (m, f) in old.items(): os.makedirs(f"{d}/{m}", exist_ok=True); shutil.copy(f"{b.site}/{f}", f"{d}/{m}/{n}")
    h.env["ORTARIACORE_HOST"] = "http://127.0.0.1:9"
    x = {m["id"]: m for m in h.json("list")["models"]}; assert x["glimmer-16"]["installed"], x["glimmer-16"]
    assert h.json("get", "glimmer-16")[-1]["step"] == "ready"; assert h.json("start")["model"] == "glimmer-16"; h.run("stop")
    r = h.run("get", "glimmer", "16"); has(r.stdout + r.stderr, "déjà")

@test
def an_engine_that_fails(b):
    h = b.home(); h.get("glimmer-16")
    e = h.json("start", code=1, FALSE_ENGINE="broken")["error"]; assert "cannot read the model" in e["raw"], e
    e = h.json("start", code=6, FALSE_ENGINE="ram")["error"]; assert "2" in e["title"] + e["help"], e
    assert h.json("status", code=3)["state"] == "stopped"
    e = h.json("start", code=6, ORTARIA_SIMULATE=DESK.replace("free=15825", "free=6000"))["error"]; assert e["code"] == "memory", e

@test
def memory(b):
    pc = {"os": "linux", "system": "x", "arch": "amd64", "cpu": "x", "cores": 8, "avx2": True, "ram_total_mib": 32600, "ram_free_mib": 27000, "disk_free_bytes": 400 * 10**9, "apps": {"browser": [2600, 9000], "chat": [400, 1500], "drawing": [300, 900]},
          "gpus": [{"vendor": "nvidia", "name": "NVIDIA GeForce RTX 5070 Ti", "total_mib": 16303, "free_mib": 16000, "driver": "600.1", "compute": "12.0"}]}
    h = b.home(pc); h.get("glimmer-16")
    web, chat, draw = h.app("browser", "Navigateur"), h.app("chat", "Discussion"), h.app("drawing", "Dessin", "--stubborn"); h.app("alacritty", "Alacritty", kind="System;TerminalEmulator;")
    m = h.json("memory", code=6); ids = {a["name"]: a["id"] for a in m["apps"]}
    assert list(ids) == ["Navigateur", "Discussion", "Dessin"] and m["card"]["lacks"] > 0 and not m["enough"], m       # no terminal
    assert m["apps"][0]["card"] == 2600 and m["apps"][0]["ram"] == 9000
    has(h.run("memory", code=6).stdout, "Navigateur", "--close", "9")
    assert web.poll() is None and chat.poll() is None
    assert h.json("start", code=6)["error"]["code"] == "memory"; assert web.poll() is None, "closed without being asked"
    n = h.json("memory", "--close", ids["Navigateur"], "--close", ids["Dessin"]); assert n["enough"] and n["card"]["free"] == m["card"]["free"] + 2600 and n["left"] == ["Dessin"], n
    assert web.wait(5) is not None and chat.poll() is None and draw.poll() is None, "only the one named, and never by force"
    assert h.json("start")["running"]; h.run("stop")
    # the performance mode: the one named is closed, the gain is measured, and the model starts
    web = h.app("browser", "Navigateur"); p = h.json("perf", "on", "--close", ids["Navigateur"]); assert p["on"] and p["gained"], p; assert web.wait(5) is not None
    assert h.json("status")["perf"]; has(h.run("perf").stdout, "Activé"); assert not h.json("perf", "off")["on"]; assert chat.poll() is None
    # « always » is kept, and given back by the setting
    web = h.app("browser", "Navigateur"); h.json("memory", "--close", ids["Navigateur"], "--always"); assert h.json("config")["settings"]["close_before"] == [{"id": ids["Navigateur"], "name": "Navigateur"}]
    h.run("config", "close_before", ""); assert h.json("config")["settings"]["close_before"] == []

@test
def settings(b):
    h = b.home(); h.change(of_the_application={"a": 1}); h.run("config", "lang", "en"); has(h.run("recommend", LANG="fr_FR.UTF-8").stdout, "Recommended")
    c = json.load(open(h.root + "/config.json")); assert c["of_the_application"] == {"a": 1} and c["lang"] == "en", c
    assert h.run("config", "port").stdout.strip() == str(c["port"]); d = h.dir + "/Mes modèles"; h.run("config", "models_dir", d); h.get("glimmer-12")
    assert os.listdir(d) and not os.path.exists(h.root + "/models/glimmer"); assert h.json("version")["models_dir"] == d
    has(h.run("list").stdout, "ready"); r = h.run("get", "glimmer", "12"); has(r.stdout + r.stderr, "already")             # the words of 1.2.1 look there too

@test
def update(b):
    for v, s in (("1.2.4", "ds4-server"), ("1.2.5", "ds4-broken")): b.release(v, s)
    h = b.home(); h.get("glimmer-16"); Releases.latest = "1.2.3"; u = h.json("update", "--check")[-1]; assert not u["newer"], u; assert not h.json("update", "--yes")[-1]["newer"]
    Releases.latest = "1.2.4"; u = h.json("update", "--check")[-1]; assert (u["current"], u["latest"], u["newer"]) == ("1.2.3", "1.2.4", True), u
    assert h.json("update", code=5)[-1]["error"]["code"] == "needs_yes"; h.run("start"); assert h.json("update", code=5)[-1]["error"]["code"] == "running"
    one = h.json("status")["pid"]; l = h.json("update", "--yes"); steps = list(dict.fromkeys(x["step"] for x in l)); assert steps[-1] == "ready" and {"download", "check", "unpack", "try", "replace", "start"} <= set(steps), steps
    assert h.run("version").stdout == "OrtariaCore 1.2.4\n"; s = h.json("status"); assert s["running"] and s["pid"] != one, s
    assert not [x for x in os.listdir(h.root) if x in (".new", ".before", "update.json")], os.listdir(h.root)
    h.run("stop"); assert h.json("list")["models"] and os.path.exists(h.root + "/models/glimmer/Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf")
    # one that does not start the model gives its place back, and the model runs again
    h = b.home(); h.get("glimmer-16"); h.run("start"); Releases.latest = "1.2.5"; e = h.json("update", "--yes", code=1)[-1]["error"]; assert e["title"], e
    assert h.run("version").stdout == "OrtariaCore 1.2.3\n"; assert h.json("status")["running"]; h.run("stop")
    # a wrong sum changes nothing
    h = b.home(); p = f"{b.site}/moteur-1.2.4/SHA256SUMS"; t = open(p).read(); open(p, "w").write("0" * 64 + t[64:]); Releases.latest = "1.2.4"; e = h.json("update", "--yes", code=1)[-1]["error"]; open(p, "w").write(t)
    assert e["code"] == "sum" and h.run("version").stdout == "OrtariaCore 1.2.3\n", e

PC = {"os": "linux", "system": "x", "arch": "amd64", "cpu": "x", "cores": 8, "avx2": True, "ram_total_mib": 32600, "ram_free_mib": 27000, "disk_free_bytes": 400 * 10**9, "apps": {"browser": [2600, 9000], "chat": [400, 1500]},
      "gpus": [{"vendor": "nvidia", "name": "NVIDIA GeForce RTX 5070 Ti", "total_mib": 16303, "free_mib": 16000, "driver": "600.1", "compute": "12.0"}]}
WORDS = {"computer": ("Votre ordinateur", "Your computer"), "best": ("Conseillé pour", "Recommended for"), "others": ("Possibles en libérant", "Possible once memory is freed"), "version": ("Quelle version", "Which version"), "ready": ("est prêt", "is ready"),
         "try": ("vérifier qu'il répond", "check that it answers"), "answer": ("je réponds bien", "je réponds bien"), "manage": ("En marche", "Running"), "stopped": ("Arrêté", "Stopped"), "apps": ("Applications ouvertes", "Open applications"),
         "start": ("› Démarrer le modèle", "› Start the model"), "estimate": ("2,5 Go sur la carte", "2.5 GB on the card"), "close": ("› Fermer les applications", "› Close the chosen"), "enough": ("› Lancer Glimmer", "› Start Glimmer"), "perf": ("› Activer le mode", "› Turn the performance"), "stop?": ("› Annuler", "› Cancel")}

def journey(b, lang, wide):
    """From the first screen to an answer, then what is there the next time: freeing memory, and the stop."""
    w = {k: v[lang == "en"] for k, v in WORDS.items()}; tag = f"{lang}-{wide}"
    def see(s, name, what): t = s.wait(re.escape(what)); b.keep(f"{tag}-{name}", t); assert not s.over, f"{name}: too wide {s.over[:5]}"; return t
    def leave(s, k): s.key(k); assert s.end(), "it does not leave"; assert b"\x1b[?1049l" in s.raw, "the screen is not given back"
    h = b.home(LANG={"fr": "fr_FR.UTF-8", "en": "en_US.UTF-8"}[lang]); s = h.screen(wide)
    has(see(s, "1-computer", w["computer"]), "RTX 5070 Ti"); s.key("enter"); has(see(s, "2-best", w["best"]), "Glimmer 16"); s.key("down"); s.key("enter"); t = see(s, "3-others", w["others"]); has(t, "NemoChonk", "17,5" if lang == "fr" else "17.5")
    s.key("enter"); see(s, "4-version", w["version"]); s.key("enter"); s.key("enter"); t = see(s, "5-ready", w["ready"]); has(t, "/v1", "muse-glimmer")
    s.key("enter"); see(s, "6-try", w["try"]); s.key("enter"); see(s, "7-answer", w["answer"]); leave(s, "ctrl-c")
    assert h.json("status")["model"] == "glimmer-16", "leaving the screens does not stop the model"
    s = h.screen(wide); see(s, "8-manage", w["manage"]); s.key("down"); s.key("down"); s.key("enter"); see(s, "9-stop", w["stop?"]); assert h.json("status")["running"]; s.key("down"); s.key("enter"); see(s, "10-stopped", w["stopped"]); h.json("status", code=3); leave(s, "q")
    # the same model on a computer whose card is taken
    h.env.pop("ORTARIA_SIMULATE"); json.dump(PC, open(h.dir + "/pc.json", "w")); h.env["ORTARIA_PC"] = h.dir + "/pc.json"
    web, chat = h.app("browser", "Navigateur"), h.app("chat", "Discussion"); s = h.screen(wide); see(s, "11-start", w["start"]); s.key("enter"); t = see(s, "12-memory", w["apps"]); has(t, "Navigateur" if lang == "fr" else "Browser", "Discussion" if lang == "fr" else "Chat")
    s.key("space"); see(s, "13-chosen", w["estimate"])
    for _ in range(3): s.key("down")
    see(s, "14-close", w["close"]); assert web.poll() is None, "closed before it was agreed"
    s.key("enter"); see(s, "15-enough", w["enough"]); s.key("enter"); see(s, "15-started", w["manage"]); assert web.wait(5) is not None and chat.poll() is None
    for _ in range(5): s.key("down")
    s.key("enter"); see(s, "16-performance", w["perf"]); s.key("esc"); s.wait(re.escape(w["manage"])); leave(s, "q"); h.run("stop"); chat.kill()

def _screens(lang, wide):
    def f(b): journey(b, lang, wide)
    f.__name__ = f"screens_{lang}_{wide}"; return test(f)
for _l in ("fr", "en"):
    for _w in (80, 120): _screens(_l, _w)

@test
def screens_of_who_cannot(b):
    for name, pc, what in (("no-card", "kind=none ram=20000 ram_total=32600 disk=400", "NVIDIA"), ("old-driver", CARD.replace("600.1", "551.2") + "free=15000 ram=20000 disk=400", "551.2"), ("full-disk", DESK.replace("disk=400", "disk=0.0001"), "disque"), ("busy-card", DESK.replace("free=15825", "free=5000"), "carte")):
        h = b.home(pc); s = h.screen(80); t = s.wait("Votre ordinateur"); s.read(.5); b.keep("cannot-" + name, s.text()); assert what in s.text() or s.key("enter") or what in s.wait(what), s.text(); b.keep("cannot-" + name + "-2", s.text()); s.key("ctrl-c"); assert s.end()
    h = b.home(); s = h.screen(50, 12); s.read(1); b.keep("small", s.text()); s.key("ctrl-c"); assert s.end()
    h = b.home(ORTARIA_ASCII="1"); s = h.screen(80); s.wait("RTX"); b.keep("ascii", s.text()); s.key("ctrl-c"); assert s.end()
    r = subprocess.run([h.exe], env={**h.env, "TERM": "dumb"}, stdin=subprocess.DEVNULL, capture_output=True, text=True); has(r.stdout, "recommend")


class WineScreen(Screen):
    """wine 8 counts the signs that command the terminal as if they were seen, and folds them at the width: its own ends of lines are taken out."""
    all = ""
    def feed(self, s): self.all += s; self.cells, self.x, self.y, self.rest, self.over = [[" "] * self.wide for _ in range(self.high)], 0, 0, "", []; super().feed(self.all.replace("\r\r\n", ""))


def wine(program, show, port=27950):
    """ortariacore.exe under wine: not a real Windows, but the same program, its processes, its windows and its files."""
    tmp = tempfile.mkdtemp(prefix="ortariacore-cli-"); b = Bench(tmp, program, show); tools, root, apps = tmp + "/wbin", tmp + "/Léo & cie/OrtariaCore", tmp + "/programs"; res = []
    mingw = lambda text, out, *a: subprocess.run(["x86_64-w64-mingw32-gcc", "-O1", "-w", "-static", "-x", "c", "-", "-o", out, *a], input=text.encode(), check=True)
    os.makedirs(tools); os.makedirs(root + "/ortaria-moteur/assets"); open(root + "/.ortariacore", "w").close(); d = root + "/ortaria-moteur"
    old_wine(tools); mingw(FAKE_CURL, tools + "/curl.exe"); mingw(ENGINE, d + "/ds4-server.exe", "-DBROKEN=0", "-lws2_32"); mingw(WINDOW, apps + "/drawing.exe", "-lgdi32"); shutil.copy(apps + "/drawing.exe", apps + "/writing.exe"); shutil.copy(program, d + "/ortariacore.exe")
    open(d + "/assets/models.txt", "w", encoding="utf-8").write("".join(b.models)); json.dump({"port": port, "of_the_application": 1}, open(root + "/config.json", "w"))
    env = {**wine_env(tmp), "ORTARIA_LANG": "en", "FAKE_SITE": "Z:" + b.site, "WINEPATH": "Z:" + tools.replace("/", "\\"), "ORTARIA_SIMULATE": DESK, "ORTARIA_APPS_ONLY": "Z:" + apps.replace("/", "\\"), "ORTARIA_CALM": "1"}
    eyes = subprocess.Popen(["Xvfb", "-displayfd", "1", "-screen", "0", "640x480x24", "-nolisten", "tcp"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL); env["DISPLAY"] = ":" + eyes.stdout.readline().decode().strip()
    b.procs.append(eyes)
    def run(*a, code=0, **more):
        with open(tmp + "/err", "w+", encoding="utf-8", errors="replace") as e:      # a file: wine gives its own errors, which are not those of Windows, to every program that is started
            r = subprocess.run(["wine", d + "/ortariacore.exe", *a], env={**env, **more}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=e, encoding="utf-8", timeout=30); e.seek(0); r.stderr = e.read()
        assert r.returncode == code, f"{' '.join(a)}: code {r.returncode}, not {code}\n{r.stdout}{r.stderr}"; return r.stdout.replace("\r\n", "\n")
    def ask(*a, code=0, **more): return [json.loads(x) for x in run(*a, "--json", code=code, **more).splitlines()][-1]
    def app(name, *a): x = subprocess.Popen(["wine", f"{apps}/{name}.exe", *a], env=env, stdout=subprocess.PIPE); assert x.stdout.readline().strip() == b"open"; return x
    def step(name, f):
        t = time.time()
        try: f(); ok = True; e = ""
        except Exception as x: ok = False; e = f"{type(x).__name__} {str(x)[:1500]}"
        res.append(ok); print("ok  " if ok else "FAIL", f" wine, {name}  {time.time() - t:.1f} s", e, flush=True)
    def advice():
        v = ask("version"); assert v["installed"] and v["engine_ready"] and v["root"].endswith("OrtariaCore"), v
        shutil.copy(ROOT + "/os/models.txt", d + "/assets/"); r = ask("recommend"); open(d + "/assets/models.txt", "w", encoding="utf-8").write("".join(b.models))
        assert r["best"]["id"] == "glimmer-16" and r["pc"]["os"] == "windows" and [x["code"] for x in r["others"] if x["id"] == "nemochonk-s"] == ["lack_ram"], r
        has(run("recommend"), "RTX 5070 Ti", "ortariacore get glimmer-16"); assert ask("get", code=5)["error"]["code"] == "needs_yes"
        assert ask("recommend", code=9, ORTARIA_SIMULATE="")["problem"]      # the computer of wine: no card
    def start():
        assert ask("get", "glimmer-16") == {"format": 1, "step": "ready", "model": "glimmer-16", "already": False}; assert ask("start", "glimmer-16")["answers"]; s = ask("status"); assert s["running"] and s["port"] == port, s
        assert "faux modèle" in ask("ask", "Bonjour")["answer"]; assert ask("logs")["lines"]; assert ask("remove", "glimmer-16", code=5)["error"]["code"] == "running"; assert not ask("stop")["running"]; assert ask("status", code=3)["state"] == "stopped"
    def settings():
        run("config", "models_dir", "Z:" + tmp.replace("/", "\\") + "\\é models"); run("config", "models_dir", ""); c = json.load(open(root + "/config.json", encoding="utf-8")); assert c["of_the_application"] == 1 and c["port"] == port, c
        assert ask("remove", "glimmer-16", "--yes")["freed"] > 0
    def memory():
        json.dump({**PC, "os": "windows", "apps": {"drawing": [2600, 900], "writing": [400, 1500]}}, open(tmp + "/pc.json", "w")); env["ORTARIA_PC"] = "Z:" + tmp.replace("/", "\\") + "\\pc.json"
        one, two = app("drawing"), app("writing", "--stubborn"); m = ask("memory", "glimmer-16", code=6); ids = {a["name"].lower(): a["id"] for a in m["apps"]}; assert set(ids) == {"drawing", "writing"}, m
        assert one.poll() is None; m = ask("memory", "glimmer-16", "--close", ids["drawing"]); assert one.wait(10) is not None and two.poll() is None and not m["left"] and m["enough"], m
        m = ask("memory", "glimmer-16", "--close", ids["writing"]); assert [x.lower() for x in m["left"]] == ["writing"] and two.poll() is None, m
    def screens():
        for _ in range(4):      # wine 8 starts a program by a copy of this one, which now and then stays on a lock of its memory (glibc, after a fork): nothing of ours is then under way
            s = WineScreen([shutil.which("wine"), d + "/ortariacore.exe"], {**env, "TERM": "xterm-256color"}, 100, 30); t = s.wait("Your computer", 30); b.keep("wine", t); has(t, "RTX 5070 Ti"); s.key("ctrl-c")
            if s.end(4): return
        raise AssertionError("it does not leave, four times")
    b.log, b.keep = lambda *a: None, lambda what, t: show and open(f"{show}/screen-{what}.txt", "w", encoding="utf-8").write(t + "\n")
    try:
        subprocess.run(["wineboot", "-i"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        for f in (advice, start, settings, screens, memory): step(f.__name__, f)
    finally: subprocess.run(["wineserver", "-k"], env=env); b.close(); shutil.rmtree(tmp, ignore_errors=True)
    print("cli under wine: " + ("PASS" if all(res) else "FAIL")); return 0 if all(res) else 1


def main():
    p = argparse.ArgumentParser(); p.add_argument("--program"); p.add_argument("--wine"); p.add_argument("--show"); p.add_argument("--one", help=argparse.SUPPRESS); p.add_argument("--jobs", type=int, default=4); p.add_argument("only", nargs="*"); a = p.parse_args()
    if a.wine: return wine(os.path.abspath(a.wine), a.show and os.path.abspath(a.show))
    if not a.program:
        subprocess.run(["cargo", "build"], cwd=ROOT + "/cli", check=True); a.program = os.path.join(os.environ.get("CARGO_TARGET_DIR", ROOT + "/cli/target"), "debug", "ortariacore")
    if not a.one:
        # Each in a process of its own, several at a time: none waits for another, and one that hangs is ended.
        if a.show: shutil.rmtree(a.show, ignore_errors=True); os.makedirs(a.show)
        def go(x):
            i, f = x; t = time.time()
            cmd = [sys.executable, __file__, "--program", a.program, "--one", f"{i}:{f.__name__}", *(["--show", a.show] if a.show else [])]
            r = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            try: out = r.communicate(timeout=120)[0]
            except subprocess.TimeoutExpired: r.send_signal(signal.SIGINT); time.sleep(3); os.killpg(r.pid, signal.SIGKILL); out = (r.communicate()[0] or "") + "\nit hangs"; r.returncode = 1
            print(f"{'FAIL' if r.returncode else 'ok  '}  {f.__name__}  {time.time() - t:.1f} s" + ("\n" + out if r.returncode else ""), flush=True); return r.returncode
        l = [x for x in enumerate(TESTS) if not a.only or x[1].__name__ in a.only]
        with ThreadPoolExecutor(a.jobs) as pool: bad = any(list(pool.map(go, l)))
        print("cli: " + ("FAIL" if bad else "PASS")); return 1 if bad else 0
    i, name = a.one.split(":"); f = next(x for x in TESTS if x.__name__ == name); Home.port = 20000 + int(i) * 900
    tmp = tempfile.mkdtemp(prefix="ortariacore-cli-"); b = Bench(tmp, os.path.abspath(a.program), a.show)
    def log(what, r):
        if a.show: open(f"{a.show}/{name}.txt", "a", encoding="utf-8").write(f"$ ortariacore {what}\n{r.stdout}{r.stderr}[{r.returncode}]\n\n")
    def keep(what, t):
        if a.show: open(f"{a.show}/screen-{what}.txt", "w", encoding="utf-8").write(t + "\n")
    b.log, b.keep = log, keep
    try: f(b); return 0
    except BaseException as e:
        w = traceback.extract_tb(e.__traceback__); print(f"line {[x.lineno for x in w if x.filename == __file__]}: {type(e).__name__} {str(e)[:2500]}"); return 1
    finally:
        for d, _, l in os.walk(tmp):
            if "run.json" in l:
                try: os.kill(json.load(open(d + "/run.json"))["pid"], signal.SIGKILL)
                except (OSError, ValueError): pass
        b.close(); shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__": sys.exit(main())
