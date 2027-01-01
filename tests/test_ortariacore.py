#!/usr/bin/env python3
"""ortariacore and its installers, from the line to copy to the uninstallation.  No card, no model, no network: small false files, a server
that cuts each first download in the middle, a false nvidia-smi and a false ds4-server.

  tests/test_ortariacore.py                      here, each scenario in a home of its own
  tests/test_ortariacore.py --docker IMAGE       in a new container of that image, which has curl
  tests/test_ortariacore.py --powershell IMAGE   install.ps1 with the pwsh of that image (not the 5.1 of Windows)
  tests/test_ortariacore.py --wine               ortariacore.exe under wine, with a false curl.exe"""
import argparse, fcntl, hashlib, http.server, os, pty, re, select, shutil, struct, subprocess, sys, tempfile, termios, threading, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from test_launch import SERVER
L, Z = "ortaria-moteur-linux-nvidia-x64.tar.gz", "ortaria-moteur-windows-nvidia-x64.zip"
SMI = '''#!/bin/sh
[ -n "$FAKE_CARD" ] || exit 9
IFS=, ; set -- "$1" $FAKE_CARD      # driver, chip, free, total
case "$1" in
*memory.free,memory.total*) echo "$4, $5" ;;
*driver_version,memory.total,name*) echo "$2, $5, NVIDIA GeForce RTX 5070 Ti" ;;
*driver_version*) echo "$2" ;;
*compute_cap*) echo "$3" ;;
*name*) echo "NVIDIA GeForce RTX 5070 Ti" ;;
esac
'''
FAKE_CURL = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {      /* the file of that name in FAKE_SITE; half of it the first time */
    const char *url = argv[argc - 1], *to = "-"; char from[4096]; static char b[1 << 20];
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "-o")) to = argv[i + 1];
    if (!strcmp(to, "-")) return 0;
    snprintf(from, sizeof from, "%s/%s", getenv("FAKE_SITE"), strrchr(url, '/') + 1);
    FILE *in = fopen(from, "rb"), *out = fopen(to, "ab");
    if (!in || !out) return 22;
    fseek(out, 0, SEEK_END); long had = ftell(out); size_t n = fread(b, 1, sizeof b, in);
    if ((size_t)had < n) fwrite(b + had, 1, had ? n - had : n / 2, out);
    return had ? 0 : 18;
}
'''


class Site(http.server.BaseHTTPRequestHandler):
    top, seen, lock = "", {}, threading.Lock()
    def do_GET(self):
        bad = self.path.startswith("/bad/")
        p = os.path.join(self.top, os.path.basename(self.path))
        if not os.path.isfile(p): self.send_error(404); return
        data = open(p, "rb").read()
        if bad: data = data[:-1] + b"X"
        at = int((re.match(r"bytes=(\d+)-", self.headers.get("Range") or "") or [0, 0])[1])
        if at and at >= len(data): self.send_error(416); return
        self.send_response(206 if at else 200)
        if at: self.send_header("Content-Range", f"bytes {at}-{len(data) - 1}/{len(data)}")
        self.send_header("Content-Length", str(len(data) - at)); self.end_headers()
        with self.lock: n = self.seen[self.path] = self.seen.get(self.path, 0) + 1; self.seen.setdefault("ranges", []).append((self.path, at))
        self.wfile.write(data[at:at + (len(data) - at) // 2] if n == 1 and self.path.startswith("/cut/") else data[at:])
    def log_message(self, *a): pass


class Bench:
    def __init__(self, tmp):
        self.tmp, self.site, self.bin = tmp, tmp + "/site", tmp + "/bin"
        lin, win = tmp + "/linux", tmp + "/windows"
        for d in (self.site, self.bin, lin + "/lib", lin + "/assets", win + "/assets"): os.makedirs(d)
        self.write(self.bin + "/nvidia-smi", SMI)
        self.write(lin + "/ds4-server", '#!/bin/sh\n[ "$1" != --help ] || exit 0\necho "LIB=$LD_LIBRARY_PATH"\nfor a; do echo "arg $a"; done\nenv | grep -E "^(DS4_|KEEP)" || :\n')
        self.write(lin + "/lib/libfalse.so", "x")
        cc = lambda out, text: subprocess.run(["x86_64-w64-mingw32-gcc", "-O1", "-static", "-x", "c", "-", "-o", out], input=text.encode(), check=True)
        cc(win + "/ds4-server.exe", SERVER); self.write(win + "/ortaria.exe", "old")
        subprocess.run([ROOT + "/paquets.sh", lin, win], check=True)
        assert not os.path.exists(win + "/ortaria.exe")
        rows = []                                          # the same names and versions, small
        for r in open(ROOT + "/os/models.txt", encoding="utf-8"):
            w = r.split()
            if w and w[0] == "file":
                data = (w[3] * 2000).encode(); open(f"{self.site}/{w[6].rsplit('/', 1)[1]}", "wb").write(data) if not os.path.exists(f"{self.site}/{w[6].rsplit('/', 1)[1]}") else None
                data = open(f"{self.site}/{w[6].rsplit('/', 1)[1]}", "rb").read(); w[4], w[5] = str(len(data)), hashlib.sha256(data).hexdigest(); r = " ".join(w) + "\n"
            rows.append(r)
        for d in (lin, win): self.write(d + "/assets/models.txt", "".join(rows))
        self.lin, self.win = lin, win
        stage = tmp + "/stage"
        for src, out in ((lin, L), (win, Z)):
            os.makedirs(stage); shutil.copytree(src, stage + "/ortaria-moteur")
            if out == L: subprocess.run(["tar", "-C", stage, "-czf", f"{self.site}/{L}", "ortaria-moteur"], check=True)
            else: shutil.make_archive(f"{self.site}/{Z}"[:-4], "zip", stage, "ortaria-moteur")
            shutil.rmtree(stage)
        subprocess.run([ROOT + "/paquets.sh", self.site], check=True)
        Site.top = self.site
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
    @staticmethod
    def write(p, s): open(p, "w", encoding="utf-8").write(s); os.chmod(p, 0o755)


GOOD = "581.57,12.0,15825,16303"
def scenarios(b):
    """name, environment, script; the script prints OK at its end, and each line `not ...` is a failure."""
    pre = 'no() { echo "NOT $*"; }; has() { case "$1" in *"$2"*) ;; *) no "$3: $1" ;; esac; }\n'
    line = "curl -fsSL $U/site/install.sh | sh"
    root = "$HOME/.local/share/ortariacore"
    return [
        ("no card, English", {"LANG": "de_DE.UTF-8"}, f'o=$({line} 2>&1) && no "code 0"; has "$o" "No NVIDIA card answers" text; has "$o" "Nothing is installed" text; [ ! -e {root} ] || no "left something"'),
        ("no card, French", {"LC_ALL": "fr_CA.UTF-8"}, f'o=$({line} 2>&1) && no "code 0"; has "$o" "Aucune carte NVIDIA" text'),
        ("old driver", {"FAKE_CARD": "575.10,12.0,15825,16303"}, f'o=$({line} 2>&1) && no "code 0"; has "$o" "575.10 is too old" text'),
        ("old card", {"FAKE_CARD": "581.57,7.5,7825,8192"}, f'o=$({line} 2>&1) && no "code 0"; has "$o" "card is too old" text'),
        ("wrong archive", {"FAKE_CARD": GOOD, "ORTARIACORE_DOWNLOAD": "$U/bad"}, f'o=$({line} 2>&1) && no "code 0"; has "$o" "not the right one" text; [ ! -e {root}/ortaria-moteur ] || no installed'),
        ("all of it", {"FAKE_CARD": GOOD, "ORTARIACORE_DOWNLOAD": "$U/cut", "ORTARIACORE_HOST": "$U/cut", "RAM_FREE_MIB": "17500"}, f'''
touch "$HOME/.bashrc"; {line} > $HOME/o1 2>&1 || {line} > $HOME/o1 2>&1 || no "install: $(cat $HOME/o1)"      # the first is cut
has "$(cat $HOME/o1)" "is installed in" install; has "$(cat $HOME/o1)" "advises a model" ending; case "$(cat $HOME/o1)" in *"Open OrtariaCore now"*) no "a question without a terminal" ;; esac
[ "$(cat $HOME/.config/ortariacore/location)" = {root} ] || no "where it is"; [ -s {root}/ortaria-moteur/LICENSES.txt ] || no licences
O=$HOME/.local/bin/ortariacore; [ -x $O ] || no command
grep -q "# ortariacore" $HOME/.bashrc || no "PATH in bashrc"
[ "$(bash -ic 'command -v ortariacore' 2>/dev/null)" = $O ] || no "not found in a new terminal"
has "$($O doctor 2>&1)" "Engine   ok" doctor; $O doctor > /dev/null 2>&1 || no "doctor code"
o=$($O run qwen4 2>&1) && no "run without model"; has "$o" "ortariacore get qwen4" "what to do"
for m in qwen4 nemochonk glimmer; do $O get $m > $HOME/g 2>&1 || no "get $m: $(cat $HOME/g)"; has "$(cat $HOME/g)" "is ready" $m; done
[ -z "$(find {root}/models -name '*.part')" ] || no "parts left"
o=$($O get qwen4 2>&1); has "$o" "already there" again
o=$($O run qwen4 9001 2>&1); has "$o" "LIB={root}/ortaria-moteur/lib" lib; has "$o" "Ungarbled-v2" version; has "$o" "arg 9001" port; has "$o" "arg --mtp-model" draft; has "$o" "arg --vision" images
o=$($O run nemochonk 2>&1); has "$o" "nano-iq2" file; has "$o" "DS4_M5_POOL_MIB=" settings; has "$o" "arg 8080" port
o=$($O run glimmer -- --cors 2>&1); has "$o" "Ortaria-16GB.gguf" "16 GB"; has "$o" "arg --cors" option; has "$o" "{root}/conversations" kept
o=$($O run glimmer 16 8001 2>&1); has "$o" "arg 8001" "version and port"
o=$($O list); has "$o" "ready" list; case "$o" in *received*) no "a shared file taken for a part: $o" ;; esac
# an update keeps the models
{line} > $HOME/o2 2>&1 || no "update: $(cat $HOME/o2)"; [ "$(grep -c '# ortariacore' $HOME/.bashrc)" = 1 ] || no "PATH twice"; has "$($O list)" ready "after the update"
o=$(echo n | $O uninstall); has "$o" "Nothing has changed" refuse; [ -x $O ] || no "gone after n"
echo mine > {root}/models/qwen4/mine.txt
o=$(printf 'y\\nn\\n' | $O uninstall 2>&1); has "$o" "models stay" keep; [ ! -e $O ] || no "still there"; [ ! -e {root}/ortaria-moteur ] || no "engine still there"; [ -e {root}/models/qwen4/dflash2.safetensors ] || no "models lost"
{line} > /dev/null 2>&1 || no "install again"
o=$(printf 'y\\ny\\n' | $O uninstall 2>&1); [ ! -e {root}/models/glimmer ] || no "models still there"; [ -e {root}/models/qwen4/mine.txt ] || no "erased what is not ours"
[ "$(find {root} -type f)" = {root}/models/qwen4/mine.txt ] || no "left: $(find {root} -type f)"; [ ! -e $HOME/.config/ortariacore ] || no "the file that says where it is"'''),
        ("wrong model", {"FAKE_CARD": GOOD, "ORTARIACORE_DOWNLOAD": "$U/site", "ORTARIACORE_HOST": "$U/bad", "LC_ALL": "fr_FR.UTF-8"}, f'''
{line} > /dev/null 2>&1; O=$HOME/.local/bin/ortariacore; o=$($O get qwen4 2>&1) && no "code 0"; has "$o" "n'est pas le bon" text; [ -z "$(find {root}/models -type f)" ] || no "kept a wrong file"'''),
        ("folder with spaces", {"FAKE_CARD": GOOD, "ORTARIACORE_DOWNLOAD": "$U/site", "ORTARIACORE_HOME": "$HOME/Léo & cie/x", "ORTARIACORE_HOST": "$U/site"}, f'''
{line} > /dev/null 2>&1; O=$HOME/.local/bin/ortariacore; $O get glimmer 12 > /dev/null 2>&1 || no get; has "$($O run glimmer 12 2>&1)" "Ora-2.5bpw" run; [ "$(cat $HOME/.config/ortariacore/location)" = "$HOME/Léo & cie/x" ] || no "where it is"; $O uninstall --yes --delete-models > /dev/null || no uninstall; [ ! -e "$HOME/Léo & cie/x" ] || no "left: $(find "$HOME/Léo & cie")"'''),
        ("folder already used", {"FAKE_CARD": GOOD, "ORTARIACORE_DOWNLOAD": "$U/site", "ORTARIACORE_HOME": "$HOME/mine"}, f'''
mkdir -p $HOME/mine/conversations; echo mine > $HOME/mine/conversations/a; o=$({line} 2>&1) && no "code 0"; has "$o" "Choose an empty folder" text; [ "$(find $HOME/mine -type f)" = $HOME/mine/conversations/a ] || no "touched it"
rm -r $HOME/mine/conversations; mkdir $HOME/mine/models; echo mine > $HOME/mine/models/b; {line} > /dev/null 2>&1 || no "models that stayed"; [ -e $HOME/mine/models/b ] || no "models lost"'''),
        ("application", {"LANG": "fr_FR.UTF-8"}, 'o=$(curl -fsSL $U/site/install-app.sh | sh); has "$o" "sous le nom d\'Ortaria" text'),
        # the version by the card and the RAM, with the true list: launch.c needs the true sizes
        *[(f"NemoChonk, {n}", {"FAKE_CARD": f"581.57,12.0,{free},{total}", "RAM_FREE_MIB": ram, "ORTARIACORE_HOST": "$U/none"}, f'''
mkdir -p $HOME/e/assets; cp /t/linux/ortariacore /t/linux/ds4-server $HOME/e/; cp /t/models.txt $HOME/e/assets/
o=$($HOME/e/ortariacore get nemochonk 2>&1) && no "code 0"; has "$o" "{want}" version''')
          for n, free, total, ram, want in (("16 GB, 17.5 of RAM", 15825, 16303, "17500", "NemoChonk, compact:"), ("16 GB, 26 of RAM", 15825, 16303, "26000", "NemoChonk: 36.5"),
                                            ("24 GB, 17.5 of RAM", 24122, 24576, "17500", "NemoChonk: 36.5"), ("8 GB", 7828, 8192, "26000", "NemoChonk, compact:"),
                                            ("16 GB, busy card", 9000, 16303, "17500", "NemoChonk, compact:"), ("16 GB, 14 of RAM", 15825, 16303, "14000", "will have to be closed"),
                                            ("computer of 16", 15825, 16303, "14000\" RAM_TOTAL_MIB=\"15900", "Take this instead"))],
    ], pre


def offered(b):
    """`curl | sh` in a terminal: it asks whether to open ortariacore, and opens its screen only if the answer is yes."""
    res = []
    for lang, answer, question, want in (("fr", "o", "Ouvrir OrtariaCore maintenant", True), ("en", "n", "Open OrtariaCore now", False)):
        home = tempfile.mkdtemp(dir=b.tmp); env = {"HOME": home, "PATH": b.bin + ":/usr/bin:/bin", "TERM": "xterm-256color", "LANG": "C.UTF-8", "ORTARIA_LANG": lang, "ORTARIA_SIMULATE": "name=RTX_5070_Ti total=16303 free=15825 ram=17920 ram_total=32600 disk=400 driver=600.1 compute=12.0", "FAKE_CARD": GOOD, "ORTARIACORE_DOWNLOAD": b.url + "/site"}
        pid, fd = pty.fork()
        if not pid: os.execve("/bin/sh", ["sh", "-c", f"curl -fsSL {b.url}/site/install.sh | sh"], env)
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0)); out, end, told, left = b"", time.time() + 20, False, False
        while time.time() < end:
            if not select.select([fd], [], [], .1)[0]: continue
            try: s = os.read(fd, 65536)
            except OSError: break
            if not s: break
            out += s
            if b"\x1b[6n" in s: os.write(fd, b"\x1b[1;1R")
            if question.encode() in out and not told: told = True; os.write(fd, answer.encode() + b"\n")
            if b"RTX 5070 Ti" in out.partition(b"\x1b[?1049h")[2] and not left: left = True; time.sleep(.3); os.write(fd, b"\x03")
        else: os.kill(pid, 9)
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]); opened = b"\x1b[?1049h" in out
        res.append((f"opens the screen, {lang}, answer {answer}", told and opened == want == left and code == 0, (told, opened, left, code, out[-1500:].decode("utf-8", "replace"))))
    return res


def linux(b, image):
    cases, pre = scenarios(b)
    shutil.copy(ROOT + "/os/models.txt", b.tmp + "/models.txt")
    def one(case):
        name, env, script = case
        text = f"U={b.url}\nexport RAM_TOTAL_MIB=32600\n" + "".join(f'export {k}="{v}"\n' for k, v in env.items()) + pre + script + "\necho OK\n"
        if image:
            cmd = ["docker", "run", "--rm", "--network", "host", "-v", b.tmp + ":/t:ro", "-e", "HOME=/root", "-e", "LC_ALL=", "-e", "PATH=/t/bin:/usr/bin:/bin", image, "bash", "-c", text]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=300)
        else:
            home = tempfile.mkdtemp(dir=b.tmp)
            r = subprocess.run(["bash", "-c", text.replace("/t/", b.tmp + "/")], env={"HOME": home, "PATH": b.bin + ":/usr/bin:/bin"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=300)
        out = "\n".join(l for l in r.stdout.decode("utf-8", "replace").splitlines() if "setlocale" not in l)      # a language that this system does not have
        return name, out.strip() == "OK", out
    with ThreadPoolExecutor(4) as pool: r = list(pool.map(one, cases))
    went_on = {p for p, at in Site.seen.get("ranges", []) if at and p.startswith("/cut/")}
    return r + [("downloads went on from the middle", len(went_on) >= 10, sorted(went_on))] + ([] if image else offered(b))


def powershell(b, image):
    def one(name, env, script, want, code=0, absent=()):
        r = subprocess.run(["docker", "run", "--rm", "--network", "host", "-v", b.tmp + ":/t:ro", *sum((["-e", f"{k}={v}"] for k, v in env.items()), []), image, "pwsh", "-NoProfile", "-Command",
                            f"$env:PATH = '/t/bin:' + $env:PATH; $U = '{b.url}'; " + script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        out = r.stdout.decode("utf-8", "replace"); flat = re.sub(r"\x1b\[[0-9;]*m|\s*\n\s*\|?\s*", " ", out)
        return name, all(w in flat for w in want) and not any(w in flat for w in absent) and (r.returncode == 0) == (code == 0), out
    go = "irm $U/site/install.ps1 | iex; "
    d = {"ORTARIACORE_DOWNLOAD": b.url + "/site"}
    look = "$h = '/root/.local/share/OrtariaCore'; Get-ChildItem -Force -Recurse -Name $h; "
    jobs = [("pwsh, no card, French", {**d, "ORTARIA_LANG": "fr"}, go, ["Aucune carte NVIDIA ne répond", "Rien n'est installé."], 1),
            ("pwsh, old driver", {**d, "FAKE_CARD": "575.10,12.0,1,2"}, go, ["575.10 is too old", "Nothing is installed."], 1),
            ("pwsh, old card", {**d, "FAKE_CARD": "581.57,8.0,1,2"}, go, ["this card is too old"], 1),
            ("pwsh, installs, then again", {**d, "FAKE_CARD": GOOD, "ORTARIA_LANG": "fr"}, go + go + look, ["Carte : NVIDIA GeForce RTX 5070 Ti, pilote 581.57", "est installé dans /root/.local/share/OrtariaCore", "ortaria-moteur/ortariacore.exe", "ortaria-moteur/assets/models.txt"], 0, (".new", ".zip")),
            ("pwsh, says where it is, and asks nothing", {**d, "FAKE_CARD": GOOD, "APPDATA": "/root/app data", "ORTARIACORE_HOME": "/root/é x"}, go + "'[' + [IO.File]::ReadAllText('/root/app data/OrtariaCore/location') + ']'", ["advises a model", "[/root/é x ]"], 0, ("Open OrtariaCore now",)),
            ("pwsh, wrong archive", {"ORTARIACORE_DOWNLOAD": b.url + "/bad", "FAKE_CARD": GOOD}, "try { " + go + "} catch { \"$_\" }; " + look, ["not the right one"], 0, ("ortariacore.exe", ".zip")),
            ("pwsh, folder already used", {**d, "FAKE_CARD": GOOD, "ORTARIACORE_HOME": "/root/mine"}, "New-Item -ItemType File -Force /root/mine/conversations/a | Out-Null; try { " + go + "} catch { \"$_\" }; Get-ChildItem -Force -Recurse -Name /root/mine", ["Choose an empty folder", "conversations/a"], 0, ("ortariacore.exe", ".ortariacore")),
            ("pwsh, application", {"ORTARIA_LANG": "fr"}, "irm $U/site/install-app.ps1 | iex", ["elle revient bientôt, à part, sous le nom d'Ortaria"])]
    with ThreadPoolExecutor(3) as pool: return list(pool.map(lambda j: one(*j), jobs))


def old_wine(tools):
    """Every Windows has bcryptprimitives.dll, that the library of Rust asks for its random numbers; wine has it since 9 only."""
    text = "#include <windows.h>\n#include <ntsecapi.h>\n__declspec(dllexport) BOOL WINAPI ProcessPrng(PBYTE p, SIZE_T n) { return RtlGenRandom(p, (ULONG)n); }\n"
    subprocess.run(["x86_64-w64-mingw32-gcc", "-O1", "-w", "-shared", "-x", "c", "-", "-o", tools + "/bcryptprimitives.dll", "-ladvapi32"], input=text.encode(), check=True)


def wine_env(tmp): return {**os.environ, "WINEPREFIX": tmp + "/wine", "WINEDEBUG": "-all", "WINEDLLOVERRIDES": "mscoree,mshtml="}


def wine(b):
    tools, env = b.tmp + "/wbin", {**wine_env(b.tmp), "ORTARIA_LANG": "en", "FAKE_SITE": "Z:" + b.site}
    os.makedirs(tools)
    smi = SERVER.replace("puts(smi); return 0;", 'puts(strstr(GetCommandLineA(), "compute_cap") ? "12.0" : strstr(GetCommandLineA(), "driver_version") ? "581.57, 16303, NVIDIA GeForce RTX 5070 Ti" : smi); return 0;')
    for name, text in (("curl", FAKE_CURL), ("nvidia-smi", smi)): subprocess.run(["x86_64-w64-mingw32-gcc", "-O1", "-static", "-x", "c", "-", "-o", f"{tools}/{name}.exe"], input=text.encode(), check=True)
    old_wine(tools)
    env["WINEPATH"] = "Z:" + tools.replace("/", "\\")
    base = b.tmp + "/Léo & cie/OrtariaCore"; shutil.copytree(b.win, base + "/ortaria-moteur"); open(base + "/.ortariacore", "w").close()
    exe, res = base + "/ortaria-moteur/ortariacore.exe", []
    def go(*a, text=None, **more):
        r = subprocess.run(["wine", exe, *a], env={**env, **more}, input=text, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120, **({} if text else {"stdin": None})); return r.returncode, r.stdout.decode("utf-8", "replace")
    def say(name, ok, r): res.append(("wine, " + name, bool(ok), r))
    try:
        subprocess.run(["wineboot", "-i"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        r = go("doctor"); say("no card", r[0] == 1 and "No NVIDIA card" in r[1] and "Engine   ok" in r[1], r)
        env.update(FAKE_SMI="15825, 16303", RAM_FREE_MIB="17500")
        r = go("doctor"); say("doctor", r[0] == 0 and "RTX 5070 Ti, 16303 MiB, driver 581" in r[1], r)
        for m in ("qwen4", "glimmer", "nemochonk"): r = go("get", m); say("get " + m, r[0] == 0 and "is ready" in r[1], r)
        r = go("run", "qwen4", "9001"); say("run", r[0] == 0 and "arg 9001" in r[1] and "Ungarbled" in r[1] and "Léo & cie" in r[1], r)
        r = go("run", "glimmer"); say("run glimmer", "Ortaria-16GB" in r[1] and "conversations" in r[1], r)
        r = go("run", "qwen4", FAKE_CODE="3"); say("the code of the engine", r[0] == 3, r)
        ours = subprocess.run(["winepath", "-w", base + "/ortaria-moteur"], env=env, stdout=subprocess.PIPE).stdout.decode().strip()
        reg = lambda *a: subprocess.run(["wine", "reg", *a], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.decode("utf-8", "replace")
        reg("add", "HKCU\\Environment", "/v", "Path", "/t", "REG_EXPAND_SZ", "/d", "%USERPROFILE%\\a;" + ours + ";C:\\b", "/f")
        where = subprocess.run(["wine", "cmd", "/c", "echo %APPDATA%"], env=env, stdout=subprocess.PIPE).stdout.decode().strip()
        where = subprocess.run(["winepath", "-u", where], env=env, stdout=subprocess.PIPE).stdout.decode().strip() + "/OrtariaCore"; os.makedirs(where); open(where + "/location", "w", encoding="utf-8").write(ours[:-len("\\ortaria-moteur")] + "\n")
        r = go("uninstall", "--yes", "--delete-models"); left = lambda: [os.path.join(d, f) for d, _, l in os.walk(base) for f in l]
        end = time.time() + 20
        while os.path.exists(base) and time.time() < end: time.sleep(.5)
        say("uninstall", r[0] == 0 and not os.path.exists(base), (r, left()))
        say("where it was is forgotten", not os.path.exists(where), where)
        q = reg("query", "HKCU\\Environment", "/v", "Path"); say("PATH", "%USERPROFILE%\\a;C:\\b" in q and "REG_EXPAND_SZ" in q, q)
    finally: subprocess.run(["wineserver", "-k"], env=env)
    return res


def main():
    p = argparse.ArgumentParser(); p.add_argument("--docker"); p.add_argument("--powershell"); p.add_argument("--wine", action="store_true"); a = p.parse_args()
    tmp = tempfile.mkdtemp(prefix="ortariacore-test-")
    try:
        b = Bench(tmp); os.chmod(tmp, 0o755)
        r = powershell(b, a.powershell) if a.powershell else wine(b) if a.wine else linux(b, a.docker)
    finally: shutil.rmtree(tmp, ignore_errors=True)
    for name, ok, out in r: print("ok  " if ok else "FAIL", name, "" if ok else out)
    print("ortariacore: " + ("PASS" if all(x[1] for x in r) else "FAIL")); return 0 if all(x[1] for x in r) else 1


if __name__ == "__main__": sys.exit(main())
