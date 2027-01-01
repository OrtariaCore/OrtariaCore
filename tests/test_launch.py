#!/usr/bin/env python3
"""os/launch.c against the scripts it follows (scripts/serve-*.sh): same arguments and same variables for ds4-server, case after case.

  tests/test_launch.py [--cases N] [--seed N] [--jobs N] [--part I/N]     the launcher compiled for Linux, N random cases a model besides the edges
  tests/test_launch.py --wine [--cases N]                    a part of them again with the launcher compiled by mingw, under wine

No card, no model: a false ds4-server writes what it was given; false nvidia-smi, awk (for /proc/meminfo), nproc and systemd-run stand
before the true ones.  All of it in a folder that is erased.  Only LD_LIBRARY_PATH is not compared: a DLL is found beside the program."""
import argparse, os, random, re, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER = r'''
#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
extern char **environ;
#endif
static int keep(const char *e) {
    static const char *const names[] = {"DS4_", "CUDA_", "GPU_", "PREFILL", "REQUEST", "HIP_", "CARD_ENGINE", "GLIMMER_ROCM", "MODEL=", "CTX="};
    if (!strncmp(e, "DS4_SYS_", 8)) return 0;
    for (size_t i = 0; i < sizeof(names)/sizeof(names[0]); ++i) if (!strncmp(e, names[i], strlen(names[i]))) return 1;
    return 0;
}
int main(int argc, char **argv) {
#ifdef _WIN32
    static char s[131072];
    const char *smi = getenv("FAKE_SMI");
    if (strstr(argv[0], "nvidia-smi")) { if (!smi) return 9; puts(smi); return 0; }
    wchar_t **w = CommandLineToArgvW(GetCommandLineW(), &argc);
    for (int i = 1; i < argc; ++i) { WideCharToMultiByte(CP_UTF8, 0, w[i], -1, s, sizeof s, 0, 0); printf("arg %s\n", s); }
    for (wchar_t *e = GetEnvironmentStringsW(); *e; e += wcslen(e) + 1) { WideCharToMultiByte(CP_UTF8, 0, e, -1, s, sizeof s, 0, 0); if (keep(s)) printf("env %s\n", s); }
#else
    for (int i = 1; i < argc; ++i) printf("arg %s\n", argv[i]);
    for (char **e = environ; *e; ++e) if (keep(*e)) printf("env %s\n", *e);
#endif
#ifdef _WIN32
    if (getenv("FAKE_WAIT")) { fflush(stdout); Sleep(60000); }
#endif
    return getenv("FAKE_CODE") ? atoi(getenv("FAKE_CODE")) : 0;
}
'''
TOOLS = {
    "nvidia-smi": '#!/bin/sh\n[ -n "$FAKE_FREE" ] || exit 9\ncase "$*" in *memory.free,memory.total*) echo "$FAKE_FREE, $FAKE_TOTAL" ;; *) echo "$FAKE_FREE" ;; esac\n',
    "awk": '#!/bin/sh\nfor a; do :; done\ncase "$a" in /proc/meminfo) echo "$FAKE_RAM" ;; *) exec %s "$@" ;; esac\n' % shutil.which("awk"),
    "nproc": '#!/bin/sh\necho "${FAKE_CORES:-8}"\n',
    "systemctl": "#!/bin/sh\nexit 0\n",
    "systemd-run": '#!/bin/bash\nwhile :; do case "$1" in -p) case "$2" in MemoryMax=*G) v="${2#*=}"; export DS4_WIN_RAM_CAP_MIB=$(( ${v%G} * 1024 )) ;; esac; shift 2 ;; -*) shift ;; *) break ;; esac; done\nexec "$@"\n',
}
KNOWN = [100300, 100301, 100302, 110000, 110001, 110002, 120000, 120001]
STRANGE = [100304, 100306, 110003, 110501, 100100, 90010, 130000]
EDGES = [6300, 6428, 6700, 7168, 8700, 9216, 10500, 10856, 10983, 11264, 14000, 14392, 14900, 15300, 15302, 15812, 19300, 20000, 21500, 23000, 23550, 29500, 30700, 30790]
FREES = sorted({e + d for e in EDGES for d in (-1, 0, 1)} | set(range(5000, 33001, 700)) | {7828, 11865, 14961, 15825, 24122, 32108})
OWN = {      # settings that a user may have given
    "nemochonk": {"DS4_M5_POOL_MIB": "5000", "DS4_M5_POOL_MAX_MIB": "9000", "DS4_M5_MTP_SEED": "77", "PREFILL_CHUNK": "512", "DS4_M5_SHADOW_GIB": "1.5", "ALL_OPTIONS": "0", "DS4_M5_LEND": "0",
        "DS4_M5_LEND_KV": "1", "DS4_M5_CONF_MIN": "0.1,0.2,0.3", "DS4_M5_MILESTONES": "2", "REQUEST_MB": "99", "DS4_M5_CPU_EXPERTS": "0", "MEMCAP": "off", "KV_DIR": "/k v", "KV_MB": "12", "SLOTS": "6150",
        "GPU_SAMPLE": "0", "CUDA_DEVICE_MAX_CONNECTIONS": "8", "DS4_M5_GDP_WY_TF32": "1", "DS4_M5_MTP_DRAFT_VOCAB": "1000", "GPU_MAX_HW_QUEUES": "4", "DS4_M5_T1_DEPTH": ""},
    "qwen4": {"LEND": "0", "NGRAMS": "disk", "PLE_CACHE": "300", "DS4_QWEN4_PLE_CACHE_MIB": "200", "CHUNK": "768", "DS4_QWEN4_MTP": "1", "DRAFT": "off", "PROFILE": "/none", "REQUEST_MB": "64",
        "DS4_QWEN4_SPARE_MIB": "700", "MEMCAP": "11G", "DS4_QWEN4_PROFILE": "/p", "GPU_MAX_HW_QUEUES": "4"},
    "glimmer": {"CTX": "131072", "VRAM_MARGIN_MB": "300", "KEEP": "off", "KEEP_MB": "10", "NAME": "autre", "HOST": "0.0.0.0", "PORT": "9000"},
}


def read(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f: return f.read()
    except OSError: return b""


def run(cmd, env):
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, timeout=120)
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


class Bench:
    def __init__(self, tmp, wine):
        self.tmp, self.wine = tmp, wine
        self.tree = os.path.join(tmp, "Léo & modèles")            # an accent, a space, a sign: as in the folder of a user
        os.makedirs(self.tree + "/assets"); shutil.copytree(ROOT + "/scripts", self.tree + "/scripts")
        for f in ("hotlist.txt", "qwen4-experts.bin"): open(f"{self.tree}/assets/{f}", "w").close()
        self.tools = tmp + "/tools"; os.makedirs(self.tools); os.makedirs(tmp + "/home"); os.makedirs(tmp + "/no-group")
        for name, body in TOOLS.items():
            with open(f"{self.tools}/{name}", "w") as f: f.write(body)
            os.chmod(f"{self.tools}/{name}", 0o755)
        with open(tmp + "/server.c", "w") as f: f.write(SERVER)
        for flag in ("avx2", "sse2"):
            with open(f"{tmp}/{flag}", "w") as f: f.write(f"flags : fpu {flag} end\n")
        cc = ["gcc", "-O1", "-std=c99", "-Wall", "-Wextra", "-Werror"]
        subprocess.check_call(cc + ["-o", self.tree + "/ortaria", ROOT + "/os/launch.c"])
        subprocess.check_call(["gcc", "-std=gnu99", "-o", self.tree + "/ds4-server", tmp + "/server.c"])
        if wine:
            win = ["x86_64-w64-mingw32-gcc", "-O1", "-static"]
            subprocess.check_call(win + ["-std=c99", "-pedantic", "-Wall", "-Wextra", "-Werror", "-o", self.tree + "/ortaria.exe", ROOT + "/os/launch.c", "-lshell32"])
            subprocess.check_call(win + ["-std=gnu99", "-o", self.tree + "/ds4-server.exe", tmp + "/server.c", "-lshell32"])
            os.makedirs(tmp + "/tools-windows"); shutil.copy(self.tree + "/ds4-server.exe", tmp + "/tools-windows/nvidia-smi.exe")
            subprocess.run(["wineboot", "-i"], env={**self.base(), "WINEPREFIX": tmp + "/wine", "WINEDEBUG": "-all", "WINEDLLOVERRIDES": "mscoree,mshtml="}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        m = self.models = self.tree + "/models"
        for d in ("nemochonk", "qwen4", "glimmer", "qwen sans brouillon", "deux"): os.makedirs(f"{m}/{d}")
        self.sparse(f"{m}/nemochonk/nano-iq2s-m5r2.gguf", 34760000000); self.sparse(f"{m}/nemochonk/Nano-IQ2_S.gguf", 34760000000)
        self.sparse(f"{m}/nemochonk/NANO-IQ2_XXS.gguf", 28850000000); self.sparse(f"{m}/nemochonk/nano-iq2sx.gguf", 5)
        for n in ("a-IQ2_S.gguf", "b-IQ2_S.gguf"): self.sparse(f"{m}/deux/{n}", 5)
        for d in ("qwen4", "qwen sans brouillon"):
            for i in (1, 2): self.sparse(f"{m}/{d}/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{i}-of-00002.gguf", 9)
        self.sparse(f"{m}/qwen4/dflash2.safetensors", 9)
        self.sparse(f"{m}/qwen4/mmproj-Qwen4-35B-A3B-BF16.gguf", 9); self.sparse(f"{m}/nemochonk/mistral5-nano-vision-q8_0.gguf", 9)
        for d, n in (("sans images", "nano-iq2s-m5r2.gguf"), ("yeux", "encodeur é.gguf")): os.makedirs(f"{m}/{d}"); self.sparse(f"{m}/{d}/{n}", 9)
        for n in ("Muse-Glimmer-1.5-30B-UD-Q4_K_XL", "Muse-Glimmer-1.5-30B-Ortaria-16GB", "Muse-Glimmer-1.5-30B-Ora-2.5bpw", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M", "mmproj-Muse-Glimmer-1.5-30B-INT4"):
            self.sparse(f"{m}/glimmer/{n}.gguf", 9)

    @staticmethod
    def sparse(path, n):
        with open(path, "wb") as f: f.truncate(n)

    def base(self): return {"LC_ALL": "C.UTF-8", "ORTARIA_LANG": "fr", "PATH": self.tools + ":" + os.environ["PATH"], "HOME": self.tmp + "/home", "CGROUP_TOP": self.tmp + "/no-group", "CGROUP_AT": "/"}

    def script(self, c, at):
        env = {**self.base(), **c["own"], "FAKE_RAM": str(c["ram"]), "FAKE_CORES": str(c["cores"]), "CPUINFO": f"{self.tmp}/{'avx2' if c['avx2'] else 'sse2'}"}
        by_hand = c["model"] == "glimmer" and not c["amd"]            # GeForce: one script a size, which the user picks; here the one the rule of the Radeon script gives
        if c["amd"] or by_hand:
            top = f"{self.tmp}/kfd-{at}"; card = f"{top}/drm/renderD128/device"
            os.makedirs(f"{top}/kfd/1/io_links/0"); os.makedirs(card)
            with open(f"{top}/kfd/1/properties", "w") as f: f.write(f"simd_count 96\ngfx_target_version {c['gfx']}\ndrm_render_minor 128\n")
            with open(f"{top}/kfd/1/io_links/0/properties", "w") as f: f.write(f"max_bandwidth {c['bus']}\n")
            with open(f"{card}/mem_info_vram_total", "w") as f: f.write(str(c["total"] << 20))
            with open(f"{card}/mem_info_vram_used", "w") as f: f.write(str((c["total"] - c["free"]) << 20))
            env.update(KFD_TOP=top + "/kfd", DRI_TOP=top + "/drm", DS4_SYS_KFD=top + "/kfd", DS4_SYS_DRM=top + "/drm")
        if not c["amd"]: env.update(FAKE_FREE=str(c["free"]), FAKE_TOTAL=str(c["total"]))
        name = {"nemochonk": "serve-auto.sh", "qwen4": "serve-qwen4-auto.sh"}.get(c["model"])
        if name: cmd = ["bash", f"{self.tree}/scripts/{name}", c["path"], c["port"], c["ctx"]]
        else:
            env["MODELS"] = c["path"]
            if c["port"]: env["PORT"] = c["port"]
            if c["ctx"]: env["CTX"] = c["ctx"]
            cmd = ["bash", self.tree + "/scripts/serve-glimmer-radeon.sh"]
            if by_hand:
                out = run(cmd, {**env, "DRY_RUN": "1"}); size = re.search(r"version for (\d+) GB, context", out[2])
                if size: cmd = ["bash", self.tree + "/scripts/serve-glimmer" + {"24": "", "16": "-16gb", "12": "-12gb"}[size[1]] + ".sh"]
        out = run(cmd, env)
        if c["amd"] or by_hand: shutil.rmtree(f"{self.tmp}/kfd-{at}")
        return out

    def simulate(self, c, **more):
        words = dict(kind="amd" if c["amd"] else "nvidia", free=c["free"], total=c["total"], ram=c["ram"], bus=c["bus"] if c["amd"] else 0, cores=c["cores"], avx2=int(c["avx2"]), windows=0, **({"gfx": c["gfx"]} if c["amd"] else {}))
        words.update(more)
        return " ".join(f"{k}={v}" for k, v in words.items())

    def launcher(self, c, wine=False, print_only=False, **more):
        args = (["--print"] if print_only else []) + [c["model"], c["path"], c["port"], c["ctx"]] + c.get("extra", [])
        env = {**self.base(), **c["own"], "ORTARIA_SIMULATE": self.simulate(c, **more)}
        if not wine: return run([self.tree + "/ortaria"] + args, env)
        args[1 + print_only] = "Z:" + c["path"].replace("/", "\\") if c["path"] else ""
        env.update(WINEPREFIX=self.tmp + "/wine", WINEDEBUG="-all", WINEDLLOVERRIDES="mscoree,mshtml=", LOCALAPPDATA="Z:" + (self.tmp + "/home").replace("/", "\\"))
        env.setdefault("DS4_WIN_VRAM_RESERVE_MIB", "0")
        return run(["wine", self.tree + "/ortaria.exe"] + args, env)


def what(out, bench):
    """The lines of the false server, without what two systems write in their own way; the arguments in their order, the variables sorted."""
    root = "Z:" + bench.tree.replace("/", "\\"); lines = []
    for line in out.replace("\r", "").splitlines():
        if line.startswith("env DS4_WIN_VRAM_RESERVE"): continue
        if root in line: line = line.replace("Z:", "").replace("\\", "/")
        lines.append("arg KEPT" if line == "arg \\.cache\\ds4" else line)      # wine keeps HOME for itself
    # the folder of kept conversations is not at the same place
    for i, line in enumerate(lines): lines[i] = line.replace("Z:" + (bench.tmp + "/home").replace("/", "\\") + "\\ds4", "KEPT").replace(bench.tmp + "/home/.cache/ds4", "KEPT")
    return [l for l in lines if l.startswith("arg ")] + sorted(l for l in lines if l.startswith("env "))


def cases(bench, n, rng):
    paths = {"nemochonk": [bench.models + "/nemochonk", bench.models + "/nemochonk/nano-iq2s-m5r2.gguf", bench.models + "/nemochonk/NANO-IQ2_XXS.gguf", bench.models + "/sans images/nano-iq2s-m5r2.gguf"], "qwen4": [bench.models + "/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
             bench.models + "/qwen sans brouillon/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"], "glimmer": [bench.models + "/glimmer"]}
    def one(model, amd, free, path, **kw):
        size = next((t for t in (8176, 10224, 12272, 16303, 20464, 24560, 32607) if t >= free), 33100)
        c = dict(model=model, amd=amd, free=free, total=size, path=path, port="8080" if model != "glimmer" else "", ctx="", ram=33000, cores=8, avx2=True, bus=32000, gfx=110000, own={})
        c.update(kw); return c
    for model in paths:                                               # every edge, with the plain settings
        for amd in (False, True):
            for free in FREES:
                for path in paths[model]: yield one(model, amd, free, path)
    for free in FREES:                                                # Qwen4: the edges of the RAM for that card
        need = 4096 + max(0, 15300 - free) if free >= 14000 else 8192 + max(0, 11264 - free) if free >= 10500 else 9608 + max(0, 7168 - free)
        if free < 6300: continue
        for edge in {need + 880, need + 1520, need + 12524, need + 13164, 14848, 25836, 20000}:
            for d in (-1, 0): yield one("qwen4", False, free, paths["qwen4"][0], ram=edge + d, own={"DS4_QWEN4_MTP": "1"} if d else {})
    for model in paths:                                               # anything
        for _ in range(n):
            free = rng.choice(FREES) if rng.random() < .7 else rng.randrange(5000, 33000)
            keys = [k for k in OWN[model] if rng.random() < .12]
            c = one(model, rng.random() < .5, free, rng.choice(paths[model]), ram=rng.randrange(8000, 40000), cores=rng.choice([1, 2, 3, 4, 6, 8, 16]), avx2=rng.random() < .8,
                    bus=rng.choice([0, 0, 4000, 8000, 16000, 19999, 20000, 32000]), gfx=rng.choice(KNOWN), own={k: OWN[model][k] for k in keys} | ({"VISION": rng.choice(["off", "", bench.models + "/yeux/encodeur é.gguf", "/none.gguf"])} if model != "glimmer" and rng.random() < .3 else {}),
                    ctx=rng.choice(["", "", "8192", "32768", "65536", "131072", "262144"]))
            if model == "nemochonk" and "MEMCAP" not in keys and rng.random() < .3: c["own"]["MEMCAP"] = rng.choice(["24G", "28G", "16G"])
            if c["amd"] and rng.random() < .1: c["gfx"] = rng.choice(STRANGE)
            if model == "glimmer" and rng.random() < .3: c["total"] = max(c["total"], 24560)
            yield c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--wine", action="store_true"); ap.add_argument("--cases", type=int, default=500); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--part", default="0/1", help="I/N: one case in N, from the I-th; the checks without a script are in every part")
    a = ap.parse_args(); tmp = tempfile.mkdtemp(prefix="ortaria-launch-"); bad = []; rng = random.Random(a.seed)
    try:
        b = Bench(tmp, a.wine); every = list(cases(b, a.cases, rng))
        if a.wine: every = rng.sample(every, min(len(every), a.cases))
        part, parts = map(int, a.part.split("/")); every = every[part::parts]

        def check(job):
            at, c = job; s, l = b.script(c, at), b.launcher(c, wine=a.wine)
            if (s[0] == 0) != (l[0] == 0): return c, f"script {s[0]}: {s[2][-200:]}\n  launcher {l[0]}: {l[2][-200:]}", False
            x, y = what(s[1], b), what(l[1], b)
            if c["model"] == "glimmer" and not c["amd"]: x, y = ([i for i in z if not i.startswith(("env MODEL=", "env CTX="))] for z in (x, y))      # of the scripts for themselves
            return c, "" if s[0] or (x and x == y) else "\n  ".join(["different:"] + [f"script   {i}" for i in x if i not in y] + [f"launcher {i}" for i in y if i not in x] + (["order"] if sorted(x) == sorted(y) else [])), s[0] == 0
        with ThreadPoolExecutor(2 if a.wine else a.jobs) as pool: results = list(pool.map(check, enumerate(every)))
        bad += [f"{c}\n  {r}" for c, r, _ in results if r]
        served = {m: sum(ok for c, _, ok in results if c["model"] == m) for m in OWN}; total = {m: sum(c["model"] == m for c in every) for m in OWN}
        print("against the scripts: " + ", ".join(f"{m} {total[m]} cases ({served[m]} started, {total[m] - served[m]} refused by both)" for m in OWN) + f": {len(bad)} differ")

        # What Windows adds, and what has no script to be compared with.  `more` goes over the PC that is simulated.
        count = 0
        def say(name, ok, seen=""):
            nonlocal count; count += 1
            if not ok: bad.append(f"{name}: {seen}")
        plain = dict(amd=False, free=15400, total=16303, port="8080", ctx="", ram=26000, cores=8, avx2=True, bus=0, gfx=0, own={})
        def go(own=None, more=None, **kw): c = {**plain, **kw, "own": own or {}}; return b.launcher(c, wine=a.wine, **({"windows": 1} | (more or {})))
        def drop(out, *names): return [l for l in what(out, b) if not any(l.startswith(f"env {n}=") for n in names)]
        nemo, qwen, glim = (dict(model="nemochonk", path=b.models + "/nemochonk"), dict(model="qwen4", path=b.models + "/qwen4"), dict(model="glimmer", path=b.models + "/glimmer"))
        for m in (nemo, qwen):                                        # a reserve of R with F + R free: the choices for F
            for free in ((7168, 11264, 14488, 15299, 15300, 15825, 24122, 32108) if not a.wine else (14488,)):
                x = go({"DS4_WIN_VRAM_RESERVE_MIB": "512"}, free=free + 512, total=33100, **m); y = go({"VRAM_FREE_MIB": str(free)}, total=33100, **m)
                say(f"reserve {m['model']} {free}", x[0] == 0 and drop(x[1], "DS4_QWEN4_SPARE_MIB") == drop(y[1], "DS4_QWEN4_SPARE_MIB"), x)
                if m is qwen: say(f"spare {free}", f"env DS4_QWEN4_SPARE_MIB={512 + (204 if free >= 15300 else 384)}" in what(x[1], b), x[1]); say(f"no spare {free}", "SPARE" not in y[1], y[1])
        if not a.wine:
            r = go(**nemo); say("512 by default", "env DS4_M5_POOL_MIB=9288" in r[1], r); say("weights of 16 GB", "nano-iq2s-m5r2.gguf" in r[1], r); say("cap of the RAM", "env DS4_WIN_RAM_CAP_MIB=24576" in r[1], r)
            r = go(free=12000, total=12282, **nemo); say("weights of 12 GB", "NANO-IQ2_XXS.gguf" in r[1], r)
        r = go({"DS4_WIN_VRAM_RESERVE_MIB": "512"}, **glim); say("glimmer 16 GB under a screen", "-16GB.gguf" in r[1] and re.search(r"arg -c\s+arg auto\s+arg --vram-margin-mb\s+arg 512", r[1]), r)
        r = go({"DS4_WIN_VRAM_RESERVE_MIB": "100"}, **glim); say("glimmer, nearly the whole card", re.search(r"arg -c\s+arg auto\s+arg --vram-margin-mb\s+arg 256", r[1]), r)
        r = go({"DS4_WIN_VRAM_RESERVE_MIB": "0"}, **glim); say("glimmer, the whole card: the server may shorten a context that nobody asked for", re.search(r"arg -c\s+arg auto:262144\s+arg --vram-margin-mb\s+arg 256", r[1]) and "contexte 262144." in r[2], r)
        r = go({"DS4_WIN_VRAM_RESERVE_MIB": "0", "CTX": "65536"}, **glim); say("glimmer, a context asked for", re.search(r"arg -c\s+arg 65536", r[1]) and "margin" not in r[1], r)
        r = go({"DS4_WIN_VRAM_RESERVE_MIB": "0"}, ctx="131072", **glim); say("glimmer, a context asked for on the command line", re.search(r"arg -c\s+arg 131072", r[1]) and "margin" not in r[1], r)
        r = go({"DS4_WIN_VRAM_RESERVE_MIB": "0"}, free=14392 + 100, **glim); say("glimmer 16 GB without its margin: the version under it", "2.5bpw" in r[1], r)
        r = go({"DS4_WIN_VRAM_RESERVE_MIB": "512"}, free=13000, **glim); say("glimmer, card half taken", "2.5bpw" in r[1], r)
        r = go({"DS4_WIN_VRAM_RESERVE_MIB": "512"}, free=9000, **glim); say("glimmer refused", r[0] == 1 and "RESERVE" in r[2], r)
        r = go({"GLIMMER_SIZE": "12"}, **glim); say("glimmer, size given", "2.5bpw" in r[1], r)
        for m in ("nemochonk", "qwen4", "glimmer"): r = go(model=m, path=""); say(f"{m} from the folder models", r[0] == 0 and "arg -m" in r[1], r)
        r = go(model="nemochonk", path=b.models + "/deux"); say("two of a kind", r[0] == 1 and "a-IQ2_S" in r[2], r)
        r = go(model="qwen4", path=b.models + "/deux"); say("no such model", r[0] == 1 and "Pas de fichier" in r[2], r)
        r = go({"FAKE_CODE": "7"}, **nemo); say("code of the server", r[0] == 7, r)
        hard = ["--", "a b", "", 'x"y', "c:\\dir é\\", 'q\\"', "\\\\\\", "日本", "%PATH%", "a&b|c"]
        r = go(extra=hard, port="8080", ctx="32768", **nemo); say("arguments passed on", [l[4:] for l in r[1].replace("\r", "").splitlines() if l.startswith("arg")][-9:] == hard[1:], r[1])
        eyes = lambda r: re.findall(r"arg --vision\s+arg (\S.*)", r[1].replace("\r", ""))
        for m, name in ((nemo, "mistral5-nano-vision-q8_0.gguf"), (qwen, "mmproj-Qwen4-35B-A3B-BF16.gguf")):
            r = go(**m); say(f"images {m['model']}", len(eyes(r)) == 1 and eyes(r)[0].endswith(name), r)
            r = go({"VISION": "off"}, **m); say(f"images off {m['model']}", r[0] == 0 and not eyes(r), r)
            r = go({"VISION": "/none.gguf"}, **m); say(f"images refused {m['model']}", r[0] == 1 and "/none.gguf" in r[2], r)
        r = go(own={"BIN": "/none"}, **nemo); say("no server", r[0] == 1 and "introuvable" in r[2], r)
        r = b.launcher({**plain, **nemo}, wine=a.wine, print_only=True, windows=1); say("--print", r[0] == 0 and "env DS4_M5_POOL_MIB=" in r[1] and "arg --mtp" in r[1], r)
        env = {**b.base(), "FAKE_FREE": "15825", "FAKE_TOTAL": "16303", "DS4_WIN_VRAM_RESERVE_MIB": "0"}      # the card asked through nvidia-smi
        if a.wine:
            env.update(WINEPREFIX=tmp + "/wine", WINEDEBUG="-all", WINEDLLOVERRIDES="mscoree,mshtml=", FAKE_SMI="15825, 16303", WINEPATH="Z:" + (tmp + "/tools-windows").replace("/", "\\"))
            r = run(["wine", b.tree + "/ortaria.exe", "nemochonk"], env)
        else: r = run([b.tree + "/ortaria", "nemochonk"], env)
        say("nvidia-smi", "env DS4_M5_POOL_MIB=9300" in r[1] and "15825" in r[2], r)
        env.pop("FAKE_FREE"); env.pop("FAKE_SMI", None); env["CARD"] = "nvidia"
        r = run(["wine", b.tree + "/ortaria.exe", "nemochonk"] if a.wine else [b.tree + "/ortaria", "nemochonk"], env); say("no nvidia-smi", r[0] == 1 and "nvidia-smi" in r[2], r)
        env.pop("CARD"); r = run(["wine", b.tree + "/ortaria.exe", "nemochonk"] if a.wine else [b.tree + "/ortaria", "nemochonk"], env); say("no card", r[0] == 1 and "Radeon" in r[2], r)
        env["ORTARIA_SIMULATE"] = "free=15825 total=16303 ram=26000"                                          # the menu: the second model
        r = subprocess.run((["wine", b.tree + "/ortaria.exe"] if a.wine else [b.tree + "/ortaria"]), env=env, input=b"2", stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        if not a.wine: say("menu", b"NemoChonk" in r.stdout and b"nano-iq2s-m5r2" in r.stdout, r)               # _getch reads a console, not a pipe
        if a.wine:                                                    # the launcher is killed: its server must not stay
            p = subprocess.Popen(["wine", b.tree + "/ortaria.exe", "nemochonk"], env={**env, "FAKE_WAIT": "1"}, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            line = p.stdout.readline(); mine = lambda: [q for q in os.listdir("/proc") if q.isdigit() and b"ds4-server.exe" in read(q) and b"ortaria-launch-" in read(q)]
            had = mine(); p.kill(); p.wait(); end = time.time() + 15
            while mine() and time.time() < end: time.sleep(.2)
            say("the server ends with its launcher", line and had and not mine(), (line, had, mine()))
        print(f"beside the scripts: {count} checks")
    finally:
        if a.wine: subprocess.run(["wineserver", "-k"], env={**os.environ, "WINEPREFIX": tmp + "/wine"})
        shutil.rmtree(tmp, ignore_errors=True)
    for x in bad[:12]: print("FAIL", x)
    print("launcher: " + ("FAIL" if bad else "PASS")); return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())
