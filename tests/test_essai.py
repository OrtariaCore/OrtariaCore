#!/usr/bin/env python3
"""The trial of a Windows PC (os/windows/essai.c) under Wine, with stand-ins for the card: the steps that follow each other, what is not done
twice, the limits of time, a wrong answer that stops everything, a server that dies, the figures of the summary.
  python3 tests/test_essai.py [--keep DIR]        needs x86_64-w64-mingw32-gcc and wine; about a minute"""
import argparse, concurrent.futures, os, pathlib, shutil, subprocess, sys, tempfile
top = pathlib.Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser(); p.add_argument("--keep"); a = p.parse_args()
work = pathlib.Path(a.keep or tempfile.mkdtemp(prefix="ds4-essai-")); work.mkdir(parents=True, exist_ok=True)
env = os.environ | {"WINEDEBUG": "-all", "WINEPREFIX": os.environ.get("WINEPREFIX", str(work / "wine")), "WINEDLLOVERRIDES": "mscoree,mshtml="}
cc = next(c for c in ("x86_64-w64-mingw32-gcc-posix", "x86_64-w64-mingw32-gcc") if shutil.which(c))
FAKE = r'''
#include <winsock2.h>
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* every program of the trial at once, by its own name; FAUX=... what goes wrong */
static int port_of(char **v, int n) { return n > 3 ? atoi(v[3]) : 0; }
int main(int n, char **v) {
    char me[MAX_PATH]; GetModuleFileNameA(NULL, me, sizeof(me)); const char *b = strrchr(me, '\\') + 1, *f = getenv("FAUX"); if (!f) f = "";
    setvbuf(stdout, NULL, _IONBF, 0);
    if (strstr(b, "nvidia-smi")) { if (n > 2 && strstr(v[1], "memory.used")) for (int i = 0;; ++i) { printf("%d\n", 1000 + i); Sleep(1000); } printf("a card\n"); return 0; }
    if (strstr(b, "test_os")) { printf("all good\n"); if (strstr(f, "slow")) Sleep(600000); return strstr(f, "crash") ? *(volatile int *)8 : 0; }
    if (strstr(b, "test_win_card")) { printf("MESURE bus : 1 Go/s\nall good\n"); return strstr(f, "nocard") ? 3 : 0; }
    if (strstr(b, "test_m5_half")) { printf(strstr(f, "bits") ? "IQ2_S type 22  gap 3.0e-01, before FAILED\n1 FAILED\n" : strstr(f, "gap") ? "IQ2_S type 22  gap 3.0e-03, before FAILED\n1 FAILED\n" : "all good\n"); return *f != 0; }
    if (strstr(b, "test_qwen4_run")) { if (n > 5 && strcmp(v[5], "-")) { FILE *o = fopen(v[5], "w"); fputs("1:-0.1\n", o); fclose(o); } printf("text 1 T=0 presence 0.0: 200 tokens, 200 with the draft, the same up to 200, 41.2 and 121.4 tok/s ok\n%s NGRAMS\n", getenv("NGRAMS")); return 0; }
    if (strstr(b, "compare_probs") || strstr(b, "test_qwen4_draft")) { printf("all good\n"); return 0; }
    /* ortaria: a server */
    WSADATA w; WSAStartup(MAKEWORD(2, 2), &w); SOCKET l = socket(AF_INET, SOCK_STREAM, 0); struct sockaddr_in at = {0}; at.sin_family = AF_INET; at.sin_port = htons((u_short)port_of(v, n)); at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    printf("server %s from %s\n", v[1], v[2]); if (strstr(f, "dead")) { printf("no memory\n"); return 1; }
    Sleep(300); if (bind(l, (struct sockaddr *)&at, sizeof(at)) || listen(l, 4)) return 9;
    char name[64]; sprintf(name, "Local\\ds4-stop-%lu", GetCurrentProcessId()); HANDLE stop = CreateEventA(NULL, TRUE, FALSE, name);
    const int glimmer = !strcmp(v[1], "glimmer"); u_long yes = 1; ioctlsocket(l, FIONBIO, &yes);
    for (int served = 0;;) {
        if (WaitForSingleObject(stop, 5) == WAIT_OBJECT_0) { printf("stopped cleanly\n"); return 0; }
        SOCKET c = accept(l, NULL, NULL); if (c == INVALID_SOCKET) continue;
        yes = 0; ioctlsocket(c, FIONBIO, &yes);
        static char q[1 << 20]; int have = 0, x; char *body = NULL; long want = -1;
        while ((x = recv(c, q + have, sizeof(q) - 1 - have, 0)) > 0) { have += x; q[have] = 0; if (!body && (body = strstr(q, "\r\n\r\n"))) { body += 4; want = atol(strstr(q, "Content-Length: ") + 16); } if (body && q + have - body >= want) break; }
        if (!body) { closesocket(c); continue; }                       /* only looking whether we listen */
        if (strstr(f, "dies") && ++served == 2) return 7;
        const char *say = strstr(body, "17 fois 23") ? strstr(f, "wrong") ? "1391" : "17 \\u00d7 23 = 391." : strstr(body, "ustralie") ? strstr(f, "wrong") ? "Sydney" : "Canberra." : "rouge Lisbon 48213";
        char r[2048], h[256]; Sleep(20);
        sprintf(r, "{\"choices\":[{\"message\":{\"content\":\"%s\"}}],\"usage\":{\"prompt_tokens\":7000,\"completion_tokens\":400},\"timings\":{\"prompt_ms\":2000,\"predicted_per_second\":111.0}}", say);
        sprintf(h, "HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n", (int)strlen(r));
        send(c, h, (int)strlen(h), 0); send(c, r, (int)strlen(r), 0); closesocket(c);
        if (!glimmer) printf("1228 21:10:52 ds4-server: chat ctx=0..5000:5000 prompt done 2.000s\n1228 21:10:52 ds4-server: chat ctx=0..21:21 gen=400 finish=length 4.000s\n");
    }
}
'''
(work / "fake.c").write_text(FAKE)
def run(*c, **k): return subprocess.run([str(x) for x in c], **k)
run(cc, "-O1", "-w", "-static", "-o", work / "fake.exe", work / "fake.c", "-lws2_32", check=True)
run(cc, "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-D__USE_MINGW_ANSI_STDIO=1", "-static", "-o", work / "essai.exe", top / "os/windows/essai.c", "-lws2_32", "-lshell32", check=True)
WEIGHTS = {"Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf": 15537914144, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf": 11520258240, "dflash2.safetensors": 790326352,
    "nano-iq2s-m5r2.gguf": 34755855616, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf": 1883987232, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf": 1664293760, "Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf": 14783441184}
QUESTIONS = ["calcul", "juste1", "json", "image", "cherche"] + [f"texte{i}" for i in range(1, 9)] + [f"code{i}" for i in range(1, 5)] + [f"lire{k}K-{i}" for k in (7, 15, 30) for i in (1, 2)]
def place(name, weights=WEIGHTS):
    d = work / name; shutil.rmtree(d, ignore_errors=True); here = d / "dossier é"; (here / "essai").mkdir(parents=True); (here / "ref").mkdir(); (d / "poids à moi").mkdir()
    shutil.copy(work / "essai.exe", here)
    for e in ("ortaria", "nvidia-smi", "essai/test_os", "essai/test_win_card", "essai/test_m5_half", "essai/test_qwen4_run", "essai/test_qwen4_draft", "essai/compare_probs"): os.link(work / "fake.exe", here / f"{e}.exe")
    for w, n in weights.items():
        with open(d / "poids à moi" / w, "wb") as f: f.truncate(n)                  # holes: no room taken
    for m in ("qwen4", "nemochonk", "glimmer"):
        q = here / "requetes" / m; q.mkdir(parents=True)
        names = QUESTIONS if m != "nemochonk" else QUESTIONS[:5] + [f"{x}-{t}" for x in QUESTIONS[5:17] for t in (1, 95)] + ["lire7K", "lire15K", "lire30K"]
        for n in names: (q / f"{n}.json").write_text('{"content": "%s"}' % {"calcul": "17 fois 23", "juste1": "capitale de l'Australie"}.get(n, n))
    (here / "VERSION").write_text("essai\n")
    return d
def trial(d, *more, faux="", limit=240):
    r = run("wine", d / "dossier é/essai.exe", "--poids", "Z:" + str(d / "poids à moi").replace("/", "\\"), "--sortie", "Z:" + str(d / "sortie é").replace("/", "\\"), *more,
            env=env | {"FAUX": faux}, stdout=open(d / "dit.txt", "ab"), stderr=subprocess.STDOUT, timeout=limit, cwd=d / "dossier é")
    return r.returncode, (d / "sortie é/journal.txt").read_text(encoding="utf-8"), (d / "sortie é/BILAN.txt").read_text(encoding="utf-8-sig") if (d / "sortie é/BILAN.txt").exists() else ""
bad = []
def check(what, ok, more=""):
    print(("ok     " if ok else "FAILED ") + what + ("" if ok else f"\n{more}"), flush=True)
    if not ok: bad.append(what)
def everything():
    d = place("tout"); c, j, b = trial(d)
    check("a whole trial goes well", c == 0 and "ÉCHEC" not in j and "PAS FAIT" not in j, j[-3000:])
    check("speeds: the log of the server, or the answer of Glimmer", all(x in b for x in ("Qwen4, texte : 200 (200 à 200, 8)", "NemoChonk IQ2_S, texte, top_p 0,95 : 200 (200 à 200, 8)", "NemoChonk IQ2_S, lecture : 2500", "Glimmer 16 Go, texte : 111 (111 à 111, 8)", "Glimmer 16 Go, lecture : 3500")), b)
    check("answers judged, figures of Windows, memory followed", b.count(": juste") == 9 and "MESURE bus" in b and "carte 1" in b, b)
    log = (d / "sortie é/nemochonk-1.log").read_text(encoding="utf-8", errors="replace")
    check("the server is stopped cleanly", "stopped cleanly" in log and "coupé de force" not in log, log[-800:])
    c, k, b = trial(d); k = k[len(j):]
    check("the second time nothing is done again", c == 0 and k.count("commence") == 1 and k.count("déjà fait") >= 14, k)
    c, k2, b = trial(d, "--refaire", "glimmer-1", "--modeles", "glimmer"); k2 = k2[len(j) + len(k):]
    check("one step again when asked, its old log kept", c == 0 and "glimmer-1 : commence" in k2 and k2.count("commence") == 2 and (d / "sortie é/glimmer-1.log.1").exists(), k2)
def odd():
    few = {k: v for k, v in WEIGHTS.items() if "nano" not in k}
    d = place("faux", few); c, j, b = trial(d, faux="wrong", limit=120)
    check("a wrong answer stops everything, with 2", c == 2 and "CALCUL FAUX" in j and "CALCUL FAUX" in b and "glimmer-juste" not in j, j)
    c, j, b = trial(d, limit=120); check("what was wrong is not asked again by itself: the key is the same, the answer is judged again", c == 2, j[-1500:])
    c, j, b = trial(d, "--refaire", "qwen4-juste", "--essentiel", limit=120); check("missing weights leave a model out, the rest goes on", c == 0 and "NemoChonk : PAS FAIT" in j and "glimmer-1 : fini" in j, j[-2500:])
def kernels():
    d = place("noyaux", {}); c, j, b = trial(d, faux="bits"); check("kernels far off stop everything", c == 2, j)
    d = place("ecart", {}); c, j, b = trial(d, faux="gap"); check("kernels a little over their limit are only said", c == 1 and "À REGARDER, noyaux" in j and "== à regarder" in b, j)
    d = place("absente", {}); c, j, b = trial(d, faux="nocard"); check("no card: it stops there", c == 1 and "noyaux" not in j, j)
    d = place("tombe", {}); c, j, b = trial(d, faux="crash"); check("a program that falls is a failure, the next ones go on", c == 1 and "systeme : ÉCHEC" in j and "carte : fini" in j, j)
def time_():
    d = place("long", {}); c, j, b = trial(d, "--duree", "20", faux="slow", limit=90); check("a program too long is cut, the rest waits for the next time", c == 3 and "systeme : TROP LONG" in j and "carte : PAS FAIT, plus de temps" in j, j)
def servers():
    g = {k: v for k, v in WEIGHTS.items() if "Glimmer" in k}
    d = place("meurt", g); c, j, b = trial(d, "--essentiel", faux="dies"); check("a server that dies in an answer is a failure, not a wrong result", c == 1 and "glimmer-juste : ÉCHEC" in j and "FAUX" not in j, j)
    d = place("mort", g); c, j, b = trial(d, "--essentiel", faux="dead"); check("a server that never listens: its last words are in the journal", c == 1 and "avant d'écouter" in j, j)
run("wineboot", "-i", env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
with concurrent.futures.ThreadPoolExecutor(1) as one:                                    # the ports are fixed: servers one after the other
    parts = [one.submit(f) for f in (everything, odd, servers)]
    with concurrent.futures.ThreadPoolExecutor(2) as two: list(two.map(lambda f: f(), (kernels, time_)))
    for x in parts: x.result()
if not a.keep: run("wineserver", "-k", env=env); shutil.rmtree(work, ignore_errors=True)
print("%d FAILED" % len(bad) if bad else "all good"); sys.exit(bool(bad))
