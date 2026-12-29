#!/usr/bin/env python3
# The script of the trial on a RX 7900 (tests/essai7900/essai.sh), run whole without a card: the programs and the launchers are small
# stand-ins that say what a card could say, right or wrong; the weights are empty files of the right size.  What is checked: the order,
# what is taken for a wrong result, what is only to be looked at, what is measured again, and a server that answers badly or does not stop.
#   python3 -I tests/test_essai7900.py [essai.sh]
import os, re, shutil, stat, subprocess, sys, tempfile
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
script = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else here + "/essai7900/essai.sh"
bad = 0
def check(good, what):
    global bad; bad += not good; print("%s %s" % ("ok  " if good else "FAIL", what), flush=True)

SONDE = r'''#!/bin/bash
case "$1" in
card) echo "CARD ${CARTE_NOM:-Radeon RX 7900 XTX}, gfx1100, 96 compute units, 24560 MiB, $((24000 - RANDOM % 100)) MiB left, HIP 70200000" ;;
memory) echo "READ_GBS 900" ;;
ballast) sleep "${BALLAST_LENT:-0}"; echo "LEFT 11264"; date +%s%N > "$JOURNAUX/ballast"; exec sleep 300 ;;
*) echo "$1 0 ok" ;;
esac
'''
HALF = r'''#!/bin/bash
echo "${HALF_DIT:-dense  type 30  4096 x 4096,   64 columns: gap 1.0e-04, before 1.000 ms, halves 0.500 ms (x2.00) ok}"
case "$HALF_DIT" in *FAILED*) echo "1 FAILED"; exit 1 ;; esac; echo "all good"
'''
PASS = '#!/bin/bash\necho "${PASS_DIT:-PASS}"; case "$PASS_DIT" in FAIL*) exit 1 ;; esac\n'
RUN = r'''#!/bin/bash
[ "$5" = - ] || echo x > "$5"
[ "$2" != 32768 ] || { date +%s%N >> "$JOURNAUX/run"; sleep 1.5; echo "packed: experts: 60 % on the card"; }
w=100; [ -z "$DS4_QWEN4_GRAPHS" ] || w=110; shift 6; n=0
for t in "$@"; do n=$((n + 1)); [ -z "$PREFILL_ONLY" ] || continue
  for h in 0 1; do if [ $w = 110 ] && [ $n = 2 ]; then echo "text $n T=$h presence 0.0: 200 tokens, 200 with the draft, the same up to 12, 40.0 and 400.0 tok/s DIFFERENT"; else echo "text $n T=$h presence 0.0: 200 tokens, 200 with the draft, the same up to 200, 40.0 and $w.0 tok/s ok"; fi; done; done
exit 0
'''
SAYS = '#!/bin/bash\necho "a check 0 ok"\n'
SERVER = r'''#!/usr/bin/env python3
import http.server, json, os, signal, sys
port = int(os.environ.get("PORT") or sys.argv[2]); how = os.environ.get("SERVEUR", ""); asked = 0
if how == "sourd": signal.signal(signal.SIGTERM, signal.SIG_IGN)
else: signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def do_POST(self):
        global asked; asked += 1; q = self.rfile.read(int(self.headers["Content-Length"])).decode(); code = 200
        text = "391" if "17 fois 23" in q else "Canberra" if "Australie" in q else "rouge Lisbon 48213"
        if how == "faux": text = "1391" if "17 fois 23" in q else "Sydney"; code = 200 if asked < 3 else 500
        if how == "erreur": code = 500
        b = json.dumps({"choices": [{"message": {"content": text}}], "timings": {"predicted_per_second": 50.0, "prompt_ms": 10.0}, "usage": {"prompt_tokens": 9, "cached_tokens": 0}}, separators=(",", ":")).encode()
        self.send_response(code); self.send_header("Content-Length", str(len(b))); self.send_header("Connection", "close"); self.end_headers(); self.wfile.write(b); self.close_connection = True
http.server.HTTPServer.allow_reuse_address = True
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''
WEIGHTS = {"Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf": 15537914144, "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf": 11520258240, "dflash2.safetensors": 790326352,
           "nano-iq2s-m5r2.gguf": 34755855616, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf": 1883987232, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf": 1664293760, "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf": 15686273120}
READS = "disque nemo-disque glimmer-disque-24"
QUESTIONS = {"calcul": "Combien font 17 fois 23 ?", "juste1": "Quelle est la capitale de l'Australie ?"}

def put(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True); open(path, "w").write(text); os.chmod(path, mode)

with tempfile.TemporaryDirectory(prefix="essai") as top:
    kit, poids, logs = top + "/kit", top + "/poids", top + "/journaux"; os.makedirs(logs); os.makedirs(poids); os.makedirs(top + "/vide")
    shutil.copytree(root + "/scripts", kit + "/scripts"); shutil.copy(script, kit + "/essai.sh"); put(kit + "/COMMIT", "abc\n")
    for s in ("serve-qwen4-auto.sh", "serve-auto.sh", "serve-glimmer-radeon.sh"):                       # bash runs them: they give way to the stand-in
        put(kit + "/scripts/" + s, 'exec python3 -I "$(dirname "$0")/../serveur.py" "$@"\n')
    put(kit + "/serveur.py", SERVER)
    for n, text in {"sonde": SONDE, "sonde-lds": SONDE, "sonde-points": SONDE, "sonde-nemo": SAYS, "test_m5_iq": SAYS, "test_m5_half": HALF, "test_qwen4_draft": SAYS, "test_qwen4_run": RUN, "compare": SAYS,
                    "glimmer-amd-check": SAYS, "glimmer-amd-pass": PASS, "ds4-server": '#!/bin/bash\nPORT=18480 exec python3 -I "$(dirname "$0")/../serveur.py"\n'}.items(): put(kit + "/bin/" + n, text, 0o755)
    for v in ("24", "12"): put("%s/ref/glimmer/%s/model.gguf" % (kit, v), "x")
    for n in ("texte1", "texte2", "code1", "code2", "doc7K", "doc15K", "doc30K"): put("%s/textes/%s.txt" % (kit, n), "x")
    T = ["texte%d" % i for i in range(1, 9)] + ["code%d" % i for i in range(1, 9)]
    for d, names in {"qwen4": [], "nemochonk": [t + e for t in T for e in ("-1", "-95")] + ["lire7K", "lire15K", "lire30K", "cherche"],
                     "glimmer": T + ["lire%s-%d" % (k, i) for k in ("7K", "15K", "30K") for i in (1, 2)] + ["json", "image", "cherche"]}.items():
        for q in names + list(QUESTIONS): put("%s/requetes/%s/%s.json" % (kit, d, q), '{"q":"%s"}' % QUESTIONS.get(q, q))
    for n, size in WEIGHTS.items():
        with open(poids + "/" + n, "w") as f: f.truncate(size)
    put(top + "/kfd/1/properties", "gfx_target_version 110000\ndrm_render_minor 128\n"); put(top + "/dri/renderD128/device/mem_info_vram_total", str(24560 << 20)); put(top + "/dri/renderD128/device/mem_info_vram_used", str(21000 << 20))
    put(top + "/groupe/memory.max", str(4 << 30)); put(top + "/groupe/memory.current", "0"); put(top + "/groupe/memory.stat", "active_file 0\n")

    def run(out, limit=300, poids_=poids, again=False, **env):
        S = top + "/" + out
        if not again:
            os.makedirs(S)
            for n in READS.split(): put("%s/%s.rc" % (S, n), "0\n")
        e = {k: v for k, v in os.environ.items() if not k.startswith(("DS4_", "HIP_", "ROCR_", "VRAM_", "CARD"))}
        e.update(KFD_TOP=top + "/kfd", DRI_TOP=top + "/dri", CGROUP_TOP=top + "/groupe", CGROUP_AT="", JOURNAUX=logs, ESSAI_DEJA=READS, **env)
        try: r = subprocess.run(["bash", kit + "/essai.sh", poids_, S], capture_output=True, text=True, env=e, timeout=limit, start_new_session=True); return r.returncode, r.stdout + r.stderr
        except subprocess.TimeoutExpired as x:
            subprocess.run(["pkill", "-9", "-f", kit]); return -1, (x.stdout or b"").decode()
    began = lambda text: re.findall(r"^\S+ (\S+) : commence", text, re.M)
    read = lambda name: open(top + "/" + name).read() if os.path.exists(top + "/" + name) else ""
    none = top + "/vide"

    # ---- the whole trial ----
    rc, text = run("tout", BALLAST_LENT="8", VERSIONS="24"); steps = began(text); report = read("tout/BILAN.txt")
    check(rc == 0 and steps, "the whole trial ends with 0 (%d, %d steps)" % (rc, len(steps)))
    speeds = [i for i, s in enumerate(steps) if re.match(r"blocs|nemo-blocs|glimmer-blocs|texte-|documents|nemo-1$|qwen4-serveur|.*regle|graphes", s)]
    right = [i for i, s in enumerate(steps) if s in ("tuiles", "poids", "experts", "formats", "lots", "attention", "lecture-bits", "nemo-experts", "glimmer-noyaux", "passe-24", "logits", "logits-compare", "brouillon", "nemo-juste", "glimmer-24-juste")]
    check(len(right) == 15 and speeds and max(right) < min(speeds), "card, memory, then every correctness check of the three models, then the speeds")
    main = [i for i, s in enumerate(steps) if s in ("texte-1", "nemo-1", "glimmer-24-regle-1")]; more = [i for i, s in enumerate(steps) if s in ("nemo-2", "graphes-1", "glimmer-24-graphe-1", "petite")]
    check(len(main) == 3 and len(more) == 4 and max(main) < min(more), "the three models before the comparisons")
    line = [l for l in report.splitlines() if l.startswith("hipGraph")]
    check(line and "PAS GARDÉ" in line[0] and "différents" in line[0], "hipGraph is not kept when a text differs: %s" % line)
    check("graphes-1  texte 40 sans brouillon, 110 avec" in report, "the speed of a text that differs is in no median")
    check(re.search(r"pendant texte-1 : 21000 Mio", report) is not None, "the memory of the card during Qwen4 is in the report")
    try: late = int(open(logs + "/ballast").read()) < int(open(logs + "/run").read().split()[-1])
    except (OSError, IndexError, ValueError): late = False
    check(late, "the smaller card is measured once the memory is really taken")
    check("RAM disponible : 4096 Mio, table n-gram de Qwen4 : disk" in text, "the limit of the container counts for the RAM")

    # ---- what is done again ----
    first = began(run("reprise", poids_=none, MODELES=" ", SUITE="0")[1])
    rc, text = run("reprise", again=True, poids_=none, MODELES=" ", SUITE="0"); check(rc == 0 and began(text) == ["machine", "carte"], "the same command again: only the machine and the card (%s)" % began(text))
    text = run("reprise", again=True, poids_=none, MODELES=" ", SUITE="0", DS4_AMD_BLOCK="64")[1]; check(set(first) <= set(began(text)), "another setting of the engine: measured again")
    text = run("reprise", again=True, poids_=none, MODELES=" ", SUITE="0", DS4_AMD_BLOCK="64", CARTE_NOM="Radeon RX 7900 XT")[1]
    check(set(first) <= set(began(text)) and os.path.isdir(top + "/reprise/avant-1"), "another card: all again, the old results put aside")
    put(kit + "/COMMIT", "def\n"); text = run("reprise", again=True, poids_=none, MODELES=" ", SUITE="0", DS4_AMD_BLOCK="64", CARTE_NOM="Radeon RX 7900 XT")[1]; check(set(first) <= set(began(text)), "other programs: all again")

    # ---- wrong, or only to be looked at ----
    k = 0
    def half(says, want, what):
        global k; k += 1; rc, text = run("bits%d" % k, poids_=none, MODELES=" ", SUITE="0", HALF_DIT=says); check(rc == want and (want == 2 or not says or "regarder" in read("bits%d/BILAN.txt" % k)), "%s: %s" % (what, "stops" if want else "goes on, and it is in the report"))
    half("deep   type 30  4096 x 4096,   64 columns: 64 columns 1.0 ms FAILED", 2, "bits that should be the same and are not")
    half("dense  type 30  4096 x 4096,   64 columns: gap nan, before 1.0 ms, halves 1.0 ms (x1.00) FAILED", 2, "a gap that is not a number")
    half("dense  type 30  4096 x 4096,   64 columns: gap 3.0e-01, before 1.0 ms, halves 1.0 ms (x1.00) FAILED", 2, "a gap of 30 %")
    half("dense  type 30  4096 x 4096,   64 columns: gap 2.0e-03, before 1.0 ms, halves 1.0 ms (x1.00) FAILED", 0, "a gap a little over its limit")
    rc, _ = run("rangs", poids_=none, MODELES="glimmer", SUITE="0", PASS_DIT="FAIL: text, row 3: not the best scores"); check(rc == 2, "Glimmer: the best scores are not those of the reference: stops")

    # ---- servers ----
    rc, text = run("faux", MODELES="nemochonk", SUITE="0", SERVEUR="faux"); check(rc == 2 and "CALCUL FAUX" in text, "1391 and Sydney are wrong, even when the step fails later (%d)" % rc)
    rc, text = run("erreur", MODELES="nemochonk", SUITE="0", SERVEUR="erreur"); check(rc == 0 and read("erreur/nemo-1.log").count("demande ") == 2, "after two errors in a row the server is left (%d questions)" % read("erreur/nemo-1.log").count("demande "))
    rc, text = run("sourd", limit=150, MODELES="nemochonk", SUITE="0", SERVEUR="sourd"); check(rc == 0, "a server that does not stop is stopped (%d)" % rc)
print("%d FAILED" % bad if bad else "all good"); sys.exit(bad != 0)
