/* ortaria: one launcher for Qwen4, NemoChonk and Muse Glimmer.  It looks at the card and at the RAM, chooses the settings, starts ds4-server.
 *
 *   ortaria <qwen4|nemochonk|glimmer> [model: a file or a folder] [port] [context] [-- other arguments of ds4-server]
 *   ortaria --print ...      only says what it would start
 *   ortaria                  a menu of the models found in models\ beside the program
 *
 * The settings are those of the scripts for Linux, which stay the reference: serve-auto.sh with serve-256k.sh, serve-qwen4-auto.sh,
 * serve-glimmer.sh with its versions for 16 and 12 GB, and the choice between these of serve-glimmer-radeon.sh.  The figures and where
 * they come from are explained there.  tests/test_launch.py compares both over some thousand cases: change a figure here and there.
 * The same variables are obeyed (DS4_*, MEMCAP, NGRAMS, CTX, KEEP...; a setting that is given is left alone), and besides:
 *   VRAM_FREE_MIB=n, RAM_FREE_MIB=n     use this instead of asking; the first is then taken as it is, without the reserve below
 *   DS4_WIN_VRAM_RESERVE_MIB=n          Windows: what stays free of the card for the screen and the system.  512: SUPPOSED, never measured
 *   GLIMMER_SIZE=24|16|12               that version of Glimmer, whatever the card
 *   BIN=file                            another ds4-server
 *   ORTARIA_LANG=fr|en                  the language of the messages; else the one of the system: French, or English for all others
 *   ORTARIA_SIMULATE="kind=nvidia free=15825 total=16303 ram=26000 cores=8 avx2=1 bus=16000 gfx=100302 windows=1"      another PC, for the tests
 * For the application (app/), which asks this program instead of keeping figures of its own:
 *   ORTARIA_ENGINE=folder               where ds4-server and assets are, when it is not beside this program
 *   ORTARIA_FIT=1                       Glimmer on Linux as on Windows: a shorter context when the screen leaves less than it needs, and with
 *                                       GLIMMER_SIZE too a refusal when even that does not fit
 *   files=26 in ORTARIA_SIMULATE        the files are not there yet, the model will take 26 GiB: only says, with --print, if it would do
 *   with --print, a refusal for lack of memory also writes "need vram|vram_total|ram NEEDED LEFT", in MiB
 * On Windows the differences are: the reserve; Glimmer keeps the version of the size of the card and takes a shorter context (-c auto) when
 * the screen leaves less than it needs, and as auto:N otherwise, so that the server looks at the card again once the model is loaded; MEMCAP goes to the server as DS4_WIN_RAM_CAP_MIB, there being no control group.
 * On Linux this program serves the tests: the scripts are what to use there, and it does not look for a Radeon.
 *
 * NEVER TRIED: Windows itself (only wine), nvidia-smi.exe, and all of the search for a Radeon by the HIP library of its driver.
 * C99, no other file.  What is allocated is not freed: the program ends, or waits. */
#ifdef _WIN32
#define _CRT_SECURE_NO_WARNINGS
#define __USE_MINGW_ANSI_STDIO 1       /* snprintf as C99 has it; nothing to MSVC */
#define WIN32_LEAN_AND_MEAN
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>
#include <shellapi.h>
#include <conio.h>
#undef small                             /* a word of rpcndr.h */
#define SEP "\\"
#define EXE ".exe"
#else
#define _GNU_SOURCE
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
extern char **environ;
#define SEP "/"
#define EXE ""
#endif
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef long long num;

/* ---- text and lists ---- */
static int french = 1;           /* the language of the system: set at the start */
#define T(fr, en) (french ? fr : en)
#ifndef ME
#define ME "ortaria"
#endif
static void *get_memory(size_t n) { void *p = calloc(1, n ? n : 1); if (!p) { fputs(T(ME " : plus de mémoire\n", ME ": out of memory\n"), stderr); exit(1); } return p; }
static char *vtext(const char *f, va_list a) {
    va_list b;
    va_copy(b, a);
    const int n = vsnprintf(NULL, 0, f, b);
    va_end(b);
    char *s = get_memory((size_t)n + 1);
    vsnprintf(s, (size_t)n + 1, f, a);
    return s;
}
static char *text(const char *f, ...) { va_list a; va_start(a, f); char *s = vtext(f, a); va_end(a); return s; }
static int low(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
static int same(const char *a, const char *b, size_t n) {                    /* whatever the case, n characters at most */
    for (; n; --n, ++a, ++b) { if (low((unsigned char)*a) != low((unsigned char)*b)) return 0; if (!*a) return 1; }
    return 1;
}
static const char *find(const char *s, const char *what) { for (const size_t n = strlen(what); *s; ++s) if (same(s, what, n)) return s; return NULL; }
static int ends(const char *s, const char *with) { const size_t n = strlen(s), k = strlen(with); return n >= k && same(s + n - k, with, k); }
typedef struct { char **v; size_t n; } list;
static void put(list *l, const char *s) {
    char **v = get_memory((l->n + 2) * sizeof(*v));
    if (l->n) memcpy(v, l->v, l->n * sizeof(*v));
    free(l->v);
    l->v = v; l->v[l->n++] = text("%s", s);
}
static const char *file_name(const char *p) { const char *at = p; for (; *p; ++p) if (*p == '/' || *p == SEP[0]) at = p + 1; return at; }
static char *folder_of(const char *p) {
    const size_t n = (size_t)(file_name(p) - p);
    return n ? text("%.*s", (int)(n > 1 ? n - 1 : n), p) : text(".");
}
static char *in(const char *dir, const char *name) { return text("%s" SEP "%s", dir, name); }

/* ---- the environment of the server: ours, then changed ---- */
static size_t name_length(const char *e) { const char *q = strchr(e + (*e != 0), '='); return q ? (size_t)(q - e) : strlen(e); }
static char **slot(const list *env, const char *name) {
    const size_t n = strlen(name);
    for (size_t i = 0; i < env->n; ++i) {
        if (name_length(env->v[i]) != n) continue;
#ifdef _WIN32
        if (same(env->v[i], name, n)) return &env->v[i];
#else
        if (!memcmp(env->v[i], name, n)) return &env->v[i];
#endif
    }
    return NULL;
}
static int given(const list *env, const char *name) { return slot(env, name) != NULL; }
static const char *value(const list *env, const char *name) {                /* NULL when it is empty too, as ${NAME:-} */
    char **s = slot(env, name);
    const char *v = s ? *s + strlen(name) + 1 : "";
    return *v ? v : NULL;
}
static const char *or_else(const list *env, const char *name, const char *other) { const char *v = value(env, name); return v ? v : other; }
static void set(list *env, const char *name, const char *v) {
    char **s = slot(env, name), *e = text("%s=%s", name, v);
    if (s) *s = e; else { put(env, e); free(e); }
}
static void unset(list *env, const char *name) { char **s = slot(env, name); if (s) { *s = env->v[env->n - 1]; env->v[--env->n] = NULL; } }
static void keep_or(list *env, const char *name, const char *v) { if (!value(env, name)) set(env, name, v); }
static void keep_or_num(list *env, const char *name, num v) { char *s = text("%lld", v); keep_or(env, name, s); free(s); }
static int to_number(const char *s, num *out) {
    char *end;
    if (!s || !*s) return 0;
    *out = strtoll(s, &end, 10);
    return !*end;
}

/* ---- what is known of the PC, and what comes out ---- */
typedef struct {
    int windows, amd;
    num free, total, reserve;      /* MiB; `free`: what can be taken, `reserve` of it already out */
    num ram, bus;                  /* MiB; MB/s, 0: not known */
    int cores, avx2;
    const char *here;              /* folder of the program */
} facts;
typedef struct { list env, args; char *said, *refused; const char *lack; num need, left; } plan;
static int no(plan *p, const char *f, ...) { va_list a; va_start(a, f); p->refused = vtext(f, a); va_end(a); return 0; }
static void lacks(plan *p, const char *what, num need, num left) { p->lack = what; p->need = need; p->left = left; }
static void say(plan *p, const char *f, ...) {
    va_list a;
    va_start(a, f);
    char *s = vtext(f, a);
    va_end(a);
    p->said = p->said ? text("%s\n%s", p->said, s) : s;
}
static void args(plan *p, ...) { va_list a; const char *s; va_start(a, p); while ((s = va_arg(a, const char *))) put(&p->args, s); va_end(a); }

/* The only questions that the choices ask outside. */
static num file_bytes(const char *path);                                      /* -1: no such file */
static num pretended = -1;                                                   /* GiB of a model that is not there yet, -1: look at the files */
static num size_of(const char *path) { return pretended >= 0 ? pretended * 1073741824 : file_bytes(path); }
static int folder_there(const char *path);
static list names_in(const char *dir);

/* The chips that the engine is compiled for, and why not another one: amd_refusal of scripts/card.sh. */
static const char *amd_refusal(num g) {
    static char s[320];
    const char *const known = "le moteur est compilé pour les RX 6600 à 6950, RX 7600 à 7900, RX 9060 et 9070";
    char name[32];
    snprintf(name, sizeof(name), "gfx%lld%lld%llx", g / 10000, g / 100 % 100, g % 100);
    if (g == 100300 || g == 100301 || g == 100302 || g == 110000 || g == 110001 || g == 110002 || g == 120000 || g == 120001) return NULL;
    if (g == 100304) snprintf(s, sizeof(s), "%s (RX 6400, 6500) : pas pris en charge, noyaux jamais compilés ni vérifiés ; %s", name, known);
    else if (g / 100 == 1003 || g == 110003 || g / 100 == 1105) snprintf(s, sizeof(s), "%s : partie graphique d'un processeur, sans mémoire à elle ; %s", name, known);
    else if (g / 100 == 1001) snprintf(s, sizeof(s), "%s (RX 5000) : pas pris en charge, il faut les instructions de RDNA2 ; %s", name, known);
    else if (g / 10000 == 9) snprintf(s, sizeof(s), "%s (Vega, Instinct) : pas pris en charge, il faut des vagues de 32 voies ; %s", name, known);
    else snprintf(s, sizeof(s), "%s : puce inconnue ; %s", name, known);
    return s;
}

/* What the three have in common on a Radeon. */
static void amd_env(const facts *f, plan *p) { if (f->amd) keep_or(&p->env, "GPU_MAX_HW_QUEUES", "8"); }

/* The image encoder: VISION, else the file of that name beside the model if it is there; "": none.  0: refused. */
static int sight(plan *p, const char *model, const char *name, const char **file) {
    const char *asked = value(&p->env, "VISION");
    *file = asked ? asked : in(folder_of(model), name);
    if (!strcmp(*file, "off") || (!asked && file_bytes(*file) < 0)) *file = "";
    else if (size_of(*file) < 0) return no(p, T("Lecture des images : fichier introuvable : %s (VISION=off : sans les images)", "Images: file not found: %s (VISION=off: without images)"), *file);
    return 1;
}

/* ---- NemoChonk: scripts/serve-auto.sh, then scripts/serve-256k.sh ---- */
static int kind_in(const char *name, const char *kind) {                     /* IQ2_S or iq2s, apart from other letters and digits */
    char bare[16]; size_t n = 0;
    for (const char *k = kind; *k; ++k) if (*k != '_') bare[n++] = *k;
    bare[n] = 0;
    const char *const way[2] = {kind, bare};
    for (int w = 0; w < 2; ++w) for (const char *s = name; (s = find(s, way[w])); ++s) {
        const int before = s == name ? 0 : low((unsigned char)s[-1]), after = low((unsigned char)s[strlen(way[w])]);
#define PLAIN(c) (((c) >= 'a' && (c) <= 'z') || ((c) >= '0' && (c) <= '9'))
        if (!PLAIN(before) && !PLAIN(after)) return 1;
#undef PLAIN
    }
    return 0;
}
static char *several(const char *dir, const list *l) { char *s = text("%s", ""); for (size_t i = 0; i < l->n; ++i) s = text("%s\n  %s", s, in(dir, l->v[i])); return s; }
static char *nemo_file(const facts *f, plan *p, const char *dir) {
    const char *kind = f->free >= 14000 ? "IQ2_S" : "IQ2_XXS";
    const list all = names_in(dir);
    list found = {0}, packed = {0};
    for (size_t i = 0; i < all.n; ++i) if (ends(all.v[i], ".gguf") && kind_in(all.v[i], kind)) { put(&found, all.v[i]); if (find(all.v[i], "m5r2")) put(&packed, all.v[i]); }
    if (packed.n) found = packed;
    if (!found.n) return no(p, T("Pas de fichier *%s*.gguf dans %s : c'est la version pour une carte avec %lld Mio libres.", "No *%s*.gguf file in %s: the version for a card with %lld MiB free."), kind, dir, f->free), NULL;
    if (found.n > 1) return no(p, T("Plusieurs versions %s dans %s, donnez celle à utiliser :%s", "Several %s versions in %s, give the one to use:%s"), kind, dir, several(dir, &found)), NULL;
    return in(dir, found.v[0]);
}
/* MiB of 24G or 24576M; 0: off; -1: not that. */
static num memcap(const char *s, int g_only) {
    char *end;
    if (!strcmp(s, "off")) return 0;
    const num n = strtoll(s, &end, 10);
    if (end == s || n <= 0 || !*end || end[1]) return -1;
    return *end == 'G' ? n * 1024 : *end == 'M' && !g_only ? n : -1;
}
static int nemochonk(const facts *f, plan *p, const char *bin, const char *model, const char *port, const char *ctx_asked) {
    list *const e = &p->env;
    const num free = f->free, bytes = size_of(model), gib = bytes / 1073741824;
    if (bytes < 0) return no(p, T("Modèle introuvable : %s", "Model not found: %s"), model);
    num want, pool, mtp, chunk, ctx, requests; double small, large; int big = 0;
    if (free >= 29500) {
        big = 1; want = free; mtp = 512; chunk = 2048; ctx = 262144; small = 2; large = 8; requests = 1024;
        if (gib >= 29) pool = free - 6500; else { pool = free - 6290; if (pool > 24500) pool = 24500; }
    } else if (free >= 21500) { want = 23550; pool = 17500; mtp = 320; chunk = 2048; ctx = 262144; small = 8; large = 8; requests = 1024; }
    else if (free >= 19300 && f->amd) { want = 19300; pool = 13700; mtp = 96; chunk = 2048; ctx = 262144; small = 8; large = 5; requests = 512; }
    else if (free >= 14000) { want = 14900; pool = 9300; mtp = 96; chunk = 2048; ctx = 262144; small = 6.8; large = 1; requests = 512; }
    else if (free >= 10500) { want = 11264; pool = 6600; mtp = 40; chunk = 1024; ctx = 131072; small = 4.2; large = 0; requests = 256; }
    else if (free >= 8700 && f->amd) { want = 9216; pool = 4548; mtp = 40; chunk = 1024; ctx = 131072; small = 2.5; large = 0; requests = 256; }
    else if (free >= 6700) { want = 7168; pool = 2500; mtp = 40; chunk = 1024; ctx = 131072; small = 0.7; large = 0; requests = 256; }
    else return lacks(p, "vram", 6700, free), no(p, T("Il reste %lld Mio sur la carte, il en faut 6700.", "%lld MiB free on the card: 6700 needed."), free);
    if (gib >= 29 && free < 10500 && !value(e, "MEMCAP")) return lacks(p, "vram", 10500, free), no(p, T("Avec cette carte, ce fichier demande environ 28 Gio de RAM : prenez le plus petit (IQ2_XXS), ou donnez MEMCAP.", "With this card, this file needs about 28 GiB of RAM: take the smaller one (IQ2_XXS), or set MEMCAP."));
    if (gib >= 29 && pool == 6600) { pool = 7030; ctx = 45056; requests = 128; }
    int options = 1;
    if (free >= 21500 && !big) { options = !strcmp(or_else(e, "ALL_OPTIONS", "1"), "1"); if (options) pool = 17850; }
    num asked = ctx;
    if (ctx_asked && *ctx_asked && (!to_number(ctx_asked, &asked) || asked <= 0)) return no(p, T("Contexte : un nombre de tokens, pas « %s ».", "Context: a number of tokens, not \"%s\"."), ctx_asked);
    const num less = (free < want ? want - free : 0) + (asked - ctx) * 13 / 2048;
    pool -= less;
    const num most = free > want + 60 ? pool + free - want - 60 : pool;
    if (pool < 1500) return no(p, T("Contexte trop grand pour cette carte.", "Context too large for this card."));
    if (!value(e, "DS4_M5_POOL_MIB")) keep_or_num(e, "DS4_M5_POOL_MAX_MIB", most);
    keep_or_num(e, "DS4_M5_POOL_MIB", pool); keep_or_num(e, "DS4_M5_MTP_SEED", mtp); keep_or_num(e, "PREFILL_CHUNK", chunk);
    double shadow = (gib >= 29 ? large : small) - (double)less / 1024;
    char *s = text("%.2f", shadow > 0 ? shadow : 0.0);
    keep_or(e, "DS4_M5_SHADOW_GIB", s);
    if (options) {
        const char *lend = free >= 21500 || (free >= 14000 && gib < 29) ? "0" : "1";
        keep_or(e, "DS4_M5_LEND", lend); keep_or(e, "DS4_M5_LEND_KV", lend); keep_or(e, "DS4_M5_CACHE_SCORE", "1");
        keep_or(e, "DS4_M5_MTP_DRAFT_VOCAB", "49152");
        keep_or(e, "DS4_M5_T1_DEPTH", "conf"); keep_or(e, "DS4_M5_DRAFT_DRAW", "1"); keep_or(e, "DS4_M5_MTP_MISS", "3");
        if (free >= 21500) { keep_or(e, "DS4_M5_PROMOTE_HITS", "1"); keep_or(e, "DS4_M5_EARLY_START", "1"); keep_or(e, "DS4_M5_CONF_MIN", "0.33,0.28,0.50"); }
        else if (free < 10500) keep_or(e, "DS4_M5_CONF_MIN", "0.55,0.55,0.75");
    }
    if (free >= 21500) keep_or(e, "DS4_M5_MILESTONES", "8");
    keep_or_num(e, "REQUEST_MB", requests);
    if (f->amd && f->bus > 0 && f->bus < 20000 && f->cores >= 4 && !big && !given(e, "DS4_M5_CPU_EXPERTS") && f->avx2) keep_or_num(e, "DS4_M5_CPU_EXPERTS", f->cores < 8 ? f->cores : 8);
    set(e, "CARD_ENGINE", f->amd ? "--rocm" : "--cuda");
    amd_env(f, p);

    static const char *const fixed[][2] = {{"DS4_CUDA_NO_Q8_F16_CACHE", "1"}, {"DS4_CUDA_END_STREAM_SYNC", "1"}, {"DS4_CUDA_MODEL_COPY_CHUNK_MB", "16"}, {"DS4_M5_RAM_TIER", "1"},
        {"DS4_M5_SHADOW_SLOTS", "0"}, {"DS4_M5_SEG_GRAPH", "1"}, {"DS4_M5_ADAPT_TOTAL", "1200"}};
    for (size_t i = 0; i < sizeof(fixed) / sizeof(fixed[0]); ++i) set(e, fixed[i][0], fixed[i][1]);
    set(e, "DS4_M5_HOTLIST", in(f->here, "assets" SEP "hotlist.txt"));
    set(e, "DS4_M5_PREFILL_CHUNK", value(e, "PREFILL_CHUNK")); set(e, "DS4_M5_LONG_CHUNK", value(e, "PREFILL_CHUNK"));
    set(e, "DS4_M5_GPU_SAMPLE", or_else(e, "GPU_SAMPLE", "1"));
    keep_or(e, "CUDA_DEVICE_MAX_CONNECTIONS", "32"); keep_or(e, "DS4_M5_MTP_DRAFT_VOCAB", "98304");
    unset(e, "DS4_M5_GDP_WY_TF32");
    char *c = text("%lld", asked);
    args(p, bin, f->amd ? "--rocm" : "--cuda", "-m", model, "-c", c, "--ssd-streaming", "--ssd-streaming-cache-experts", or_else(e, "SLOTS", "6300"),
         "--mtp", "--mtp-draft", "2", "--host", "127.0.0.1", "--port", port ? port : "8080", "--request-memory-mb", value(e, "REQUEST_MB"), (char *)NULL);
    const char *vision;
    if (!sight(p, model, "mistral5-nano-vision-q8_0.gguf", &vision)) return 0;
    if (*vision) args(p, "--vision", vision, (char *)NULL);
    if (value(e, "KV_DIR")) args(p, "--kv-disk-dir", value(e, "KV_DIR"), "--kv-disk-space-mb", or_else(e, "KV_MB", "8192"), "--kv-cache-continued-interval-tokens", "32768", (char *)NULL);
    const num cap = memcap(or_else(e, "MEMCAP", "24G"), 0);
    if (cap < 0) return no(p, T("MEMCAP : un nombre de Gio, comme 24G, ou off.", "MEMCAP: a number of GiB, like 24G, or off."));
    if (cap) keep_or_num(e, "DS4_WIN_RAM_CAP_MIB", cap);
    say(p, T("NemoChonk : %lld Mio libres sur la carte, %s Mio d'experts dessus, contexte %lld, doubles en RAM %s Gio%s, images : %s.", "NemoChonk: %lld MiB free on the card, %s MiB of experts on it, context %lld, second copies in RAM %s GiB%s, images: %s."), free, value(e, "DS4_M5_POOL_MIB"), asked, value(e, "DS4_M5_SHADOW_GIB"),
        strcmp(or_else(e, "DS4_M5_CPU_EXPERTS", "0"), "0") ? T(", une partie des experts sur le processeur", ", part of the experts on the processor") : "", *vision ? file_name(vision) : T("non", "no"));
    return 1;
}

/* ---- Qwen4: scripts/serve-qwen4-auto.sh ---- */
static int qwen4(const facts *f, plan *p, const char *bin, const char *model, const char *port, const char *ctx_asked) {
    list *const e = &p->env;
    const num free = f->free, more = f->amd && !value(e, "DS4_QWEN4_SPARE_MIB") ? 128 : 0;
    num chunk, ctx, least_card = 6300 + more; int cached;
    if (free >= 21500) { chunk = 2048; ctx = 262144; cached = 0; }
    else if (free >= 15300) { chunk = 2048; ctx = 32768; cached = 0; }
    else if (free >= 14000) { chunk = 1024; ctx = 32768; cached = 0; }
    else if (free >= 10500 || (free >= 8700 && f->amd)) { chunk = 512; ctx = 32768; cached = 1; }
    else if (free >= least_card) { chunk = 512; ctx = 16384; cached = 1; }
    else return lacks(p, "vram", least_card, free), no(p, T("Il reste %lld Mio sur la carte, il en faut %lld.", "%lld MiB free on the card: %lld needed."), free, least_card);
    if (size_of(model) < 0) return no(p, T("Modèle introuvable : %s", "Model not found: %s"), model);
    if (ctx_asked && *ctx_asked && (!to_number(ctx_asked, &ctx) || ctx <= 0)) return no(p, T("Contexte : un nombre de tokens, pas « %s ».", "Context: a number of tokens, not \"%s\"."), ctx_asked);
    num own_chunk = 0;
    if (value(e, "CHUNK") && !to_number(value(e, "CHUNK"), &own_chunk)) return no(p, T("CHUNK : un nombre.", "CHUNK: a number."));
    if (own_chunk) chunk = own_chunk;
    const num whole = more ? 15812 : 15300;                                  /* from here on all the experts and the predictor are on the card */

    num ram = f->ram;
    const num cap = memcap(or_else(e, "MEMCAP", "off"), 1);
    if (cap < 0) return no(p, T("MEMCAP : un nombre de Gio, comme 24G.", "MEMCAP: a number of GiB, like 24G."));
    if (cap && cap < ram) ram = cap;
    if (cap) keep_or_num(e, "DS4_WIN_RAM_CAP_MIB", cap);
    num need = !cached ? 4096 + (free < whole ? whole - free : 0) : free >= 10500 ? 8192 + (free < 11264 ? 11264 - free : 0) : 9608 + (free < 7168 ? 7168 - free : 0);
    if (cached) need += more;
    const num places = 640, least = need + 880;
    if (ram < least) return lacks(p, "ram", least, ram), no(p, T("Il reste %lld Mio de RAM, il en faut %lld avec %lld Mio sur la carte.  Fermez des programmes.", "%lld MiB of RAM left: %lld needed with %lld MiB on the card.  Close some programs."), ram, least, free);
    const char *lend = or_else(e, "LEND", cached && ram >= least + places ? "1" : "0");
    if (strcmp(lend, "0")) { set(e, "DS4_QWEN4_LEND", "1"); chunk = own_chunk ? own_chunk : 2048; need += places; }
    const num left = ram - need - 1536;
    const char *ngrams = or_else(e, "NGRAMS", (!cached && ram >= 20000) || left >= 10988 ? "ram" : "disk");
    const int in_ram = !strcmp(ngrams, "ram"), on_disk = !strcmp(ngrams, "disk"), every = !cached || ram - (in_ram ? 10988 : 0) >= 14848;
    if (on_disk && chunk > 1024) chunk = own_chunk ? own_chunk : 1024;
    set(e, "DS4_QWEN4_PLE_CACHE_MIB", on_disk ? or_else(e, "PLE_CACHE", or_else(e, "DS4_QWEN4_PLE_CACHE_MIB", "0")) : "0");
    amd_env(f, p);
    set(e, "DS4_CUDA_NO_Q8_F16_CACHE", "1");
    keep_or(e, "CUDA_DEVICE_MAX_CONNECTIONS", "32");
    const char *profile = or_else(e, "PROFILE", in(f->here, "assets" SEP "qwen4-experts.bin"));
    if (file_bytes(profile) >= 0) keep_or(e, "DS4_QWEN4_PROFILE", profile);
    const char *draft = or_else(e, "DRAFT", in(folder_of(model), "dflash2.safetensors"));
    char *c = text("%lld", ctx), *k = text("%lld", chunk);
    args(p, bin, f->amd ? "--rocm" : "--cuda", "-m", model, "-c", c, "--prefill-chunk", k, "--host", "127.0.0.1", "--port", port ? port : "8080", "--request-memory-mb", or_else(e, "REQUEST_MB", "256"), (char *)NULL);
    const int drafts = strcmp(draft, "off") && size_of(draft) >= 0;
    if (drafts) {
        args(p, "--mtp-model", draft, (char *)NULL);
        if (free >= whole) keep_or(e, "DS4_QWEN4_MTP", "1");
        else if (free >= 10500) keep_or(e, "DS4_QWEN4_MTP", "0");
        else if (!every && strcmp(or_else(e, "DS4_QWEN4_MTP", "0"), "0")) {
            say(p, T("DS4_QWEN4_MTP=%s laissé de côté : pas assez de mémoire pour lui.", "DS4_QWEN4_MTP=%s ignored: not enough memory for it."), value(e, "DS4_QWEN4_MTP"));
            set(e, "DS4_QWEN4_MTP", "0");
        }
    }
    const char *vision;
    if (!sight(p, model, "mmproj-Qwen4-35B-A3B-BF16.gguf", &vision)) return 0;
    if (*vision) args(p, "--vision", vision, (char *)NULL);
    if (in_ram) args(p, "--ngrams-in-ram", (char *)NULL);
    /* The engine counts the free memory of the card itself, so the reserve has to be in what it leaves (qwen4 in ds4.c: spare_kept, or
     * spare_whole where all the experts are to fit with the predictor).  Without the variable it has both figures, and picks the right one;
     * with it only one: should the experts not all fit after all, 180 MiB (Radeon: 204 more) of the reserve go to them. */
    if (f->reserve > 0) {
        const int all = free >= whole && strcmp(or_else(e, "DS4_QWEN4_MTP", "0"), "0");
        keep_or_num(e, "DS4_QWEN4_SPARE_MIB", f->reserve + (f->amd ? all ? 716 : 512 : all ? 204 : 384));
    }
    say(p, T("Qwen4 : %lld Mio libres sur la carte, %lld Mio de RAM, contexte %lld, table des n-grammes %s, brouillon : %s, images : %s.", "Qwen4: %lld MiB free on the card, %lld MiB of RAM, context %lld, n-gram table %s, draft: %s, images: %s."), free, ram, ctx, in_ram ? T("en RAM", "in RAM") : T("lue sur le disque", "read from the disk"), drafts ? file_name(draft) : T("aucun", "none"), *vision ? file_name(vision) : T("non", "no"));
    return 1;
}

/* ---- Muse Glimmer: scripts/serve-glimmer.sh; the version for the card as in scripts/serve-glimmer-radeon.sh ---- */
static const struct { num size, least_total, full, small; const char *file, *ctx; } glimmers[] = {      /* what it takes in all with this context, and about with 32768 tokens */
    {24, 23000, 22634, 18604, "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "1048576"},
    {16, 15300, 15302, 14392, "Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf", "262144"},
    {12, 11300, 10983, 10856, "Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf", "65536"}};
static int glimmer(const facts *f, plan *p, const char *bin, const char *model, const char *dir, const char *port, const char *ctx_asked) {
    list *const e = &p->env;
    size_t w = 3;
    const char *forced = value(e, "GLIMMER_SIZE");
    const int fit = f->windows || value(e, "ORTARIA_FIT");                   /* the screen may be on the card */
    const num spare = f->reserve >= 256 ? 0 : 256 - f->reserve;                    /* what -c auto leaves, when no reserve holds it already */
    if (forced) {
        for (w = 0; w < 3 && atoll(forced) != glimmers[w].size; ++w) { }
        if (w == 3) return no(p, T("GLIMMER_SIZE : 24, 16 ou 12.", "GLIMMER_SIZE: 24, 16 or 12."));
        if (value(e, "ORTARIA_FIT") && f->free < glimmers[w].small + spare)
            return lacks(p, "vram", glimmers[w].small + spare, f->free), no(p, T("Il reste %lld Mio sur la carte, cette version de Glimmer en demande %lld.", "%lld MiB free on the card: this version of Glimmer needs %lld."), f->free, glimmers[w].small + spare);
    } else {
        for (w = 0; w < 3 && f->total < glimmers[w].least_total; ++w) { }
        if (w == 3) return lacks(p, "vram_total", glimmers[2].least_total, f->total), no(p, T("Cette carte a %lld Mio de mémoire : Muse Glimmer 1.5 30B demande une carte de 12 Go au moins.", "This card has %lld MiB of memory: Muse Glimmer 1.5 30B needs a card of 12 GB or more."), f->total);
        const size_t size = w;
        if (w == 0 && f->free < 20000) w = 1;
        /* Windows: the screen is on the card, so nearly none has all of its memory free.  A shorter context, before smaller weights. */
        if (w == 1 && f->free < (fit ? glimmers[1].small + spare : glimmers[1].full)) w = 2;
        const num least = fit ? glimmers[2].small + spare : glimmers[2].full;
        if (f->free < least) return lacks(p, "vram", least, f->free), no(p, T("%lld Mio utilisables sur %lld de cette carte%s : Muse Glimmer 1.5 30B en demande %lld au moins.  Fermez ce qui s'en sert.", "%lld MiB usable out of %lld on this card%s: Muse Glimmer 1.5 30B needs %lld at least.  Close what uses it."), f->free, f->total,
                                       f->reserve > 0 ? T(" (réserve pour l'écran déduite, DS4_WIN_VRAM_RESERVE_MIB)", " (less what is kept for the screen, DS4_WIN_VRAM_RESERVE_MIB)") : "", least);
        if (w != size) say(p, T("Il ne reste que %lld Mio sur la carte : version %lld Go au lieu de %lld.", "Only %lld MiB left on the card: the %lld GB version instead of the %lld GB one."), f->free, glimmers[w].size, glimmers[size].size);
    }
    const char *ctx = ctx_asked && *ctx_asked ? ctx_asked : value(e, "CTX"), *margin = value(e, "VRAM_MARGIN_MB");
    if (!ctx && fit && f->free < glimmers[w].full) {
        ctx = "auto";
        if (!margin) margin = text("%lld", f->reserve > 256 ? f->reserve : 256);
        say(p, T("Il faudrait %lld Mio pour un contexte de %s : le serveur prendra le plus grand qui tient, en laissant %s Mio.", "%lld MiB would be needed for a context of %s: the server will take the largest that fits, leaving %s MiB."), glimmers[w].full, glimmers[w].ctx, margin);
    }
    if (!ctx && f->windows) {                                                  /* ours, not one that was asked for: the server may shorten it when the memory has moved once loaded */
        ctx = text("auto:%s", glimmers[w].ctx);
        if (!margin) margin = text("%lld", f->reserve > 256 ? f->reserve : 256);
    }
    if (!ctx) ctx = glimmers[w].ctx;
    if (!model) model = value(e, "MODEL");
    if (!model) model = in(dir, glimmers[w].file);
    const char *draft = or_else(e, "DRAFT", in(dir, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")), *vision = or_else(e, "VISION", in(dir, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"));
    const char *const files[3] = {model, draft, vision};
    for (int i = 0; i < 3; ++i) if (size_of(files[i]) < 0) return no(p, T("Fichier introuvable : %s", "File not found: %s"), files[i]);
    if (f->amd) set(e, "GLIMMER_ROCM", "1");
    set(e, "MODEL", model); set(e, "CTX", ctx);
    args(p, bin, "-m", model, "--mtp-model", draft, "--vision", vision, "--model-name", or_else(e, "NAME", "muse-glimmer"), "--host", or_else(e, "HOST", "127.0.0.1"),
         "--port", port ? port : or_else(e, "PORT", "8000"), "-c", ctx, (char *)NULL);
    if (margin) args(p, "--vram-margin-mb", margin, (char *)NULL);
    const char *keep = value(e, "KEEP");
    if (!keep) keep = f->windows ? value(e, "LOCALAPPDATA") ? in(value(e, "LOCALAPPDATA"), "ds4") : "off" : in(or_else(e, "HOME", ""), ".cache" SEP "ds4");
    if (strcmp(keep, "off")) args(p, "--kv-disk-dir", keep, "--kv-disk-space-mb", or_else(e, "KEEP_MB", "32768"), (char *)NULL);
    say(p, T("Muse Glimmer : %lld Mio libres sur %lld, version %lld Go, contexte %s.", "Muse Glimmer: %lld MiB free out of %lld, %lld GB version, context %s."), f->free, f->total, glimmers[w].size, !strcmp(ctx, "auto") ? T("au plus grand", "the largest that fits") : !strncmp(ctx, "auto:", 5) ? ctx + 5 : ctx);
    return 1;
}

/* ---- where the models are ---- */
static const char *const programs[3] = {"qwen4", "nemochonk", "glimmer"}, *const titles[3] = {"Qwen4", "NemoChonk", "Muse Glimmer"};
static char *qwen_file(plan *p, const char *dir) {
    const list all = names_in(dir);
    list found = {0};
    for (size_t i = 0; i < all.n; ++i) if (ends(all.v[i], "-00001-of-00002.gguf") && find(all.v[i], "qwen4")) put(&found, all.v[i]);
    if (!found.n) return no(p, T("Pas de fichier Qwen4*-00001-of-00002.gguf dans %s", "No Qwen4*-00001-of-00002.gguf file in %s"), dir), NULL;
    if (found.n > 1) return no(p, T("Plusieurs Qwen4 dans %s, donnez celui à utiliser :%s", "Several Qwen4 in %s, give the one to use:%s"), dir, several(dir, &found)), NULL;
    return in(dir, found.v[0]);
}
static int holds(int which, const char *dir) {                               /* some version of that model is in the folder */
    const list all = names_in(dir);
    for (size_t i = 0; i < all.n; ++i) {
        const char *n = all.v[i];
        if (!ends(n, ".gguf")) continue;
        if (which == 0 && find(n, "qwen4") && ends(n, "-00001-of-00002.gguf")) return 1;
        if (which == 1 && (kind_in(n, "IQ2_S") || kind_in(n, "IQ2_XXS"))) return 1;
        if (which == 2 && same(n, "Muse-Glimmer", 12)) return 1;
    }
    return 0;
}
static char *home_of(int which, const list *env, const char *here) {         /* models, or a folder of its name in it; NULL: nowhere */
    const char *top = or_else(env, "MODELS", in(here, "models"));
    if (holds(which, top)) return text("%s", top);
    char *own = in(top, programs[which]);
    return holds(which, own) ? own : NULL;
}

static int choose(const facts *f, plan *p, int which, const char *model, const char *port, const char *ctx) {
    const char *bin = value(&p->env, "BIN");
    if (!bin) {
        bin = in(f->here, "ds4-server" EXE);
        if (f->windows && f->amd && file_bytes(in(f->here, "ds4-server-radeon" EXE)) >= 0) bin = in(f->here, "ds4-server-radeon" EXE);
    }
    if (size_of(bin) < 0) return no(p, T("ds4-server introuvable : %s.  Il se construit d'abord, à côté du lanceur.", "ds4-server not found: %s.  Build it first, beside the launcher."), bin);
    if (port && !*port) port = NULL;
    if (model && !*model) model = NULL;
    const char *dir = model && folder_there(model) ? model : NULL;
    if (which == 2) {
        if (dir) model = NULL;
        else if (model) dir = value(&p->env, "MODELS") ? value(&p->env, "MODELS") : folder_of(model);
        else if (!(dir = home_of(2, &p->env, f->here))) dir = or_else(&p->env, "MODELS", in(f->here, "models"));
        return glimmer(f, p, bin, model, dir, port, ctx);
    }
    if (!model && !(dir = home_of(which, &p->env, f->here))) return no(p, T("Aucun modèle %s dans %s", "No %s model in %s"), titles[which], or_else(&p->env, "MODELS", in(f->here, "models")));
    if (dir && !(model = which == 0 ? qwen_file(p, dir) : nemo_file(f, p, dir))) return 0;
    return which == 0 ? qwen4(f, p, bin, model, port, ctx) : nemochonk(f, p, bin, model, port, ctx);
}

/* ---- the system ---- */
#ifdef _WIN32
static wchar_t *wide(const char *s) { const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0); wchar_t *w = get_memory((size_t)n * sizeof(*w)); MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n); return w; }
static char *narrow(const wchar_t *w) { const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL); char *s = get_memory((size_t)n); WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL); return s; }
static num file_bytes(const char *path) {
    /* opened, not looked up: a link gives the size of its file, as stat -L */
    HANDLE h = CreateFileW(wide(path), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, 0, NULL);
    LARGE_INTEGER n;
    if (h == INVALID_HANDLE_VALUE) return -1;
    const int ok = GetFileSizeEx(h, &n);
    CloseHandle(h);
    return ok ? (num)n.QuadPart : -1;
}
static int folder_there(const char *path) { const DWORD a = GetFileAttributesW(wide(path)); return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY); }
static list names_in(const char *dir) {
    list l = {0};
    WIN32_FIND_DATAW d;
    HANDLE h = FindFirstFileW(wide(in(dir, "*")), &d);
    if (h == INVALID_HANDLE_VALUE) return l;
    do if (!(d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) put(&l, narrow(d.cFileName)); while (FindNextFileW(h, &d));
    FindClose(h);
    return l;
}
static list own_environment(void) {
    list l = {0};
    wchar_t *const all = GetEnvironmentStringsW();
    for (wchar_t *e = all; e && *e; e += wcslen(e) + 1) put(&l, narrow(e));
    if (all) FreeEnvironmentStringsW(all);
    return l;
}
static char *own_folder(void) {
    wchar_t w[32768];
    const DWORD n = GetModuleFileNameW(NULL, w, 32768);
    return n && n < 32768 ? folder_of(narrow(w)) : text(".");
}
/* One argument as CommandLineToArgvW and the C library read it back: backslashes count double before a quote only. */
static wchar_t *quoted(wchar_t *to, const wchar_t *s) {
    if (*s && !wcspbrk(s, L" \t\n\v\"")) { while (*s) *to++ = *s++; return to; }
    *to++ = L'"';
    for (;; ++s) {
        size_t back = 0;
        while (*s == L'\\') { ++s; ++back; }
        if (!*s) { for (back *= 2; back; --back) *to++ = L'\\'; break; }
        if (*s == L'"') back = back * 2 + 1;
        for (; back; --back) *to++ = L'\\';
        *to++ = *s;
    }
    *to++ = L'"';
    return to;
}
static wchar_t *command_line(const list *a) {
    size_t n = 1;
    for (size_t i = 0; i < a->n; ++i) n += 2 * strlen(a->v[i]) + 3;
    wchar_t *const line = get_memory(n * sizeof(*line)), *to = line;
    for (size_t i = 0; i < a->n; ++i) { if (i) *to++ = L' '; to = quoted(to, wide(a->v[i])); }
    return line;
}
static int by_name(const void *a, const void *b) { return _wcsicmp(*(wchar_t *const *)a, *(wchar_t *const *)b); }
static wchar_t *environment_block(const list *env) {                         /* in the order of the names, as Windows wants it */
    wchar_t **w = get_memory((env->n + 1) * sizeof(*w));
    size_t n = 2;
    for (size_t i = 0; i < env->n; ++i) { w[i] = wide(env->v[i]); n += wcslen(w[i]) + 1; }
    qsort(w, env->n, sizeof(*w), by_name);
    wchar_t *const block = get_memory(n * sizeof(*block)), *to = block;
    for (size_t i = 0; i < env->n; ++i) { const size_t k = wcslen(w[i]) + 1; memcpy(to, w[i], k * sizeof(*to)); to += k; }
    return block;
}

/* What a program prints, without a window; NULL: not there, or it failed. */
static char *output_of(const wchar_t *program, const char *arguments) {
    SECURITY_ATTRIBUTES share = {sizeof(share), NULL, TRUE};
    HANDLE from, to;
    if (!CreatePipe(&from, &to, &share, 0)) return NULL;
    SetHandleInformation(from, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW s;
    PROCESS_INFORMATION child;
    memset(&s, 0, sizeof(s));
    s.cb = sizeof(s); s.dwFlags = STARTF_USESTDHANDLES; s.hStdOutput = to; s.hStdError = to; s.hStdInput = INVALID_HANDLE_VALUE;
    wchar_t *const a = wide(arguments), *const line = get_memory((wcslen(program) + wcslen(a) + 4) * sizeof(*line));
    line[0] = L'"'; wcscpy(line + 1, program); wcscat(line, L"\" "); wcscat(line, a);
    const BOOL ok = CreateProcessW(program, line, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &s, &child);
    CloseHandle(to);
    char *out = get_memory(65536);
    DWORD n = 0, all = 0, code = 1;
    while (ok && all < 65535 && ReadFile(from, out + all, 65535 - all, &n, NULL) && n) all += n;
    CloseHandle(from);
    if (!ok) return NULL;
    WaitForSingleObject(child.hProcess, 30000);
    GetExitCodeProcess(child.hProcess, &code);
    CloseHandle(child.hThread); CloseHandle(child.hProcess);
    return code ? NULL : out;
}
static char *nvidia_smi(const char *arguments) {
    wchar_t path[4096], *name;
    char *out = NULL;
    if (SearchPathW(NULL, L"nvidia-smi.exe", NULL, 4096, path, &name)) out = output_of(path, arguments);
    if (!out) { const UINT n = GetSystemDirectoryW(path, 4000); if (n && n < 4000) { wcscat(path, L"\\nvidia-smi.exe"); if (GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES) out = output_of(path, arguments); } }
    return out;
}

/* NEVER TRIED, neither on Windows nor under wine.  A Radeon, asked through the HIP library that its driver installs.  Of hipDeviceProp_t
 * (hipGetDevicePropertiesR0600) only the name of the chip is read, at the place it has in the headers of HIP 7.2: 1160 of 1472 bytes.
 * The rank is the one HIP gives, the one HIP_VISIBLE_DEVICES takes.  With HIP_VISIBLE_DEVICES set, HIP shows those cards only, from 0. */
enum { HIP_CHIP_AT = 1160, HIP_ROOM = 65536 };
typedef int (*hip_number)(int *);
typedef int (*hip_rank)(int);
typedef int (*hip_memory)(size_t *, size_t *);
typedef int (*hip_card)(void *, int);
static num chip_number(const char *s) {                                      /* gfx1100 -> 110000, gfx90a -> 90010 */
    size_t n = 0;
    if (!same(s, "gfx", 3)) return 0;
    for (s += 3; n < 6 && ((s[n] >= '0' && s[n] <= '9') || (low(s[n]) >= 'a' && low(s[n]) <= 'f')); ++n) { }
    if (n < 3) return 0;
    const int last = low(s[n - 1]);
    return (num)strtoll(text("%.*s", (int)(n - 2), s), NULL, 10) * 10000 + (s[n - 2] - '0') * 100 + (last >= 'a' ? last - 'a' + 10 : last - '0');
}
static int find_radeon(facts *f, list *env, num *chip, char **why) {
    static const wchar_t *const names[] = {L"amdhip64_7.dll", L"amdhip64_6.dll", L"amdhip64.dll"};
    HMODULE dll = NULL;
    for (int i = 0; i < 3 && !dll; ++i) dll = LoadLibraryW(names[i]);
    if (!dll) { *why = text(T("Aucune carte : ni nvidia-smi, ni le pilote d'une Radeon (amdhip64_7.dll).", "No card: neither nvidia-smi nor the driver of a Radeon (amdhip64_7.dll).")); return 0; }
    union { FARPROC p; hip_number number; hip_rank rank; hip_memory memory; hip_card card; } number, use, memory, card;
    number.p = GetProcAddress(dll, "hipGetDeviceCount"); use.p = GetProcAddress(dll, "hipSetDevice");
    memory.p = GetProcAddress(dll, "hipMemGetInfo"); card.p = GetProcAddress(dll, "hipGetDevicePropertiesR0600");
    int n = 0, best = -1;
    if (!number.p || !use.p || !memory.p || !card.p || number.number(&n) || n < 1) { *why = text("Le pilote de la Radeon est trop ancien, ou ne montre aucune carte."); return 0; }
    const char *asked = value(env, "HIP_VISIBLE_DEVICES");
    char *const about = get_memory(HIP_ROOM);
    *why = text("Aucune Radeon utilisable :");
    for (int i = 0; i < n; ++i) {
        size_t left = 0, all = 0;
        memset(about, 0, HIP_ROOM);
        if (card.card(about, i) || use.rank(i) || memory.memory(&left, &all)) continue;
        about[HIP_CHIP_AT + 255] = 0;
        const num g = chip_number(about + HIP_CHIP_AT);
        const char *bad = value(env, "HSA_OVERRIDE_GFX_VERSION") ? NULL : amd_refusal(g);
        if (bad) *why = text("%s\n  carte %d : %s", *why, i, bad);
        else if (best < 0 || (num)(left >> 20) > f->free) { best = i; *chip = g; f->free = (num)(left >> 20); f->total = (num)(all >> 20); }
        if (asked) break;                                                    /* the first of those that were asked for */
    }
    if (best < 0) return 0;
    if (!asked) set(env, "HIP_VISIBLE_DEVICES", text("%d", best));
    return 1;
}
static void look_at_pc(facts *f) {
    MEMORYSTATUSEX m;
    m.dwLength = sizeof(m);
    if (GlobalMemoryStatusEx(&m)) f->ram = (num)((m.ullAvailPhys < m.ullAvailPageFile ? m.ullAvailPhys : m.ullAvailPageFile) >> 20);
    f->cores = (int)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    f->avx2 = IsProcessorFeaturePresent(40) != 0;                            /* PF_AVX2_INSTRUCTIONS_AVAILABLE */
}
static HANDLE server;
static BOOL WINAPI on_event(DWORD what) {
    if (what == CTRL_C_EVENT || what == CTRL_BREAK_EVENT) return TRUE;       /* the server got it too: it ends, then so do we */
    if (server) WaitForSingleObject(server, 20000);                          /* the window closes: Windows gives a few seconds, the server uses them */
    return TRUE;
}
static int start(const plan *p) {
    STARTUPINFOW s;
    PROCESS_INFORMATION child;
    memset(&s, 0, sizeof(s));
    s.cb = sizeof(s); s.dwFlags = STARTF_USESTDHANDLES;
    s.hStdInput = GetStdHandle(STD_INPUT_HANDLE); s.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE); s.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    const HANDLE std[3] = {s.hStdInput, s.hStdOutput, s.hStdError};
    for (int i = 0; i < 3; ++i) if (std[i] && std[i] != INVALID_HANDLE_VALUE) SetHandleInformation(std[i], HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
    /* the server ends with us, however we end */
    HANDLE job = CreateJobObjectW(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit;
    memset(&limit, 0, sizeof(limit));
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (job) SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof(limit));
    SetConsoleCtrlHandler(on_event, TRUE);
    if (!CreateProcessW(wide(p->args.v[0]), command_line(&p->args), NULL, NULL, TRUE, CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT, environment_block(&p->env), NULL, &s, &child)) {
        const DWORD why = GetLastError();
        fprintf(stderr, T(ME " : %s ne démarre pas (erreur Windows %lu)\n", ME ": %s does not start (Windows error %lu)\n"), p->args.v[0], (unsigned long)why);
        return 1;
    }
    if (job) AssignProcessToJobObject(job, child.hProcess);
    server = child.hProcess;
    ResumeThread(child.hThread);
    WaitForSingleObject(child.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(child.hProcess, &code);
    if (code == 0xC0000135u) fprintf(stderr, T(ME " : il manque une bibliothèque (DLL) à côté de ds4-server.exe\n", ME ": a library (DLL) is missing beside ds4-server.exe\n"));
    else if (code) fprintf(stderr, T(ME " : le serveur s'est arrêté, code %lu (0x%lX)\n", ME ": the server stopped, code %lu (0x%lX)\n"), (unsigned long)code, (unsigned long)code);
    return (int)code;
}
static int system_french(void) { return PRIMARYLANGID(GetUserDefaultUILanguage()) == LANG_FRENCH; }
static int own_window(void) { DWORD who[2]; return GetConsoleProcessList(who, 2) == 1; }      /* started by a double click */
static int key(void) { return _getch(); }
#else
static num file_bytes(const char *path) { struct stat s; return stat(path, &s) || S_ISDIR(s.st_mode) ? -1 : (num)s.st_size; }
static int folder_there(const char *path) { struct stat s; return !stat(path, &s) && S_ISDIR(s.st_mode); }
static list names_in(const char *dir) {
    list l = {0};
    DIR *d = opendir(dir);
    for (struct dirent *e; d && (e = readdir(d));) if (e->d_name[0] != '.') put(&l, e->d_name);
    if (d) closedir(d);
    return l;
}
static list own_environment(void) { list l = {0}; for (char **e = environ; *e; ++e) put(&l, *e); return l; }
static char *own_folder(void) { char s[4096]; const ssize_t n = readlink("/proc/self/exe", s, sizeof(s) - 1); if (n <= 0) return text("."); s[n] = 0; return folder_of(s); }
static char *nvidia_smi(const char *arguments) {
    char *out = get_memory(65536);
    FILE *p = popen(text("nvidia-smi %s 2>/dev/null", arguments), "r");
    if (!p) return NULL;
    (void)!fread(out, 1, 65535, p);
    return pclose(p) ? NULL : out;
}
static int find_radeon(facts *f, list *env, num *chip, char **why) { (void)f; (void)env; (void)chip; *why = text(T("Pas de GeForce ; pour une Radeon sous Linux : scripts/serve-*.sh", "No GeForce; for a Radeon on Linux: scripts/serve-*.sh")); return 0; }
static void look_at_pc(facts *f) {
    char line[4096];
    FILE *m = fopen("/proc/meminfo", "r"), *c = fopen("/proc/cpuinfo", "r");
    while (m && fgets(line, sizeof(line), m)) { num k; if (sscanf(line, "MemAvailable: %lld", &k) == 1) f->ram = k / 1024; }
    while (c && !f->avx2 && fgets(line, sizeof(line), c)) f->avx2 = strstr(line, " avx2") != NULL;
    if (m) fclose(m);
    if (c) fclose(c);
    f->cores = (int)sysconf(_SC_NPROCESSORS_ONLN);
}
static int start(const plan *p) { fflush(NULL); execve(p->args.v[0], p->args.v, p->env.v); perror(p->args.v[0]); return 1; }
static int system_french(void) {
    static const char *const names[] = {"LC_ALL", "LC_MESSAGES", "LANG"};
    for (int i = 0; i < 3; ++i) { const char *v = getenv(names[i]); if (v && *v) return same(v, "fr", 2); }
    return 0;
}
static int own_window(void) { return 0; }
static int key(void) { return getchar(); }
#endif

/* The card and the PC, in the order of card_find (scripts/card.sh): a GeForce first.  0: `why` says what is wrong. */
static int look(facts *f, list *env, char **why) {
#ifdef _WIN32
    f->windows = 1;
#endif
    const char *kind = value(env, "CARD"), *net = value(env, "VRAM_FREE_MIB"), *pretend = value(env, "ORTARIA_SIMULATE");
    num chip = 0;
    int known = 0;
    look_at_pc(f);
    if (pretend) {
        char *s = text("%s", pretend);
        for (char *w = strtok(s, " "); w; w = strtok(NULL, " ")) {
            char *v = strchr(w, '=');
            if (!v) continue;
            *v++ = 0;
            const num n = atoll(v);
            if (!strcmp(w, "kind")) f->amd = !strcmp(v, "amd");
            else if (!strcmp(w, "free")) { f->free = n; known = 1; }
            else if (!strcmp(w, "total")) f->total = n;
            else if (!strcmp(w, "ram")) f->ram = n;
            else if (!strcmp(w, "bus")) f->bus = n;
            else if (!strcmp(w, "cores")) f->cores = (int)n;
            else if (!strcmp(w, "avx2")) f->avx2 = n != 0;
            else if (!strcmp(w, "gfx")) chip = n;
            else if (!strcmp(w, "windows")) f->windows = n != 0;
            else if (!strcmp(w, "files")) pretended = n;
        }
        if (f->amd && chip) {
            const char *bad = amd_refusal(chip);
            if (bad) { *why = text("%s", bad); return 0; }
            keep_or(env, "HIP_VISIBLE_DEVICES", "0");
        }
        if (kind) f->amd = !strcmp(kind, "amd");
    } else {
        if (kind && strcmp(kind, "nvidia") && strcmp(kind, "amd")) { *why = text("CARD: nvidia, amd"); return 0; }
        if (!kind || !strcmp(kind, "nvidia")) {
            const char *out = nvidia_smi(text("--query-gpu=memory.free,memory.total --format=csv,noheader,nounits -i %s", or_else(env, "CUDA_VISIBLE_DEVICES", "0")));
            known = out && sscanf(out, "%lld, %lld", &f->free, &f->total) == 2;
            if (!known && kind && !net) { *why = text(T("nvidia-smi ne répond pas : le pilote NVIDIA est-il installé ?", "nvidia-smi does not answer: is the NVIDIA driver installed?")); return 0; }
        }
        if (!known && !(kind && !strcmp(kind, "nvidia"))) {
            known = find_radeon(f, env, &chip, why);
            f->amd = known || kind;
            if (!known && !net) return 0;
        }
    }
    if (f->amd && !f->bus && (chip == 100302 || chip == 110002)) f->bus = 16000;      /* RX 6600 and 7600: 8 lanes of PCIe 4.0; HIP does not tell the speed of the slot */
    if (f->windows && f->amd && chip / 100 == 1003) fprintf(stderr, T("Attention : AMD ne prend pas en charge les RX 6000 avec HIP sous Windows.\n", "Beware: AMD does not support the RX 6000 with HIP on Windows.\n"));
    if (value(env, "RAM_FREE_MIB")) f->ram = atoll(value(env, "RAM_FREE_MIB"));
    f->reserve = f->windows ? 512 : 0;                                       /* SUPPOSED: never measured on a PC whose screen is on the card */
    if (value(env, "DS4_WIN_VRAM_RESERVE_MIB") && (!to_number(value(env, "DS4_WIN_VRAM_RESERVE_MIB"), &f->reserve) || f->reserve < 0)) { *why = text(T("DS4_WIN_VRAM_RESERVE_MIB : un nombre de Mio.", "DS4_WIN_VRAM_RESERVE_MIB: a number of MiB.")); return 0; }
    if (net) { f->free = atoll(net); f->reserve = 0; if (f->total < f->free) f->total = f->free; }
    else f->free = f->free > f->reserve ? f->free - f->reserve : 0;
    return 1;
}

static int menu(const list *env, const char *here) {                         /* rank of the model, -1: none */
    int there[3], n = 0;
    for (int i = 0; i < 3; ++i) if (home_of(i, env, here)) there[n++] = i;
    printf("OrtariaCore\n\n");
    if (!n) {
        printf(T("Aucun modèle trouvé dans %s\nMettez-y les fichiers .gguf, puis relancez.\n", "No model found in %s\nPut the .gguf files there, then start again.\n"), or_else(env, "MODELS", in(here, "models")));
        return -1;
    }
    printf(T("Quel modèle ?\n", "Which model?\n"));
    for (int i = 0; i < n; ++i) printf("  %d  %s\n", i + 1, titles[there[i]]);
    printf(T("  0  quitter\nTapez le chiffre : ", "  0  quit\nType the number: "));
    fflush(stdout);
    for (;;) {
        const int k = key();
        if (k == '0' || k == 27 || k == 3 || k == EOF) { printf("\n"); return -2; }
        if (k > '0' && k <= '0' + n) { printf("%c\n\n", k); return there[k - '1']; }
    }
}
static void usage(void) {
    if (!french) fputs("ortaria <qwen4|nemochonk|glimmer> [model: file or folder] [port] [context] [-- other options of ds4-server]\n"
          "ortaria --print ...   only says the settings\n"
          "ortaria               choose among the models of the models folder\n", stderr);
    else fputs("ortaria <qwen4|nemochonk|glimmer> [modèle : fichier ou dossier] [port] [contexte] [-- autres options de ds4-server]\n"
          "ortaria --print ...   dit seulement les réglages\n"
          "ortaria               choisit parmi les modèles du dossier models\n", stderr);
}
static void speak(void) { const char *v = getenv("ORTARIA_LANG"); french = v && *v ? same(v, "fr", 2) : system_french(); }
static int run(int argc, char **argv) {
    plan p;
    facts f;
    int at = 1, print = 0, which = -1;
    memset(&p, 0, sizeof(p)); memset(&f, 0, sizeof(f));
    p.env = own_environment();
    f.here = or_else(&p.env, "ORTARIA_ENGINE", own_folder());
    if (at < argc && !strcmp(argv[at], "--print")) { print = 1; ++at; }
    if (at < argc && (!strcmp(argv[at], "-h") || !strcmp(argv[at], "--help"))) { usage(); return 0; }
    if (at >= argc) { which = menu(&p.env, f.here); if (which < 0) return which == -2 ? 0 : 1; }
    else {
        for (int i = 0; i < 3; ++i) if (same(argv[at], programs[i], 99)) which = i;
        if (which < 0) { fprintf(stderr, T(ME " : modèle « %s » inconnu\n", ME ": unknown model \"%s\"\n"), argv[at]); usage(); return 1; }
        ++at;
    }
    const char *word[3] = {NULL, NULL, NULL};
    for (int i = 0; i < 3 && at < argc && strcmp(argv[at], "--"); ++i) word[i] = argv[at++];
    if (at < argc && strcmp(argv[at], "--")) { fprintf(stderr, T(ME " : « %s » en trop ; les options de ds4-server viennent après --\n", ME ": \"%s\" is one too many; the options of ds4-server come after --\n"), argv[at]); return 1; }
    char *why = NULL;
    if (!look(&f, &p.env, &why)) { fprintf(stderr, ME " : %s\n", why); return 1; }
    const list before = own_environment();
    const int ok = choose(&f, &p, which, word[0], word[1], word[2]);
    if (p.said) fprintf(stderr, "%s\n", p.said);
    if (!ok) { fprintf(stderr, ME " : %s\n", p.refused); if (print && p.lack) printf("need %s %lld %lld\n", p.lack, p.need, p.left); return 1; }
    if (pretended >= 0 && !print) { fprintf(stderr, T(ME " : files= ne va qu'avec --print\n", ME ": files= goes with --print only\n")); return 1; }
    for (++at; at < argc; ++at) put(&p.args, argv[at]);
#ifdef _WIN32
    set(&p.env, "PATH", text("%s;%s", f.here, or_else(&p.env, "PATH", "")));
#endif
    if (!print) return start(&p);
    for (size_t i = 0; i < p.env.n; ++i) {
        int was = 0;
        for (size_t k = 0; k < before.n && !was; ++k) was = !strcmp(before.v[k], p.env.v[i]);
        if (!was && !same(p.env.v[i], "PATH=", 5)) printf("env %s\n", p.env.v[i]);
    }
    for (size_t i = 0; i < p.args.n; ++i) printf("arg %s\n", p.args.v[i]);
    return 0;
}

#ifndef MAIN
#define MAIN run
#endif
#ifdef IN_RUST                           /* cli/ has the main of the program: see cli/src/base/native.rs */
#ifdef _WIN32
#define ENTER const UINT page = GetConsoleOutputCP(); SetConsoleOutputCP(CP_UTF8)
#define LEAVE if (page) SetConsoleOutputCP(page)
#else
#define ENTER (void)system_french
#define LEAVE (void)own_window
#endif
int ortaria_command(int argc, char **argv, int fr);
int ortaria_launch(int argc, char **argv, int fr);
int ortaria_command(int argc, char **argv, int fr) { ENTER; french = fr; const int code = MAIN(argc, argv); fflush(NULL); LEAVE; return code; }
int ortaria_launch(int argc, char **argv, int fr) { ENTER; french = fr; (void)speak; const int code = run(argc, argv); fflush(NULL); LEAVE; return code; }
#elif defined(_WIN32)
int main(void) {
    int argc = 0;
    wchar_t **const w = CommandLineToArgvW(GetCommandLineW(), &argc);
    char **argv = get_memory(((size_t)argc + 1) * sizeof(*argv));
    for (int i = 0; i < argc; ++i) argv[i] = narrow(w[i]);
    const UINT page = GetConsoleOutputCP();
    SetConsoleOutputCP(CP_UTF8);
    speak();
    const int code = MAIN(argc, argv);
    if (own_window()) { fflush(stdout); fprintf(stderr, T("\nAppuyez sur une touche pour fermer.", "\nPress a key to close.")); (void)key(); }
    if (page) SetConsoleOutputCP(page);
    return code;
}
#else
int main(int argc, char **argv) { speak(); const int code = MAIN(argc, argv); (void)own_window; return code; }
#endif
