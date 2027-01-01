/* ortariacore: gets a model, starts it, says what is there, uninstalls.  The settings are those of launch.c, which is part of this program:
 * nothing of them is written again here.  The files, their sums and their addresses are in assets/models.txt.
 *
 *   ORTARIACORE_HOST=address     instead of https://huggingface.co, for the tests or a mirror
 *   MODELS=folder                where the models are; default: models, beside the folder of the engine
 *   and all the variables of launch.c
 * Downloads go through curl, which Windows has since 2018.  C99, no other library. */
#define ME "ortariacore"
#define MAIN command
static int command(int argc, char **argv);
#include "launch.c"
#ifdef IN_RUST
void ortaria_starting(const char *model, const char *version, const char *port);      /* `status` and `stop` will know this server */
#else
static void ortaria_starting(const char *model, const char *version, const char *port) { (void)model; (void)version; (void)port; }
#endif
#ifdef _WIN32
#include <direct.h>
#else
#include <errno.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#endif

#define DRIVER_MIN 580
#define CUDA_MIN 806             /* RTX 3000: the oldest chip that the engine is compiled for */
#ifndef VERSION
#define VERSION "1.2.2"
#endif

/* ---- files ---- */
#ifdef _WIN32
static FILE *open_file(const char *p, const char *how) { return _wfopen(wide(p), wide(how)); }
static int make_folder(const char *p) { return !_wmkdir(wide(p)) || folder_there(p); }
static int erase(const char *p) { return DeleteFileW(wide(p)); }
static int erase_empty(const char *p) { return RemoveDirectoryW(wide(p)); }
static int move(const char *a, const char *b) { return MoveFileExW(wide(a), wide(b), MOVEFILE_REPLACE_EXISTING); }
static num disk_left(const char *p) { ULARGE_INTEGER n; return GetDiskFreeSpaceExW(wide(p), &n, NULL, NULL) ? (num)(n.QuadPart >> 20) : -1; }
static int tool(const list *a) {                                             /* waits for it; its code, or 127 */
    STARTUPINFOW s;
    PROCESS_INFORMATION child;
    DWORD code = 127;
    memset(&s, 0, sizeof(s)); s.cb = sizeof(s);
    if (!CreateProcessW(NULL, command_line(a), NULL, NULL, TRUE, 0, NULL, NULL, &s, &child)) return 127;
    WaitForSingleObject(child.hProcess, INFINITE); GetExitCodeProcess(child.hProcess, &code);
    CloseHandle(child.hThread); CloseHandle(child.hProcess);
    return (int)code;
}
static int erase_all(const char *p) { list a = {0}; put(&a, "cmd.exe"); put(&a, "/d"); put(&a, "/c"); put(&a, "rmdir"); put(&a, "/s"); put(&a, "/q"); put(&a, p); (void)tool(&a); return !folder_there(p); }
#else
static FILE *open_file(const char *p, const char *how) { return fopen(p, how); }
static int make_folder(const char *p) { return !mkdir(p, 0755) || folder_there(p); }
static int erase(const char *p) { return !unlink(p); }
static int erase_empty(const char *p) { return !rmdir(p); }
static int move(const char *a, const char *b) { return !rename(a, b); }
static num disk_left(const char *p) { struct statvfs s; return statvfs(p, &s) ? -1 : (num)(s.f_bavail / 1024 * s.f_frsize / 1024); }
static int tool(const list *a) {
    int code = 0;
    fflush(NULL);
    const pid_t p = fork();
    if (!p) { execvp(a->v[0], a->v); _exit(127); }
    while (p > 0 && waitpid(p, &code, 0) < 0 && errno == EINTR) { }
    return p > 0 && WIFEXITED(code) ? WEXITSTATUS(code) : 127;
}
static int erase_all(const char *p) { list a = {0}; put(&a, "rm"); put(&a, "-rf"); put(&a, "--"); put(&a, p); return !tool(&a); }
#endif
static num ram_all(void) {                                                   /* MiB in the computer; RAM_TOTAL_MIB=n: another figure, for the tests */
    const char *const told = getenv("RAM_TOTAL_MIB");
    if (told) return atoll(told);
#ifdef _WIN32
    MEMORYSTATUSEX m;
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? (num)(m.ullTotalPhys >> 20) : 0;
#else
    return (num)(sysconf(_SC_PHYS_PAGES) / 1024 * (sysconf(_SC_PAGESIZE) / 1024));
#endif
}
static int fail(const char *f, ...) { va_list a; va_start(a, f); fprintf(stderr, ME ": %s\n", vtext(f, a)); va_end(a); return 1; }

static int sum_of(const char *path, char out[65]) {                          /* SHA-256, FIPS 180-4 */
    static const uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    enum { ROOM = 1 << 20 };
    unsigned char *const b = get_memory(ROOM + 128);
    FILE *const f = open_file(path, "rb");
    if (!f) { free(b); return 0; }
    uint64_t all = 0;
    for (int last = 0; !last;) {
        size_t n = fread(b, 1, ROOM, f);
        all += n;
        if (n < ROOM) {
            last = 1;
            b[n++] = 0x80;
            while (n % 64 != 56) b[n++] = 0;
            for (int i = 7; i >= 0; --i) b[n++] = (unsigned char)(all * 8 >> (8 * i));
        }
        for (const unsigned char *p = b; p < b + n; p += 64) {
            uint32_t w[64], v[8];
            for (int i = 0; i < 16; ++i) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
#define R(x, k) ((x) >> (k) | (x) << (32 - (k)))
            for (int i = 16; i < 64; ++i) w[i] = w[i - 16] + (R(w[i - 15], 7) ^ R(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] + (R(w[i - 2], 17) ^ R(w[i - 2], 19) ^ w[i - 2] >> 10);
            memcpy(v, h, sizeof(v));
            for (int i = 0; i < 64; ++i) {
                const uint32_t x = v[7] + (R(v[4], 6) ^ R(v[4], 11) ^ R(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + K[i] + w[i];
                const uint32_t y = (R(v[0], 2) ^ R(v[0], 13) ^ R(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
                memmove(v + 1, v, 7 * sizeof(*v)); v[4] += x; v[0] = x + y;
            }
#undef R
            for (int i = 0; i < 8; ++i) h[i] += v[i];
        }
    }
    const int ok = !ferror(f);
    fclose(f); free(b);
    for (int i = 0; i < 8; ++i) snprintf(out + 8 * i, 9, "%08x", (unsigned)h[i]);
    return ok;
}

/* ---- what can be had: assets/models.txt ---- */
typedef struct { char model[16], version[16], name[128], sum[65], url[400]; num bytes; } item;
static item *items; static int n_items;
static num experts[2];                                                       /* NemoChonk normal, compact: MiB */
static int read_table(const char *here) {
    FILE *f = open_file(in(in(here, "assets"), "models.txt"), "r");
    char line[1024], model[16], version[16];
    if (!f) return fail(T("%s manque : réinstallez OrtariaCore.", "%s is missing: install OrtariaCore again."), in(in(here, "assets"), "models.txt")), 0;
    items = get_memory(64 * sizeof(*items));
    while (fgets(line, sizeof(line), f) && n_items < 64) {
        item *const i = &items[n_items];
        num n;
        if (sscanf(line, "file %15s %15s %127s %lld %64s %399s", i->model, i->version, i->name, &i->bytes, i->sum, i->url) == 6) ++n_items;
        else if (sscanf(line, "experts %15s %15s %lld", model, version, &n) == 3) experts[!strcmp(version, "compact")] = n;
    }
    fclose(f);
    return n_items > 0;
}
/* The versions of a model, the best first. */
static const char *const versions[3][4] = {{"-", NULL}, {"normal", "compact", NULL}, {"24", "16", "12", NULL}};
static int is_of(const item *i, int which, const char *version) { return !strcmp(i->model, programs[which]) && !strcmp(i->version, version); }
static const item *main_of(int which, const char *version) { for (int i = 0; i < n_items; ++i) if (is_of(&items[i], which, version)) return &items[i]; return NULL; }
static char *called(int which, const char *version) {
    return which == 0 ? text("Qwen4") : which == 1 ? text(!strcmp(version, "compact") ? T("NemoChonk compact", "NemoChonk, compact") : "NemoChonk") : text(T("Glimmer %s Go", "Glimmer %s GB"), version);
}
static const char *hint(int which, const char *version) { return which == 0 ? "qwen4" : text("%s %s", programs[which], version); }

/* ---- where things are ---- */
static const char *here, *root, *models;                                     /* folder of ds4-server; of the installation; of the models */
static list own_env;
static int installed;                                                        /* by install.sh or install.ps1: they leave a mark */
static void places(void) {
    own_env = own_environment();
    here = or_else(&own_env, "ORTARIA_ENGINE", own_folder());
    root = folder_of(here);
    installed = file_bytes(in(root, ".ortariacore")) >= 0;
    if (!installed) root = here;
    models = or_else(&own_env, "MODELS", in(root, "models"));
}
static char *folder_for(int which) { char *d = home_of(which, &own_env, root); return d ? d : in(models, programs[which]); }
static int there(int which, const char *version) {
    const char *d = folder_for(which);
    for (int i = 0; i < n_items; ++i) if (is_of(&items[i], which, version) && file_bytes(in(d, items[i].name)) != items[i].bytes) return 0;
    return 1;
}

/* ---- the card ---- */
static int card(char **said) {                                               /* 0: the engine cannot run on it, or there is none */
    const char *id = or_else(&own_env, "CUDA_VISIBLE_DEVICES", "0");
    if (value(&own_env, "ORTARIA_SIMULATE") || value(&own_env, "VRAM_FREE_MIB")) { *said = text("simulated"); return 1; }
    char *out = nvidia_smi(text("--query-gpu=driver_version,memory.total,name --format=csv,noheader,nounits -i %s", id)), name[128];
    int driver = 0, major = 0, minor = 0;
    num total = 0;
    if (!out || sscanf(out, "%d%*[^,], %lld, %127[^\r\n]", &driver, &total, name) != 3) {
        *said = text(T("Aucune carte NVIDIA ne répond.  OrtariaCore demande une GeForce RTX 3000, 4000 ou 5000 et le pilote NVIDIA %d ou plus : https://www.nvidia.com/drivers",
                       "No NVIDIA card answers.  OrtariaCore needs a GeForce RTX 3000, 4000 or 5000 and the NVIDIA driver %d or newer: https://www.nvidia.com/drivers"), DRIVER_MIN);
        return 0;
    }
    if (driver < DRIVER_MIN) {
        *said = text(T("%s : le pilote NVIDIA %d est trop ancien, il faut la version %d ou plus : https://www.nvidia.com/drivers", "%s: the NVIDIA driver %d is too old, version %d or newer is needed: https://www.nvidia.com/drivers"), name, driver, DRIVER_MIN);
        return 0;
    }
    out = nvidia_smi(text("--query-gpu=compute_cap --format=csv,noheader -i %s", id));
    if (out && sscanf(out, "%d.%d", &major, &minor) == 2 && major * 100 + minor < CUDA_MIN) {
        *said = text(T("%s : carte trop ancienne, il faut une GeForce RTX 3000, 4000 ou 5000.", "%s: this card is too old, a GeForce RTX 3000, 4000 or 5000 is needed."), name);
        return 0;
    }
    *said = text(T("%s, %lld Mio, pilote %d", "%s, %lld MiB, driver %d"), name, total, driver);
    return 1;
}

/* ---- which version ---- */
/* What NemoChonk takes in RAM, MiB: the count of ds4_m5_memory.h, made before the engine is there.  `full`: with nothing given up but the second
 * copies; else the least, with all that the engine can give up.  The share of the card is the one that launch.c has just chosen. */
static num nemo_ram(const plan *p, num all, int full) {
    num pool = 0, most = 0;
    (void)to_number(value(&p->env, "DS4_M5_POOL_MIB"), &pool);
    if (!to_number(value(&p->env, "DS4_M5_POOL_MAX_MIB"), &most) || most < pool) most = pool;
    if (pool > all) pool = all;
    if (most > all) most = all;
    const num lent = strcmp(or_else(&p->env, "DS4_M5_LEND", "0"), "0") ? 250 : 0;               /* a copy of each place that is lent */
    const num always = 60 + 384 + 614 + 512 + lent;                                             /* buffers, work, the server itself, what is never taken from the machine */
    return full ? all - pool + always + 816 + 27 * atoll(or_else(&p->env, "DS4_M5_MILESTONES", "0")) + atoll(or_else(&p->env, "REQUEST_MB", "0")) : all - most + always + 64;
}
typedef struct { plan p; int ok; num ram, comfort; } trial;
/* The settings of launch.c for one version.  idle: as if the card had nothing else to do, and the files were there. */
static trial try_version(const facts *pc, int which, const char *version, const char *file, int idle, const char *port, const char *ctx) {
    trial t;
    facts f = *pc;
    memset(&t, 0, sizeof(t));
    for (size_t i = 0; i < own_env.n; ++i) put(&t.p.env, own_env.v[i]);
    set(&t.p.env, "ORTARIA_FIT", "1");
    if (!file) set(&t.p.env, "MODELS", folder_for(which));
    keep_or(&t.p.env, "KEEP", in(root, "conversations"));
    if (which == 2) set(&t.p.env, "GLIMMER_SIZE", version);
    if (idle) {
        const num most = f.total - f.reserve - 480;                          /* 480: what a GeForce of 16 GB keeps with nothing running */
        if (f.free < most) f.free = most;
        pretended = main_of(which, version)->bytes / 1073741824;
    }
    if (!file) file = which == 2 ? folder_for(which) : in(folder_for(which), main_of(which, version)->name);
    t.ok = choose(&f, &t.p, which, file, port ? port : "8080", ctx);
    pretended = -1;
    if (which == 1 && t.ok) {
        const int compact = !strcmp(version, "compact");
        t.ram = nemo_ram(&t.p, experts[compact], 0); t.comfort = nemo_ram(&t.p, experts[compact], 1);
        /* nemo_file: the larger weights are for the cards of 16 GB and more */
        if (!compact && f.free < 14000) { t.ok = 0; t.p.refused = text(T("Cette version demande une carte de 16 Go.", "This version needs a card of 16 GB.")); }
    }
    return t;
}
/* The best version that fits: rank in versions[which], -1: none, and why is the last refusal.  NemoChonk normal only with all the RAM it likes: with
 * less, the compact one has room for the copies that make it fast. */
static int best(const facts *pc, int which, int only_there, const char *port, const char *ctx, trial *t) {
    int fallback = -1;
    trial kept;
    memset(&kept, 0, sizeof(kept)); memset(t, 0, sizeof(*t));
    for (int v = 0; versions[which][v]; ++v) {
        if (only_there && !there(which, versions[which][v])) continue;
        trial now = try_version(pc, which, versions[which][v], NULL, !only_there, port, ctx);
        if (which == 2 && !only_there && now.ok && pc->total < glimmers[v].least_total) { now.ok = 0; now.p.refused = text(T("Glimmer demande une carte de 12 Go au moins.", "Glimmer needs a card of 12 GB or more.")); }
        if (now.ok && (which != 1 || pc->ram >= now.comfort)) { *t = now; return v; }
        if (now.ok || fallback < 0) { fallback = now.ok ? v : fallback; kept = now; }
    }
    *t = kept;
    return fallback;
}
static int version_named(int which, const char *s) { for (int v = 0; s && versions[which][v]; ++v) if (same(s, versions[which][v], 99)) return v; return -1; }

/* ---- get ---- */
static const char *gigas(num bytes) { char *s = text(T("%.1f Go", "%.1f GB"), (double)bytes / 1e9), *c = french ? strchr(s, '.') : NULL; if (c) *c = ','; return s; }
static int fetch(const item *i, const char *dir) {
    char *const to = in(dir, i->name), *const part = text("%s.part", to), sum[65];
    if (file_bytes(to) == i->bytes) { printf(T("%s : déjà là\n", "%s: already there\n"), i->name); return 1; }
    const char *url = i->url, *host = value(&own_env, "ORTARIACORE_HOST"), *path = strstr(url, "://");
    if (host && path && (path = strchr(path + 3, '/'))) url = text("%s%s", host, path);
    printf(T("%s, %s\n", "%s, %s\n"), i->name, gigas(i->bytes)); fflush(stdout);
    if (file_bytes(part) > i->bytes) erase(part);
    for (int again = 0; file_bytes(part) != i->bytes; ++again) {
        list a = {0};
        const char *const w[] = {"curl" EXE, "-fL", "--progress-bar", "--retry", "8", "--retry-delay", "3", "--connect-timeout", "30", "--speed-limit", "1000", "--speed-time", "60", "-C", "-", "-o", part, url};
        for (size_t k = 0; k < sizeof(w) / sizeof(*w); ++k) put(&a, w[k]);
        const num had = file_bytes(part);
        const int code = tool(&a);
        if (file_bytes(part) == i->bytes) break;
        if (code == 127) return fail(T("Il faut le programme curl.  Sous Ubuntu : sudo apt install curl", "The program curl is needed.  On Ubuntu: sudo apt install curl")), 0;
        if (code == 33 && had > 0) { erase(part); if (!again) continue; }                       /* the server cannot go on from the middle */
        if (code && file_bytes(part) > had && again < 20) continue;                             /* cut, but it went further: go on */
        return fail(T("Téléchargement interrompu.  Relancez la même commande : il reprendra où il en est.", "The download stopped.  Run the same command again: it goes on from there.")), 0;
    }
    printf(T("  vérification...\n", "  checking...\n")); fflush(stdout);
    if (!sum_of(part, sum) || strcmp(sum, i->sum)) { erase(part); return fail(T("%s : le fichier reçu n'est pas le bon, il est effacé.  Relancez la commande.", "%s: the file received is not the right one, it is erased.  Run the command again."), i->name), 0; }
    return move(part, to) ? 1 : (fail(T("Impossible d'écrire %s", "Cannot write %s"), to), 0);
}
static int get(int which, const char *asked) {
    facts f;
    char *why = NULL, *said;
    trial t;
    memset(&f, 0, sizeof(f)); f.here = here;
    int v = version_named(which, asked);
    if (asked && v < 0) return fail(T("Version inconnue : %s", "Unknown version: %s"), asked);
    if (v < 0) {                                                             /* chosen from the card and the RAM; a version that is named is not judged */
        if (!card(&said)) return fail("%s", said);
        if (!look(&f, &own_env, &why)) return fail("%s", why);
        v = best(&f, which, 0, NULL, NULL, &t);
        if (v < 0 && t.p.lack && !strcmp(t.p.lack, "ram")) { v = 0; fprintf(stderr, "%s\n", t.p.refused); }           /* programs can be closed later */
        else if (v < 0) return fail("%s", t.p.refused);
        if (which == 1) {
            printf(T("Carte : %lld Mio.  RAM libre : %lld Mio.\n", "Card: %lld MiB.  Free RAM: %lld MiB.\n"), f.total, f.ram);
            trial n = try_version(&f, 1, "normal", NULL, 1, NULL, NULL);
            if (v == 1 && n.ok) printf(T("La version normale est à l'aise avec %lld Mio de RAM libre : voici la compacte, plus légère.\n", "The normal version is at ease with %lld MiB of free RAM: here is the compact one, which is lighter.\n"), n.comfort);
            const num all = ram_all();                                       /* 1500: what a system keeps with everything closed, supposed */
            if (all > 0 && all < t.ram + 1500) return fail(T("Cet ordinateur a %lld Mio de RAM : NemoChonk en demande environ %lld de libres avec cette carte.  Prenez plutôt : ortariacore get qwen4", "This computer has %lld MiB of RAM: NemoChonk needs about %lld of them free with this card.  Take this instead: ortariacore get qwen4"), all, t.ram);
            if (f.ram < t.ram) fprintf(stderr, T("Attention : il faut environ %lld Mio de RAM libre pour la lancer.  Il faudra fermer des programmes.\n", "Beware: about %lld MiB of free RAM are needed to start it.  Some programs will have to be closed.\n"), t.ram);
        }
    }
    const char *const version = versions[which][v], *const dir = folder_for(which);
    if (!make_folder(models) || !make_folder(dir)) return fail(T("Impossible de créer %s", "Cannot make %s"), dir);
    num left = 0;
    for (int i = 0; i < n_items; ++i) if (is_of(&items[i], which, version) && file_bytes(in(dir, items[i].name)) != items[i].bytes) {
        const num part = file_bytes(text("%s.part", in(dir, items[i].name)));
        left += items[i].bytes - (part > 0 ? part : 0);
    }
    printf(T("%s : %s à télécharger dans %s\n", "%s: %s to download into %s\n"), called(which, version), gigas(left), dir);
    const num disk = disk_left(dir);
    if (disk >= 0 && disk < (left >> 20) + 1024) return fail(T("Pas assez de place : %s libres.  MODELS=dossier : ailleurs.", "Not enough room on the disk: %s free.  MODELS=folder: somewhere else."), gigas(disk << 20));
    for (int i = 0; i < n_items; ++i) if (is_of(&items[i], which, version) && !fetch(&items[i], dir)) return 1;
    printf(T("%s est prêt.  Pour le lancer : ortariacore run %s\n", "%s is ready.  To start it: ortariacore run %s\n"), called(which, version), programs[which]);
    return 0;
}

/* ---- run ---- */
static int start_model(int which, int argc, char **argv) {
    facts f;
    trial t;
    char *why = NULL, *said;
    const char *word[3] = {NULL, NULL, NULL};                                /* file or version, port, context */
    int at = 0, n = 1, print = 0, v;
    memset(&f, 0, sizeof(f)); f.here = here;
    if (at < argc && !strcmp(argv[at], "--print")) { print = 1; ++at; }
    if (at < argc && strcmp(argv[at], "--") && strspn(argv[at], "0123456789") != strlen(argv[at])) word[0] = argv[at++];
    else if (at < argc && which == 2 && version_named(2, argv[at]) >= 0) word[0] = argv[at++];
    for (; at < argc && strcmp(argv[at], "--"); ++at) { if (n > 2) return fail(T("« %s » en trop ; les options de ds4-server viennent après --", "\"%s\" is one too many; the options of ds4-server come after --"), argv[at]); word[n++] = argv[at]; }
    if (!card(&said)) return fail("%s", said);
    if (!look(&f, &own_env, &why)) return fail("%s", why);
    v = version_named(which, word[0]);
    if (word[0] && v < 0) t = try_version(&f, which, which == 1 && kind_in(file_name(word[0]), "IQ2_XXS") ? "compact" : which == 2 ? "" : versions[which][0], word[0], 0, word[1], word[2]);
    else {
        int any = v >= 0 && there(which, versions[which][v]);
        for (int k = 0; v < 0 && versions[which][k]; ++k) any |= there(which, versions[which][k]);
        if (!any) return fail(T("%s n'est pas là, ou pas en entier.  D'abord : ortariacore get %s", "%s is not there, or not whole.  First: ortariacore get %s"), titles[which], v >= 0 ? hint(which, versions[which][v]) : programs[which]);
        if (v >= 0) t = try_version(&f, which, versions[which][v], NULL, 0, word[1], word[2]);
        else v = best(&f, which, 1, word[1], word[2], &t);
    }
    if (t.p.said) fprintf(stderr, "%s\n", t.p.said);
    if (!t.ok) return fail("%s", t.p.refused);
    if (which == 1 && f.ram < t.ram) fprintf(stderr, T("Attention : %lld Mio de RAM libre, il en faut environ %lld.  Fermez des programmes si le moteur s'arrête.\n", "Beware: %lld MiB of RAM free, about %lld needed.  Close some programs if the engine stops.\n"), f.ram, t.ram);
    for (++at; at < argc; ++at) put(&t.p.args, argv[at]);
#ifdef _WIN32
    set(&t.p.env, "PATH", text("%s;%s", f.here, or_else(&t.p.env, "PATH", "")));
#else
    const char *more = value(&t.p.env, "LD_LIBRARY_PATH");                   /* the libraries of NVIDIA that come with the engine */
    if (folder_there(in(here, "lib"))) set(&t.p.env, "LD_LIBRARY_PATH", more ? text("%s:%s", in(here, "lib"), more) : in(here, "lib"));
#endif
    if (print) { for (size_t i = 0; i < t.p.args.n; ++i) printf("%s%s", i ? " " : "", t.p.args.v[i]); printf("\n"); return 0; }
    const char *port = word[1] ? word[1] : "8080";
    fprintf(stderr, T("Le modèle se charge, une minute environ.  Adresse pour vos programmes : http://127.0.0.1:%s/v1   Ctrl+C : arrêter.\n", "The model is loading, about a minute.  Address for your programs: http://127.0.0.1:%s/v1   Ctrl+C: stop.\n"), port);
    fflush(stderr);
    ortaria_starting(programs[which], v >= 0 ? versions[which][v] : "", port);
    return start(&t.p);
}

/* ---- list, doctor ---- */
static int list_models(void) {
    for (int w = 0; w < 3; ++w) for (int v = 0; versions[w][v]; ++v) {
        num all = 0, have = 0;
        for (int i = 0; i < n_items; ++i) if (is_of(&items[i], w, versions[w][v])) {
            const num n = file_bytes(in(folder_for(w), items[i].name)), part = file_bytes(text("%s.part", in(folder_for(w), items[i].name)));
            all += items[i].bytes; have += n == items[i].bytes ? n : part > 0 ? part : 0;
        }
        const char *const own = in(folder_for(w), main_of(w, versions[w][v])->name);      /* the versions of a model share their small files */
        if (file_bytes(own) < 0 && file_bytes(text("%s.part", own)) < 0) have = 0;
        const char *const state = have == all ? T("prêt", "ready") : have ? text(T("%s reçus", "%s received"), gigas(have)) : "-";
        printf("%-20s %9s   %-16s ortariacore %s %s\n", called(w, versions[w][v]), gigas(all), state, have == all ? "run" : "get", hint(w, versions[w][v]));
    }
    printf(T("\nDossier : %s\n", "\nFolder: %s\n"), models);
    return 0;
}
static int doctor(void) {
    facts f;
    char *said = NULL, *why = NULL;
    memset(&f, 0, sizeof(f)); f.here = here;
    printf("OrtariaCore %s   %s\n", VERSION, here);
    int bad = !card(&said);
    printf(T("Carte    %s  %s\n", "Card     %s  %s\n"), bad ? "!!" : "ok", said);
    if (!bad && look(&f, &own_env, &why)) printf(T("Mémoire      %lld Mio libres sur la carte (sur %lld), %lld Mio de RAM libre\n", "Memory       %lld MiB free on the card (of %lld), %lld MiB of RAM free\n"), f.free, f.total, f.ram);
    list a = {0};
#ifdef _WIN32
    put(&a, in(here, "ds4-server.exe"));
#else
    put(&a, "env"); put(&a, text("LD_LIBRARY_PATH=%s", in(here, "lib"))); put(&a, "sh"); put(&a, "-c"); put(&a, "exec \"$0\" --help > /dev/null 2>&1"); put(&a, in(here, "ds4-server"));
#endif
#ifdef _WIN32
    const int code = output_of(wide(a.v[0]), "--help") ? 0 : 1;
#else
    const int code = tool(&a);
#endif
    printf(T("Moteur   %s  ds4-server %s\n", "Engine   %s  ds4-server %s\n"), code ? "!!" : "ok", code ? T("ne démarre pas", "does not start") : T("démarre", "starts"));
    list c = {0};
    put(&c, "curl" EXE); put(&c, "-s"); put(&c, "-o"); put(&c, "-"); put(&c, "file:///");
    const int curl = tool(&c) != 127;
    printf("curl     %s\n", curl ? "ok" : T("!!  absent : il sert à télécharger", "!!  missing: it is what downloads"));
    const num disk = disk_left(folder_there(models) ? models : root);
    printf(T("Disque       %s libres\n\n", "Disk         %s free\n\n"), gigas(disk << 20));
    list_models();
    return bad || code || !curl;
}

/* ---- uninstall ---- */
static int ask(const char *question) {
    char line[64];
    printf("%s ", question); fflush(stdout);
    return fgets(line, sizeof(line), stdin) && (low((unsigned char)*line) == 'y' || low((unsigned char)*line) == 'o');
}
#ifdef _WIN32
static void leave_path(void) {                                               /* our folder leaves the PATH of the user, whose other words stay as they were */
    HKEY k;
    DWORD kind = 0, n = 0;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, L"Environment", 0, KEY_READ | KEY_WRITE, &k)) return;
    if (!RegQueryValueExW(k, L"Path", NULL, &kind, NULL, &n) && (kind == REG_SZ || kind == REG_EXPAND_SZ)) {
        wchar_t *const was = get_memory(n + 4), *const now = get_memory(n + 4), *const ours = wide(here);
        int gone = 0;
        if (!RegQueryValueExW(k, L"Path", NULL, NULL, (BYTE *)was, &n)) {
            for (wchar_t *w = was, *end; *w; w = end) {
                end = wcschr(w, L';');
                if (end) *end++ = 0; else end = w + wcslen(w);
                if (!_wcsicmp(w, ours)) { gone = 1; continue; }
                if (*now) wcscat(now, L";");
                wcscat(now, w);
            }
            if (gone) RegSetValueExW(k, L"Path", 0, kind, (const BYTE *)now, (DWORD)((wcslen(now) + 1) * sizeof(*now)));
        }
    }
    RegCloseKey(k);
    SendMessageTimeoutW(HWND_BROADCAST, WM_SETTINGCHANGE, 0, (LPARAM)L"Environment", SMTO_ABORTIFHUNG, 2000, NULL);
}
#endif
static void forget_all(void) {                                               /* what the program in cli/ keeps beside the engine: its settings, its state, its logs */
    static const char *const files[] = {"config.json", "run.json", "performance.json", "lock", "update.json"}, *const folders[] = {"conversations", "logs", ".new", ".before"};
    for (size_t i = 0; i < sizeof(files) / sizeof(*files); ++i) (void)erase(in(root, files[i]));
    for (size_t i = 0; i < sizeof(folders) / sizeof(*folders); ++i) if (folder_there(in(root, folders[i]))) (void)erase_all(in(root, folders[i]));
    /* The file that tells the application where we are: only when it speaks of this installation. */
#ifdef _WIN32
    const char *const top = value(&own_env, "APPDATA");
    const char *const dir = top ? in(top, "OrtariaCore") : NULL;
#else
    const char *const top = value(&own_env, "XDG_CONFIG_HOME"), *const home = value(&own_env, "HOME");
    const char *const dir = top && *top == '/' ? in(top, "ortariacore") : home ? in(in(home, ".config"), "ortariacore") : NULL;
#endif
    char line[4096] = "";
    FILE *const f = dir ? open_file(in(dir, "location"), "rb") : NULL;
    if (!f) return;
    if (!fgets(line, sizeof(line), f)) *line = 0;
    fclose(f);
    line[strcspn(line, "\r\n")] = 0;
    if (!strcmp(line, root)) { (void)erase(in(dir, "location")); (void)erase_empty(dir); }
}
static int uninstall(int argc, char **argv) {
    int yes = 0, drop = -1;
    for (int i = 0; i < argc; ++i) {
        if (!strcmp(argv[i], "--yes")) yes = 1;
        else if (!strcmp(argv[i], "--keep-models")) drop = 0;
        else if (!strcmp(argv[i], "--delete-models")) drop = 1;
        else return fail("uninstall [--yes] [--keep-models | --delete-models]");
    }
    if (!installed) return fail(T("Ce dossier n'a pas été mis par l'installeur : il suffit de l'effacer.  %s", "This folder was not put there by the installer: just delete it.  %s"), here);
    num size = 0;
    for (int w = 0; w < 3; ++w) { const char *d = in(models, programs[w]); const list l = names_in(d); for (size_t i = 0; i < l.n; ++i) size += file_bytes(in(d, l.v[i])); }
    if (!yes && !ask(T("Désinstaller OrtariaCore ? (o/n)", "Uninstall OrtariaCore? (y/n)"))) { printf(T("Rien n'a changé.\n", "Nothing has changed.\n")); return 0; }
    if (size > 0 && drop < 0) drop = !yes && ask(text(T("Effacer aussi les modèles, %s dans %s ? (o/n)", "Delete the models too, %s in %s? (y/n)"), gigas(size), models));
    if (drop == 1) {
        for (int w = 0; w < 3; ++w) {                                        /* our files by their names: what someone else put there stays */
            const char *d = in(models, programs[w]);
            for (int i = 0; i < n_items; ++i) if (!strcmp(items[i].model, programs[w])) { (void)erase(in(d, items[i].name)); (void)erase(text("%s.part", in(d, items[i].name))); }
            (void)erase_empty(d);
        }
        (void)erase_empty(models);
    } else if (size > 0) printf(T("Les modèles restent dans %s\n", "The models stay in %s\n"), models);
    forget_all();
#ifdef _WIN32
    leave_path();
    (void)erase(in(root, ".ortariacore"));
    /* A program cannot erase itself: another one does, once this one has ended. */
    STARTUPINFOW s;
    PROCESS_INFORMATION child;
    memset(&s, 0, sizeof(s)); s.cb = sizeof(s);
    wchar_t *line = wide(text("cmd.exe /d /c \"ping -n 3 127.0.0.1 >nul & rmdir /s /q \"%s\" & rmdir \"%s\"\"", here, root));
    if (!CreateProcessW(NULL, line, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, wide(folder_of(root)), &s, &child)) return fail(T("Effacez vous-même %s", "Please delete %s yourself"), here);
#else
    const char *const link = in(in(in(or_else(&own_env, "HOME", ""), ".local"), "bin"), "ortariacore");
    char to[4096];
    const ssize_t n = readlink(link, to, sizeof(to) - 1);
    if (n > 0) { to[n] = 0; if (!strcmp(to, in(here, "ortariacore"))) (void)erase(link); }
    if (!erase_all(here)) return fail(T("Impossible d'effacer %s", "Cannot delete %s"), here);
    (void)erase(in(root, ".ortariacore")); (void)erase_empty(root);
#endif
    printf(T("OrtariaCore est désinstallé.\n", "OrtariaCore is uninstalled.\n"));
    return 0;
}

static int help(int code) {
    fputs(T("OrtariaCore " VERSION ", un moteur d'IA sur votre ordinateur\n\n"
            "  ortariacore get qwen4|nemochonk|glimmer    télécharge le modèle, dans la version qui va à votre carte et à votre RAM\n"
            "  ortariacore run <modèle> [port] [contexte] le lance ; adresse : http://127.0.0.1:8080/v1\n"
            "  ortariacore list                           les modèles et leurs versions\n"
            "  ortariacore doctor                         vérifie la carte, le pilote, le moteur et le disque\n"
            "  ortariacore uninstall                      désinstalle, et demande quoi faire des modèles\n\n"
            "Une version précise : ortariacore get nemochonk compact.  Voir les réglages sans lancer : ortariacore run <modèle> --print\n"
            "Autres options du moteur : ortariacore run <modèle> -- --cors\n",
            "OrtariaCore " VERSION ", an AI engine on your computer\n\n"
            "  ortariacore get qwen4|nemochonk|glimmer    downloads the model, in the version for your card and your RAM\n"
            "  ortariacore run <model> [port] [context]   starts it; address: http://127.0.0.1:8080/v1\n"
            "  ortariacore list                           the models and their versions\n"
            "  ortariacore doctor                         checks the card, the driver, the engine and the disk\n"
            "  ortariacore uninstall                      uninstalls, and asks what to do with the models\n\n"
            "One version: ortariacore get nemochonk compact.  To see the settings without starting: ortariacore run <model> --print\n"
            "Other options of the engine: ortariacore run <model> -- --cors\n"), code ? stderr : stdout);
    return code;
}
static int command(int argc, char **argv) {
    const char *const what = argc > 1 ? argv[1] : "help";
    if (!strcmp(what, "help") || !strcmp(what, "--help") || !strcmp(what, "-h")) return help(0);
    if (!strcmp(what, "version") || !strcmp(what, "--version")) { printf("OrtariaCore " VERSION "\n"); return 0; }
    places();
    if (!read_table(here)) return 1;
    if (!strcmp(what, "list")) return list_models();
    if (!strcmp(what, "doctor")) return doctor();
    if (!strcmp(what, "uninstall")) return uninstall(argc - 2, argv + 2);
    const int getting = !strcmp(what, "get");
    if (!getting && strcmp(what, "run")) return help(1);
    for (int w = 0; w < 3 && argc > 2; ++w) if (same(argv[2], programs[w], 99)) {
        if (getting && argc > 4) return help(1);
        return getting ? get(w, argc > 3 ? argv[3] : NULL) : start_model(w, argc - 3, argv + 3);
    }
    return help(1);
}
