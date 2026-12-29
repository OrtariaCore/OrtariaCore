/* The trial of a Windows PC: started by essai.ps1 once the programs are built.  Every step has a time limit, everything is kept, and the
 * same command goes on where it stopped: a step that went well with the same command and settings is not done again.
 *   essai --poids DIR --sortie DIR [--ici DIR] [--modeles "qwen4 nemochonk glimmer"] [--duree SECONDS] [--refaire "step step"] [--essentiel]
 * It installs nothing and changes no setting of the PC; the card is only read (nvidia-smi).  Results: SORTIE\BILAN.txt.
 * Ends with 0: done, 1: something could not run, 2: a wrong result, which stops everything, 3: no time left, start it again.
 * No shell here on purpose: this file runs under Wine too, with stand-ins for the programs of the card (tests/test_essai.py). */
#define WIN32_LEAN_AND_MEAN
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <wchar.h>
enum { PATHS = 2048, ENVS = 32 };
typedef long long num;

/* ---- text: UTF-8 inside, UTF-16 at the doors of Windows ---- */
static void out_of_memory(void) { fputs("essai : plus de mémoire\n", stderr); exit(1); }
static void *room(size_t n) { void *p = calloc(1, n ? n : 1); if (!p) out_of_memory(); return p; }
static wchar_t *wide(const char *s) { const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0); wchar_t *w = room((size_t)n * sizeof(*w)); MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n); return w; }
static char *narrow(const wchar_t *w) { const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL); char *s = room((size_t)n); WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL); return s; }
static char *vtext(const char *f, va_list a) {
    va_list b; va_copy(b, a);
    const int n = vsnprintf(NULL, 0, f, b); va_end(b);
    char *s = room((size_t)(n < 0 ? 0 : n) + 1);
    if (n > 0) vsnprintf(s, (size_t)n + 1, f, a);
    return s;
}
static char *text(const char *f, ...) { va_list a; va_start(a, f); char *s = vtext(f, a); va_end(a); return s; }
static FILE *file(const char *path, const wchar_t *how) { wchar_t *w = wide(path); FILE *f = _wfopen(w, how); free(w); return f; }
static num size_of(const char *path) {
    WIN32_FILE_ATTRIBUTE_DATA d; wchar_t *w = wide(path); const BOOL ok = GetFileAttributesExW(w, GetFileExInfoStandard, &d); free(w);
    return !ok || (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? -1 : (num)(((uint64_t)d.nFileSizeHigh << 32) | d.nFileSizeLow);
}
static void folder(const char *path) { wchar_t *w = wide(path); CreateDirectoryW(w, NULL); free(w); }
static int rename_to(const char *a, const char *b) { wchar_t *x = wide(a), *y = wide(b); const BOOL ok = MoveFileExW(x, y, MOVEFILE_REPLACE_EXISTING); free(x); free(y); return ok; }
static char *whole(const char *path, size_t *n) {                             /* the file and a zero; NULL when it cannot be read */
    FILE *f = file(path, L"rb"); size_t have = 0, cap = 1 << 16;
    if (!f) return NULL;
    char *s = room(cap);
    for (size_t k; (k = fread(s + have, 1, cap - have - 1, f)) > 0;) { have += k; if (cap - have < 2) { s = realloc(s, cap *= 2); if (!s) out_of_memory(); } }
    s[have] = 0; fclose(f); if (n) *n = have;
    return s;
}
static void write_file(const char *path, const char *s) { FILE *f = file(path, L"wb"); if (f) { fputs(s, f); fclose(f); } }

/* ---- the state ---- */
static char *here, *weights, *out;                                            /* the folder of the trial, of the models, of the results */
static const char *models = "qwen4 nemochonk glimmer", *again = "", *wrong;
static num limit_all = 10800; static ULONGLONG began;
static int failed_steps, unfinished, essential;
static HANDLE step_job;
static double since(ULONGLONG t) { return (double)(GetTickCount64() - t) / 1000; }
static num left_s(void) { return limit_all - (num)since(began); }
static char *at(const char *name, const char *end) { return text("%s\\%s%s", out, name, end); }
static void now_text(char *to, size_t n) { const time_t t = time(NULL); strftime(to, n, "%Y-%m-%d %H:%M:%S", localtime(&t)); }
static void say(const char *f, ...) {
    char when[32]; va_list a; va_start(a, f); char *s = vtext(f, a); va_end(a);
    now_text(when, sizeof(when)); printf("%s %s\n", when + 11, s); fflush(stdout);
    char *p = at("journal", ".txt"); FILE *j = file(p, L"ab"); if (j) { fprintf(j, "%s %s\r\n", when, s); fclose(j); }
    free(p); free(s);
}
static int word_in(const char *list, const char *w) {
    const size_t n = strlen(w);
    for (const char *p = list; (p = strstr(p, w)); p += n) if ((p == list || p[-1] == ' ') && (!p[n] || p[n] == ' ')) return 1;
    return 0;
}
static void look_at(const char *step, const char *f, ...) {                   /* odd, not wrong: at the top of the summary, once */
    va_list a; va_start(a, f); char *s = vtext(f, a); va_end(a);
    char *line = text("%s : %s", step, s), *p = at("a-regarder", ".txt"), *was = whole(p, NULL);
    if (!was || !strstr(was, line)) { FILE *o = file(p, L"ab"); if (o) { fprintf(o, "%s\r\n", line); fclose(o); } say("À REGARDER, %s", line); }
    free(was); free(p); free(line); free(s);
}
static void forget(const char *step) {                                        /* what an earlier run said of this step */
    char *p = at("a-regarder", ".txt"), *was = whole(p, NULL), *start = text("%s : ", step);
    FILE *o = was ? file(p, L"wb") : NULL;
    for (char *l = was; o && l && *l;) { char *e = strchr(l, '\n'); const size_t n = e ? (size_t)(e - l) + 1 : strlen(l); if (strncmp(l, start, strlen(start))) fwrite(l, 1, n, o); l += n; }
    if (o) fclose(o);
    free(was); free(p); free(start);
}

/* ---- processes ---- */
typedef struct { const char *name, *value; } setting;
typedef struct { const char *v[24]; int n; } words;
static words line_of(const char *first, ...) { words w = {{first}, 1}; va_list a; va_start(a, first); for (const char *s; w.n < 24 && (s = va_arg(a, const char *));) w.v[w.n++] = s; va_end(a); return w; }
static wchar_t *command_of(const words *w) {                                   /* the rules of CommandLineToArgvW */
    size_t cap = 16; for (int i = 0; i < w->n; ++i) cap += 2 * strlen(w->v[i]) + 4;
    wchar_t *c = room(cap * sizeof(*c)), *to = c;
    for (int i = 0; i < w->n; ++i) {
        wchar_t *s = wide(w->v[i]); size_t slashes = 0;
        if (i) *to++ = L' ';
        *to++ = L'"';
        for (const wchar_t *p = s; ; ++p) {
            if (*p == L'\\') { ++slashes; continue; }
            const size_t k = *p == L'"' ? 2 * slashes + 1 : !*p ? 2 * slashes : slashes;
            for (size_t j = 0; j < k; ++j) *to++ = L'\\';
            slashes = 0;
            if (!*p) break;
            *to++ = *p;
        }
        *to++ = L'"'; free(s);
    }
    *to = 0;
    return c;
}
static HANDLE log_file(const char *path) {                                     /* shared by us and by the programs: every write goes to the end */
    SECURITY_ATTRIBUTES s = {sizeof(s), NULL, TRUE}; wchar_t *w = wide(path);
    HANDLE h = CreateFileW(w, FILE_APPEND_DATA | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, &s, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    free(w); return h;
}
static void note(HANDLE log, const char *f, ...) { va_list a; va_start(a, f); char *s = vtext(f, a); va_end(a); DWORD n; WriteFile(log, s, (DWORD)strlen(s), &n, NULL); WriteFile(log, "\r\n", 2, &n, NULL); free(s); }
static HANDLE new_job(void) {
    HANDLE j = CreateJobObjectW(NULL, NULL); JOBOBJECT_EXTENDED_LIMIT_INFORMATION l; memset(&l, 0, sizeof(l));
    l.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (j) SetInformationJobObject(j, JobObjectExtendedLimitInformation, &l, sizeof(l));
    return j;
}
/* The settings are put in our own environment for the time of the launch: one thread starts programs. */
static HANDLE start(const words *w, const setting *env, HANDLE log, HANDLE job, DWORD *pid) {
    STARTUPINFOW s; PROCESS_INFORMATION p; memset(&s, 0, sizeof(s)); s.cb = sizeof(s);
    SECURITY_ATTRIBUTES in = {sizeof(in), NULL, TRUE};
    s.dwFlags = STARTF_USESTDHANDLES; s.hStdOutput = s.hStdError = log; s.hStdInput = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &in, OPEN_EXISTING, 0, NULL);
    wchar_t *c = command_of(w);
    for (const setting *e = env; e && e->name; ++e) { wchar_t *n = wide(e->name), *v = wide(e->value); SetEnvironmentVariableW(n, v); free(n); free(v); }
    const BOOL ok = CreateProcessW(NULL, c, NULL, NULL, TRUE, CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | CREATE_NEW_PROCESS_GROUP, NULL, NULL, &s, &p);
    const DWORD why = GetLastError();
    for (const setting *e = env; e && e->name; ++e) { wchar_t *n = wide(e->name); SetEnvironmentVariableW(n, NULL); free(n); }
    CloseHandle(s.hStdInput); free(c);
    if (!ok) { note(log, "%s ne démarre pas, erreur Windows %lu", w->v[0], (unsigned long)why); return NULL; }
    if (job) AssignProcessToJobObject(job, p.hProcess);
    ResumeThread(p.hThread); CloseHandle(p.hThread); if (pid) *pid = p.dwProcessId;
    return p.hProcess;
}

/* ---- a step: NAME.log what it said, NAME.rc how it ended, NAME.cle what it was asked ---- */
static int code_of(const char *step) { char *p = at(step, ".rc"), *s = whole(p, NULL); const int c = s && (isdigit((unsigned char)*s) || *s == '-') ? atoi(s) : -1; free(s); free(p); return c; }
static char *key_of(const words *w, const setting *env, const char *more) {
    char *k = text("%s", more ? more : "");
    for (const setting *e = env; e && e->name; ++e) { char *n = text("%s%s=%s\n", k, e->name, e->value); free(k); k = n; }
    for (int i = 0; w && i < w->n; ++i) { char *n = text("%s%s\n", k, w->v[i]); free(k); k = n; }
    char *path = text("%s\\VERSION", here), *v = whole(path, NULL), *n = text("%s%s", k, v ? v : ""); free(k); free(v); free(path);
    return n;
}
static int done(const char *step, const char *key) {
    if (code_of(step) || word_in(again, step)) return 0;
    char *p = at(step, ".cle"), *was = whole(p, NULL); const int same = was && !strcmp(was, key);
    say(same ? "%s : déjà fait" : "%s : à refaire, la commande, les réglages ou les programmes ont changé", step);
    free(was); free(p); return same;
}
static num begin(const char *step, num most, const char *key) {               /* seconds it may take; 0: no time left */
    const num l = left_s();
    if (l < 15) { say("%s : PAS FAIT, plus de temps", step); unfinished = 1; return 0; }
    char *log = at(step, ".log"), *rc = at(step, ".rc"), *cle = at(step, ".cle");
    if (size_of(log) >= 0) for (int k = 1; ; ++k) { char *old = text("%s.%d", log, k); const int there = size_of(old) >= 0; if (!there) rename_to(log, old); free(old); if (!there) break; }
    forget(step);
    write_file(rc, "encours"); write_file(cle, key); free(log); free(rc); free(cle);
    if (most > l) most = l;
    say("%s : commence (limite %lld s)", step, most);
    return most;
}
static char *last_line(const char *step) {
    char *p = at(step, ".log"), *s = whole(p, NULL); free(p);
    if (!s) return text("journal vide");
    char *e = s + strlen(s); while (e > s && strchr("\r\n \t", e[-1])) *--e = 0;
    char *b = strrchr(s, '\n'), *l = text("%.160s", b ? b + 1 : s); free(s); return l;
}
static int end(const char *step, int code, double took) {
    char *rc = at(step, ".rc"), *c = text("%d", code); write_file(rc, c); free(rc); free(c);
    if (!code) say("%s : fini en %.0f s", step, took);
    else if (code == 124) { say("%s : TROP LONG, coupé après %.0f s", step, took); ++failed_steps; }
    else { char *l = last_line(step); say("%s : ÉCHEC, code %d (0x%X), en %.0f s : %s", step, code, (unsigned)code, took, l); free(l); ++failed_steps; }
    return code;
}
static int step(const char *name, num most, const setting *env, words w) {
    char *key = key_of(&w, env, NULL);
    if (done(name, key)) { free(key); return 0; }
    most = begin(name, most, key); free(key);
    if (!most) return 99;
    char *p = at(name, ".log"); HANDLE log = log_file(p); free(p);
    const ULONGLONG t = GetTickCount64(); DWORD code = 127;
    step_job = new_job(); HANDLE h = start(&w, env, log, step_job, NULL);
    if (h) {
        if (WaitForSingleObject(h, (DWORD)(most * 1000)) == WAIT_TIMEOUT) { TerminateJobObject(step_job, 124); WaitForSingleObject(h, 10000); code = 124; }
        else GetExitCodeProcess(h, &code);
        CloseHandle(h);
    }
    CloseHandle(step_job); step_job = NULL; CloseHandle(log);                  /* whatever it left running ends here */
    return end(name, (int)code, since(t));
}

/* ---- the summary ---- */
static int by_value(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
typedef struct { double v[256]; int n; } series;
static void add(series *s, double x) { if (s->n < 256 && x > 0) s->v[s->n++] = x; }
static char *middle(series *s) {
    if (!s->n) return text("-");
    qsort(s->v, (size_t)s->n, sizeof(double), by_value);
    const double m = s->n & 1 ? s->v[s->n / 2] : (s->v[s->n / 2 - 1] + s->v[s->n / 2]) / 2;
    return text("%.0f (%.0f à %.0f, %d)", m, s->v[0], s->v[s->n - 1], s->n);
}
static char *cut_line(char **at_) { char *l = *at_; if (!l || !*l) return NULL; char *e = strchr(l, '\n'); if (e) { if (e > l && e[-1] == '\r') e[-1] = 0; *e = 0; *at_ = e + 1; } else *at_ = NULL; return l; }
static void lines_with(FILE *b, const char *step, const char *what, const char *before) {
    char *p = at(step, ".log"), *s = whole(p, NULL), *l, *next = s; free(p);
    while ((l = cut_line(&next))) if (strstr(l, what)) fprintf(b, "%s%.200s\r\n", before, l);
    free(s);
}
/* Speeds of a server step.  The log of the server gives for each request the seconds of the prompt, then the tokens and the seconds in all;
 * Glimmer says them in its answer.  way 0: tokens written a second, 1: tokens read a second.  Only answers longer than 32 tokens count. */
static double field(const char *s, const char *name) { char *k = text("\"%s\":", name); const char *p = s ? strstr(s, k) : NULL, *q; double v = 0; while (p && (q = strstr(p + 1, k))) p = q; if (p) v = atof(p + strlen(k)); free(k); return v; }
static void speeds(const char *step, const char *start, const char *finish, int way, series *to) {
    char *p = at(step, ".log"), *s = whole(p, NULL), *l, *next = s, ask[64] = ""; double prompt = 0, read = 0; free(p);
    while ((l = cut_line(&next))) {
        char *x;
        if (!strncmp(l, "demande ", 8)) { snprintf(ask, sizeof(ask), "%.60s", l + 8); prompt = read = 0; }
        else if ((x = strstr(l, "prompt done "))) {
            prompt = atof(x + 12); x = strstr(l, "ctx="); int a = 0, b = 0; if (x && sscanf(x + 4, "%d..%d", &a, &b) == 2) read = b - a;
        } else if ((x = strstr(l, " finish=")) && strstr(l, " gen=") && !strstr(l, "error=")) {
            const double n = atof(strstr(l, " gen=") + 5), all = atof(strrchr(l, ' ') + 1); const size_t k = strlen(ask), f = strlen(finish);
            if (*ask && !strncmp(ask, start, strlen(start)) && k >= f && !strcmp(ask + k - f, finish)) {
                if (way) { if (prompt > 0 && read > 1000) add(to, read / prompt); }
                else if (n >= 32 && all > prompt) add(to, n / (all - prompt));
            }
            *ask = 0;
        }
    }
    free(s);
    if (to->n) return;
    char *mask = text("%s\\reponses\\%s-%s*%s.json", out, step, start, finish); wchar_t *w = wide(mask); WIN32_FIND_DATAW d; HANDLE h = FindFirstFileW(w, &d); free(w); free(mask);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        char *n = narrow(d.cFileName), *path = text("%s\\reponses\\%s", out, n), *r = whole(path, NULL);
        if (way) { const double got = field(r, "prompt_tokens") - field(r, "cached_tokens"), ms = field(r, "prompt_ms"); if (got > 1000 && ms > 0) add(to, got * 1000 / ms); }
        else if (field(r, "completion_tokens") >= 32) add(to, field(r, "predicted_per_second"));
        free(r); free(path); free(n);
    } while (FindNextFileW(h, &d));
    FindClose(h);
}
static void highest(FILE *b, const char *step) {                              /* memory of the card and of the PC during a step */
    char *p = at("machine", ".csv"), *s = whole(p, NULL), *l, *next = s; free(p); double card = 0, ram = 1e30; const size_t n = strlen(step);
    while ((l = cut_line(&next))) if (!strncmp(l, step, n) && l[n] == ',') { double c = 0, r = 0; const char *x = strchr(l + n + 1, ','); if (x && sscanf(x + 1, "%lf,%lf", &r, &c) >= 1) { if (c > card) card = c; if (r < ram) ram = r; } }
    if (ram < 1e30) fprintf(b, "  %s : carte %.0f Mio au plus haut, RAM %.0f Mio libres au plus bas\r\n", step, card, ram);
    free(s);
}
static void summary(void) {
    char *path = at("BILAN", ".txt"), when[32]; FILE *b = file(path, L"wb"); free(path); if (!b) return;
    now_text(when, sizeof(when));
    char *v = text("%s\\VERSION", here), *version = whole(v, NULL); free(v);
    fprintf(b, "\xEF\xBB\xBFOrtariaCore sous Windows, essai du %s, programmes %.60s\r\n", when, version ? version : "?"); free(version);
    if (wrong) fprintf(b, "\r\nCALCUL FAUX : %s\r\n", wrong);
    char *p = at("a-regarder", ".txt"), *odd = whole(p, NULL); free(p);
    if (odd && *odd) fprintf(b, "\r\n== à regarder\r\n%s", odd);
    free(odd);
    static const char *const names[] = {"systeme", "carte", "noyaux", "nemo-calcul", "qwen4-logits", "qwen4-compare", "qwen4-brouillon", "qwen4-juste", "nemochonk-juste", "glimmer-juste",
        "qwen4-textes", "qwen4-documents", "qwen4-1", "nemochonk-1", "glimmer-1", "nemochonk-2", "glimmer-2", "qwen4-2"};
    fprintf(b, "\r\n== étapes (0 : réussie, 124 : trop longue, rien : pas faite)\r\n");
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); ++i) { char *q = at(names[i], ".rc"), *r = whole(q, NULL); if (r) fprintf(b, "%-18s %s\r\n", names[i], r); free(r); free(q); }
    fprintf(b, "\r\n== ce que Windows laisse prendre (les réserves du programme sont supposées tant que ces lignes ne sont pas lues)\r\n");
    lines_with(b, "carte", "MESURE", "");
    fprintf(b, "\r\n== justesse\r\n");
    lines_with(b, "systeme", "all good", "couche système : "); lines_with(b, "systeme", "FAILED", "couche système : ");
    lines_with(b, "noyaux", "all good", "noyaux : "); lines_with(b, "noyaux", "FAILED", "noyaux : ");
    { char *l = last_line("qwen4-compare"); fprintf(b, "Qwen4 contre la 3090 sous Linux : %s\r\n", l); free(l); l = last_line("qwen4-brouillon"); fprintf(b, "brouillon de Qwen4 : %s\r\n", l); free(l); }
    p = at("juges", ".txt"); char *judged = whole(p, NULL); free(p); if (judged) fputs(judged, b); free(judged);
    fprintf(b, "\r\n== vitesses, tok/s : médiane (de, à, nombre).  Repère : même carte sous Linux, autres questions, une autre machine\r\n");
    static const struct { const char *title, *step, *start, *finish; int way; const char *linux_; } rows[] = {
        {"Qwen4, texte", "qwen4", "texte", "", 0, "238"}, {"Qwen4, code", "qwen4", "code", "", 0, "438"}, {"Qwen4, lecture", "qwen4", "lire", "", 1, "7600"},
        {"NemoChonk IQ2_S, texte, top_p 1", "nemochonk", "texte", "-1", 0, "175 (tout confondu)"}, {"NemoChonk IQ2_S, texte, top_p 0,95", "nemochonk", "texte", "-95", 0, "-"},
        {"NemoChonk IQ2_S, code, top_p 1", "nemochonk", "code", "-1", 0, "-"}, {"NemoChonk IQ2_S, code, top_p 0,95", "nemochonk", "code", "-95", 0, "-"}, {"NemoChonk IQ2_S, lecture", "nemochonk", "lire", "", 1, "-"},
        {"Glimmer 16 Go, texte", "glimmer", "texte", "", 0, "110"}, {"Glimmer 16 Go, code", "glimmer", "code", "", 0, "222"}, {"Glimmer 16 Go, lecture", "glimmer", "lire", "", 1, "3100"}};
    for (size_t i = 0; i < sizeof(rows) / sizeof(*rows); ++i) {
        char *m[2];
        for (int k = 0; k < 2; ++k) { series s = {{0}, 0}; char *n = text("%s-%d", rows[i].step, k + 1); if (size_of(at(n, ".rc")) >= 0) speeds(n, rows[i].start, rows[i].finish, rows[i].way, &s); m[k] = middle(&s); free(n); }
        fprintf(b, "%s : %s ; second passage %s ; Linux %s\r\n", rows[i].title, m[0], m[1], rows[i].linux_); free(m[0]); free(m[1]);
    }
    lines_with(b, "qwen4-textes", "tok/s", "Qwen4 sans et avec brouillon, "); lines_with(b, "qwen4-documents", "read text", "Qwen4, ");
    fprintf(b, "\r\n== mémoire\r\n");
    for (size_t i = 4; i < sizeof(names) / sizeof(*names); ++i) highest(b, names[i]);
    for (size_t i = 4; i < sizeof(names) / sizeof(*names); ++i) { lines_with(b, names[i], "Windows:", "  "); lines_with(b, names[i], "libres sur", "  "); }
    fclose(b);
}
static void stop_wrong(const char *step, const char *what) { wrong = text("%s : %s", step, what); say("CALCUL FAUX : %s", wrong); summary(); say("arrêt ; tout est dans %s", out); exit(2); }

/* ---- memory of the PC and of the card, every second ---- */
static char now_doing[64] = "-"; static CRITICAL_SECTION doing;
static volatile double card_used;
static DWORD WINAPI card_reader(void *pipe) {                                 /* one number a line, from nvidia-smi */
    char s[256]; DWORD n; size_t have = 0;
    while (have < sizeof(s) - 1 && ReadFile((HANDLE)pipe, s + have, (DWORD)(sizeof(s) - 1 - have), &n, NULL) && n) {
        have += n; s[have] = 0; char *e = strrchr(s, '\n'); if (!e) { if (have > 200) have = 0; continue; }
        *e = 0; char *l = strrchr(s, '\n'); card_used = atof(l ? l + 1 : s); have = 0;
    }
    return 0;
}
static DWORD WINAPI watcher(void *x) {
    (void)x; char *p = at("machine", ".csv"); const int fresh = size_of(p) < 0; FILE *f = file(p, L"ab"); free(p); if (!f) return 0;
    if (fresh) fputs("etape,heure,ram_libre_mio,carte_mio\r\n", f);
    for (;;) {
        MEMORYSTATUSEX m; m.dwLength = sizeof(m); GlobalMemoryStatusEx(&m); char when[32]; now_text(when, sizeof(when));
        EnterCriticalSection(&doing); fprintf(f, "%s,%s,%lld,%.0f\r\n", now_doing, when + 11, (num)(m.ullAvailPhys >> 20), card_used); LeaveCriticalSection(&doing);
        fflush(f); Sleep(1000);
    }
}
static void doing_now(const char *s) { EnterCriticalSection(&doing); snprintf(now_doing, sizeof(now_doing), "%s", s); LeaveCriticalSection(&doing); }
static HANDLE watch_job;
static void watch(void) {
    HANDLE r, w; SECURITY_ATTRIBUTES s = {sizeof(s), NULL, TRUE};
    CreateThread(NULL, 0, watcher, NULL, 0, NULL);
    if (!CreatePipe(&r, &w, &s, 0)) return;
    SetHandleInformation(r, HANDLE_FLAG_INHERIT, 0); watch_job = new_job();
    words c = line_of("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0", "-l", "1", NULL);
    HANDLE h = start(&c, NULL, w, watch_job, NULL); CloseHandle(w);
    if (h) { CloseHandle(h); CreateThread(NULL, 0, card_reader, r, 0, NULL); } else { say("nvidia-smi ne répond pas : la mémoire de la carte ne sera pas suivie"); CloseHandle(r); }
}

/* ---- the servers, started by the launcher as anybody would ---- */
static SOCKET reach(int port) {
    struct sockaddr_in a; memset(&a, 0, sizeof(a)); a.sin_family = AF_INET; a.sin_port = htons((u_short)port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP); if (s == INVALID_SOCKET) return s;
    if (connect(s, (struct sockaddr *)&a, sizeof(a))) { closesocket(s); return INVALID_SOCKET; }
    return s;
}
static int request(int port, const char *body, size_t n, const char *to, num seconds) {      /* 1: answered with 200 */
    SOCKET s = reach(port); if (s == INVALID_SOCKET) return 0;
    char *head = text("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %llu\r\nConnection: close\r\n\r\n", (unsigned long long)n);
    const ULONGLONG t = GetTickCount64(); int ok = send(s, head, (int)strlen(head), 0) > 0; free(head);
    for (size_t k = 0; ok && k < n;) { const int x = send(s, body + k, (int)(n - k > 65536 ? 65536 : n - k), 0); if (x <= 0) ok = 0; else k += (size_t)x; }
    FILE *f = file(to, L"wb"); char first[13] = ""; size_t have = 0; static char buffer[65536];
    while (ok && f) {
        const double rest = (double)seconds - since(t); const DWORD ms = rest <= 0 ? 1 : (DWORD)(rest * 1000);
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&ms, sizeof(ms));
        const int x = recv(s, buffer, sizeof(buffer), 0); if (x < 0) ok = 0;
        if (x <= 0) break;
        for (int i = 0; i < x && have < 12; ++i) first[have++] = buffer[i];
        fwrite(buffer, 1, (size_t)x, f);
    }
    if (f) fclose(f);
    closesocket(s);
    return ok && !memcmp(first, "HTTP/1.1 200", 12);
}
static void ask_stop(HANDLE job) {                                            /* the clean end that ds4_win.c listens to, for each program of the step */
    struct { JOBOBJECT_BASIC_PROCESS_ID_LIST l; ULONG_PTR more[63]; } all; memset(&all, 0, sizeof(all));
    if (!QueryInformationJobObject(job, JobObjectBasicProcessIdList, &all, sizeof(all), NULL)) return;
    for (DWORD i = 0; i < all.l.NumberOfProcessIdsInList; ++i) {
        wchar_t n[64]; swprintf(n, 64, L"Local\\ds4-stop-%lu", (unsigned long)all.l.ProcessIdList[i]);
        HANDLE e = OpenEventW(EVENT_MODIFY_STATE, FALSE, n); if (e) { SetEvent(e); CloseHandle(e); }
    }
}
static int server(const char *name, const char *model, num most, const setting *env, const char *asks) {
    static const struct { const char *name; int port; } ports[] = {{"qwen4", 18477}, {"nemochonk", 18478}, {"glimmer", 18480}};
    int port = 0; for (int i = 0; i < 3; ++i) if (!strcmp(ports[i].name, model)) port = ports[i].port;
    char *program = text("%s\\ortaria.exe", here), *p = text("%d", port);
    words w = line_of(program, model, weights, p, NULL);
    char *key = key_of(&w, env, text("%s\n", asks));
    if (done(name, key)) return 0;
    most = begin(name, most, key); if (!most) return 99;
    char *lp = at(name, ".log"); HANDLE log = log_file(lp); const ULONGLONG t = GetTickCount64(); int code = 0, up = 0, bad = 0, killed = 0;
    { SOCKET s = reach(port); if (s != INVALID_SOCKET) { closesocket(s); note(log, "le port %d est déjà pris par un autre programme", port); CloseHandle(log); return end(name, 1, since(t)); } }
    step_job = new_job(); HANDLE h = start(&w, env, log, step_job, NULL);
    if (!h) { CloseHandle(log); return end(name, 127, since(t)); }
    while (!up && since(t) < (double)most) {
        if (WaitForSingleObject(h, 500) == WAIT_OBJECT_0) break;
        SOCKET s = reach(port); if (s != INVALID_SOCKET) { closesocket(s); up = 1; }
    }
    if (!up) { code = since(t) >= (double)most ? 124 : 1; note(log, code == 1 ? "le serveur s'est arrêté avant d'écouter" : "le serveur n'écoute toujours pas"); }
    else note(log, "le serveur écoute après %.1f s", since(t));
    for (const char *a = asks; up && *a;) {
        char q[64]; size_t n = strcspn(a, " "); snprintf(q, sizeof(q), "%.*s", (int)(n < 63 ? n : 63), a); a += n; while (*a == ' ') ++a;
        const num rest = most - (num)since(t); if (rest < 5) { code = 124; break; }
        char *from = text("%s\\requetes\\%s\\%s.json", here, model, q), *to = text("%s\\reponses\\%s-%s.json", out, name, q); size_t size = 0; char *body = whole(from, &size);
        note(log, "demande %s", q); const ULONGLONG t1 = GetTickCount64();
        const int ok = body && request(port, body, size, to, rest < 240 ? rest : 240);
        Sleep(50);                                                            /* the server writes its line after the answer */
        note(log, "%s %s, %.2f s", ok ? "reponse" : "PAS DE REPONSE CORRECTE", q, since(t1));
        bad = ok ? 0 : bad + 1; if (!ok) code = 1;
        free(body); free(from); free(to);
        if (WaitForSingleObject(h, 0) == WAIT_OBJECT_0) { note(log, "le serveur s'est arrêté pendant %s", q); code = 1; break; }
        if (bad == 2) { note(log, "deux demandes de suite sans réponse : le reste n'est pas demandé"); break; }
    }
    if (up) { ask_stop(step_job); if (WaitForSingleObject(h, 40000) == WAIT_TIMEOUT) killed = 1; }
    if (killed) { note(log, "le serveur ne s'est pas arrêté en 40 s : coupé de force"); if (!code) code = 1; }
    TerminateJobObject(step_job, 124); WaitForSingleObject(h, 10000); CloseHandle(h); CloseHandle(step_job); step_job = NULL; CloseHandle(log);
    free(lp); free(key); free(program); free(p);
    return end(name, code, since(t));
}
/* What the model said, without the escapes of JSON; the word must stand alone: 1391 is not 391. */
static char *said_in(const char *name, const char *q) {
    char *p = text("%s\\reponses\\%s-%s.json", out, name, q), *s = whole(p, NULL); free(p); if (!s) return NULL;
    const char *a = strstr(s, "\"content\":\""); char *to = room(strlen(s) + 1); size_t n = 0;
    for (a = a ? a + 11 : ""; *a && *a != '"'; ++a) { if (*a == '\\' && a[1]) { ++a; if (*a == 'u') a += strlen(a) > 4 ? 4 : 0; to[n++] = ' '; } else to[n++] = *a; }
    free(s); return to;
}
static int has_word(const char *s, const char *w) {
    const size_t n = strlen(w);
    for (; *s; ++s) { size_t i = 0; while (i < n && tolower((unsigned char)s[i]) == w[i]) ++i; if (i == n && !isalnum((unsigned char)s[n])) return 1; if (isalnum((unsigned char)*s)) while (isalnum((unsigned char)s[1])) ++s; }
    return 0;
}
static int judge(const char *name, const char *q, const char *w1, const char *w2) {   /* 1 right, 0 not, -1 no answer */
    char *s = said_in(name, q); if (!s) return -1;
    if (!*s) { free(s); look_at(name, "%s, réponse vide", q); return -1; }
    const int ok = has_word(s, w1) || (w2 && has_word(s, w2));
    if (!ok) look_at(name, "%s, attendu %s, reçu : %.120s", q, w1, s);
    char *p = at("juges", ".txt"), *was = whole(p, NULL), *l = text("%s %s : %s\r\n", name, q, ok ? "juste" : "À REGARDER"); if (!was || !strstr(was, l)) { FILE *f = file(p, L"ab"); if (f) { fputs(l, f); fclose(f); } }
    free(was); free(p); free(l); free(s); return ok;
}
static void two_simple(const char *name) {                                    /* a wrong computation would show in the two simplest questions */
    const int a = judge(name, "calcul", "391", NULL), b = judge(name, "juste1", "canberra", NULL);
    if (a != 1 && b != 1 && (a == 0 || b == 0)) stop_wrong(name, "aucune réponse juste aux deux questions les plus simples");
}
static int there(const char *name, num bytes) {
    char *p = text("%s\\%s", weights, name); const num n = size_of(p); free(p);
    if (n == bytes) return 1;
    say("poids absents ou incomplets : %s (%lld octets, %lld attendus)", name, n < 0 ? 0 : n, bytes); return 0;
}
static int wanted(const char *m) { return word_in(models, m); }
static int bad_bits(const char *step, char **what) {                          /* as in tests/essai7900/essai.sh: 1 wrong, 0 not */
    char *p = at(step, ".log"), *s = whole(p, NULL), *l, *next = s; int is = 0; free(p);
    while (!is && (l = cut_line(&next))) {
        char *g = strstr(l, " gap "), *f = strstr(l, "FAILED");
        if (strstr(l, "A COLUMN DEPENDS") || (!strncmp(l, "deep ", 5) && f)) is = 1;
        else if (g && f) { const char *v = g + 5; while (*v == ' ') ++v; is = !isdigit((unsigned char)*v) || atof(v) > 0.1; if (!is) look_at(step, "écart au-dessus de la limite : %.140s", l); }
        if (is) *what = text("%.160s", l);
    }
    free(s); return is;
}
static BOOL WINAPI on_event(DWORD e) { (void)e; if (step_job) { ask_stop(step_job); Sleep(1500); TerminateJobObject(step_job, 130); } return FALSE; }

static int run(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--essentiel")) { essential = 1; continue; }
        if (!v) { fprintf(stderr, "essai : il manque une valeur après %s\n", a); return 64; }
        ++i;
        if (!strcmp(a, "--poids")) weights = text("%s", v); else if (!strcmp(a, "--sortie")) out = text("%s", v); else if (!strcmp(a, "--ici")) here = text("%s", v);
        else if (!strcmp(a, "--modeles")) models = v; else if (!strcmp(a, "--duree")) limit_all = atoll(v); else if (!strcmp(a, "--refaire")) again = v;
        else { fprintf(stderr, "essai : option inconnue %s\n", a); return 64; }
    }
    if (!weights || !out) { fputs("essai --poids DOSSIER --sortie DOSSIER [--modeles \"qwen4 nemochonk glimmer\"] [--duree SECONDES] [--refaire \"étape étape\"] [--essentiel]\n", stderr); return 64; }
    if (!here) { wchar_t w[PATHS]; w[0] = 0; GetModuleFileNameW(NULL, w, PATHS); here = narrow(w); char *e = strrchr(here, '\\'); if (e) *e = 0; }
    folder(out); { char *r = at("reponses", ""); folder(r); free(r); r = at("tmp", ""); folder(r); free(r); }
    { char *l = at("verrou", ""); wchar_t *w = wide(l); if (CreateFileW(w, GENERIC_WRITE, 0, NULL, OPEN_ALWAYS, FILE_FLAG_DELETE_ON_CLOSE, NULL) == INVALID_HANDLE_VALUE) { fprintf(stderr, "essai : %s ne s'écrit pas, ou un autre essai y écrit déjà\n", out); return 75; } free(w); free(l); }
    began = GetTickCount64(); InitializeCriticalSection(&doing); SetConsoleCtrlHandler(on_event, TRUE);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);             /* a program that falls says it here, not in a window that waits for a click */
    WSADATA wsa; if (WSAStartup(MAKEWORD(2, 2), &wsa)) return 1;
    MEMORYSTATUSEX m; m.dwLength = sizeof(m); GlobalMemoryStatusEx(&m); const num ram = (num)(m.ullAvailPhys >> 20);
    say("début : %lld Mio de RAM, %lld libres, %lu processeurs logiques, limite %lld s", (num)(m.ullTotalPhys >> 20), ram, (unsigned long)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS), limit_all);
    watch();
#define T(name) text("%s\\essai\\" name ".exe", here)
#define STEP(name, most, env, ...) (doing_now(name), step(name, most, env, line_of(__VA_ARGS__, NULL)))
#define SERVE(name, model, most, env, asks) (doing_now(name), server(name, model, most, env, asks), summary())
    { const char *keep = again; again = text("%s info", keep); STEP("info", 30, NULL, "nvidia-smi", "-q", "-d", "MEMORY,CLOCK,POWER,PCIE,COMPUTE"); again = keep; }   /* read only, each time */

    /* ---- 1. Windows, the card, the kernels ---- */
    STEP("systeme", 420, NULL, T("test_os"));
    if (STEP("carte", 180, NULL, T("test_win_card"))) { if (code_of("carte") != 99) { say("la carte n'a pas tout réussi : voir carte.log"); if (code_of("carte") == 3) { summary(); return 1; } } }
    STEP("noyaux", 240, NULL, T("test_m5_half"));
    { char *what = NULL; if (bad_bits("noyaux", &what)) stop_wrong("noyaux", what); }
    summary();

    /* ---- 2. right first ---- */
    char *qm = text("%s\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", weights), *qd = text("%s\\dflash2.safetensors", weights);
    if (size_of(qd) < 0) qd = text("%s\\model.safetensors", weights);
    const int qwen = wanted("qwen4") && there("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15537914144) && there("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf", 11520258240) &&
        (size_of(qd) == 790326352 || (say("poids absents ou incomplets : dflash2.safetensors"), 0));
    const int nemo = wanted("nemochonk") && there("nano-iq2s-m5r2.gguf", 34755855616);
    const int glim = wanted("glimmer") && there("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", 1883987232) && there("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", 1664293760) && there("Muse-Glimmer-1.5-30B-Ortaria-16GB.gguf", 14783441184);
    if (!qwen) say("Qwen4 : PAS FAIT");
    if (!nemo) say("NemoChonk : PAS FAIT");
    if (!glim) say("Glimmer : PAS FAIT");
    const char *ngrams = ram >= 20000 ? "ram" : "disk";
    char *spare = text("%d", 384 + (getenv("DS4_WIN_VRAM_RESERVE_MIB") ? atoi(getenv("DS4_WIN_VRAM_RESERVE_MIB")) : 512));     /* as the launcher */
    const setting env[] = {{"NGRAMS", ngrams}, {"DS4_QWEN4_SPARE_MIB", spare}, {"DS4_CUDA_NO_Q8_F16_CACHE", "1"}, {NULL, NULL}};
    const setting texts_env[] = {{"NGRAMS", ngrams}, {"DS4_QWEN4_SPARE_MIB", spare}, {"DS4_CUDA_NO_Q8_F16_CACHE", "1"}, {"WAYS", "2"}, {NULL, NULL}};
    const setting read_env[] = {{"NGRAMS", ngrams}, {"DS4_QWEN4_SPARE_MIB", spare}, {"DS4_CUDA_NO_Q8_F16_CACHE", "1"}, {"PREFILL_ONLY", "1"}, {NULL, NULL}};
    const setting serve_env[] = {{"KEEP", "off"}, {"GLIMMER_SIZE", "16"}, {"DS4_M5_PROFILE", "1"}, {NULL, NULL}};
    char *probs = at("qwen4", ".probs"), *forced = text("%s\\ref\\force.txt", here), *ref = text("%s\\ref\\nvidia24.probs", here);
#define TEXTS(n) text("@%s\\textes\\" n ".txt", here)
    if (qwen) {
        STEP("qwen4-logits", 600, env, T("test_qwen4_run"), qm, "8192", "1024", "-", probs, forced);
        { char *p = at("qwen4-logits", ".log"), *s = whole(p, NULL), *x = s ? strstr(s, "are not numbers") : NULL; if (x) stop_wrong("qwen4-logits", "des résultats ne sont pas des nombres"); free(s); free(p); }
        if (code_of("qwen4-logits") == 0) { const int c = STEP("qwen4-compare", 20, NULL, T("compare_probs"), ref, probs); if (c == 2) stop_wrong("qwen4-compare", "rien à voir avec la carte de référence"); if (c == 1) look_at("qwen4-compare", "écart avec la carte de référence au-dessus de la limite"); }
        if (STEP("qwen4-brouillon", 150, NULL, T("test_qwen4_draft"), qd) > 0 && code_of("qwen4-brouillon") < 100) { char *l = last_line("qwen4-brouillon"); look_at("qwen4-brouillon", "%s", l); }
        SERVE("qwen4-juste", "qwen4", 420, serve_env, "calcul juste1"); two_simple("qwen4-juste");
    }
    if (nemo) { SERVE("nemochonk-juste", "nemochonk", 900, serve_env, "calcul juste1"); two_simple("nemochonk-juste"); }
    if (glim) {
        SERVE("glimmer-juste", "glimmer", 600, serve_env, "calcul juste1 json image cherche"); two_simple("glimmer-juste");
        judge("glimmer-juste", "json", "lisbon", "lisbonne"); judge("glimmer-juste", "image", "rouge", "red"); judge("glimmer-juste", "cherche", "48213", NULL);
    }
    summary(); say("la justesse est passée");

    /* ---- 3. then fast ---- */
#define PLAIN "texte1 texte2 texte3 texte4 texte5 texte6 texte7 texte8 code1 code2 code3 code4"
#define BOTH(t) t "-1 " t "-95 "
#define BACK(t) t "-95 " t "-1 "
#define ALL(W) W("texte1") W("texte2") W("texte3") W("texte4") W("texte5") W("texte6") W("texte7") W("texte8") W("code1") W("code2") W("code3") W("code4")
    if (qwen) SERVE("qwen4-1", "qwen4", 700, serve_env, "calcul " PLAIN " lire7K-1 lire15K-1 lire30K-1");
    if (nemo) SERVE("nemochonk-1", "nemochonk", 1200, serve_env, "calcul " ALL(BOTH) "lire7K lire15K lire30K cherche");
    if (glim) SERVE("glimmer-1", "glimmer", 900, serve_env, "calcul " PLAIN " lire7K-1 lire15K-1 lire30K-1");
    say("l'essentiel est passé ; à lire dès maintenant : %s\\BILAN.txt", out);

    /* ---- 4. a second time in the other order, and Qwen4 with and without its draft: is the speed the same, are the words? ---- */
    if (!essential) {
        if (glim) SERVE("glimmer-2", "glimmer", 900, serve_env, PLAIN " lire7K-2 lire15K-2 lire30K-2");
        if (nemo) SERVE("nemochonk-2", "nemochonk", 1200, serve_env, ALL(BACK) "lire7K");
        if (qwen) {
            SERVE("qwen4-2", "qwen4", 700, serve_env, PLAIN " lire7K-2 lire15K-2 lire30K-2");
            STEP("qwen4-textes", 500, texts_env, T("test_qwen4_run"), qm, "32768", "1024", qd, "-", "-", TEXTS("texte1"), TEXTS("texte2"), TEXTS("code1"), TEXTS("code2"));
            STEP("qwen4-documents", 400, read_env, T("test_qwen4_run"), qm, "32768", "1024", qd, "-", "-", TEXTS("doc7K"), TEXTS("doc15K"));
        }
    }
    doing_now("-"); summary();
    say("fini en %.0f s, %d étape(s) en échec%s ; à lire : %s\\BILAN.txt", since(began), failed_steps, unfinished ? ", d'autres pas faites : relancez la même commande" : "", out);
    if (watch_job) CloseHandle(watch_job);
    return unfinished ? 3 : failed_steps ? 1 : 0;
}
int main(void) {
    int n = 0; wchar_t **w = CommandLineToArgvW(GetCommandLineW(), &n); char **v = room(((size_t)n + 1) * sizeof(*v)); if (!w) return 1;
    for (int i = 0; i < n; ++i) v[i] = narrow(w[i]);
    const UINT page = GetConsoleOutputCP(); SetConsoleOutputCP(CP_UTF8);
    const int code = run(n, v); if (page) SetConsoleOutputCP(page);
    return code;
}
