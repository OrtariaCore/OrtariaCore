// A small GGUF file with a vocabulary shaped like that of Muse Glimmer: the 256 bytes, fillers, the control tokens at their
// real places.  Lets the text side of Glimmer be tested without the model.
#ifndef GLIMMER_VOCAB_H
#define GLIMMER_VOCAB_H
#include "../ds4_glimmer_text.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void gv_n(FILE *f, uint64_t v, int n) { fwrite(&v, 1, (size_t)n, f); }
static void gv_str(FILE *f, const char *s) { gv_n(f, strlen(s), 8); fwrite(s, 1, strlen(s), f); }
static void gv_key(FILE *f, const char *k, int type) { gv_str(f, k); gv_n(f, (uint64_t)type, 4); }
static bool gv_write(const char *path) {
    static const struct { int id; const char *s; } ctl[] = {{GLT_BOS, "<|begin_of_text|>"}, {GLT_EOS, "<|end_of_text|>"}, {GLT_EOM, "<|eom|>"}, {GLT_EOT, "<|eot|>"},
        {GLT_START, "<|start|>"}, {GLT_MESSAGE, "<|message|>"}, {GLT_PATCH, "<|patch|>"}, {200080, "<|image_start|>"}, {200081, "<|image_end|>"}};
    FILE *f = fopen(path, "wb"); if (!f) return false;
    gv_n(f, 0x46554747, 4); gv_n(f, 3, 4); gv_n(f, 0, 8); gv_n(f, 5, 8);
    gv_key(f, "general.architecture", 8); gv_str(f, "muse-glimmer");
    gv_key(f, "tokenizer.ggml.pre", 8); gv_str(f, "inkling2");
    gv_key(f, "tokenizer.ggml.tokens", 9); gv_n(f, 8, 4); gv_n(f, GLM_VOCAB, 8);
    for (int i = 0, x = 256; i < GLM_VOCAB; i++) {
        char s[32];
        if (i < 256) {                                              // the byte alphabet of GPT-2
            const int c = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174 ? i : x++;
            if (c < 128) { s[0] = (char)c; s[1] = 0; } else { s[0] = (char)(0xC0 | c >> 6); s[1] = (char)(0x80 | (c & 63)); s[2] = 0; }
        } else if (i < 200000) snprintf(s, sizeof s, "zq%06d", i);
        else {
            snprintf(s, sizeof s, "<|reserved_%d|>", i);
            for (size_t k = 0; k < sizeof ctl/sizeof *ctl; k++) if (ctl[k].id == i) snprintf(s, sizeof s, "%s", ctl[k].s);
        }
        gv_str(f, s);
    }
    gv_key(f, "tokenizer.ggml.token_type", 9); gv_n(f, 5, 4); gv_n(f, GLM_VOCAB, 8);
    for (int i = 0; i < GLM_VOCAB; i++) gv_n(f, i < 200000 ? 1 : 3, 4);
    gv_key(f, "tokenizer.ggml.merges", 9); gv_n(f, 8, 4); gv_n(f, 1, 8); gv_str(f, "z q");
    return !fclose(f);
}
glf_file *gv_file;
static inline glt_vocab *gv_vocab(void) {
    char path[] = "/tmp/glimmer-vocab-XXXXXX", err[256] = "cannot write"; const int fd = mkstemp(path);
    if (fd < 0 || !gv_write(path)) { fprintf(stderr, "%s\n", err); exit(1); }
    gv_file = glf_open(path, err, sizeof err); glt_vocab *v = gv_file ? glt_vocab_load(gv_file, err, sizeof err) : NULL;      // the file stays mapped
    remove(path); if (!v) { fprintf(stderr, "%s\n", err); exit(1); }
    return v;
}
#endif
