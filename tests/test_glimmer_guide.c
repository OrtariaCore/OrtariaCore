// The JSON guarantee of Muse Glimmer: what the automaton of a schema lets through.  No model, no GPU.
#include "../ds4_glimmer_guide.h"
#include "glimmer_vocab.h"

#ifdef GLIMMER_OLD                                                 // the code before these limits
#define WHY(g) NULL
#else
#define WHY(g) glg_gave_up(g)
#endif
static glt_vocab *V0; static int bad;
static glj *J(const char *s) { glj *j = glj_parse(s, strlen(s)); if (!j) { printf("test JSON does not parse: %s\n", s); exit(1); } return j; }

// 1: the answer can be written under the schema, 0: it cannot, -1: the schema is refused (why in err)
static int answer(const char *schema, const char *text, char err[256]) {
    glj *j = J(schema); const glg_opts o = {.schema = j, .parallel = true}; int r = -1; err[0] = 0;
    glg *g = glg_new(V0, &o, err, 256);
    if (g) {
        int s = glg_start(g);
        for (const char *p = " to=user"; *p && s >= 0; p++) s = glg_next(g, s, (uint8_t)*p);
        if (s >= 0) s = glg_next(g, s, GLT_MESSAGE);
        for (const char *p = text; *p && s >= 0; p++) s = glg_next(g, s, (uint8_t)*p);
        if (s >= 0) s = glg_next(g, s, GLT_EOT);
        r = s >= 0; glg_free(g);
    }
    glj_free(j); return r;
}
static void want(const char *schema, const char *text, int r) {
    char err[256]; const int got = answer(schema, text, err);
    static const char *const say[] = {"schema refused", "not allowed", "allowed"};
    if (got != r) { const size_t n = strlen(schema); bad++; printf("FAIL %.60s <- ..%s: %s%s%s, expected %s\n", text, schema + (n > 100 ? n - 100 : 0), say[got + 1], *err ? ": " : "", err, say[r + 1]); }
}

static void integers(void) {
    static const char *const yes[] = {"0", "-0", "7", "-12", "1.0", "1e2", "1.50e1", "100e-2", "0.0", "0e-5", "0.000e-99999999999999999999", "12345678901234567890123", "9007199254740993.0", "1200E-02"},
        *const no[] = {"1.00000000000000001", "0.5", "1e-1", "12345678901234567890.5", "9007199254740993.5", "150e-2", "-3.0000000000000000000001", "0.1e0", "1e-400"};
    char s[200];
    for (size_t i = 0; i < sizeof yes/sizeof *yes; i++) {
        snprintf(s, sizeof s, "{\"type\":\"integer\",\"const\":%s}", yes[i]); want(s, yes[i], 1);
        snprintf(s, sizeof s, "{\"type\":[\"integer\",\"null\"],\"enum\":[%s,null]}", yes[i]); want(s, yes[i], 1);
    }
    for (size_t i = 0; i < sizeof no/sizeof *no; i++) {
        snprintf(s, sizeof s, "{\"type\":\"integer\",\"const\":%s}", no[i]); want(s, no[i], -1);              // no value left
        snprintf(s, sizeof s, "{\"type\":\"integer\",\"enum\":[%s,2]}", no[i]); want(s, no[i], 0); want(s, "2", 1);
        snprintf(s, sizeof s, "{\"type\":\"number\",\"const\":%s}", no[i]); want(s, no[i], 1);
        snprintf(s, sizeof s, "{\"type\":\"array\",\"minItems\":%s}", no[i]); want(s, "[]", -1);
    }
    want("{\"type\":\"array\",\"minItems\":2.0,\"maxItems\":20e-1,\"items\":{\"type\":\"null\"}}", "[null, null]", 1);
}
static void pointers(void) {
    // the names of the definitions are told apart by the constant they allow
    #define DEFS "\"$defs\":{\"a/b\":{\"const\":1},\"a~1b\":{\"const\":2},\"a~b\":{\"const\":3},\"a%7Eb\":{\"const\":4},\"a b\":{\"const\":5},\"\":{\"const\":6},\"c\":{\"enum\":[7],\"anyOf\":[]},\"l\":{\"anyOf\":[{\"const\":8},{\"const\":9}]},\"n\\u0000x\":{\"const\":10},\"é\":{\"const\":11}}"
    static const struct { const char *ref; int v; } t[] = {{"a~1b", 1}, {"a%7E1b", 1}, {"a%7e1b", 1}, {"a~01b", 2}, {"a%7E01b", 2}, {"a~0%31b", 2}, {"a~0b", 3}, {"a%7E0b", 3}, {"a%257Eb", 4}, {"a%20b", 5},
        {"", 6}, {"l/anyOf/1", 9}, {"l%2FanyOf%2F1", 9}, {"%C3%A9", 11},
        {"a/b", -1}, {"a%2Fb", -1}, {"n%00x", 10}, {"n", -1}, {"l/anyOf/2", -1}, {"l/anyOf/01", -1}, {"l/anyOf/+1", -1}, {"l/anyOf/", -1}};
    for (size_t i = 0; i < sizeof t/sizeof *t; i++) for (int v = 1; v < 12; v++) {
        char s[700], n[12]; snprintf(s, sizeof s, "{%s,\"$ref\":\"#/$defs/%s\"}", DEFS, t[i].ref); snprintf(n, sizeof n, "%d", v);
        want(s, n, t[i].v < 0 ? -1 : t[i].v == v);
    }
    want("{\"$defs\":{\"x\":{\"const\":1},\"x\":{\"const\":2}},\"$ref\":\"#/$defs/x\"}", "1", -1);
    want("{\"type\":\"object\",\"properties\":{\"k\":{\"$ref\":\"#\"}},\"additionalProperties\":false}", "{\"k\": {}}", 1);
    want("{\"$defs\":{\"x\":{\"const\":1}},\"$ref\":\"#%2F$defs%2Fx\"}", "1", 1);
}
// Limits: what cannot be followed is said, never dropped.
static void limits(void) {
    char err[256]; glt_buf b = {0};
    want("{\"type\":\"array\",\"minItems\":1000000000}", "[]", -1);
    want("{\"type\":\"array\",\"minItems\":65537}", "[]", -1);
    want("{\"type\":\"array\",\"minItems\":0,\"maxItems\":1000000000,\"items\":{\"const\":1}}", "[1, 1]", 1);
    // 256 alternatives of 3 readings each: more than are followed at once, the last ones used to be dropped in silence
    static const char *const kind[] = {"const\":7", "type\":\"integer", "type\":\"string"};
    glt_puts(&b, "{\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"a\"],\"properties\":{\"a\":{\"anyOf\":[");
    for (int i = 0; i < 256; i++) {
        glt_printf(&b, "%s{\"type\":\"array\",\"minItems\":2,\"items\":{\"anyOf\":[", i ? "," : "");
        for (int k = 0; k < 3; k++) glt_printf(&b, "%s{\"type\":\"object\",\"properties\":{\"k%d\":{\"%s%s},\"k%d\":{\"const\":%d}},\"additionalProperties\":false}", k ? "," : "", k, kind[k], k ? "\"" : "", i + 3, i);
        glt_puts(&b, "]}}");
    }
    glt_puts(&b, "]}}}");
    glj *j = J(b.p); const glg_opts o = {.schema = j, .parallel = true}; glg *g = glg_new(V0, &o, err, sizeof err);
    if (!g) printf("limit met at once: %s\n", err);
    else {
        int s = glg_start(g); const char *p = " to=user";
        for (; *p; p++) s = glg_next(g, s, (uint8_t)*p);
        s = glg_next(g, s, GLT_MESSAGE);
        for (p = "{\"a\": [{\"k255\": 252}, {\"k255\": 252}]}"; *p && s >= 0; p++) s = glg_next(g, s, (uint8_t)*p);     // valid for alternative 252
        if (s < 0 && !WHY(g)) { bad++; printf("FAIL a valid text is forbidden and nothing says why, at \"%s\"\n", p); }
        else printf("limit said: %s\n", s < 0 ? WHY(g) : "none, the text passes");
        glg_free(g);
    }
    glj_free(j); glt_free(&b);
}
int main(void) {
    V0 = gv_vocab();
    integers(); pointers(); limits();
    printf(bad ? "glimmer guide: %d failures\n" : "glimmer guide: ok\n", bad); return bad != 0;
}
