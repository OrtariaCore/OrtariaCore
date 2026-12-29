/* Two files of tests/test_qwen4_run: the 40 best log-probabilities of each position.  compare_probs REFERENCE OTHER
 * The divergence of OTHER from REFERENCE on these words and the rest, and how often the best word is the same.
 * Returns 0 when they agree (mean <= 0.01, best word 98 %), 1 when they are apart, 2 when they have nothing to do with each other. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { int n, id[64]; double p[64]; } row;
static int next(FILE *f, row *r) {
    static char line[1 << 16];
    do if (!fgets(line, sizeof(line), f)) return 0; while (!line[strspn(line, " \r\n")]);
    r->n = 0;
    for (char *x = strtok(line, " \r\n"); x && r->n < 64; x = strtok(NULL, " \r\n")) if (sscanf(x, "%d:%lf", &r->id[r->n], &r->p[r->n]) == 2) r->n++;
    return r->n > 0;
}
static int order(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
int main(int argc, char **argv) {
    FILE *f = argc > 2 ? fopen(argv[1], "r") : NULL, *g = argc > 2 ? fopen(argv[2], "r") : NULL; row a, b;
    static double all[1 << 20]; int n = 0, same = 0, x = 0, y = 0; double sum = 0;
    if (!f || !g) { fprintf(stderr, "cannot read them\n"); return 3; }
    while (n < 1 << 20 && (x = next(f, &a)) & (y = next(g, &b))) {
        double low = b.p[0], ra = 1, rb = 1, k = 0; int ia = 0, ib = 0;
        for (int i = 0; i < b.n; i++) { if (b.p[i] < low) low = b.p[i]; if (b.p[i] > b.p[ib]) ib = i; }
        for (int i = 0; i < a.n; i++) {
            double q = low; if (a.p[i] > a.p[ia]) ia = i;
            for (int j = 0; j < b.n; j++) if (b.id[j] == a.id[i]) q = b.p[j];
            k += exp(a.p[i])*(a.p[i] - q); ra -= exp(a.p[i]); rb -= exp(q);
        }
        if (ra > 1e-9) k += ra*log(ra/fmax(rb, 1e-9));
        same += a.id[ia] == b.id[ib]; all[n++] = k; sum += k;
    }
    if (!n || x != y) { printf("not the same number of positions, %d in common\n", n); return 3; }
    qsort(all, (size_t)n, sizeof(all[0]), order);
    const double mean = sum/n, first = 100.0*same/n; const int rc = !(mean <= 0.2 && first >= 80) ? 2 : mean <= 0.01 && first >= 98 ? 0 : 1;
    printf("KL on 40 words: mean %.5f, median %.5f, worst %.3f; best word the same %d of %d (%.1f %%) %s\n", mean, all[n/2], all[n - 1], same, n, first, rc == 0 ? "ok" : rc == 1 ? "APART" : "WRONG");
    return rc;
}
