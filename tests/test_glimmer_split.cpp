// The long attention gives every line of queries to its blocks once, whatever the number of processors of the card.
#define __host__
#define __device__
#define __forceinline__ inline
#include "../cuda/glimmer/longsplit.cuh"
#include <cstdio>
int main() {
    long bad = 0, seen = 0;
    for (int sms = 1; sms <= 512; ++sms) for (int nq = 256; nq <= 2048; ++nq) {
        const gl_lwork w = gl_long_work(nq, sms); int id = 0;
        bad += w.lines*GL_LQ < 2*nq || w.full % sms || (w.pieces && w.pieces != sms) || w.lines - w.full >= sms;   // whole rounds of the card
        for (int line = 0; line < w.lines; ++line) {               // parts 0 .. k - 1 of each line, one block after the other
            const int first = gl_long_first(w, line), k = gl_long_first(w, line + 1) - first;
            bad += first != id || k < 1 || (line < w.full && k != 1);
            for (int i = 0; i < k; ++i, ++id) { const gl_lpart p = gl_long_part(w, id); bad += p.line != line || p.i != i || p.k != k; }
        }
        bad += id != w.full + w.pieces; ++seen;
    }
    printf(bad ? "glimmer split: %ld failures\n" : "glimmer split: ok (%ld splits)\n", bad ? bad : seen);
    return bad != 0;
}
