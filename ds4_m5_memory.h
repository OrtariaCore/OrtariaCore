#ifndef DS4_M5_MEMORY_H
#define DS4_M5_MEMORY_H
/* NemoChonk (Mistral 5, packed experts): what goes in RAM, counted before any of it is taken, then again while it is.  What must stay free of
 * the machine or of a control group: ds4_ram_watch.h.  No card needed: tests/test_m5_memory.c. */
#include <stdbool.h>
#include <stdint.h>
#include "ds4_ram_watch.h"

#define M5_RAM_MIB        (1024ull * 1024ull)
#define M5_RAM_WORK       (384u * M5_RAM_MIB)   /* taken after the count: heap, threads, page tables, driver (RSS of the runs of 28/12: 300 to 330 MiB) */
#define M5_RAM_REQUESTS   (64u * M5_RAM_MIB)    /* the least a server keeps for its large requests */

typedef struct {
    uint64_t room;       /* RAM that can be taken */
    uint64_t forced;     /* experts that are not on the card, copies the lent places need, pinned buffers */
    uint64_t shadow;     /* second copies asked for */
    uint64_t mark;       /* a milestone */
    uint32_t n_marks;
    uint64_t grow;       /* more experts the card could take: they leave the RAM */
    uint64_t embd;       /* embeddings: in RAM, or read from the pages of the file */
    uint64_t requests;   /* what the server may take for the large requests */
} m5_ram_need;
typedef struct { uint64_t shadow, grow, requests, total, missing; uint32_t n_marks; bool embd_file; } m5_ram_choice;

/* Gives up, in this order and no more than needed: second copies, milestones, free memory of the card, embeddings in RAM,
 * half then most of the room for the requests.  missing != 0: it does not fit even so. */
static inline m5_ram_choice m5_ram_choose(const m5_ram_need *n) {
    m5_ram_choice c = { .shadow = n->shadow, .requests = n->requests, .n_marks = n->n_marks };
    uint64_t total = n->forced + M5_RAM_WORK + n->shadow + n->mark * n->n_marks + n->embd + n->requests;
#define M5_RAM_OVER (total > n->room ? total - n->room : 0u)
    uint64_t cut = M5_RAM_OVER < c.shadow ? M5_RAM_OVER : c.shadow;
    c.shadow -= cut; total -= cut;
    while (M5_RAM_OVER && c.n_marks) { c.n_marks--; total -= n->mark; }
    if (M5_RAM_OVER && n->grow) {
        cut = M5_RAM_OVER + 16u * M5_RAM_MIB;            /* experts are not divisible */
        c.grow = cut < n->grow ? cut : n->grow;
        total -= c.grow;
    }
    if (M5_RAM_OVER && n->embd) { c.embd_file = true; total -= n->embd; }
    while (M5_RAM_OVER && c.requests > M5_RAM_REQUESTS) {
        cut = c.requests / 2u < M5_RAM_REQUESTS ? c.requests - M5_RAM_REQUESTS : c.requests / 2u;
        c.requests -= cut; total -= cut;
    }
    c.total = total;
    c.missing = M5_RAM_OVER;
#undef M5_RAM_OVER
    return c;
}

/* While the model loads.  `n`: what was decided, less what was given up since; `taken` of it is in memory.  Nothing changes while the rest
 * fits (ds4_ram_fits).  Else the same things go in the same order, until the whole margin is there again.  False: with nothing optional
 * it does not fit even in half of the margin; c->missing is what the whole margin asks for, as at a new start. */
static inline bool m5_ram_again(m5_ram_need *n, uint64_t taken, const ds4_ram_now *now, m5_ram_choice *c) {
    const uint64_t total = n->forced + M5_RAM_WORK + n->shadow + n->mark * n->n_marks + n->embd + n->requests;
    if (taken > total) taken = total;
    n->grow = 0;                                /* the card is full by now */
    if (ds4_ram_fits(now, total - taken)) return true;
    n->room = ds4_ram_plus(taken, now->room);
    *c = m5_ram_choose(n);
    if (c->missing && c->total > ds4_ram_plus(taken, now->low)) return false;
    n->shadow = c->shadow;
    n->n_marks = c->n_marks;
    if (c->embd_file) n->embd = 0;
    n->requests = c->requests;
    return true;
}
#endif
