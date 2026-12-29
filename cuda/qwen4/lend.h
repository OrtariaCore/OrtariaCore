/* What fits where when the experts share the card with the scratch of the prompts: sums only, tested without a card (test_qwen4_pack). */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* Places can be lent when memory has a copy of every expert, or room for those of the lent places beside the ones the card cannot
 * hold.  second: the other half of the stage, lent with the scratch.  0: no, 1: the scratch alone, 2: with the second half. */
static inline int qx_lends_how(uint64_t total, uint64_t budget, uint64_t lend, uint64_t kept, uint64_t second, uint64_t host_limit) {
    const uint64_t rounding = (uint64_t)16 << 20;             /* places are whole experts, of a few sizes */
    if (lend <= kept) return 0;
    const uint64_t room = budget + lend - kept, card = room < total ? room : total;
    for (int with = second ? 2 : 1; with; with--) {
        const uint64_t gone = lend + (with == 2 ? second : 0u) + rounding;
        if (gone < card && (!host_limit || host_limit >= total || total - card + gone <= host_limit)) return with;
    }
    return 0;
}

/* What a card with `budget` bytes for the experts holds of them, for the engine that loads them and for the one who asks before.  They
 * fit whole, or the stage comes first, and the lent places are counted when they can be lent (how, as above).  cap: DS4_QWEN4_EXPERT_MIB. */
static inline uint64_t qx_card_holds(uint64_t total, uint64_t budget, uint64_t lend, uint64_t kept, uint64_t stage, int wide, uint64_t host_limit, uint64_t cap, int *how) {
    uint64_t b = budget < cap ? budget : cap;
    *how = 0;
    if (total <= b) return total;
    if (b <= stage) return 0;
    b -= stage;
    if ((*how = qx_lends_how(total, b, lend, kept, wide ? stage : 0u, host_limit)) != 0) {
        const uint64_t gone = lend + (*how == 2 ? stage : 0u), most = cap > gone ? cap : gone;
        b += lend - kept;
        if (b > most) b = most;
    }
    return b < total ? b : total;
}

/* Memory for the experts: `room`, all that the process may hold, less the n-gram table when it is there and 2.5 GiB for the token
 * embedding, the process and some file cache.  Under 1 GiB: what the process alone, 1.25 GiB, leaves of that, for the embedding then
 * stays in its file.  Never 0, which is no limit. */
static inline uint64_t qx_host_room(uint64_t room, uint64_t table) {
    const uint64_t GiB = (uint64_t)1 << 30, beside = table + ((uint64_t)5 << 29), alone = table + ((uint64_t)5 << 28);
    if (room > beside + GiB) return room - beside;
    const uint64_t left = room > alone ? room - alone : 0u;
    return left > GiB ? GiB : left ? left : 1u;
}

/* What stays free beside the second copies below: more when memory also has a copy of the token embedding, 0.95 GiB, which comes first: a
 * rare word costs two reads of the disk without it, and the answers were 2 to 3 % slower. */
#define QX_FREE ((uint64_t)1 << 30)
#define QX_FREE_EMBEDDING ((uint64_t)7 << 28)

/* One copy of each expert, on the card or in memory: bytes of memory for a second copy of those on the card that come and go, which
 * then leave without being copied back.  Those of the lent places are among them.  held: the experts the card has no place for.  At
 * most 2 GiB, and `spare` stays free. */
static inline uint64_t qx_twice_bytes(uint64_t held, uint64_t on_card, uint64_t host_limit, uint64_t spare) {
    const uint64_t most = (uint64_t)2 << 30;
    if (held + spare >= host_limit) return 0;
    uint64_t b = host_limit - held - spare;
    if (b > most) b = most;
    return b < on_card ? b : on_card;
}

/* A copy of every expert in memory, those of the card too: it must leave half a GiB, or `spare` when that is less. */
static inline int qx_copies_all(uint64_t total, uint64_t host_limit, uint64_t spare) {
    const uint64_t half = (uint64_t)1 << 29;
    return !host_limit || host_limit >= total + (spare < half ? spare : half);
}

/* The token embedding stays in its file where a copy would not leave QX_FREE_EMBEDDING beside the experts the card cannot hold and their
 * second copies: those of the lent places, `places` bytes, 0.75 GiB at least. */
static inline int qx_embedding_away(uint64_t held, uint64_t places, uint64_t host_limit) {
    const uint64_t second = (uint64_t)3 << 28;
    return host_limit < held + (places > second ? places : second) + QX_FREE_EMBEDDING;
}

/* BF16 weights that iq_half.cuh can hold: 64 times each of them is a finite half, so less than 1024. */
static inline int qx_half_holds(const uint16_t *v, size_t n) {
    unsigned most = 0;
    for (size_t k = 0; k < n; k++) if ((v[k] & 0x7FFFu) > most) most = v[k] & 0x7FFFu;
    return most < 0x4480u;
}
