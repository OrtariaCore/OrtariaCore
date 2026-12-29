// The records of pack.h for Q5_K and Q6_K, and the rows of the IQ4_NL n-gram table, against ggml's dequantization: no card.
// make test-qwen4-pack GGML_LIB=<directory of libggml-base.so>
#include "../cuda/mistral5/pack.h"
#include "../cuda/qwen4/ngram_row.h"
#include "../cuda/qwen4/lend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
extern "C" {
void dequantize_row_q5_K(const void *, float *, int64_t);
void dequantize_row_q6_K(const void *, float *, int64_t);
void dequantize_row_iq4_nl(const void *, float *, int64_t);
struct ggml_init_params { size_t size; void *mem; bool no_alloc; };
void *ggml_init(ggml_init_params);
}
static uint32_t rnd() { static uint32_t s = 2463534242u; s ^= s << 13; s ^= s >> 17; return s ^= s << 5; }
static uint16_t half_of() { return (uint16_t)((8 + rnd() % 3) << 10 | (rnd() & 1023)); }
static float f16(uint16_t h) { return ldexpf((float)((h & 1023) + 1024), (h >> 10 & 31) - 25)*(h >> 15 ? -1 : 1); }

// weight i of a row, read the way the kernels do
static float weight(int type, const uint8_t *rec, int row, int i) {
    const int nw = m5r_words(type), g = i >> 5, k = i & 31;
    const uint8_t *tail = rec + (size_t)nw*128;
    const auto word = [&](int w) { uint32_t v; memcpy(&v, rec + m5r_word_at(nw, w, row), 4); return v; };
    const auto byte = [](uint32_t v, int n) { return (v >> 8*n) & 255; };
    uint16_t h;
    if (type == M5R_Q6_K) {
        const int a = (g >> 2)*24, u = g & 3, j = k >> 2;
        const uint32_t lo = word(a + 4*u + (k >> 3)), hi = word(a + 16 + 2*u + (k >> 4));
        uint32_t v = ((lo >> 4*(j & 1)) & 0x0F0F0F0Fu) | ((hi >> 2*(j & 3)) & 0x03030303u) << 4; v |= (v & 0x20202020u)*6u;
        memcpy(&h, tail + 512 + 2*row, 2);
        return f16(h)*(float)((const int8_t *)tail)[16*row + 2*g + (k >> 4)]*(float)(int8_t)byte(v, k & 3);
    }
    const uint32_t lo = word(4*g + (k >> 3)), hi = word(32 + g); const int j = k >> 2;
    const uint32_t v = ((lo >> 4*(j & 1)) & 0x0F0F0F0Fu) | ((hi >> j) & 0x01010101u) << 4;
    uint32_t t[4]; memcpy(t, tail + 16*row, 16);
    const uint64_t s = (uint64_t)(t[3] & 0xFFFF) << 32 | t[1], m = (uint64_t)(t[3] >> 16) << 32 | t[2];
    return f16((uint16_t)t[0])*(float)((s >> 6*g) & 63)*(float)byte(v, k & 3) - f16((uint16_t)(t[0] >> 16))*(float)((m >> 6*g) & 63);
}
// The places lent to prompts: whatever the sizes, what memory must hold while they are lent stays under its limit.
static int lending() {
    const uint64_t M = 1 << 20, total_experts = 11550*M; int bad = 0, how[3] = {0, 0, 0};
    const auto say = [&](bool good, const char *what) { bad += !good; printf("lend   %s %s\n", what, good ? "ok" : "FAILED"); };
    bool fits = true, whole = true, best = true;
    for (uint64_t card = 512; card < 11600; card += 97) for (uint64_t lend = 100; lend < 700; lend += 61) for (uint64_t limit = 1024; limit < 12000; limit += 53) {
        const uint64_t total = 11550*M, kept = 30*M, second = 92*M; const int h = qx_lends_how(total, card*M, lend*M, kept, second, limit*M); ++how[h];
        const uint64_t there = std::min(total, (card + lend)*M - kept), one = total - there + lend*M, two = one + second;
        if (h && limit*M < total) fits = fits && (h == 2 ? two : one) <= limit*M;
        if (h) whole = whole && (h == 2 ? lend*M + second : lend*M) < there;
        if (h < 2 && limit*M < total) best = best && (two + 17*M > limit*M || lend*M + second + 17*M > there);
    }
    say(fits, "memory holds the experts of the lent places"); say(whole, "the lent places are those of experts"); say(best && how[0] && how[1] && how[2], "no less than what fits");
    say(qx_lends_how(11550*M, 3000*M, 439*M, 30*M, 92*M, 0) == 2 && !qx_lends_how(11550*M, 3000*M, 30*M, 30*M, 92*M, 0), "a copy of all of them, nothing to lend");
    say(!qx_twice_bytes(8100*M, 3400*M, 8700*M, 1024*M) && qx_twice_bytes(8100*M, 3400*M, 10770*M, 1024*M) == 1646*M && qx_twice_bytes(4000*M, 7000*M, 10770*M, 1024*M) == 2048*M && qx_twice_bytes(4000*M, 900*M, 10770*M, 1024*M) == 900*M, "second copies");
    // simulated cards of 8 and 12 GB: the experts without a place there; the rest in memory was measured: 940 MiB, and up to 680 of file cache
    const uint64_t table = 10988*M, embedding = 970*M, lent = 634*M;
    const auto peak = [&](uint64_t held, uint64_t room, uint64_t table, bool *away) {
        const uint64_t limit = qx_host_room(room, table); *away = qx_embedding_away(held, lent, limit);
        const uint64_t twice = qx_twice_bytes(held, total_experts - held, limit, *away ? QX_FREE : QX_FREE_EMBEDDING);
        return table + held + (twice > lent ? twice : lent) + (*away ? 0 : embedding) + 1620*M; };
    bool a, b, c, d, e; const uint64_t G = 1024*M;
    say(peak(7885*M, 24*G, table, &a) <= 23040*M && peak(7885*M, 23186*M, table, &b) <= 22162*M && peak(3930*M, 24*G, table, &c) <= 23040*M && peak(7885*M, 11*G, 0, &d) <= 10752*M && peak(3930*M, 11*G, 0, &e) <= 10752*M, "memory left on machines of 24 and 11 GiB");
    say(!a && b && !c && d && !e, "the embedding stays in its file with 8 GB of card and 23 or 11 GiB, not with 24, nor with 12 GB of card");
    bool room_left = true;                                   // a copy of it leaves room for the experts of the lent places, however many, and what must stay free
    for (uint64_t held = 0; held < 11550; held += 37) for (uint64_t limit = 1024; limit < 24000; limit += 53) for (uint64_t places : {uint64_t(0), lent, 1300*M})
        if (!qx_embedding_away(held*M, places, limit*M)) room_left = room_left && held*M + std::max(places, qx_twice_bytes(held*M, (11550 - held)*M, limit*M, QX_FREE_EMBEDDING)) + 1792*M <= limit*M;
    say(room_left, "a copy of the embedding leaves room");
    // what the card will hold, asked before the experts are loaded: the stage is counted, and lent places when they are lent only
    const uint64_t stage = 92*M, none_cap = UINT64_MAX; int ways; bool less = true;
    for (uint64_t card = 0; card < 12600; card += 41) for (uint64_t lend : {0, 20, 163, 439, 542, 1500}) for (uint64_t limit : {0, 1024, 4000, 8704, 11028, 20000}) for (uint64_t cap : {none_cap, 3000*M}) {
        const uint64_t kept = lend ? 30*M : 0, on = qx_card_holds(total_experts, card*M, lend*M, kept, stage, 1, limit*M, cap, &ways), b = std::min(card*M, cap);
        if (b >= total_experts) { less = less && on == total_experts && !ways; continue; }
        less = less && on <= total_experts && on <= (b > stage ? b - stage : 0) + (ways ? lend*M - kept : 0) && (ways || on == (b > stage ? b - stage : 0));
        if (ways && cap == none_cap && limit*M && limit*M < total_experts) less = less && total_experts - on + lend*M + (ways == 2 ? stage : 0) <= limit*M;
    }
    say(less, "never more on the card than it can hold");
    say(qx_card_holds(total_experts, 50*M, 20*M, 30*M, stage, 1, 9000*M, none_cap, &ways) == 0 && !ways, "a scratch smaller than what a pass keeps, and no room: no experts, not 2^64 bytes");
    say(qx_card_holds(total_experts, 3700*M, 439*M, 30*M, stage, 1, 7000*M, none_cap, &ways) == 3608*M && !ways && qx_card_holds(total_experts, 3700*M, 439*M, 30*M, stage, 1, 8704*M, none_cap, &ways) == 4017*M && ways == 2, "places that memory has no room for are not counted");
    // the memory left for the experts: the old figures where there is plenty, never 1 GiB that is not there
    say(qx_host_room(24*G, table) == 24*G - 2560*M - table && qx_host_room(11*G, 0) == 8704*M && qx_host_room(3584*M, 0) == G && qx_host_room(2*G, 0) == 768*M && qx_host_room(G, 0) == 1 && qx_host_room(0, table) == 1, "memory for the experts");
    bool grows = true; for (uint64_t r = 0; r < 24000; r += 7) grows = grows && qx_host_room((r + 7)*M, 0) >= qx_host_room(r*M, 0) && (r < 1300 || qx_host_room(r*M, 0) + 1280*M <= r*M);
    say(grows, "more memory never leaves less, and the process keeps 1.25 GiB");
    say(qx_copies_all(total_experts, 0, QX_FREE) && !qx_copies_all(total_experts, total_experts, QX_FREE) && qx_copies_all(total_experts, 14848*M - 2560*M, QX_FREE) && qx_copies_all(total_experts, total_experts, 0), "a copy of every expert: half a GiB stays free, but for DS4_QWEN4_HOST_MIB");
    say(qx_embedding_away(7885*M, lent, std::min(6000*M, qx_host_room(40*G, 0))) && !qx_embedding_away(7885*M, lent, qx_host_room(40*G, 0)), "the embedding follows DS4_QWEN4_HOST_MIB");
    const uint16_t most[] = {0x447F, 0xC47F, 0, 0x8001}, wide[] = {0, 0x4480}, minus[] = {0xC480, 0}, none[] = {0x7FC0};
    say(qx_half_holds(most, 4) && !qx_half_holds(wide, 2) && !qx_half_holds(minus, 2) && !qx_half_holds(none, 1), "weights that halves can hold");
    return bad;
}
int main() {
    ggml_init({1024, nullptr, false});
    int failed = lending();
    for (int type : {M5R_Q5_K, M5R_Q6_K}) {
        const int rows = 64, cols = 512; const uint32_t bb = m5r_block_bytes(type);
        std::vector<uint8_t> raw((size_t)rows*(cols/256)*bb), rec(raw.size());
        for (auto &b : raw) b = (uint8_t)(rnd() >> 11);
        for (size_t i = 0; i < raw.size(); i += bb) { uint16_t h = half_of(); if (type == M5R_Q6_K) memcpy(&raw[i + 208], &h, 2); else { memcpy(&raw[i], &h, 2); h = half_of(); memcpy(&raw[i + 2], &h, 2); } }
        m5r_pack_matrix(type, raw.data(), rows, cols, rec.data());
        double worst = 0, most = 0; std::vector<float> y(cols);
        for (int r = 0; r < rows; ++r) {
            const uint8_t *p = &raw[(size_t)r*(cols/256)*bb];
            if (type == M5R_Q5_K) dequantize_row_q5_K(p, y.data(), cols); else dequantize_row_q6_K(p, y.data(), cols);
            for (int i = 0; i < cols; ++i) {
                const float v = weight(type, &rec[((size_t)(r/32)*(cols/256) + i/256)*32*bb], r & 31, i & 255);
                worst = fmax(worst, fabs(v - y[i])); most = fmax(most, fabs(y[i]));
            }
        }
        const bool ok = most > 0 && worst <= 2e-6*most; failed += !ok;
        printf("record type %d: difference %.1e of %.1e %s\n", type, worst, most, ok ? "ok" : "FAILED");
    }
    {
        size_t bad = 0, zero = 0; const int n = 4096; std::vector<uint8_t> row(72); float a[128], b[128];
        for (int r = 0; r < n; ++r) {
            for (auto &v : row) v = (uint8_t)(rnd() >> 11);
            for (int k = 0; k < 4; ++k) { const uint16_t h = half_of() | (rnd() & 1) << 15; memcpy(&row[18*k], &h, 2); }
            dequantize_row_iq4_nl(row.data(), a, 128); qwen4_ngram_iq4_nl(row.data(), b, 128);
            for (int i = 0; i < 128; ++i) { bad += memcmp(&a[i], &b[i], 4) != 0; zero += a[i] == 0; }
        }
        failed += bad || zero; printf("IQ4_NL rows: %zu of %d values differ %s\n", bad, n*128, bad || zero ? "FAILED" : "ok");
    }
    return failed != 0;
}
