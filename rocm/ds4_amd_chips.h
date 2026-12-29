// The Radeon chips that Qwen4, NemoChonk and Glimmer are compiled for, and why another one is refused.  scripts/card.sh has the same list
// for the launchers; the Makefile gives DS4_ROCM_ARCHS, the chips this program has kernels for (gfx1100, or several with commas).
#pragma once
#include <stdio.h>
#include <string.h>

#define DS4_AMD_TEXT_(...) #__VA_ARGS__
#define DS4_AMD_TEXT(...) DS4_AMD_TEXT_(__VA_ARGS__)
struct ds4_amd_chip { const char *name, *cards, *why; };     // why: null for a chip that is known
static const ds4_amd_chip ds4_amd_chips[] = {
    {"gfx1030", "RX 6800 to 6950", nullptr},
    {"gfx1031", "RX 6700 and 6750", nullptr},
    {"gfx1032", "RX 6600 and 6650", nullptr},
    {"gfx1100", "RX 7900", nullptr},
    {"gfx1101", "RX 7700 and 7800", nullptr},
    {"gfx1102", "RX 7600", nullptr},
    {"gfx1200", "RX 9060", nullptr},
    {"gfx1201", "RX 9070", nullptr},
    {"gfx1034", "RX 6400 and 6500", "its kernels were never compiled nor checked"},
    {"gfx103", "graphics inside a processor", "it has no memory of its own"},
    {"gfx1103", "graphics inside a processor", "it has no memory of its own"},
    {"gfx115", "graphics inside a processor", "it has no memory of its own (Strix Halo: make strix-halo)"},
    {"gfx101", "RX 5000", "the kernels need the instructions of RDNA2 or later"},
    {"gfx9", "Vega and Instinct", "the kernels are written for waves of 32 lanes, it has waves of 64"},
};
static inline size_t ds4_amd_chip_length(const char *arch) { return strcspn(arch, ":"); }        // "gfx1100:sramecc-"
// Null when this program runs on that chip; else what to tell, in `text`.
static inline const char *ds4_amd_refusal(const char *arch, char *text, size_t room) {
    const size_t n = ds4_amd_chip_length(arch);
    const ds4_amd_chip *chip = nullptr;
    for (const ds4_amd_chip &c : ds4_amd_chips) if (!chip && !strncmp(arch, c.name, strlen(c.name)) && (c.why || n == strlen(c.name))) chip = &c;
#ifdef DS4_ROCM_ARCHS
    const char *const built = DS4_AMD_TEXT(DS4_ROCM_ARCHS);
    for (const char *p = built; *p; ) {
        const size_t k = strcspn(p, ",");
        if (k == n && !strncmp(p, arch, n)) return nullptr;
        p += k + (p[k] == ',');
    }
    if (chip && !chip->why) {
        snprintf(text, room, "this program is built for %s, the card is a %.*s (%s): build it with make radeon ROCM_ARCH=%.*s", built, (int)n, arch, chip->cards, (int)n, arch);
        return text;
    }
#else
    if (chip && !chip->why) return nullptr;
#endif
    snprintf(text, room, "%.*s (%s) is not supported: %s.  Supported: RX 6600 to 6950, RX 7600 to 7900, RX 9060 and 9070", (int)n, arch,
             chip ? chip->cards : "unknown to this program", chip ? chip->why : "its kernels were never compiled nor checked");
    return text;
}
