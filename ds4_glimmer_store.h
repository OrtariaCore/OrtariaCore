// Conversations of the Muse Glimmer server kept on disk: the caches of a prompt already read come back in
// seconds instead of being computed again.  One live conversation, one background writer.
#ifndef DS4_GLIMMER_STORE_H
#define DS4_GLIMMER_STORE_H
#include "ds4_glimmer.h"
#include <stdbool.h>
#define GLK_MIN 4096                                            // fewest tokens worth a file, and worth a new one
typedef struct { int at, cols, rows; uint8_t print[32], *px; } glk_image;      // tokens at .. at + cols*rows - 1; px is not stored
typedef struct glk glk;

// Tokens shared by two prompts, at most max.  An image counts whole or not at all.
int  glk_common(const int *a, int na, const glk_image *ia, int nia, const int *b, int max, const glk_image *ib, int nib);

// Files go to dir/glimmer, which is made private.  mib: most space they take.  Null: err says why.
glk *glk_open(const char *dir, long mib, glm_engine *e, int ctx, void (*say)(const char *fmt, ...), char *err, size_t nerr);
void glk_close(glk *k, int seconds);                            // lets a save in progress end, for that long

// The live conversation is not to be written, until told otherwise.
void glk_secret(glk *k, bool yes);
// Files and bytes there now.  glk_clear deletes them all, those of other models too, gives up the save in progress and makes
// the live conversation secret; it says what is gone and returns how many files could not be deleted.
void glk_usage(glk *k, int *files, uint64_t *bytes);
int  glk_clear(glk *k, int *files, uint64_t *bytes);

// Saves the first n tokens of the live conversation in the background.  low: lowest position the rings still hold.
// False: nothing started.  wait: a save in progress is waited for, otherwise it wins.
bool glk_save(glk *k, const int *tok, int n, const glk_image *im, int nim, int low, bool wait);
int  glk_saved(const glk *k);                                   // tokens of the live conversation that a file or a save in progress holds
// To be called before the engine writes positions [from, to).  Waits for a save that still needs what they replace, and
// gives that save up after patience ms.
void glk_touch(glk *k, int from, int to, int patience);
// Looks for a file that holds more of this prompt than the live tokens it can keep, and loads it.  Returns the tokens now in the
// cache and sets low; live if there is none; -1 if a file turned out to be damaged and the cache is lost.
int  glk_restore(glk *k, const int *tok, int n, const glk_image *im, int nim, int live, int *low);
#endif
