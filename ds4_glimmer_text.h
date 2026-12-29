// Muse Glimmer text side: JSON values, tokenizer and chat template.
#ifndef DS4_GLIMMER_TEXT_H
#define DS4_GLIMMER_TEXT_H
#include "ds4_glimmer.h"
#include <setjmp.h>
#include <stdbool.h>

// Memory of the text side.  While a thread has a pool everything it takes here belongs to the pool, and what cannot be had,
// or goes past a limit, leaves by longjmp to pool->out with why and an HTTP code: no request can stop the server.  Without
// a pool, at start-up and in the tools, the lack of memory ends the program.
#define GLT_REQUEST_MAX ((size_t)512 << 20)                        // bytes of one request
#define GLT_TOTAL_MAX   ((size_t)1 << 30)                          // of all of them
#define GLT_VALUES_MAX  (1 << 20)                                  // JSON values of a request
typedef struct glt_block glt_block;
typedef struct { jmp_buf out; int code; const char *why; size_t used, most; long values; glt_block *all; } glt_pool;
glt_pool *glt_pool_use(glt_pool *p);                               // of this thread from now on, null: none; returns the one before
void  glt_pool_empty(glt_pool *p);                                 // frees all it holds
void *glt_alloc(void *p, size_t n);                                // realloc, never null
void *glt_zero(size_t n, size_t size);                             // calloc, never null
void  glt_drop(void *p);                                           // frees what the two above gave
void  glt_leave(int code, const char *why);                        // as they do; comes back only if the thread has no pool

typedef struct { char *p; size_t n, cap; } glt_buf;                // always zero-terminated once written
void glt_add(glt_buf *b, const char *s, size_t n);
void glt_puts(glt_buf *b, const char *s);
void glt_printf(glt_buf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void glt_free(glt_buf *b);

enum { GLJ_NULL, GLJ_BOOL, GLJ_NUM, GLJ_STR, GLJ_ARR, GLJ_OBJ };
typedef struct glj { int type; char *key, *s; size_t klen, len; double num; struct glj *child, *next; } glj;   // s: string bytes, or the number as written
glj *glj_parse(const char *s, size_t n);                           // null: not valid JSON
void glj_free(glj *v);
glj *glj_get(const glj *o, const char *key);                       // null: absent or not an object
const char *glj_str(const glj *v);                                 // null: not a string
void glj_dump(glt_buf *b, const glj *v);                           // ", " and ": " separators, input order
void glj_quote(glt_buf *b, const char *s, size_t n);
void glt_attr(glt_buf *b, const char *s);                          // name as the attribute of a call

typedef struct glt_vocab glt_vocab;
glt_vocab *glt_vocab_load(const glf_file *f, char *err, size_t nerr);
void glt_vocab_free(glt_vocab *v);
// special: control tokens written in the text become tokens.  Returns the count, *out is to be dropped.
int  glt_encode(const glt_vocab *v, const char *s, size_t n, bool special, int **out);
const char *glt_piece(const glt_vocab *v, int id, size_t *n);      // bytes of a token (control tokens: their name)
bool glt_is_control(const glt_vocab *v, int id);

enum { GLT_BOS = 200000, GLT_EOS = 200001, GLT_EOM = 200007, GLT_EOT = 200008, GLT_START = 200022, GLT_MESSAGE = 200023, GLT_PATCH = 200092 };
#define GLT_MAX_IMAGES 16
typedef struct { const char *url[GLT_MAX_IMAGES]; int n; } glt_images;     // URLs of the request, in the order of the prompt
// Renders the chat template of the model.  req: an OpenAI chat request.  0, or -1 with a message in err.
// Every image leaves one <|patch|> in the prompt, between its two marks.  images null: text only.
int glt_render(glt_buf *b, const glj *req, const char *date, glt_images *images, char *err, size_t nerr);
#endif
