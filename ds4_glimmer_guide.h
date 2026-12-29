// Constrained output for Muse Glimmer: JSON objects, JSON schemas and tool calls that always fit.
#ifndef DS4_GLIMMER_GUIDE_H
#define DS4_GLIMMER_GUIDE_H
#include "ds4_glimmer_text.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct glg glg;                                            // one request, one thread at a time
typedef struct {
    bool json;                                                     // the answer is a JSON object
    const glj *schema;                                             // or follows this schema
    const glj *tools;                                              // tools the model may call, null: none
    bool required; const char *named;                              // the turn is a call, of this tool only
    bool parallel;
} glg_opts;
// The grammar of a whole assistant turn: headers, free reasoning, constrained answer and calls.
// Null with a message in err when a schema holds something that cannot be guaranteed.  The JSON trees must outlive it.
glg *glg_new(const glt_vocab *v, const glg_opts *o, char *err, size_t nerr);
void glg_free(glg *g);
bool glg_prepare(const glt_vocab *v);                              // done once, by glg_new if need be; false: no memory, or tokens are missing
// Why a -1 or an empty list of the functions below is no answer: a limit was met, the state may allow more.  Null: it is one.
const char *glg_gave_up(const glg *g);
void glg_retry(glg *g);                                            // forgets it: the limit was met away from the text
// States are small integers.  They stay valid until glg_trim, which keeps one and returns its new name.
int  glg_start(glg *g);
int  glg_next(glg *g, int state, int token);                       // -1: the token is forbidden here
const int *glg_allowed(glg *g, int state, int *n);                  // every allowed token in id order, or null when they are thousands
int  glg_trim(glg *g, int state);
// Arguments of a call to a strict tool, from the body of its message: 1 done, 0 not a strict tool, -1 not a whole call.
int  glg_arguments(glg *g, const char *tool, const char *body, size_t n, glt_buf *args);
#ifdef __cplusplus
}
#endif
#endif
