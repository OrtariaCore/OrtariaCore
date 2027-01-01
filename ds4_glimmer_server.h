// HTTP server for Muse Glimmer: OpenAI chat completions, text and images, one request at a time.
#ifndef DS4_GLIMMER_SERVER_H
#define DS4_GLIMMER_SERVER_H
#include <stdbool.h>
#define GLM_CTX_MAX 1048576                                        // what the model was trained for, and the default
#define GLM_MARGIN 256                                               // MiB left free by an automatic context: supposed, not measured on a card with a desktop
typedef struct { const char *model, *draft, *vision, *host, *name, *cache; int port, ctx, ctx_most, max_tokens, margin; long cache_mib; bool cors; volatile int *stop; } glm_server_opts;   // cache: folder of the conversations kept on disk, or null.  ctx 0: the largest that leaves margin MiB free, ctx_most at most (0: no limit), see glm_room
bool glm_is_glimmer(const char *path);                             // reads the start of the GGUF file only
int  glm_serve(const glm_server_opts *o);
#endif
