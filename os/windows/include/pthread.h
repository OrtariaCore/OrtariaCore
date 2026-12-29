/* Windows build only: see ../ds4_win.h */
#pragma once
#if defined(__MINGW32__) && defined(__cplusplus)
#include_next <pthread.h>
#else
#include "../ds4_win.h"
#endif
