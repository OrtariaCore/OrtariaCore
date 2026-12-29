/* What os/windows/ds4_win.h gives to the .cu files, for a test on Linux: tests/cudart_none.cpp has the bodies. */
#ifndef DS4_WIN_CARD_TEST_H
#define DS4_WIN_CARD_TEST_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
uint64_t ds4_win_pin_take(uint64_t bytes);
void     ds4_win_pin_give(uint64_t bytes);
uint64_t ds4_win_pin_used(void);
uint64_t ds4_win_pin_limit(void);
uint64_t ds4_win_memory_free(void);
void    *ds4_win_pages(uint64_t bytes);
void     ds4_win_pages_free(void *p);
#ifdef __cplusplus
}
#endif
#endif
