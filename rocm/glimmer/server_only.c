/* Linked in the server of `make radeon-glimmer`, whose ds4.c is built for the processor: the limit of the memory of the requests, which
 * ds4.c only has with a card.  Without effect: other models run on the processor there, and take what they need. */
#include <stddef.h>
#define WEAK __attribute__((weak))
void ds4_request_memory_set(size_t bytes);
size_t ds4_request_memory(void);
WEAK void ds4_request_memory_set(size_t bytes) { (void)bytes; }
WEAK size_t ds4_request_memory(void) { return 0; }
