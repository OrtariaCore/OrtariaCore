#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include "ds4_linux_memory.h"

static void memory_case(const char *text, bool valid, uint64_t expected) {
    FILE *fp = tmpfile();
    assert(fp);
    assert(fwrite(text, 1, strlen(text), fp) == strlen(text));
    rewind(fp);
    uint64_t bytes = 123;
    assert(ds4_linux_nonmovable_memory_parse(fp, &bytes) == valid);
    if (valid) assert(bytes == expected);
    fclose(fp);
}

int main(void) {
    memory_case("MemAvailable: 100 kB\n", true, 100 * 1024);
    memory_case("MemAvailable: 100 kB\nCmaFree: 30 kB\n", true, 70 * 1024);
    memory_case("CmaTotal: 0 kB\nCmaFree: 30 kB\nMemAvailable: 100 kB\n",
                true, 70 * 1024);
    memory_case("MemAvailable: 10 kB\nCmaFree: 30 kB\n", true, 0);
    memory_case("MemAvailable: 0 kB\n", true, 0);
    memory_case("CmaFree: 30 kB\n", false, 0);
    memory_case("MemAvailable: 18446744073709551615 kB\n", false, 0);
    /* what a process may hold: the machine, or its control groups; what the others of the group hold is not for it */
    const uint64_t G = 1ull << 30;
    assert(ds4_linux_process_room(30 * G, 10 * G, UINT64_MAX, 11 * G) == 40 * G);
    assert(ds4_linux_process_room(30 * G, 10 * G, 24 * G - 11 * G, 11 * G) == 24 * G);        /* alone under 24 GiB, 11 taken already */
    assert(ds4_linux_process_room(30 * G, 10 * G, 24 * G - 14 * G, 11 * G) == 21 * G);        /* with another program that holds 3 */
    assert(ds4_linux_process_room(5 * G, 0, 24 * G, 0) == 5 * G);
    assert(ds4_linux_process_room(UINT64_MAX, 1, UINT64_MAX, 1) == UINT64_MAX);
    FILE *fp = tmpfile();
    assert(fp && fputs("VmRSS:	 900 kB\nRssAnon:	 100 kB\nRssFile:	 700 kB\nRssShmem:	 20 kB\n", fp) >= 0);
    rewind(fp);
    assert(ds4_linux_own_memory_parse(fp) == 120 * 1024);
    fclose(fp);
    char *const mine = malloc(64u << 20);
    const uint64_t before = ds4_linux_own_memory();
    memset(mine, 1, 64u << 20);
    assert(before && ds4_linux_own_memory() >= before + (60u << 20) && mine[1]);
    free(mine);
    puts("Linux nonmovable memory: PASS");
    return 0;
}
