// Glimmer: other programs take the RAM before its embedding is pinned, or while the weights are read.  The real loader (ds4_glimmer_cuda.cu),
// a runtime without a card (cudart_none.cpp), a file with two tensors that are holes, and a RAM that is made up: nothing is ever short here.
// test_glimmer_ram   (make test-glimmer-ram)
#include "../ds4_glimmer.h"
#include "../ds4_linux_memory.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
extern size_t stub_card;
enum { EMBD = 6656, MB = 1 << 20 };
static std::string model() {
    std::string h = "GGUF"; const auto num = [&](uint64_t v, int n) { h.append((const char *)&v, n); };
    const uint64_t cells = (uint64_t)EMBD*GLM_VOCAB, first = cells/256*84, at2 = (first + 31)/32*32, second = cells/256*144;
    num(3, 4); num(2, 8); num(0, 8);
    const auto tensor = [&](const char *name, int type, uint64_t at) { num(strlen(name), 8); h += name; num(2, 4); num(EMBD, 8); num(GLM_VOCAB, 8); num(type, 4); num(at, 8); };
    tensor("token_embd.weight", GLF_Q2_K, 0); tensor("output.weight", GLF_Q4_K, at2);
    char name[] = "/tmp/ds4-glimmer-ram-XXXXXX"; const int fd = mkstemp(name);
    if (fd < 0 || write(fd, h.data(), h.size()) != (ssize_t)h.size() || ftruncate(fd, (off_t)((h.size() + 31)/32*32 + at2 + second))) exit(2);
    close(fd); return name;
}
// free_mib at the start; `take` more go to others once `at` MiB of ours are taken.  stage: where it must stop, or null
static int one(const std::string &file, const char *what, long free_mib, long at, long take, const char *stage) {
    fflush(stdout);
    if (!fork()) {
        char name[] = "/tmp/ds4-ram-XXXXXX", said[] = "/tmp/ds4-said-XXXXXX", next[64]; close(mkstemp(name)); snprintf(next, sizeof next, "%s.new", name);
        const int out = mkstemp(said); unlink(said); dup2(out, 2);
        const long before = (long)(ds4_linux_own_memory() >> 20); std::atomic<bool> end{false}; bool taken = false;
        const auto now_free = [&] {
            const long used = std::max(0L, (long)(ds4_linux_own_memory() >> 20) - before); if (at >= 0 && used >= at) taken = true;
            FILE *const f = fopen(next, "w"); fprintf(f, "MemAvailable: %ld kB\n", std::max(0L, free_mib - used - (taken ? take : 0)) << 10); fclose(f); rename(next, name);
        };
        now_free(); setenv("DS4_RAM_TEST_MEMINFO", name, 1); setenv("DS4_RAM_TEST_NO_GROUP", "1", 1); stub_card = (size_t)64 << 30;
        std::thread t([&] { while (!end) { now_free(); usleep(500); } });
        char err[512] = ""; const bool opened = glm_open(file.c_str(), nullptr, 32768, err, sizeof err) != nullptr;
        end = true; t.join(); unlink(name);
        const long kept = (long)(ds4_linux_own_memory() >> 20) - before;
        char text[8192] = ""; const ssize_t n = pread(out, text, sizeof text - 1, 0); text[n > 0 ? n : 0] = 0;
        const char *const line = strstr(text, "ds4-error: "); char where[16] = ""; long need = 0, have = 0, miss = 0;
        const int read = line ? sscanf(line, "ds4-error: {\"code\":\"ram_short\",\"model\":\"Glimmer\",\"stage\":\"%15[a-z]\",\"limit\":\"%*[a-z]\",\"needed_mib\":%ld,\"available_mib\":%ld,\"missing_mib\":%ld}", where, &need, &have, &miss) : 0;
        const bool right = !opened && kept < 100 && (stage ? read == 4 && !strcmp(where, stage) && miss > 0 && miss == need - have && strstr(err, "not enough RAM") : !line && strstr(err, "output_norm.weight: missing"));
        printf("%-60s %s%s\n", what, stage ? "stops, " : "reads on to the end of the file", stage ? (std::to_string(miss) + " MiB missing, stage " + where).c_str() : "");
        if (!right) printf("  FAILED: %s, %ld MiB kept\n%s", err, kept, text);
        fflush(stdout); _exit(!right);
    }
    int s = 0; wait(&s); return !WIFEXITED(s) || WEXITSTATUS(s);
}
int main() {
    const std::string file = model(); int bad = one(file, "enough RAM", 2000, -1, 0, nullptr);
    bad |= one(file, "100 MiB taken by others, still enough", 1200, 200, 100, nullptr);
    bad |= one(file, "too little from the start", 800, -1, 0, "start");
    bad |= one(file, "900 MiB taken once the embedding is there", 1400, 450, 900, "loading");
    unlink(file.c_str()); puts(bad ? "FAILED" : "PASS"); return bad;
}
