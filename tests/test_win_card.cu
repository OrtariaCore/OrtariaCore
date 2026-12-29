// What Windows leaves to a GeForce: the first thing to run on a real PC.  No model.  Three figures of the Windows version are guesses until
// this has run there: how much memory can be pinned (ds4_win_pin_limit), how much of the card is left aside (DS4_WIN_VRAM_RESERVE_MIB), and
// that a launch waits in a queue until somebody asks for the stream (ds4_win_flush).  Lines "MESURE" go to the summary of the trial.
// Changes nothing; what it takes it gives back.  Ends with 0, 1: something failed, 3: no card.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int bad;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("FAILED line %d: %s\n", __LINE__, cudaGetErrorString(e_)); fflush(stdout); bad++; } } while (0)
__global__ void mark(volatile unsigned *at, unsigned v) { *at = v; }
__global__ void sum_all(const unsigned long long *x, size_t n, unsigned long long *to) {      // a kernel that only reads
    unsigned long long s = 0;
    for (size_t i = (size_t)blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x*blockDim.x) s += x[i];
    if (s == 12345) *to = s;
}
static double read_speed(const void *p, size_t n, unsigned long long *to) {                   // GB/s
    double best = 0;
    for (int k = 0; k < 3; ++k) { const double t = now(); sum_all<<<4096, 256>>>((const unsigned long long *)p, n/8, to); CK(cudaDeviceSynchronize()); const double g = n/(now() - t)/1e9; if (g > best) best = g; }
    return best;
}
static double copy_speed(void *to, const void *from, size_t n, cudaMemcpyKind kind) {
    double best = 0;
    for (int k = 0; k < 4; ++k) { const double t = now(); CK(cudaMemcpy(to, from, n, kind)); const double g = n/(now() - t)/1e9; if (g > best) best = g; }
    return best;
}
// The processor waits for a word written by a kernel, without calling the driver: ms, or -1 after two seconds
static double wait_for(volatile unsigned *at, unsigned v, cudaStream_t s, unsigned *seen, bool ask) {
    const double t = now(); mark<<<1, 1, 0, s>>>(seen, v);
    if (ask) (void)cudaStreamQuery(s);
    while (*at != v) if (now() - t > 2) return -1;
    return (now() - t)*1000;
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int cards = 0; if (cudaGetDeviceCount(&cards) != cudaSuccess || !cards) { printf("no card\n"); return 3; }
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); int driver = 0; CK(cudaDriverGetVersion(&driver));
    size_t left = 0, all = 0; CK(cudaMemGetInfo(&left, &all));
    printf("MESURE carte : %s, CUDA %d.%d, %zu Mio sur %zu libres, %s\n", p.name, driver/1000, driver % 1000/10, left >> 20, all >> 20, p.tccDriver ? "pilote TCC" : "pilote WDDM ou Linux");
    enum { B = 256 << 20 };
    unsigned long long *to; void *dev; CK(cudaMalloc(&to, 8)); CK(cudaMalloc(&dev, B)); if (bad) return 1;
    // ---- the bus ----
    void *pinned = nullptr, *plain = malloc(B); CK(cudaHostAlloc(&pinned, B, 0)); if (!pinned || !plain) return 1;
    memset(pinned, 1, B); memset(plain, 1, B);
    const double a = copy_speed(dev, pinned, B, cudaMemcpyHostToDevice), b = copy_speed(pinned, dev, B, cudaMemcpyDeviceToHost), c = copy_speed(dev, plain, B, cudaMemcpyHostToDevice);
    printf("MESURE bus : vers la carte %.1f Go/s depuis la mémoire épinglée, %.1f depuis la mémoire ordinaire ; retour %.1f\n", a, c, b);
    { cudaStream_t s; CK(cudaStreamCreate(&s)); enum { N = 2048, ONE = 98304 }; double best = 1e9;                       // copies of an expert's size, one by one
      for (int k = 0; k < 4; ++k) { const double t = now(); for (int i = 0; i < N; ++i) CK(cudaMemcpyAsync((char *)dev + (size_t)i*ONE, (char *)pinned + (size_t)(N - 1 - i)*ONE, ONE, cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s)); if (now() - t < best) best = now() - t; }
      printf("MESURE petites copies : %d de 96 Kio en %.2f ms, %.1f Go/s, %.1f us chacune\n", N, best*1000, (double)N*ONE/best/1e9, best*1e6/N); CK(cudaStreamDestroy(s)); }
    // ---- launches ----
    { cudaStream_t s; CK(cudaStreamCreate(&s)); unsigned *word, *seen; CK(cudaHostAlloc(&word, 4096, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer((void **)&seen, word, 0)); word[0] = 0; if (bad) return 1;
      mark<<<1, 1, 0, s>>>(seen, 1); CK(cudaStreamSynchronize(s));
      double t = now(); for (int i = 0; i < 500; ++i) { mark<<<1, 1, 0, s>>>(seen, 2); CK(cudaStreamSynchronize(s)); }
      printf("MESURE noyau vide, lancé puis attendu : %.0f us\n", (now() - t)*1e6/500);
      double most[2] = {0, 0}, sum[2] = {0, 0}; int stuck[2] = {0, 0}; unsigned v = 100;
      for (int i = 0; i < 40; ++i) for (int ask = 0; ask < 2; ++ask) {
          const double ms = wait_for(word, ++v, s, seen, ask); CK(cudaStreamSynchronize(s));
          if (ms < 0) { ++stuck[ask]; if (stuck[ask] > 2) goto enough; } else { sum[ask] += ms; if (ms > most[ask]) most[ask] = ms; }
      }
      enough:
      printf("MESURE noyau attendu par le processeur seul : sans demande %d bloqués, %.2f ms au plus ; avec cudaStreamQuery %d bloqués, %.2f ms au plus\n", stuck[0], most[0], stuck[1], most[1]);
      if (stuck[1]) { printf("FAILED: a launch stays in the queue even after cudaStreamQuery: NemoChonk would wait for ever\n"); bad++; }
      CK(cudaFreeHost(word)); CK(cudaStreamDestroy(s)); }
    CK(cudaFreeHost(pinned)); free(plain);
    // ---- the memory of the card, by 256 MiB: Windows may give more than there is, and put it in the RAM ----
    { std::vector<void *> took; double first = 0; int slow = 0; size_t good = 0; void *q;
      while (took.size() < all/B + 4 && cudaMalloc(&q, B) == cudaSuccess) {
          took.push_back(q); (void)cudaMemset(q, 0, B); const double g = read_speed(q, B, to); if (first == 0) first = g;
          if (g < first/3) { ++slow; if (slow > 3) break; } else good += B;
      }
      (void)cudaGetLastError(); size_t rest = 0, x = 0; (void)cudaMemGetInfo(&rest, &x);
      const double again = took.empty() ? 0 : read_speed(took[0], B, to);
      printf("MESURE mémoire de la carte : %zu Mio obtenus pleine vitesse (%.0f Go/s) sur %zu annoncés libres, %d blocs de 256 Mio lents ; reste %zu ; le premier relu à %.0f Go/s\n", good >> 20, first, left >> 20, slow, rest >> 20, again);
      for (void *y : took) CK(cudaFree(y)); }
    // ---- pinned memory, by 512 MiB, while 4 GiB of RAM stay free ----
    { enum { H = 512 << 20 }; std::vector<void *> took; const size_t ram = ds4_win_memory_free(); size_t rest = ram; void *q; const char *why = "il fallait laisser 4 Gio libres"; double t = now();
      while (rest > (size_t)4608 << 20) {
          const cudaError_t e = cudaHostAlloc(&q, H, 0); if (e != cudaSuccess) { why = cudaGetErrorString(e); break; }
          took.push_back(q); memset(q, 1, H); rest = ds4_win_memory_free(); if (now() - t > 60) { why = "une minute passée"; break; }
      }
      (void)cudaGetLastError();
      const double g = took.empty() ? 0 : copy_speed(dev, took.back(), B, cudaMemcpyHostToDevice);
      printf("MESURE mémoire épinglée : %zu Mio obtenus sur %zu de RAM libres, arrêt : %s ; le dernier bloc copié à %.1f Go/s ; limite supposée du programme : %zu Mio\n", took.size()*512, ram >> 20, why, g, (size_t)(ds4_win_pin_limit() >> 20));
      for (void *y : took) CK(cudaFreeHost(y)); }
    CK(cudaFree(dev)); CK(cudaFree(to));
    printf(bad ? "%d FAILED\n" : "all good\n", bad);
    return bad != 0;
}
