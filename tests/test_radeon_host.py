#!/usr/bin/env python3
"""Two pieces of host code that only a refusal or a lack of memory reaches, on made up functions of the runtime.  No card, no ROCm.
  cuda/ds4_moves.cuh    the streams and events of the copies: whichever call fails, nothing is kept, and the next try gives all of them
  ds4_rocm_memory.h     what an allocation in RAM must leave: 256 MiB beside a card, 2 GiB for a processor with graphics
python3 tests/test_radeon_host.py [directory of other sources]"""
import os, subprocess, sys, tempfile
ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MOVES = r'''
#include <stdint.h>
#include <stdio.h>
#include <set>
#define DS4_GPU_LOG_PREFIX "ds4: "
typedef int cudaError_t; typedef void *cudaStream_t; typedef void *cudaEvent_t;
enum { cudaSuccess, cudaErrorMemoryAllocation = 2, cudaStreamNonBlocking = 1, cudaEventDisableTiming = 2 };
static int calls, fail_at, last; static std::set<void *> alive; static uintptr_t next = 16;
static int step() { if (++calls == fail_at) return last = cudaErrorMemoryAllocation; return cudaSuccess; }
static int make(void **p) { if (step()) return last; *p = (void *)(next += 16); alive.insert(*p); return cudaSuccess; }
static int cudaStreamCreateWithFlags(void **s, unsigned) { return make(s); }
static int cudaEventCreateWithFlags(void **e, unsigned) { return make(e); }
static int cudaEventRecord(void *e, void *s) { if (!alive.count(e) || (s && !alive.count(s))) { puts("FAIL: an event or a stream that is not there"); return last = 1; } return step(); }
static int cudaStreamDestroy(void *s) { alive.erase(s); return cudaSuccess; }
static int cudaEventDestroy(void *e) { alive.erase(e); return cudaSuccess; }
static int cudaGetLastError() { const int e = last; last = 0; return e; }
static const char *cudaGetErrorString(int) { return "made up"; }
static void *g_decode_graph_stream; static void *cuda_decode_graph_target() { return g_decode_graph_stream; }
static bool cuda_ok(int e, const char *) { return e == cudaSuccess; }
#include "moves.inc"
int main(int argc, char **argv) {
    sscanf(argv[1], "%d", &fail_at); const int first = m5_swap_streams_init(), seen = calls;
    if (fail_at > seen) { if (!first) puts("FAIL: refused without a failure"); printf("calls %d\n", seen); return !first; }      // one run without a failure tells how many there are
    int bad = 0;
    if (first) { puts("FAIL: ready after a failure"); bad = 1; }
    if (!alive.empty()) { printf("FAIL: %zu handles left after a failure\n", alive.size()); bad = 1; }
    if (last) { puts("FAIL: the error is left for the next launch"); bad = 1; }
    if (!m5_swap_streams_init()) { puts("FAIL: the second try"); bad = 1; }
    void *all[] = {g_m5_h2d_stream, g_m5_d2h_stream, g_m5_h2d_ev[0], g_m5_h2d_ev[1], g_m5_d2h_ev[0], g_m5_d2h_ev[1], g_m5_router_ev, g_m5_h2d_ready_ev};
    for (void *p : all) if (!alive.count(p)) { puts("FAIL: something is missing after the second try"); return 1; }
    for (int i = 0; i < 16; ++i) if (!alive.count(g_m5_bank_h2d_ev[i]) || !alive.count(g_m5_bank_comp_ev[i])) { puts("FAIL: an event is missing after the second try"); return 1; }
    return bad;
}
'''
MEMORY = r'''
#include <stdio.h>
#include <stdint.h>
static long mib; static int integrated;
static FILE *made_up(const char *, const char *) { FILE *f = tmpfile(); fprintf(f, "MemAvailable: %ld kB\nCmaFree: 0 kB\n", mib << 10); rewind(f); return f; }
#define fopen made_up
#include "ds4_rocm_memory.h"
int main() {
    static const struct { long free; int integrated; long asked; bool host, fits; } t[] = {
        {1500, 0, 1000, true, true}, {1500, 0, 1300, true, false}, {200, 0, 1, true, false}, {1500, 0, 20000, false, true},
        {1500, 1, 1, true, false}, {1500, 1, 1, false, false}, {4000, 1, 1900, false, true}, {4000, 1, 2000, true, false}};
    int bad = 0;
    for (const auto &c : t) { mib = c.free; integrated = c.integrated; if (ds4_rocm_allocation_fits((size_t)c.asked << 20, c.host) != c.fits) { printf("FAIL: %ld MiB of %ld, %s\n", c.asked, c.free, c.integrated ? "processor with graphics" : "card"); bad = 1; } }
    return bad;
}
'''
HIP = r'''#pragma once
#include <stddef.h>
typedef int hipError_t; struct hipDeviceProp_t { int integrated; }; extern int integrated_now();
enum { hipSuccess, hipErrorOutOfMemory = 2, hipErrorUnknown = 999 };
static int hipGetDevice(int *d) { *d = 0; return 0; } static int hipGetDeviceProperties(hipDeviceProp_t *p, int) { p->integrated = integrated; return 0; }
static int hipMalloc(void **, size_t) { return 0; } static int hipHostMalloc(void **, size_t) { return 0; } static int hipMallocManaged(void **, size_t) { return 0; } static int hipMemGetInfo(size_t *, size_t *) { return 0; }
'''
with tempfile.TemporaryDirectory() as d:
    s = open(ROOT + '/cuda/ds4_moves.cuh').read()
    open(d + '/moves.inc', 'w').write(s[s.index('static cudaStream_t g_m5_h2d_stream'):s.index('extern "C" int ds4_gpu_m5_read_top_idx_async')])
    os.makedirs(d + '/hip'); open(d + '/hip/hip_runtime.h', 'w').write(HIP); bad = 0
    def build(name, text):
        open(f'{d}/{name}.cpp', 'w').write(text)
        subprocess.check_call(['g++', '-std=c++17', '-O1', '-w', '-I' + d, '-I' + ROOT, '-o', f'{d}/{name}', f'{d}/{name}.cpp']); return f'{d}/{name}'
    go = lambda *a: subprocess.run(a, capture_output=True, text=True)
    moves = build('moves', MOVES); calls = int(go(moves, '9999').stdout.split()[-1])
    for n in range(1, calls + 1):
        r = go(moves, str(n))
        if r.returncode: bad += 1; print(f'call {n} fails:', '; '.join(r.stdout.splitlines()) or r.returncode) if bad < 6 else None
    print('FAIL' if bad else 'ok  ', f'copies of experts: each of the {calls} calls that make them fails in turn, {bad} left something half done')
    r = go(build('memory', MEMORY)); bad += r.returncode != 0; print(r.stdout, end=''); print('FAIL' if r.returncode else 'ok  ', 'RAM that an allocation must leave')
print('host code of Radeon:', 'FAIL' if bad else 'PASS'); sys.exit(bad != 0)
