/* Host-side helpers of the MI300A path (see README_MI300A.md).
 *
 * The CplusplusFactor sources are compiled as HIP without -fopenmp, so "#pragma omp" is
 * ignored there. sluParFor() runs a loop on std::threads instead. With SLU_LVL_FIX=1 the
 * panels are built, unpacked and freed in parallel, and device buffers that a run on one
 * process never reads are not allocated. Without it every loop here is serial. */
#pragma once
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

static inline int sluEnvInt(const char *n, int def)
{
    const char *s = getenv(n);
    return (s && *s) ? atoi(s) : def;
}

/* SLU_LVL_FIX=1: parallel host set-up and tear-down of the panels */
static inline bool sluParSetup()
{
#ifdef SLU_MI300A
    static const bool on = sluEnvInt("SLU_LVL_FIX", 0) != 0;
    return on;
#else
    return false;
#endif
}

#ifdef SLU_MI300A
/* Streams and hipBLAS handles made in advance by the warm-up thread.
   setLUstruct_GPU takes them from here before it creates new ones. */
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
static std::vector<hipStream_t> sluPoolStreams;
static std::vector<hipblasHandle_t> sluPoolHandles;
static inline void sluPoolStreamCreate(hipStream_t *s)
{
    if (!sluPoolStreams.empty()) { *s = sluPoolStreams.back(); sluPoolStreams.pop_back(); }
    else hipStreamCreate(s);
}
static inline void sluPoolBlasCreate(hipblasHandle_t *h)
{
    if (!sluPoolHandles.empty()) { *h = sluPoolHandles.back(); sluPoolHandles.pop_back(); }
    else hipblasCreate(h);
}
#endif

/* Cores of the NUMA node of `cpu` */
static inline bool sluNodeCpus(int cpu, cpu_set_t *set)
{
    char path[128];
    int node = -1;
    for (int n = 0; n < 64 && node < 0; n++) {
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/node%d", cpu, n);
        if (access(path, F_OK) == 0) node = n;
    }
    if (node < 0) return false;
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    std::ifstream f(path);
    std::string list;
    if (!(f >> list)) return false;
    CPU_ZERO(set);
    size_t pos = 0;
    while (pos < list.size()) {
        size_t e = list.find(',', pos);
        std::string r = list.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
        int a, b;
        if (sscanf(r.c_str(), "%d-%d", &a, &b) == 2) { for (int c = a; c <= b; c++) CPU_SET(c, set); }
        else if (sscanf(r.c_str(), "%d", &a) == 1) CPU_SET(a, set);
        if (e == std::string::npos) break;
        pos = e + 1;
    }
    return CPU_COUNT(set) > 0;
}

/* Let the calling helper thread run on the other cores of the master's NUMA node. The OpenMP
   master is bound to one core, and a new thread would inherit that single-core mask. */
static inline void sluPinAway(int masterCpu)
{
    cpu_set_t set;
    if (masterCpu < 0 || !sluNodeCpus(masterCpu, &set)) return;
    CPU_CLR(masterCpu, &set);
    if (CPU_COUNT(&set) > 0) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static inline int sluNumThreads()
{
    static int nt = 0;
    if (!nt) {
        nt = sluEnvInt("OMP_NUM_THREADS", 0);
        if (nt <= 0) nt = (int)std::thread::hardware_concurrency();
        if (nt <= 0) nt = 1;
    }
    return nt;
}

/* f(i) for i in [0, n), in dynamic chunks, spread over the cores of the caller's NUMA node */
template <typename F>
static void sluParFor(long n, long chunk, bool par, F f)
{
    int nt = par ? sluNumThreads() : 1;
    if (nt <= 1 || n < 2 * chunk) { for (long i = 0; i < n; i++) f(i); return; }
    cpu_set_t set;
    bool haveSet = sluNodeCpus(sched_getcpu(), &set);
    std::atomic<long> next(0);
    auto work = [&]() {
        for (;;) {
            long b = next.fetch_add(chunk);
            if (b >= n) break;
            long e = b + chunk < n ? b + chunk : n;
            for (long i = b; i < e; i++) f(i);
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < nt; t++)
        th.emplace_back([&]() {
            if (haveSet) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
            work();
        });
    work();
    for (auto &t : th) t.join();
}
