/* CPU steps that used to run on one thread. MI300A build only, on by default; SLU_IDLE=0 turns all of them off, SLU_IDLE_<NAME>=0 one.
   SLU_IDLE_IPERM  do not build the static schedule that only the old C factorization reads
   SLU_IDLE_UHEAP  touch the memory of the U blocks with all threads before one thread allocates them
                   (only if malloc() takes it from the heap: GLIBC_TUNABLES=glibc.malloc.mmap_max=0)
   SLU_IDLE_SOLVE  several threads for the column pointers of U that the triangular solve needs
   SLU_IDLE_MC64   MC64 on one thread during the column ordering (one process, mt-Metis, and only if the
                   identity is known to be the best row permutation)
   SLU_IDLE_LOOPS  OpenMP in the loops over the rows of A (same operations, same results) */
#ifndef SLU_IDLE_H
#define SLU_IDLE_H
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
static inline int slu_idle_on(const char *name)
{
#ifdef SLU_MI300A
    const char *s = getenv(name);
    if (!s || !*s) s = getenv("SLU_IDLE");
    return !s || !*s || atoi(s);
#else
    (void) name;
    return 0;
#endif
}
static inline void slu_idle_copy(void *dst, const void *src, size_t bytes)
{
    const size_t step = (size_t) 1 << 20;
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < bytes; p += step)
        memcpy((char *) dst + p, (const char *) src + p, bytes - p < step ? bytes - p : step);
}
/* c = max(c, v), safe between threads */
static inline void slu_idle_max(double *c, double v)
{
    double old;
    __atomic_load(c, &old, __ATOMIC_RELAXED);
    while (old < v && !__atomic_compare_exchange(c, &old, &v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) ;
}
#endif
