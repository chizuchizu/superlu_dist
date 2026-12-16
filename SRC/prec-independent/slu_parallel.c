/* Threaded versions of serial steps around the factorization. They are only used in the
 * MI300A build (-Denable_mi300a=ON) and only with SLU_LVL3=1. Every one of them gives
 * the same result as the serial code that it replaces. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "superlu_defs.h"
#include "slu_parallel.h"

/* SLU_LVL3=1 turns all of them on. SLU_LVL3_<NAME>=0 or 1 sets one of them:
     CSC        transposes of A (gather and redistribution)
     ATPA       structure of A'+A, built once for the ordering and the elimination tree
     RELABEL    renumbering of the row indices before the symbolic factorization
     UCB        nonzero counts per block column of U
     TRSCOMM    no messages to itself when one process builds the solve trees
     DIAGINV    inverses of the diagonal blocks
     SKIPCONVU  no column copies of U, which only the GPU triangular solve reads */
int slu_threads_on(const char *name)
{
#ifdef SLU_MI300A
    char key[64];
    const char *e;
    snprintf(key, sizeof(key), "SLU_LVL3_%s", name);
    if ((e = getenv(key)) && e[0]) return atoi(e) > 0;
    return (e = getenv("SLU_LVL3")) && atoi(e) > 0;
#else
    return 0;
#endif
}

/* CSR -> CSC transpose on one process with OpenMP threads, with exactly the
   output of the serial loops it replaces: within a column the entries keep the order
   of the CSR rows (a counting sort by column that is stable in the row number).
   Thread t takes a contiguous range of rows and counts its entries per column;
   the start of thread t in column j is colptr[j] + sum_{t' < t} cnt[t'][j].
   rowmap (may be NULL): the row index written for CSR row i is rowmap[i] (else i + rowoff).
   vals (may be NULL): values are moved along.  Outputs are allocated here
   (colptr n+1, rowind nnz, a nnz if vals).  Returns 0, or -1 if it declined (caller
   falls back to the serial code): nnz >= 2^31 (32-bit counters) or one thread. */
int slu_csr2csc(int_t m, int_t n, int_t nnz, const int_t *rowptr, const int_t *colind,
                     const double *vals, const int_t *rowmap, int_t rowoff,
                     int_t **colptr_out, int_t **rowind_out, double **a_out)
{
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    if (nt < 2 || nnz >= 2147483647L || n <= 0) return -1;
    if (nt > 64) nt = 64;
    int *cnt = (int *) malloc((size_t) nt * (size_t) n * sizeof(int));
    int_t *colptr = intMalloc_dist(n + 1);
    int_t *rowind = nnz ? intMalloc_dist(nnz) : NULL;
    double *a = (vals && nnz) ? (double *) SUPERLU_MALLOC(nnz * sizeof(double)) : NULL;
    int_t rlo[65];
    if (!cnt || !colptr || (nnz && !rowind) || (vals && nnz && !a))
        ABORT("Malloc fails in slu_csr2csc");
    /* split rows into nt ranges of about nnz/nt entries */
    rlo[0] = 0;
    for (int t = 1; t < nt; ++t) {
        int_t target = (int_t) ((double) nnz * t / nt), lo = rlo[t-1], hi = m;
        while (lo < hi) { int_t mid = lo + (hi - lo) / 2; if (rowptr[mid] < target) lo = mid + 1; else hi = mid; }
        rlo[t] = lo;
    }
    rlo[nt] = m;
#pragma omp parallel num_threads(nt)
    {
        /* Robust to receiving fewer than nt threads (OMP_DYNAMIC, thread limits,
           nested regions): each thread handles row ranges t, t+nth, ... */
        int t = 0, nth = 1;
#ifdef _OPENMP
        t = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        for (int u = t; u < nt; u += nth) {
            int *c = cnt + (size_t) u * n;
            memset(c, 0, (size_t) n * sizeof(int));
            for (int_t i = rlo[u]; i < rlo[u+1]; ++i)
                for (int_t j = rowptr[i]; j < rowptr[i+1]; ++j) ++c[colind[j]];
        }
#pragma omp barrier
        /* exclusive scan over threads per column, then over columns (colptr) */
#pragma omp for schedule(static)
        for (int_t j = 0; j < n; ++j) {
            int s = 0;
            for (int u = 0; u < nt; ++u) { int v = cnt[(size_t) u * n + j]; cnt[(size_t) u * n + j] = s; s += v; }
            colptr[j] = s;   /* column count for now */
        }
#pragma omp single
        {
            int_t s = 0;
            for (int_t j = 0; j < n; ++j) { int_t v = colptr[j]; colptr[j] = s; s += v; }
            colptr[n] = s;
        }
        /* implicit barrier after single */
        for (int u = t; u < nt; u += nth) {
            int *c = cnt + (size_t) u * n;
            for (int_t i = rlo[u]; i < rlo[u+1]; ++i) {
                int_t r = rowmap ? rowmap[i] : i + rowoff;
                for (int_t j = rowptr[i]; j < rowptr[i+1]; ++j) {
                    int_t col = colind[j];
                    int_t pos = colptr[col] + c[col]++;
                    rowind[pos] = r;
                    if (a) a[pos] = vals[j];
                }
            }
        }
    }
    free(cnt);
    *colptr_out = colptr; *rowind_out = rowind; if (a_out) *a_out = a;
    return 0;
}
