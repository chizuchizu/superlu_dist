/* Threaded versions of serial steps, see prec-independent/slu_parallel.c */
#pragma once
#include "superlu_defs.h"
#ifdef __cplusplus
extern "C" {
#endif
int slu_threads_on(const char *name);
int slu_csr2csc(int_t m, int_t n, int_t nnz, const int_t *rowptr, const int_t *colind,
                const double *vals, const int_t *rowmap, int_t rowoff,
                int_t **colptr_out, int_t **rowind_out, double **a_out);
/* sp_colorder(): take the structure of A'+A that get_perm_c_dist() kept, 1 = there was one */
int slu_atpa_take(int_t n, int_t nnz, int_t *colptr, int_t *rowind,
                  int_t *bnz, int_t **b_colptr, int_t **b_rowind);
#ifdef __cplusplus
}
#endif
