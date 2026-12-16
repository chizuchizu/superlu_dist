/* Handoff from the distribution to the numerical factorization, for one solve on an MI300A.
   With it the leaf panels are factored while the distribution still fills the others. */
#pragma once

typedef struct {
    double thresh;
    int_t count;      /* number of completed leaf panels */
    int_t *order;     /* leaves followed by all other columns */
    int tiny;
    int shared_u;    /* full-height skyline segments alias the packed U values */
    int dist_leaves;  /* process grid: factor the leaves during the distribution */
    int dist_width;   /* widest leaf that was completed on the process grid */
    void *distributed;
    void *prepared;  /* owned by the xLUstruct constructor after handoff */
} slu_leaf_pipe;

#ifdef SLU_MI300A
#ifdef __cplusplus
extern "C" {
#endif
void slu_dist_plan(slu_leaf_pipe *, dLUstruct_t *, gridinfo_t *, int_t, int_t *,
                   double **, int_t **, double **);
void slu_dist_warm(slu_leaf_pipe *, int_t, int);
void slu_dist_launch(slu_leaf_pipe *, int);
void slu_dist_finish(slu_leaf_pipe *, gridinfo_t *);
void slu_leaf_plan(slu_leaf_pipe *, dLUstruct_t *, int_t, int_t *, int_t *, int_t **,
                   superlu_dist_options_t *);
void slu_leaf_pack(slu_leaf_pipe *, int_t, int_t, int_t *, int_t *, double *, int_t *, double *);
void slu_leaf_launch(slu_leaf_pipe *, int);
void slu_leaf_finish(slu_leaf_pipe *);
#ifdef __cplusplus
}
#endif
#endif
