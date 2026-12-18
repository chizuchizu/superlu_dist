/*! \file
Copyright (c) 2003, The Regents of the University of California, through
Lawrence Berkeley National Laboratory (subject to receipt of any required
approvals from U.S. Dept. of Energy)

All rights reserved.

The source code is distributed under BSD license, see the file License.txt
at the top-level directory.
*/




#include "superlu_ddefs.h"
#include "slu_idle.h"
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <pthread.h>
#include <limits.h>
#include "slu_leaf_pipe.h"
#include "slu_parallel.h"
#ifdef GPU_ACC
#include "gpu_api_utils.h"
#endif
//#include "pddistribute3d.h"

#ifdef SLU_MI300A
/* Faster first distribution in pddistribute3d (SLU_FASTDIST=1).
   - no dense work array (ldaspa x maxsup doubles): values go straight from A into L and U;
   - U: one cheap sequential pass builds the index and records where each block starts in
     Unzval; then the values are filled in parallel over block columns;
   - L: block columns are independent. They are counted in parallel, then written once, in
     the final sorted order, into the flat arrays that pdflatten_LDATA would build.
   The L and U index and value arrays are the same as those of the usual path. */
#include <stdlib.h>
#include <limits.h>
#include "slu_u_ranges.h"
static int slu_env(const char *name) { const char *e = getenv(name); return e ? atoi(e) : 0; }
typedef struct { int_t gb; int_t s; } fd_pair_t;
static int fd_pair_cmp(const void *x, const void *y)
{
    int_t a = ((const fd_pair_t *) x)->gb, b = ((const fd_pair_t *) y)->gb;
    return (a > b) - (a < b);
}
#endif


#if 0
/*! \brief
 *
 * <pre>
 * Purpose
 * =======
 *   Re-distribute A on the 2D process mesh.
 *
 * Arguments
 * =========
 *
 * A      (input) SuperMatrix*
 *	  The distributed input matrix A of dimension (A->nrow, A->ncol).
 *        A may be overwritten by diag(R)*A*diag(C)*Pc^T.
 *        The type of A can be: Stype = SLU_NR_loc; Dtype = SLU_D; Mtype = SLU_GE.
 *
 * ScalePermstruct (input) dScalePermstruct_t*
 *        The data structure to store the scaling and permutation vectors
 *        describing the transformations performed to the original matrix A.
 *
 * Glu_freeable (input) *Glu_freeable_t
 *        The global structure describing the graph of L and U.
 *
 * grid   (input) gridinfo_t*
 *        The 2D process mesh.
 *
 * colptr (output) int*
 *
 * rowind (output) int*
 *
 * a      (output) double*
 *
 * Return value
 * ============
 *   > 0, working storage (in bytes) required to perform redistribution.
 *        (excluding LU factor size)
 * </pre>
 */
int_t dReDistribute_A3d(SuperMatrix *A, dScalePermstruct_t *ScalePermstruct,
                        Glu_freeable_t *Glu_freeable, int_t *xsup, int_t *supno,
                        gridinfo3d_t *grid3d, int_t *colptr[], int_t *rowind[],
                        double *a[])
{
    gridinfo_t *grid = &(grid3d->grid2d);
    NRformat_loc *Astore;
    int_t *perm_r; /* row permutation vector */
    int_t *perm_c; /* column permutation vector */
    int_t i, irow, fst_row, j, jcol, k, gbi, gbj, n, m_loc, jsize, nnz_tot;
    int_t nnz_loc; /* number of local nonzeros */
    int_t SendCnt; /* number of remote nonzeros to be sent */
    int_t RecvCnt; /* number of remote nonzeros to be sent */
    int_t *nnzToSend, *nnzToRecv, maxnnzToRecv;
    int_t *ia, *ja, **ia_send, *index, *itemp = NULL;
    int_t *ptr_to_send;
    double *aij, **aij_send, *nzval, *dtemp = NULL;
    double *nzval_a;
    double asum, asum_tot;
    int iam, it, p, procs, iam_g;
    MPI_Request *send_req;
    MPI_Status status;

    /* ------------------------------------------------------------
       INITIALIZATION.
       ------------------------------------------------------------*/
    iam = grid->iam;
#if (DEBUGlevel >= 1)
    CHECK_MALLOC(iam, "Enter dReDistribute_A()");
#endif
    perm_r = ScalePermstruct->perm_r;
    perm_c = ScalePermstruct->perm_c;
    procs = grid->nprow * grid->npcol;
    Astore = (NRformat_loc *)A->Store;
    n = A->ncol;
    m_loc = Astore->m_loc;
    fst_row = Astore->fst_row;
    nnzToRecv = intCalloc_dist(2 * procs);
    nnzToSend = nnzToRecv + procs;

    /* ------------------------------------------------------------
       COUNT THE NUMBER OF NONZEROS TO BE SENT TO EACH PROCESS,
       THEN ALLOCATE SPACE.
       THIS ACCOUNTS FOR THE FIRST PASS OF A.
       ------------------------------------------------------------*/
    for (i = 0; i < m_loc; ++i)
    {
        for (j = Astore->rowptr[i]; j < Astore->rowptr[i + 1]; ++j)
        {
            irow = perm_c[perm_r[i + fst_row]]; /* Row number in Pc*Pr*A */
            jcol = Astore->colind[j];
            gbi = BlockNum(irow);
            gbj = BlockNum(jcol);
            p = PNUM(PROW(gbi, grid), PCOL(gbj, grid), grid);
            ++nnzToSend[p];
        }
    }

    /* All-to-all communication */
    MPI_Alltoall(nnzToSend, 1, mpi_int_t, nnzToRecv, 1, mpi_int_t,
                 grid->comm);

    maxnnzToRecv = 0;
    nnz_loc = SendCnt = RecvCnt = 0;

    for (p = 0; p < procs; ++p)
    {
        if (p != iam)
        {
            SendCnt += nnzToSend[p];
            RecvCnt += nnzToRecv[p];
            maxnnzToRecv = SUPERLU_MAX(nnzToRecv[p], maxnnzToRecv);
        }
        else
        {
            nnz_loc += nnzToRecv[p];
            /*assert(nnzToSend[p] == nnzToRecv[p]);*/
        }
    }
    k = nnz_loc + RecvCnt; /* Total nonzeros ended up in my process. */

    /* Allocate space for storing the triplets after redistribution. */
    if (k)
    { /* count can be zero. */
        if (!(ia = intMalloc_dist(2 * k)))
            ABORT("Malloc fails for ia[].");
        if (!(aij = doubleMalloc_dist(k)))
            ABORT("Malloc fails for aij[].");
        ja = ia + k;
    }

    /* Allocate temporary storage for sending/receiving the A triplets. */
    if (procs > 1)
    {
        if (!(send_req = (MPI_Request *)
                  SUPERLU_MALLOC(2 * procs * sizeof(MPI_Request))))
            ABORT("Malloc fails for send_req[].");
        if (!(ia_send = (int_t **)SUPERLU_MALLOC(procs * sizeof(int_t *))))
            ABORT("Malloc fails for ia_send[].");
        if (!(aij_send = (double **)SUPERLU_MALLOC(procs * sizeof(double *))))
            ABORT("Malloc fails for aij_send[].");
        if (SendCnt)
        { /* count can be zero */
            if (!(index = intMalloc_dist(2 * SendCnt)))
                ABORT("Malloc fails for index[].");
            if (!(nzval = doubleMalloc_dist(SendCnt)))
                ABORT("Malloc fails for nzval[].");
        }
        if (!(ptr_to_send = intCalloc_dist(procs)))
            ABORT("Malloc fails for ptr_to_send[].");
        if (maxnnzToRecv)
        { /* count can be zero */
            if (!(itemp = intMalloc_dist(2 * maxnnzToRecv)))
                ABORT("Malloc fails for itemp[].");
            if (!(dtemp = doubleMalloc_dist(maxnnzToRecv)))
                ABORT("Malloc fails for dtemp[].");
        }

        for (i = 0, j = 0, p = 0; p < procs; ++p)
        {
            if (p != iam)
            {
                if (nnzToSend[p] > 0)
                    ia_send[p] = &index[i];
                i += 2 * nnzToSend[p]; /* ia/ja indices alternate */
                if (nnzToSend[p] > 0)
                    aij_send[p] = &nzval[j];
                j += nnzToSend[p];
            }
        }
    } /* if procs > 1 */

    if (!(*colptr = intCalloc_dist(n + 1)))
        ABORT("Malloc fails for *colptr[].");

    /* ------------------------------------------------------------
       LOAD THE ENTRIES OF A INTO THE (IA,JA,AIJ) STRUCTURES TO SEND.
       THIS ACCOUNTS FOR THE SECOND PASS OF A.
       ------------------------------------------------------------*/
    nnz_loc = 0; /* Reset the local nonzero count. */
    nzval_a = Astore->nzval;
    for (i = 0; i < m_loc; ++i)
    {
        for (j = Astore->rowptr[i]; j < Astore->rowptr[i + 1]; ++j)
        {
            irow = perm_c[perm_r[i + fst_row]]; /* Row number in Pc*Pr*A */
            jcol = Astore->colind[j];
            gbi = BlockNum(irow);
            gbj = BlockNum(jcol);
            p = PNUM(PROW(gbi, grid), PCOL(gbj, grid), grid);

            if (p != iam)
            { /* remote */
                k = ptr_to_send[p];
                ia_send[p][k] = irow;
                ia_send[p][k + nnzToSend[p]] = jcol;
                aij_send[p][k] = nzval_a[j];
                ++ptr_to_send[p];
            }
            else
            { /* local */
                ia[nnz_loc] = irow;
                ja[nnz_loc] = jcol;
                aij[nnz_loc] = nzval_a[j];
                ++nnz_loc;
                ++(*colptr)[jcol]; /* Count nonzeros in each column */
            }
        }
    }

    /* ------------------------------------------------------------
       PERFORM REDISTRIBUTION. THIS INVOLVES ALL-TO-ALL COMMUNICATION.
       NOTE: Can possibly use MPI_Alltoallv.
       ------------------------------------------------------------*/
    for (p = 0; p < procs; ++p)
    {
        if (p != iam && nnzToSend[p] > 0)
        {
            // if ( p != iam ) {
            it = 2 * nnzToSend[p];
            MPI_Isend(ia_send[p], it, mpi_int_t,
                      p, iam, grid->comm, &send_req[p]);
            it = nnzToSend[p];
            MPI_Isend(aij_send[p], it, MPI_DOUBLE,
                      p, iam + procs, grid->comm, &send_req[procs + p]);
        }
    }

    for (p = 0; p < procs; ++p)
    {
        if (p != iam && nnzToRecv[p] > 0)
        {
            // if ( p != iam ) {
            it = 2 * nnzToRecv[p];
            MPI_Recv(itemp, it, mpi_int_t, p, p, grid->comm, &status);
            it = nnzToRecv[p];
            MPI_Recv(dtemp, it, MPI_DOUBLE, p, p + procs,
                     grid->comm, &status);
            for (i = 0; i < nnzToRecv[p]; ++i)
            {
                ia[nnz_loc] = itemp[i];
                jcol = itemp[i + nnzToRecv[p]];
                /*assert(jcol<n);*/
                ja[nnz_loc] = jcol;
                aij[nnz_loc] = dtemp[i];
                ++nnz_loc;
                ++(*colptr)[jcol]; /* Count nonzeros in each column */
            }
        }
    }

    for (p = 0; p < procs; ++p)
    {
        if (p != iam && nnzToSend[p] > 0)
        { // cause two of the tests to hang
            // if ( p != iam ) {
            MPI_Wait(&send_req[p], &status);
            MPI_Wait(&send_req[procs + p], &status);
        }
    }

    /* ------------------------------------------------------------
       DEALLOCATE TEMPORARY STORAGE
       ------------------------------------------------------------*/

    SUPERLU_FREE(nnzToRecv);

    if (procs > 1)
    {
        SUPERLU_FREE(send_req);
        SUPERLU_FREE(ia_send);
        SUPERLU_FREE(aij_send);
        if (SendCnt)
        {
            SUPERLU_FREE(index);
            SUPERLU_FREE(nzval);
        }
        SUPERLU_FREE(ptr_to_send);
        if (maxnnzToRecv)
        {
            SUPERLU_FREE(itemp);
            SUPERLU_FREE(dtemp);
        }
    }

    /* ------------------------------------------------------------
       CONVERT THE TRIPLET FORMAT INTO THE CCS FORMAT.
       ------------------------------------------------------------*/
    if (nnz_loc)
    { /* nnz_loc can be zero */
        if (!(*rowind = intMalloc_dist(nnz_loc)))
            ABORT("Malloc fails for *rowind[].");
        if (!(*a = doubleMalloc_dist(nnz_loc)))
            ABORT("Malloc fails for *a[].");
    }

    /* Initialize the array of column pointers */
    k = 0;
    jsize = (*colptr)[0];
    (*colptr)[0] = 0;
    for (j = 1; j < n; ++j)
    {
        k += jsize;
        jsize = (*colptr)[j];
        (*colptr)[j] = k;
    }

    /* Copy the triplets into the column oriented storage */
    for (i = 0; i < nnz_loc; ++i)
    {
        j = ja[i];
        k = (*colptr)[j];
        (*rowind)[k] = ia[i];
        (*a)[k] = aij[i];
        ++(*colptr)[j];
    }

    /* Reset the column pointers to the beginning of each column */
    for (j = n; j > 0; --j)
        (*colptr)[j] = (*colptr)[j - 1];
    (*colptr)[0] = 0;

    if (nnz_loc)
    {
        SUPERLU_FREE(ia);
        SUPERLU_FREE(aij);
    }

#if (DEBUGlevel >= 1)
    CHECK_MALLOC(iam, "Exit dReDistribute_A()");
#endif

    return 0;
} /* dReDistribute_A */

float pddistribute3d(superlu_dist_options_t *options, int_t n, SuperMatrix *A,
                     dScalePermstruct_t *ScalePermstruct,
                     Glu_freeable_t *Glu_freeable, dLUstruct_t *LUstruct,
                     gridinfo3d_t *grid3d)
/*
 * -- Distributed SuperLU routine (version 9.0) --
 * Lawrence Berkeley National Lab, Univ. of California Berkeley.
 * March 15, 2003
 *
 *
 * Purpose
 * =======
 *   Distribute the matrix onto the 2D process mesh.
 *
 * Arguments
 * =========
 *
 * options (input) superlu_dist_options_t*
 *        options->Fact specifies whether or not the L and U structures will be re-used.
 *        = SamePattern_SameRowPerm: L and U structures are input, and
 *                                   unchanged on exit.
 *        = DOFACT or SamePattern: L and U structures are computed and output.
 *
 * n      (input) int
 *        Dimension of the matrix.
 *
 * A      (input) SuperMatrix*
 *	  The distributed input matrix A of dimension (A->nrow, A->ncol).
 *        A may be overwritten by diag(R)*A*diag(C)*Pc^T. The type of A can be:
 *        Stype = SLU_NR_loc; Dtype = SLU_D; Mtype = SLU_GE.
 *
 * ScalePermstruct (input) dScalePermstruct_t*
 *        The data structure to store the scaling and permutation vectors
 *        describing the transformations performed to the original matrix A.
 *
 * Glu_freeable (input) *Glu_freeable_t
 *        The global structure describing the graph of L and U.
 *
 * LUstruct (input/output) dLUstruct_t*
 *        Data structures for L and U factors.
 *
 * grid   (input) gridinfo_t*
 *        The 2D process mesh.
 *
 * Return value
 * ============
 *   > 0, working storage required (in bytes).
 *
 */
{
    gridinfo_t *grid = &(grid3d->grid2d);
    dtrf3Dpartition_t *trf3Dpart = LUstruct->trf3Dpart; /* Data structure containing 3D partition info */
    SupernodeToGridMap_t *superGridMap = trf3Dpart->superGridMap;
    Glu_persist_t *Glu_persist = LUstruct->Glu_persist;
    dLocalLU_t *Llu = LUstruct->Llu;
    int_t bnnz, fsupc, fsupc1, i, ii, irow, istart, j, ib, jb, jj, k, k1,
        len, len1, nsupc;
    int_t lib;  /* local block row number */
    int_t nlb;  /* local block rows*/
    int_t ljb;  /* local block column number */
    int_t nrbl; /* number of L blocks in current block column */
    int_t nrbu; /* number of U blocks in current block column */
    int_t gb;   /* global block number; 0 < gb <= nsuper */
    int_t lb;   /* local block number; 0 < lb <= ceil(NSUPERS/Pr) */
    int_t ub, gik, iklrow, fnz;
    int iam, jbrow, kcol, krow, mycol, myrow, pc, pr;
    int_t mybufmax[NBUFFERS];
    NRformat_loc *Astore;
    double *a;
    int_t *asub, *xa;
    int_t *xa_begin, *xa_end;
    int_t *xsup = Glu_persist->xsup; /* supernode and column mapping */
    int_t *supno = Glu_persist->supno;
    int_t *lsub, *xlsub, *usub, *usub1, *xusub;
    int_t nsupers;
    int_t next_lind;                  /* next available position in index[*] */
    int_t next_lval;                  /* next available position in nzval[*] */
    int_t *index;                     /* indices consist of headers and row subscripts */
    int_t *index_srt;                 /* indices consist of headers and row subscripts */
    int *index1;                      /* temporary pointer to array of int */
    double *lusup, *lusup_srt, *uval; /* nonzero values in L and U */
    double **Lnzval_bc_ptr;           /* size ceil(NSUPERS/Pc) */

    int_t **Lrowind_bc_ptr;          /* size ceil(NSUPERS/Pc) */
    int_t **Lindval_loc_bc_ptr;      /* size ceil(NSUPERS/Pc)                 */

    int_t *Unnz;                /* size ceil(NSUPERS/Pc)                 */
    double **Unzval_br_ptr;     /* size ceil(NSUPERS/Pr) */
    int_t **Ufstnz_br_ptr;      /* size ceil(NSUPERS/Pr) */

    int msgsize;

    int_t *Urbs, *Urbs1;       /* Number of row blocks in each block column of U. */
    Ucb_indptr_t **Ucb_indptr; /* Vertical linked list pointing to Uindex[] */
    int_t **Ucb_valptr; /* Vertical linked list pointing to Unzval[] */

    /*-- Counts to be used in factorization. --*/
    int *ToRecv, *ToSendD, **ToSendR;

    /*-- Counts to be used in lower triangular solve. --*/
    int *fmod;          /* Modification count for L-solve.        */
    int **fsendx_plist; /* Column process list to send down Xk.   */
    int nfrecvx = 0;    /* Number of Xk I will receive.           */
    int nfsendx = 0;    /* Number of Xk I will send               */
    int kseen;

    /*-- Counts to be used in upper triangular solve. --*/
    int *bmod;          /* Modification count for U-solve.        */
    int **bsendx_plist; /* Column process list to send down Xk.   */
    int nbrecvx = 0;    /* Number of Xk I will receive.           */
    int nbsendx = 0;    /* Number of Xk I will send               */
    int_t *ilsum;       /* starting position of each supernode in
               the full array (local)                 */

    /*-- Auxiliary arrays; freed on return --*/
    int_t *rb_marker = NULL;  /* block hit marker; size ceil(NSUPERS/Pr)           */
    int_t *Urb_length = NULL; /* U block length; size ceil(NSUPERS/Pr)             */
    int_t *Urb_indptr = NULL; /* pointers to U index[]; size ceil(NSUPERS/Pr)      */
    int_t *Urb_fstnz = NULL;  /* # of fstnz in a block row; size ceil(NSUPERS/Pr)  */
    int_t *Ucbs = NULL;       /* number of column blocks in a block row            */
    int_t *Lrb_length = NULL; /* L block length; size ceil(NSUPERS/Pr)             */
    int_t *Lrb_number = NULL; /* global block number; size ceil(NSUPERS/Pr)        */
    int_t *Lrb_indptr = NULL; /* pointers to L index[]; size ceil(NSUPERS/Pr)      */
    int_t *Lrb_valptr = NULL; /* pointers to L nzval[]; size ceil(NSUPERS/Pr)      */
    int_t *ActiveFlag = NULL;
    int_t *ActiveFlagAll = NULL;
    int_t Iactive;
    int *ranks;
    int_t *idxs;
    int_t **nzrows;
    double rseed;
    int rank_cnt, rank_cnt_ref, Root;
    double *dense, *dense_col; /* SPA */
    double zero = 0.0;
    int_t ldaspa; /* LDA of SPA */
    int_t iword, dword;
    float mem_use = 0.0;
    float memTRS = 0.; /* memory allocated for storing the meta-data for triangular solve (positive number)*/

    int *mod_bit; // Sherry 1/16/2022: changed to 'int'
    int *frecv, *brecv;
    int_t *lloc;
    double **Linv_bc_ptr;     /* size ceil(NSUPERS/Pc) */
    double **Uinv_bc_ptr;     /* size ceil(NSUPERS/Pc) */
    double *SeedSTD_BC, *SeedSTD_RD;
    int_t idx_indx, idx_lusup;
    int_t nbrow;
    int_t ik, il, lk, rel, knsupc, idx_r;
    int_t lptr1_tmp, idx_i, idx_v, m, uu;
    int_t nub;
    int tag;

#if (PRNTlevel >= 1)
    int_t nLblocks = 0, nUblocks = 0;
#endif
#if (PROFlevel >= 1)
    double t, t_u, t_l;
    int_t u_blks;
#endif

    /* Initialization. */
    iam = grid->iam;
    myrow = MYROW(iam, grid);
    mycol = MYCOL(iam, grid);
    for (i = 0; i < NBUFFERS; ++i)
        mybufmax[i] = 0;
    nsupers = supno[n - 1] + 1;
    Astore = (NRformat_loc *)A->Store;

    // #if ( PRNTlevel>=1 )
    iword = sizeof(int_t);
    dword = sizeof(double);
    // #endif

#if (DEBUGlevel >= 1)
    CHECK_MALLOC(iam, "Enter pddistribute()");
#endif
#if (PROFlevel >= 1)
    t = SuperLU_timer_();
#endif

    dReDistribute_A3d(A, ScalePermstruct, Glu_freeable, xsup, supno,
                      grid3d, &xa, &asub, &a);

#if (PROFlevel >= 1)
    t = SuperLU_timer_() - t;
    if (!iam)
        printf("--------\n"
               ".. Phase 1 - ReDistribute_A time: %.2f\t\n",
               t);
#endif

    if (options->Fact == SamePattern_SameRowPerm)
    {
#warning "This code is not tested in pddrive3d"
        dpropagate_A_to_LU3d(LUstruct, xa, asub, a,
                            options, grid3d, nsupers, &mem_use);
    }
    else
    {   /* options->Fact is not SamePattern_SameRowPerm */
        /* ------------------------------------------------------------
       FIRST TIME CREATING THE L AND U DATA STRUCTURES.
       ------------------------------------------------------------*/

#if (PROFlevel >= 1)
        t_l = t_u = 0;
        u_blks = 0;
#endif
        /* We first need to set up the L and U data structures and then
         * propagate the values of A into them.
         */
        lsub = Glu_freeable->lsub; /* compressed L subscripts */
        xlsub = Glu_freeable->xlsub;
        usub = Glu_freeable->usub; /* compressed U subscripts */
        xusub = Glu_freeable->xusub;

        if (!(ToRecv = (int *)SUPERLU_MALLOC(nsupers * sizeof(int))))
            ABORT("Malloc fails for ToRecv[].");
        for (i = 0; i < nsupers; ++i)
            ToRecv[i] = 0;

        k = CEILING(nsupers, grid->npcol); /* Number of local column blocks */
        if (!(ToSendR = (int **)SUPERLU_MALLOC(k * sizeof(int *))))
            ABORT("Malloc fails for ToSendR[].");
        j = k * grid->npcol;
        if (!(index1 = SUPERLU_MALLOC(j * sizeof(int))))
            ABORT("Malloc fails for index[].");

        mem_use += (float)k * sizeof(int_t *) + (j + nsupers) * iword;

        for (i = 0; i < j; ++i)
            index1[i] = SLU_EMPTY;
        for (i = 0, j = 0; i < k; ++i, j += grid->npcol)
            ToSendR[i] = &index1[j];
        k = CEILING(nsupers, grid->nprow); /* Number of local block rows */

        /* Pointers to the beginning of each block row of U. */
        if (!(Unzval_br_ptr =
                  (double **)SUPERLU_MALLOC(k * sizeof(double *))))
            ABORT("Malloc fails for Unzval_br_ptr[].");
        if (!(Ufstnz_br_ptr = (int_t **)SUPERLU_MALLOC(k * sizeof(int_t *))))
            ABORT("Malloc fails for Ufstnz_br_ptr[].");

        if (!(ToSendD = SUPERLU_MALLOC(k * sizeof(int))))
            ABORT("Malloc fails for ToSendD[].");
        for (i = 0; i < k; ++i)
            ToSendD[i] = NO;
        if (!(ilsum = intMalloc_dist(k + 1)))
            ABORT("Malloc fails for ilsum[].");

        /* Auxiliary arrays used to set up U block data structures.
           They are freed on return. */
        if (!(rb_marker = intCalloc_dist(k)))
            ABORT("Calloc fails for rb_marker[].");
        if (!(Urb_length = intCalloc_dist(k)))
            ABORT("Calloc fails for Urb_length[].");
        if (!(Urb_indptr = intMalloc_dist(k)))
            ABORT("Malloc fails for Urb_indptr[].");
        if (!(Urb_fstnz = intCalloc_dist(k)))
            ABORT("Calloc fails for Urb_fstnz[].");
        if (!(Ucbs = intCalloc_dist(k)))
            ABORT("Calloc fails for Ucbs[].");

        mem_use += 2.0 * k * sizeof(int_t *) + (7 * k + 1) * iword;

        /* Compute ldaspa and ilsum[]. */
        ldaspa = 0;
        ilsum[0] = 0;
        for (gb = 0; gb < nsupers; ++gb)
        {
#if 1
            if (superGridMap[gb] != NOT_IN_GRID || !grid3d->zscp.Iam || 1)
#endif
            {
                if (myrow == PROW(gb, grid))
                {
                    i = SuperSize(gb);
                    ldaspa += i;
                    lb = LBi(gb, grid);
                    ilsum[lb + 1] = ilsum[lb] + i;
                }
            }
            else
            {
                lb = LBi(gb, grid);
                ilsum[lb + 1] = ilsum[lb];
            }
        }

#if (PROFlevel >= 1)
        t = SuperLU_timer_();
#endif
        /* ------------------------------------------------------------
           COUNT NUMBER OF ROW BLOCKS AND THE LENGTH OF EACH BLOCK IN U.
           THIS ACCOUNTS FOR ONE-PASS PROCESSING OF G(U).
           ------------------------------------------------------------*/

        /* Loop through each supernode column. */
        for (jb = 0; jb < nsupers; ++jb)
        {
#if 1
            if (superGridMap[jb] != NOT_IN_GRID || !grid3d->zscp.Iam )
#endif
            {
                pc = PCOL(jb, grid);
                fsupc = FstBlockC(jb);
                nsupc = SuperSize(jb);
                /* Loop through each column in the block. */
                for (j = fsupc; j < fsupc + nsupc; ++j)
                {
                    /* usub[*] contains only "first nonzero" in each segment. */
                    for (i = xusub[j]; i < xusub[j + 1]; ++i)
                    {
                        irow = usub[i]; /* First nonzero of the segment. */
                        gb = BlockNum(irow);
                        kcol = PCOL(gb, grid);
                        ljb = LBj(gb, grid);
                        if (mycol == kcol && mycol != pc)
                            ToSendR[ljb][pc] = YES;
                        pr = PROW(gb, grid);
                        lb = LBi(gb, grid);
                        if (mycol == pc)
                        {
                            if (myrow == pr)
                            {
                                if (superGridMap[gb] != NOT_IN_GRID || !grid3d->zscp.Iam )
                                {
                                    ToSendD[lb] = YES;
                                    /* Count nonzeros in entire block row. */
                                    Urb_length[lb] += FstBlockC(gb + 1) - irow;
                                    if (rb_marker[lb] <= jb)
                                    { /* First see the block */
                                        rb_marker[lb] = jb + 1;
                                        Urb_fstnz[lb] += nsupc;
                                        ++Ucbs[lb]; /* Number of column blocks
                                                in block row lb. */
    #if (PRNTlevel >= 1)
                                        ++nUblocks;
    #endif
                                    }
                                    ToRecv[gb] = 1;
                                }
                            }
                            else
                                ToRecv[gb] = 2; /* Do I need 0, 1, 2 ? */
                        }
                    } /* for i ... */
                }     /* for j ... */
            }
        } /* for jb ... */

        /* Set up the initial pointers for each block row in U. */
        nrbu = CEILING(nsupers, grid->nprow); /* Number of local block rows */
        // for (lb = 0; lb < nrbu; ++lb)
        // for (jb = 0; jb < nsupers+grid->nprow-1; ++jb)
        for (jb = 0; jb < nrbu*grid->nprow; ++jb)
        {
            if(PROW(jb, grid) == myrow)
            {

                lb = LBi(jb, grid);
                len = Urb_length[lb];
                rb_marker[lb] = 0; /* Reset block marker. */
                if (len && (superGridMap[jb] != NOT_IN_GRID || !grid3d->zscp.Iam ))
                {
                    /* Add room for descriptors */
                    len1 = Urb_fstnz[lb] + BR_HEADER + Ucbs[lb] * UB_DESCRIPTOR;
                    if (!(index = intMalloc_dist(len1 + 1)))
                        ABORT("Malloc fails for Uindex[].");
                    Ufstnz_br_ptr[lb] = index;
                    if (!(Unzval_br_ptr[lb] = doubleMalloc_dist(len)))
                        ABORT("Malloc fails for Unzval_br_ptr[*][].");

                    mybufmax[2] = SUPERLU_MAX(mybufmax[2], len1);
                    mybufmax[3] = SUPERLU_MAX(mybufmax[3], len);
                    index[0] = Ucbs[lb]; /* Number of column blocks */
                    index[1] = len;      /* Total length of nzval[] */
                    index[2] = len1;     /* Total length of index[] */
                    index[len1] = -1;    /* End marker */
                }
                else
                {
                    Ufstnz_br_ptr[lb] = NULL;
                    Unzval_br_ptr[lb] = NULL;
                }
                Urb_length[lb] = 0;         /* Reset block length. */
                Urb_indptr[lb] = BR_HEADER; /* Skip header in U index[]. */
                Urb_fstnz[lb] = BR_HEADER;
            }
        } /* for lb ... */

        SUPERLU_FREE(Ucbs);

#if (PROFlevel >= 1)
        t = SuperLU_timer_() - t;
        if (!iam)
            printf(".. Phase 2 - setup U strut time: %.2f\t\n", t);
#endif

        mem_use -= 2.0 * k * iword;

        /* Auxiliary arrays used to set up L block data structures.
           They are freed on return.
           k is the number of local row blocks.   */
        if (!(Lrb_length = intCalloc_dist(k)))
            ABORT("Calloc fails for Lrb_length[].");
        if (!(Lrb_number = intMalloc_dist(k)))
            ABORT("Malloc fails for Lrb_number[].");
        if (!(Lrb_indptr = intMalloc_dist(k)))
            ABORT("Malloc fails for Lrb_indptr[].");
        if (!(Lrb_valptr = intMalloc_dist(k)))
            ABORT("Malloc fails for Lrb_valptr[].");
        if (!(dense = doubleCalloc_dist(ldaspa * sp_ienv_dist(3, options))))
            ABORT("Calloc fails for SPA dense[].");

        /* These counts will be used for triangular solves. */
        if (!(fmod = int32Calloc_dist(k)))
            ABORT("Calloc fails for fmod[].");
        if (!(bmod = int32Calloc_dist(k)))
            ABORT("Calloc fails for bmod[].");

        /* ------------------------------------------------ */
        mem_use += 6.0 * k * iword + ldaspa * sp_ienv_dist(3, options) * dword;

        k = CEILING(nsupers, grid->npcol); /* Number of local block columns */

        /* Pointers to the beginning of each block column of L. */
        if (!(Lnzval_bc_ptr =
                  (double **)SUPERLU_MALLOC(k * sizeof(double *))))
            ABORT("Malloc fails for Lnzval_bc_ptr[].");
        Lnzval_bc_ptr[k - 1] = NULL;
        if (!(Lrowind_bc_ptr = (int_t **)SUPERLU_MALLOC(k * sizeof(int_t *))))
            ABORT("Malloc fails for Lrowind_bc_ptr[].");
        Lrowind_bc_ptr[k - 1] = NULL;

        if (!(Lindval_loc_bc_ptr =
                  (int_t **)SUPERLU_MALLOC(k * sizeof(int_t *))))
            ABORT("Malloc fails for Lindval_loc_bc_ptr[].");
        Lindval_loc_bc_ptr[k - 1] = NULL;

        if (!(Linv_bc_ptr =
                  (double **)SUPERLU_MALLOC(k * sizeof(double *))))
        {
            fprintf(stderr, "Malloc fails for Linv_bc_ptr[].");
        }
        if (!(Uinv_bc_ptr =
                  (double **)SUPERLU_MALLOC(k * sizeof(double *))))
        {
            fprintf(stderr, "Malloc fails for Uinv_bc_ptr[].");
        }
        Linv_bc_ptr[k - 1] = NULL;
        Uinv_bc_ptr[k - 1] = NULL;

        if (!(Unnz =
                  (int_t *)SUPERLU_MALLOC(k * sizeof(int_t))))
            ABORT("Malloc fails for Unnz[].");

        /* These lists of processes will be used for triangular solves. */
        if (!(fsendx_plist = (int **)SUPERLU_MALLOC(k * sizeof(int *))))
            ABORT("Malloc fails for fsendx_plist[].");
        len = k * grid->nprow;
        if (!(index1 = int32Malloc_dist(len)))
            ABORT("Malloc fails for fsendx_plist[0]");
        for (i = 0; i < len; ++i)
            index1[i] = SLU_EMPTY;
        for (i = 0, j = 0; i < k; ++i, j += grid->nprow)
            fsendx_plist[i] = &index1[j];
        if (!(bsendx_plist = (int **)SUPERLU_MALLOC(k * sizeof(int *))))
            ABORT("Malloc fails for bsendx_plist[].");
        if (!(index1 = int32Malloc_dist(len)))
            ABORT("Malloc fails for bsendx_plist[0]");
        for (i = 0; i < len; ++i)
            index1[i] = SLU_EMPTY;
        for (i = 0, j = 0; i < k; ++i, j += grid->nprow)
            bsendx_plist[i] = &index1[j];
        /* -------------------------------------------------------------- */
        mem_use += 4.0 * k * sizeof(int_t *) + 2.0 * len * iword;
        memTRS += k * sizeof(int_t *) + 2.0 * k * sizeof(double *) + k * iword; // acount for Lindval_loc_bc_ptr, Unnz, Linv_bc_ptr,Uinv_bc_ptr

        /*------------------------------------------------------------
          PROPAGATE ROW SUBSCRIPTS AND VALUES OF A INTO L AND U BLOCKS.
          THIS ACCOUNTS FOR ONE-PASS PROCESSING OF A, L AND U.
          ------------------------------------------------------------*/

        for (jb = 0; jb < nsupers; ++jb)
        { /* for each block column ... */
#if 1
            if (superGridMap[jb] != NOT_IN_GRID || !grid3d->zscp.Iam )
#endif
            {
                pc = PCOL(jb, grid);
                if (mycol == pc)
                { /* Block column jb in my process column */
                    fsupc = FstBlockC(jb);
                    nsupc = SuperSize(jb);
                    ljb = LBj(jb, grid); /* Local block number */

                    /* Scatter A into SPA. */
                    for (j = fsupc, dense_col = dense; j < FstBlockC(jb + 1); ++j)
                    {
                        for (i = xa[j]; i < xa[j + 1]; ++i)
                        {
                            irow = asub[i];
                            gb = BlockNum(irow);
                            if (myrow == PROW(gb, grid))
                            {
                                lb = LBi(gb, grid);
                                irow = ilsum[lb] + irow - FstBlockC(gb);
                                dense_col[irow] = a[i];
                            }
                        }
                        dense_col += ldaspa;
                    } /* for j ... */

                    jbrow = PROW(jb, grid);

                    /*------------------------------------------------
                     * SET UP U BLOCKS.
                     *------------------------------------------------*/
#if (PROFlevel >= 1)
                    t = SuperLU_timer_();
#endif
                    kseen = 0;
                    dense_col = dense;
                    /* Loop through each column in the block column. */
                    for (j = fsupc; j < FstBlockC(jb + 1); ++j)
                    {
                        istart = xusub[j];
                        /* NOTE: Only the first nonzero index of the segment
                        is stored in usub[]. */
                        for (i = istart; i < xusub[j + 1]; ++i)
                        {
                            irow = usub[i]; /* First nonzero in the segment. */
                            gb = BlockNum(irow);
                            pr = PROW(gb, grid);
                            if (pr != jbrow &&
                                myrow == jbrow && /* diag. proc. owning jb */
                                bsendx_plist[ljb][pr] == SLU_EMPTY)
                            {
                                bsendx_plist[ljb][pr] = YES;
                                ++nbsendx;
                            }
                            if (myrow == pr)
                            {
                                lb = LBi(gb, grid); /* Local block number */
                                index = Ufstnz_br_ptr[lb];
                                if(index)
                                {
                                    uval = Unzval_br_ptr[lb];
                                    fsupc1 = FstBlockC(gb + 1);
                                    if (rb_marker[lb] <= jb)
                                    { /* First time see
                        the block       */
                                        rb_marker[lb] = jb + 1;
                                        Urb_indptr[lb] = Urb_fstnz[lb];
                                        ;
                                        index[Urb_indptr[lb]] = jb; /* Descriptor */
                                        Urb_indptr[lb] += UB_DESCRIPTOR;
                                        /* Record the first location in index[] of the
                                        next block */
                                        Urb_fstnz[lb] = Urb_indptr[lb] + nsupc;
                                        len = Urb_indptr[lb]; /* Start fstnz in index */
                                        index[len - 1] = 0;
                                        for (k = 0; k < nsupc; ++k)
                                            index[len + k] = fsupc1;
                                        if (gb != jb)   /* Exclude diagonal block. */
                                            ++bmod[lb]; /* Mod. count for back solve */
                                        if (kseen == 0 && myrow != jbrow)
                                        {
                                            ++nbrecvx;
                                            kseen = 1;
                                        }
                                    }
                                    else
                                    {                         /* Already saw the block */
                                        len = Urb_indptr[lb]; /* Start fstnz in index */
                                    }
                                    jj = j - fsupc;
                                    index[len + jj] = irow;
                                    /* Load the numerical values */
                                    k = fsupc1 - irow;   /* No. of nonzeros in segment */
                                    index[len - 1] += k; /* Increment block length in
                                                Descriptor */
                                    irow = ilsum[lb] + irow - FstBlockC(gb);
                                    for (ii = 0; ii < k; ++ii)
                                    {
                                        uval[Urb_length[lb]++] = dense_col[irow + ii];
                                        dense_col[irow + ii] = zero;
                                    }
                                }
                            } /* if myrow == pr ... */
                        }     /* for i ... */
                        dense_col += ldaspa;
                    } /* for j ... */

#if (PROFlevel >= 1)
                    t_u += SuperLU_timer_() - t;
                    t = SuperLU_timer_();
#endif
                    /*------------------------------------------------
                     * SET UP L BLOCKS.
                     *------------------------------------------------*/

                    /* Count number of blocks and length of each block. */
                    nrbl = 0;
                    len = 0; /* Number of row subscripts I own. */
                    kseen = 0;
                    istart = xlsub[fsupc];
                    for (i = istart; i < xlsub[fsupc + 1]; ++i)
                    {
                        irow = lsub[i];
                        gb = BlockNum(irow); /* Global block number */
                        pr = PROW(gb, grid); /* Process row owning this block */
                        if (pr != jbrow &&
                            myrow == jbrow && /* diag. proc. owning jb */
                            fsendx_plist[ljb][pr] == SLU_EMPTY /* first time */)
                        {
                            fsendx_plist[ljb][pr] = YES;
                            ++nfsendx;
                        }
                        if (myrow == pr)
                        {
                            lb = LBi(gb, grid); /* Local block number */
                            if (rb_marker[lb] <= jb)
                            { /* First see this block */
                                rb_marker[lb] = jb + 1;
                                Lrb_length[lb] = 1;
                                Lrb_number[nrbl++] = gb;
                                if (gb != jb)   /* Exclude diagonal block. */
                                    ++fmod[lb]; /* Mod. count for forward solve */
                                if (kseen == 0 && myrow != jbrow)
                                {
                                    ++nfrecvx;
                                    kseen = 1;
                                }
#if (PRNTlevel >= 1)
                                ++nLblocks;
#endif
                            }
                            else
                            {
                                ++Lrb_length[lb];
                            }
                            ++len;
                        }
                    } /* for i ... */

                    if (nrbl)
                    { /* Do not ensure the blocks are sorted! */
                        /* Set up the initial pointers for each block in
                        index[] and nzval[]. */
                        /* Add room for descriptors */
                        len1 = len + BC_HEADER + nrbl * LB_DESCRIPTOR;
                        if (!(index = intMalloc_dist(len1)))
                            ABORT("Malloc fails for index[]");

                        if (!(lusup = (double *)SUPERLU_MALLOC(len * nsupc * sizeof(double))))
                            ABORT("Malloc fails for lusup[]");
                        if (!(Lindval_loc_bc_ptr[ljb] = intCalloc_dist(nrbl * 3)))
                            ABORT("Malloc fails for Lindval_loc_bc_ptr[ljb][]");

                        myrow = MYROW(iam, grid);
                        krow = PROW(jb, grid);
                        if (myrow == krow)
                        { /* diagonal block */
                            if (!(Linv_bc_ptr[ljb] = (double *)SUPERLU_MALLOC(nsupc * nsupc * sizeof(double))))
                                ABORT("Malloc fails for Linv_bc_ptr[ljb][]");

                            if (!(Uinv_bc_ptr[ljb] = (double *)SUPERLU_MALLOC(nsupc * nsupc * sizeof(double))))
                                ABORT("Malloc fails for Uinv_bc_ptr[ljb][]");
                        }
                        else
                        {
                            Linv_bc_ptr[ljb] = NULL;
                            Uinv_bc_ptr[ljb] = NULL;
                        }

                        mybufmax[0] = SUPERLU_MAX(mybufmax[0], len1);
                        mybufmax[1] = SUPERLU_MAX(mybufmax[1], len * nsupc);
                        mybufmax[4] = SUPERLU_MAX(mybufmax[4], len);
                        memTRS += nrbl * 3.0 * iword + 2.0 * nsupc * nsupc * dword; // acount for Lindval_loc_bc_ptr[ljb],Linv_bc_ptr[ljb],Uinv_bc_ptr[ljb]
                        index[0] = nrbl;                                            /* Number of row blocks */
                        index[1] = len;                                             /* LDA of the nzval[] */
                        next_lind = BC_HEADER;
                        next_lval = 0;
                        for (k = 0; k < nrbl; ++k)
                        {
                            gb = Lrb_number[k];
                            lb = LBi(gb, grid);
                            len = Lrb_length[lb];
                            Lindval_loc_bc_ptr[ljb][k] = lb;
                            Lindval_loc_bc_ptr[ljb][k + nrbl] = next_lind;
                            Lindval_loc_bc_ptr[ljb][k + nrbl * 2] = next_lval;
                            Lrb_length[lb] = 0;      /* Reset vector of block length */
                            index[next_lind++] = gb; /* Descriptor */
                            index[next_lind++] = len;
                            Lrb_indptr[lb] = next_lind;
                            Lrb_valptr[lb] = next_lval;
                            next_lind += len;
                            next_lval += len;
                        }
                        /* Propagate the compressed row subscripts to Lindex[],
                                and the initial values of A from SPA into Lnzval[]. */
                        len = index[1]; /* LDA of lusup[] */
                        for (i = istart; i < xlsub[fsupc + 1]; ++i)
                        {
                            irow = lsub[i];
                            gb = BlockNum(irow);
                            if (myrow == PROW(gb, grid))
                            {
                                lb = LBi(gb, grid);
                                k = Lrb_indptr[lb]++; /* Random access a block */
                                index[k] = irow;
                                k = Lrb_valptr[lb]++;
                                irow = ilsum[lb] + irow - FstBlockC(gb);
                                for (j = 0, dense_col = dense; j < nsupc; ++j)
                                {
                                    lusup[k] = dense_col[irow];
                                    dense_col[irow] = zero;
                                    k += len;
                                    dense_col += ldaspa;
                                }
                            }
                        } /* for i ... */

                        Lrowind_bc_ptr[ljb] = index;
                        Lnzval_bc_ptr[ljb] = lusup;

                        /* sort Lindval_loc_bc_ptr[ljb], Lrowind_bc_ptr[ljb]
                                    and Lnzval_bc_ptr[ljb] here.  */
                        if (nrbl > 1)
                        {
                            krow = PROW(jb, grid);
                            if (myrow == krow)
                            { /* skip the diagonal block */
                                uu = nrbl - 2;
                                lloc = &Lindval_loc_bc_ptr[ljb][1];
                            }
                            else
                            {
                                uu = nrbl - 1;
                                lloc = Lindval_loc_bc_ptr[ljb];
                            }
                            quickSortM(lloc, 0, uu, nrbl, 0, 3);
                        }

                        if (!(index_srt = intMalloc_dist(len1)))
                            ABORT("Malloc fails for index_srt[]");
                        if (!(lusup_srt = (double *)SUPERLU_MALLOC(len * nsupc * sizeof(double))))
                            ABORT("Malloc fails for lusup_srt[]");

                        idx_indx = BC_HEADER;
                        idx_lusup = 0;
                        for (jj = 0; jj < BC_HEADER; jj++)
                            index_srt[jj] = index[jj];

                        for (i = 0; i < nrbl; i++)
                        {
                            nbrow = index[Lindval_loc_bc_ptr[ljb][i + nrbl] + 1];
                            for (jj = 0; jj < LB_DESCRIPTOR + nbrow; jj++)
                            {
                                index_srt[idx_indx++] = index[Lindval_loc_bc_ptr[ljb][i + nrbl] + jj];
                            }

                            Lindval_loc_bc_ptr[ljb][i + nrbl] = idx_indx - LB_DESCRIPTOR - nbrow;

                            for (jj = 0; jj < nbrow; jj++)
                            {
                                k = idx_lusup;
                                k1 = Lindval_loc_bc_ptr[ljb][i + nrbl * 2] + jj;
                                for (j = 0; j < nsupc; ++j)
                                {
                                    lusup_srt[k] = lusup[k1];
                                    k += len;
                                    k1 += len;
                                }
                                idx_lusup++;
                            }
                            Lindval_loc_bc_ptr[ljb][i + nrbl * 2] = idx_lusup - nbrow;
                        }

                        SUPERLU_FREE(lusup);
                        SUPERLU_FREE(index);

                        Lrowind_bc_ptr[ljb] = index_srt;
                        Lnzval_bc_ptr[ljb] = lusup_srt;
                    }
                    else
                    {

                        Lrowind_bc_ptr[ljb] = NULL;
                        Lnzval_bc_ptr[ljb] = NULL;
                        Linv_bc_ptr[ljb] = NULL;
                        Uinv_bc_ptr[ljb] = NULL;
                        Lindval_loc_bc_ptr[ljb] = NULL;

                    } /* if nrbl ... */
#if (PROFlevel >= 1)
                    t_l += SuperLU_timer_() - t;
#endif
                } /* if mycol == pc */
            }
            else
            {
                pc = PCOL(jb, grid);
                if (mycol == pc)
                { /* Block column jb in my process column */
                    fsupc = FstBlockC(jb);
                    nsupc = SuperSize(jb);
                    ljb = LBj(jb, grid); /* Local block number */

                    Lrowind_bc_ptr[ljb] = NULL;
                    Lnzval_bc_ptr[ljb] = NULL;
                    Linv_bc_ptr[ljb] = NULL;
                    Uinv_bc_ptr[ljb] = NULL;
                    Lindval_loc_bc_ptr[ljb] = NULL;
                }
            }
        } /* for jb ... */


        /* Set up additional pointers for the index and value arrays of U.
           nub is the number of local block columns. */
        nub = CEILING(nsupers, grid->npcol); /* Number of local block columns. */
        if (!(Urbs = (int_t *)intCalloc_dist(2 * nub)))
            ABORT("Malloc fails for Urbs[]"); /* Record number of nonzero
                                 blocks in a block column. */
        Urbs1 = Urbs + nub;
        if (!(Ucb_indptr = SUPERLU_MALLOC(nub * sizeof(Ucb_indptr_t *))))
            ABORT("Malloc fails for Ucb_indptr[]");
        if (!(Ucb_valptr = SUPERLU_MALLOC(nub * sizeof(int_t *))))
            ABORT("Malloc fails for Ucb_valptr[]");

        nlb = CEILING(nsupers, grid->nprow); /* Number of local block rows. */

        /* Count number of row blocks in a block column.
           One pass of the skeleton graph of U. */
        for (lk = 0; lk < nlb; ++lk)
        {
            usub1 = Ufstnz_br_ptr[lk];
            if (usub1)
            { /* Not an empty block row. */
                /* usub1[0] -- number of column blocks in this block row. */
                i = BR_HEADER; /* Pointer in index array. */
                for (lb = 0; lb < usub1[0]; ++lb)
                {                 /* For all column blocks. */
                    k = usub1[i]; /* Global block number */
                    ++Urbs[LBj(k, grid)];
                    i += UB_DESCRIPTOR + SuperSize(k);
                }
            }
        }

        /* Set up the vertical linked lists for the row blocks.
           One pass of the skeleton graph of U. */
        for (lb = 0; lb < nub; ++lb)
        {
            if (Urbs[lb])
            { /* Not an empty block column. */
                if (!(Ucb_indptr[lb] = SUPERLU_MALLOC(Urbs[lb] * sizeof(Ucb_indptr_t))))
                    ABORT("Malloc fails for Ucb_indptr[lb][]");
                if (!(Ucb_valptr[lb] = (int_t *)intMalloc_dist(Urbs[lb])))
                    ABORT("Malloc fails for Ucb_valptr[lb][]");
            }
            else
            {
                Ucb_valptr[lb] = NULL;
                Ucb_indptr[lb] = NULL;
            }
        }
        for (lk = 0; lk < nlb; ++lk)
        { /* For each block row. */
            usub1 = Ufstnz_br_ptr[lk];
            if (usub1)
            {                  /* Not an empty block row. */
                i = BR_HEADER; /* Pointer in index array. */
                j = 0;         /* Pointer in nzval array. */

                for (lb = 0; lb < usub1[0]; ++lb)
                {                       /* For all column blocks. */
                    k = usub1[i];       /* Global block number, column-wise. */
                    ljb = LBj(k, grid); /* Local block number, column-wise. */
                    Ucb_indptr[ljb][Urbs1[ljb]].lbnum = lk;

                    Ucb_indptr[ljb][Urbs1[ljb]].indpos = i;
                    Ucb_valptr[ljb][Urbs1[ljb]] = j;

                    ++Urbs1[ljb];
                    j += usub1[i + 1];
                    i += UB_DESCRIPTOR + SuperSize(k);
                }
            }
        }

        /* Count the nnzs per block column */
        for (lb = 0; lb < nub; ++lb)
        {
            Unnz[lb] = 0;
            k = lb * grid->npcol + mycol; /* Global block number, column-wise. */
            knsupc = SuperSize(k);
            for (ub = 0; ub < Urbs[lb]; ++ub)
            {
                ik = Ucb_indptr[lb][ub].lbnum; /* Local block number, row-wise. */
                i = Ucb_indptr[lb][ub].indpos; /* Start of the block in usub[]. */
                i += UB_DESCRIPTOR;
                gik = ik * grid->nprow + myrow; /* Global block number, row-wise. */
                iklrow = FstBlockC(gik + 1);
                for (jj = 0; jj < knsupc; ++jj)
                {
                    fnz = Ufstnz_br_ptr[ik][i + jj];
                    if (fnz < iklrow)
                    {
                        Unnz[lb] += iklrow - fnz;
                    }
                } /* for jj ... */
            }
        }

#if (PROFlevel >= 1)
        t = SuperLU_timer_();
#endif


        Llu->Lrowind_bc_ptr = Lrowind_bc_ptr;
        Llu->Lindval_loc_bc_ptr = Lindval_loc_bc_ptr;
        Llu->Lnzval_bc_ptr = Lnzval_bc_ptr;
        Llu->Ufstnz_br_ptr = Ufstnz_br_ptr;
        Llu->Unzval_br_ptr = Unzval_br_ptr;
        Llu->Unnz = Unnz;
        Llu->ToRecv = ToRecv;
        Llu->ToSendD = ToSendD;
        Llu->ToSendR = ToSendR;
        Llu->fmod = fmod;
        Llu->fsendx_plist = fsendx_plist;
        Llu->nfrecvx = nfrecvx;
        Llu->nfsendx = nfsendx;
        Llu->bmod = bmod;
        Llu->bsendx_plist = bsendx_plist;
        Llu->nbrecvx = nbrecvx;
        Llu->nbsendx = nbsendx;
        Llu->ilsum = ilsum;
        Llu->ldalsum = ldaspa;
        Llu->Linv_bc_ptr = Linv_bc_ptr;
        Llu->Uinv_bc_ptr = Uinv_bc_ptr;
        Llu->Urbs = Urbs;
        Llu->Ucb_indptr = Ucb_indptr;
        Llu->Ucb_valptr = Ucb_valptr;

#if (PRNTlevel >= 1)
        if (!iam)
            printf(".. # L blocks " IFMT "\t# U blocks " IFMT "\n",
                   nLblocks, nUblocks);
#endif

        SUPERLU_FREE(rb_marker);
        SUPERLU_FREE(Urb_fstnz);
        SUPERLU_FREE(Urb_length);
        SUPERLU_FREE(Urb_indptr);
        SUPERLU_FREE(Lrb_length);
        SUPERLU_FREE(Lrb_number);
        SUPERLU_FREE(Lrb_indptr);
        SUPERLU_FREE(Lrb_valptr);
        SUPERLU_FREE(dense);

        /* Find the maximum buffer size. */
        MPI_Allreduce(mybufmax, Llu->bufmax, NBUFFERS, mpi_int_t,
                      MPI_MAX, grid->comm);

        k = CEILING(nsupers, grid->nprow); /* Number of local block rows */
        if (!(Llu->mod_bit = int32Malloc_dist(k)))
            ABORT("Malloc fails for mod_bit[].");

#if (PROFlevel >= 1)
        if (!iam)
            printf(".. 1st distribute time:\n "
                   "\tL\t%.2f\n\tU\t%.2f\n"
                   "\tu_blks %d\tnrbu %d\n--------\n",
                   t_l, t_u, u_blks, nrbu);
#endif

    } /* else fact != SamePattern_SameRowPerm */

    if (xa[A->ncol] > 0)
    { /* may not have any entries on this process. */
        SUPERLU_FREE(asub);
        SUPERLU_FREE(a);
    }
    SUPERLU_FREE(xa);

#if (DEBUGlevel >= 1)
    /* Memory allocated but not freed:
       ilsum, fmod, fsendx_plist, bmod, bsendx_plist  */
    CHECK_MALLOC(iam, "Exit pddistribute3d()");
#endif

    return (mem_use + memTRS);

} /* PDDISTRIBUTE3D */
#endif


/* SLU_IDLE_SOLVE: the block rows of U are walked by a few plain threads. This runs beside the
   factorization, so it does not use the OpenMP team. Every block adds its nonzeros to its column in
   the same walk, and each column is sorted by row at the end, which gives the sequential result. */
typedef struct {
    int_t **index, *xsup, *count, *fill, *unnz, **valptr, n, next;
    Ucb_indptr_t **indptr;
    gridinfo_t *grid;
    int pass;
} ucb_job;

static void *ucb_walk(void *arg)
{
    ucb_job *w = (ucb_job *) arg;
    gridinfo_t *grid = w->grid;
    const int_t *xsup = w->xsup;
    const int myrow = MYROW(grid->iam, grid);
    const int_t chunk = 256;
    for (;;) {
	int_t first = __atomic_fetch_add(&w->next, chunk, __ATOMIC_RELAXED);
	if (first >= w->n) return NULL;
	for (int_t q = first; q < SUPERLU_MIN(first + chunk, w->n); ++q) {
	    if (w->pass == 2) { /* block column q: put the blocks into row order */
		Ucb_indptr_t *p = w->indptr[q];
		int_t *v = w->valptr[q];
		for (int_t i = 1; i < w->count[q]; ++i) {
		    Ucb_indptr_t pi = p[i];
		    int_t vi = v[i], j = i;
		    for (; j > 0 && p[j-1].lbnum > pi.lbnum; --j) { p[j] = p[j-1]; v[j] = v[j-1]; }
		    p[j] = pi; v[j] = vi;
		}
		continue;
	    }
	    int_t *u = w->index[q];
	    if (!u) continue;
	    int_t end = FstBlockC( q * grid->nprow + myrow + 1 );
	    for (int_t b = 0, i = BR_HEADER, j = 0; b < u[0]; ++b) {
		int_t k = u[i], c = LBj( k, grid ), width = SuperSize( k );
		if (w->pass == 0) __atomic_fetch_add(&w->count[c], 1, __ATOMIC_RELAXED);
		else {
		    int_t at = __atomic_fetch_add(&w->fill[c], 1, __ATOMIC_RELAXED), nz = 0;
		    w->indptr[c][at].lbnum = q;
		    w->indptr[c][at].indpos = i;
		    w->valptr[c][at] = j;
		    for (int_t jj = 0; jj < width; ++jj) {
			int_t fnz = u[i + UB_DESCRIPTOR + jj];
			if (fnz < end) nz += end - fnz;
		    }
		    __atomic_fetch_add(&w->unnz[c], nz, __ATOMIC_RELAXED);
		    j += u[i+1];
		}
		i += UB_DESCRIPTOR + width;
	    }
	}
    }
}

static void ucb_run(ucb_job *w, int pass, int_t n)
{
    enum { NT = 8 };
    pthread_t th[NT];
    int nt = 0;
    w->pass = pass; w->n = n; w->next = 0;
    while (nt < NT - 1 && pthread_create(&th[nt], NULL, ucb_walk, w) == 0) ++nt;
    ucb_walk(w);
    while (nt) pthread_join(th[--nt], NULL);
}

/* The numerical factorizer only consumes the row-oriented U and column-
   oriented L panels. U column links and solve trees can be built independently
   once those panels are final. Share the exact indexing code with normal DIST. */
static float build_ucb(dLUstruct_t *LUstruct, int_t nsupers, gridinfo_t *grid, int worker)
{
    dLocalLU_t *Llu = LUstruct->Llu;
    int_t *xsup = LUstruct->Glu_persist->xsup;
    int_t **Ufstnz_br_ptr = Llu->Ufstnz_br_ptr, *Unnz = Llu->Unnz;
    int_t *Urbs, *Urbs1, **Ucb_valptr, *usub1;
    Ucb_indptr_t **Ucb_indptr;
    int_t nub, nlb, lk, i, j, lb, k, ljb, knsupc, ub, ik, gik, iklrow, jj, fnz;
    int_t iword = sizeof(int_t);
    int mycol = MYCOL(grid->iam, grid), myrow = MYROW(grid->iam, grid);
    float mem_use = 0;
	/* Set up additional pointers for the index and value arrays of U.
	   nub is the number of local block columns. */
	nub = CEILING( nsupers, grid->npcol); /* Number of local block columns. */
	if ( !(Urbs = (int_t *) intCalloc_dist(2*nub)) )
		ABORT("Malloc fails for Urbs[]"); /* Record number of nonzero
							 blocks in a block column. */
	Urbs1 = Urbs + nub;
	if ( !(Ucb_indptr = SUPERLU_MALLOC(nub * sizeof(Ucb_indptr_t *))) )
		ABORT("Malloc fails for Ucb_indptr[]");
	if ( !(Ucb_valptr = SUPERLU_MALLOC(nub * sizeof(int_t *))) )
		ABORT("Malloc fails for Ucb_valptr[]");

	mem_use += nub * sizeof(Ucb_indptr_t *) + nub * sizeof(int_t *) + (2*nub)*iword;


	nlb = CEILING( nsupers, grid->nprow ); /* Number of local block rows. */

	/* Count number of row blocks in a block column.
	   One pass of the skeleton graph of U. */
	/* The calling thread of the normal path is bound to one core and has the OpenMP team (UCB, below). */
	const int idle = slu_idle_on("SLU_IDLE_SOLVE") && worker;
	ucb_job job = { Ufstnz_br_ptr, xsup, Urbs, Urbs1, Unnz, Ucb_valptr, 0, 0, Ucb_indptr, grid, 0 };
	if ( idle ) ucb_run(&job, 0, nlb);
	else for (lk = 0; lk < nlb; ++lk) {
		usub1 = Ufstnz_br_ptr[lk];
		// YL: no need to supernode mask here ????
		if ( usub1 ) { /* Not an empty block row. */
			/* usub1[0] -- number of column blocks in this block row. */
			i = BR_HEADER; /* Pointer in index array. */
			for (lb = 0; lb < usub1[0]; ++lb) { /* For all column blocks. */
				k = usub1[i];            /* Global block number */
				++Urbs[LBj(k,grid)];
				i += UB_DESCRIPTOR + SuperSize( k );
			}
		}
	}

	/* Set up the vertical linked lists for the row blocks.
	   One pass of the skeleton graph of U. */
	for (lb = 0; lb < nub; ++lb) {
		// YL: no need to add supernode mask here ????
		if ( Urbs[lb] ) { /* Not an empty block column. */
			if ( !(Ucb_indptr[lb]
						= SUPERLU_MALLOC(Urbs[lb] * sizeof(Ucb_indptr_t))) )
				ABORT("Malloc fails for Ucb_indptr[lb][]");
			if ( !(Ucb_valptr[lb] = (int_t *) intMalloc_dist(Urbs[lb])) )
				ABORT("Malloc fails for Ucb_valptr[lb][]");
			mem_use += Urbs[lb] * sizeof(Ucb_indptr_t) + (Urbs[lb])*iword;
		}else{
			Ucb_valptr[lb]=NULL;
			Ucb_indptr[lb]=NULL;
		}
	}
	if ( idle ) {
		for (lb = 0; lb < nub; ++lb) Unnz[lb] = 0;
		ucb_run(&job, 1, nlb);
		ucb_run(&job, 2, nub);
	} else for (lk = 0; lk < nlb; ++lk) { /* For each block row. */
		usub1 = Ufstnz_br_ptr[lk];
		// printf("ID %5d lk %5d usub1 %10d\n",superGridMap[0],lk, usub1);
		// YL: no need to add supernode mask here ????
		if ( usub1 ) { /* Not an empty block row. */
			i = BR_HEADER; /* Pointer in index array. */
			j = 0;         /* Pointer in nzval array. */

			for (lb = 0; lb < usub1[0]; ++lb) { /* For all column blocks. */
				k = usub1[i];          /* Global block number, column-wise. */
				ljb = LBj( k, grid ); /* Local block number, column-wise. */
				Ucb_indptr[ljb][Urbs1[ljb]].lbnum = lk;

				Ucb_indptr[ljb][Urbs1[ljb]].indpos = i;
				Ucb_valptr[ljb][Urbs1[ljb]] = j;

				++Urbs1[ljb];
				j += usub1[i+1];
				i += UB_DESCRIPTOR + SuperSize( k );
			}
		}
	}


/* Count the nnzs per block column */
	if (idle) { /* counted above */
	} else if (!worker && slu_threads_on("UCB")) {   /* independent per block column */
#pragma omp parallel for schedule(dynamic, 256)
	    for (int_t lb2 = 0; lb2 < nub; ++lb2) {
		int_t k2 = lb2 * grid->npcol + mycol, kn2 = k2 < nsupers ? SuperSize( k2 ) : 0, c2 = 0;
		for (int_t ub2 = 0; ub2 < Urbs[lb2]; ++ub2) {
		    int_t ik2 = Ucb_indptr[lb2][ub2].lbnum, i2 = Ucb_indptr[lb2][ub2].indpos + UB_DESCRIPTOR;
		    int_t gik2 = ik2 * grid->nprow + myrow, ikl2 = FstBlockC( gik2+1 );
		    for (int_t jj2 = 0; jj2 < kn2; ++jj2) {
			int_t fnz2 = Ufstnz_br_ptr[ik2][i2 + jj2];
			if ( fnz2 < ikl2 ) c2 += ikl2 - fnz2;
		    }
		}
		Unnz[lb2] = c2;
	    }
	} else
	for (lb = 0; lb < nub; ++lb) {
		Unnz[lb] = 0;
		k = lb * grid->npcol + mycol;/* Global block number, column-wise. */
		knsupc = k < nsupers ? SuperSize( k ) : 0;
		// printf("ID %5d lb %5d Urbs[lb] %10d\n",superGridMap[0],lb, Urbs[lb+nub]);
		for (ub = 0; ub < Urbs[lb]; ++ub) {
			ik = Ucb_indptr[lb][ub].lbnum; /* Local block number, row-wise. */
			i = Ucb_indptr[lb][ub].indpos; /* Start of the block in usub[]. */
			i += UB_DESCRIPTOR;
			gik = ik * grid->nprow + myrow;/* Global block number, row-wise. */
			iklrow = FstBlockC( gik+1 );
			for (jj = 0; jj < knsupc; ++jj) {
				fnz = Ufstnz_br_ptr[ik][i + jj];
				if ( fnz < iklrow ) {
					Unnz[lb] +=iklrow-fnz;
				}
			} /* for jj ... */
		}
	}
	Llu->Urbs = Urbs;
	Llu->Ucb_indptr = Ucb_indptr;
	Llu->Ucb_valptr = Ucb_valptr;

    return mem_use;
}

extern int slu_trs_with_extrema(superlu_dist_options_t *, int_t, dLUstruct_t *,
                                int *, gridinfo_t *, const int_t *);

// For each local block column the two broadcast trees need only the
// smallest L row and largest U row per process row. The reduction trees
// need the largest L column and smallest U column per process column.
// Collect these before starting the worker, so factorization is the only
// thread exchanging messages. -1 represents an empty list.
int_t *slu_grid_trs(int_t n, dLUstruct_t *lu, gridinfo_t *grid)
{
#ifndef SLU_MI300A
    return NULL;
#else
    if (!slu_env("SLU_GRID_TRS") || grid->nprow * grid->npcol == 1) return NULL;
    int_t ns = lu->Glu_persist->supno[n-1]+1, *xsup = lu->Glu_persist->xsup;
    int_t kc = CEILING(ns, grid->npcol), kr = CEILING(ns, grid->nprow);
    if (ns < grid->nprow || ns < grid->npcol) return NULL;
    size_t nc = 2*(size_t)kc*grid->nprow, nr = 2*(size_t)kr*grid->npcol;
    if (nc+nr > (256u<<20)/sizeof(int_t)) return NULL;
    int_t *all = malloc((nc+nr)*sizeof(*all));
    int ok = all != NULL;
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, grid->comm);
    if (!ok) { free(all); return NULL; }
    int myrow = MYROW(grid->iam,grid), mycol = MYCOL(grid->iam,grid);
    int_t *col = all + myrow*2*kc, *row = all + nc + mycol*2*kr;
    for (int_t j = 0; j < 2*kc; ++j) col[j] = -1;
    for (int_t i = 0; i < 2*kr; ++i) row[i] = -1;
    int *mask = get_new3dsolve() ? lu->trf3Dpart->supernodeMask : NULL;
    dLocalLU_t *local = lu->Llu;
    for (int_t j = mycol; j < ns; j += grid->npcol) {
        int_t lj = LBj(j,grid), *l = local->Lrowind_bc_ptr[lj];
        if (!l || (mask && mask[j] <= 0)) continue;
        int_t *loc = local->Lindval_loc_bc_ptr[lj];
        for (int_t b = 0; b < l[0]; ++b) {
            int_t i = l[loc[l[0]+b]];
            if (mask && mask[i] <= 0) continue;
            if (col[lj] < 0 || i < col[lj]) col[lj] = i;
            row[LBi(i,grid)] = j;  // j increases
        }
    }
    for (int_t i = myrow; i < ns; i += grid->nprow) {
        int_t li = LBi(i,grid), *u = local->Ufstnz_br_ptr[li];
        if (!u || (mask && mask[i] <= 0)) continue;
        for (int_t b = 0, p = BR_HEADER; b < u[0]; ++b) {
            int_t j = u[p];
            p += UB_DESCRIPTOR + SuperSize(j);
            if (mask && mask[j] <= 0) continue;
            col[kc+LBj(j,grid)] = i;  // i increases
            if (row[kr+li] < 0 || j < row[kr+li]) row[kr+li] = j;
        }
    }
    if (grid->nprow > 1)
        MPI_Allgather(MPI_IN_PLACE, 0, mpi_int_t, all, 2*kc, mpi_int_t, grid->cscp.comm);
    if (grid->npcol > 1)
        MPI_Allgather(MPI_IN_PLACE, 0, mpi_int_t, all+nc, 2*kr, mpi_int_t, grid->rscp.comm);
    return all;
#endif
}

static void build_trs(superlu_dist_options_t *options, int_t n, dLUstruct_t *LUstruct, gridinfo_t *grid, int_t *extrema)
{
    dtrf3Dpartition_t *trf3Dpart = LUstruct->trf3Dpart;
    int_t nsupers = LUstruct->Glu_persist->supno[n-1]+1;
    if (get_new3dsolve()) {
        slu_trs_with_extrema(options, n, LUstruct, trf3Dpart->supernodeMask, grid, extrema);
    } else {
        int *mask = int32Malloc_dist(nsupers);
        for (int_t ii = 0; ii < nsupers; ++ii) mask[ii] = 1;
        slu_trs_with_extrema(options, n, LUstruct, mask, grid, extrema);
        SUPERLU_FREE(mask);
    }
    free(extrema);
}

float slu_finish_dist(superlu_dist_options_t *options, int_t n, dLUstruct_t *LUstruct, gridinfo_t *grid, int_t *extrema)
{
    float mem = build_ucb(LUstruct, LUstruct->Glu_persist->supno[n-1]+1, grid, 1);
    build_trs(options, n, LUstruct, grid, extrema);
    return mem;
}

/* Reuse of the pattern (SLU_REUSE_FAST, MI300A build only, on by default): 0 gives the serial
   refill and the distribution path of upstream. */
int slu_reuse_fast(void)
{
#ifdef SLU_MI300A
    const char *e = getenv("SLU_REUSE_FAST");
    return !(e && *e) || atoi(e);
#else
    return 0;
#endif
}

/* 1 if every U segment on this process is empty or starts at the top of its block row, as the shared U layout
   stores them. The factorization can then work in place on U (no packed copy, no copy back). */
int slu_u_is_dense(int_t n, gridinfo_t *grid, dLUstruct_t *LUstruct)
{
    int_t *xsup = LUstruct->Glu_persist->xsup, nsupers = LUstruct->Glu_persist->supno[n-1] + 1;
    int myrow = MYROW( grid->iam, grid ), dense = 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 256) reduction(&&: dense)
#endif
    for (int_t ib = myrow; ib < nsupers; ib += grid->nprow) {
        int_t *index = LUstruct->Llu->Ufstnz_br_ptr[LBi( ib, grid )], p = BR_HEADER;
        if ( !index || !dense ) continue;
        for (int_t b = 0; b < index[0] && dense; ++b) {
            int_t w = SuperSize( index[p] );
            for (int_t c = 0; c < w; ++c) dense = dense && (index[p + UB_DESCRIPTOR + c] == xsup[ib] || index[p + UB_DESCRIPTOR + c] == xsup[ib+1]);
            p += UB_DESCRIPTOR + w;
        }
    }
    return dense;
}

/* Put the values of A (columns xa, asub, a, already permuted) into the existing L and U of this process,
   Fact = SamePattern_SameRowPerm. Same result as the serial loop in the distribution routine.
   All entries of L and U are set to zero first. Each block column writes to its own part of L and of
   every U row, so block columns can be filled by different threads. A U row stores its blocks one after
   another; the place where each thread's columns start is found in one pass over the U index. */
static int slu_refill_values(int_t nsupers, int_t *xsup, int_t *supno, int_t ldaspa, int_t *ilsum,
                              int_t *xa, int_t *asub, double *a, dLocalLU_t *Llu, gridinfo_t *grid)
{
    const int myrow = MYROW( grid->iam, grid ), mycol = MYCOL( grid->iam, grid );
    const int_t nrbu = CEILING( nsupers, grid->nprow );
    int_t **Li = Llu->Lrowind_bc_ptr, **Ui = Llu->Ufstnz_br_ptr;
    double **Lv = Llu->Lnzval_bc_ptr, **Uv = Llu->Unzval_br_ptr;
    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif
    /* Block columns of thread r: start[r] .. start[r+1]-1, about the same amount of work each. */
    int_t *start = intMalloc_dist( nt + 1 );
    int_t *ptr = intMalloc_dist( (int_t) nt * nrbu + 1 ), *off = intMalloc_dist( (int_t) nt * nrbu + 1 );
    if ( !start || !ptr || !off ) ABORT("Malloc fails for the refill of L and U.");
    long long work = 0, done = 0;
    for (int pass = 0; pass < 2; ++pass) {
        int r = 0;
        for (int_t jb = 0; jb < nsupers; ++jb) {
            if ( PCOL( jb, grid ) != mycol ) continue;
            int_t *index = Li[LBj( jb, grid )];
            long long w = (xa[xsup[jb+1]] - xa[xsup[jb]]) * 2 + (index ? index[1] : 0) + 8;
            if ( !pass ) { work += w; continue; }
            while ( r < nt && done * nt >= work * r ) start[r++] = jb;
            done += w;
        }
        if ( pass ) while ( r <= nt ) start[r++] = nsupers;
    }
    start[0] = 0; start[nt] = nsupers;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
        for (int_t ib = myrow; ib < nsupers; ib += grid->nprow) {
            int_t lb = LBi( ib, grid ), *index = Ui[lb];
            if ( !index ) continue;
            memset(Uv[lb], 0, index[1] * sizeof(double));
            int_t p = BR_HEADER, o = 0;
            int r = 0;
            for (int_t b = 0; b < index[0]; ++b) {
                int_t k = index[p], w = SuperSize( k );
                while ( r < nt && start[r] <= k ) { ptr[(int_t) r * nrbu + lb] = p; off[(int_t) r * nrbu + lb] = o; ++r; }
                o += index[p+1];
                p += UB_DESCRIPTOR + w;
            }
            while ( r < nt ) { ptr[(int_t) r * nrbu + lb] = p; off[(int_t) r * nrbu + lb] = o; ++r; }
        }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
        for (int_t jb = mycol; jb < nsupers; jb += grid->npcol) {
            int_t lk = LBj( jb, grid ), *index = Li[lk];
            if ( index ) memset(Lv[lk], 0, index[1] * SuperSize( jb ) * sizeof(double));
        }
        int_t *pos = intMalloc_dist( ldaspa + 1 );   /* local row -> row in the current L block column */
        if ( !pos ) ABORT("Malloc fails for pos[].");
        for (int_t i = 0; i < ldaspa; ++i) pos[i] = SLU_EMPTY;
#ifdef _OPENMP
#pragma omp for schedule(static, 1)
#endif
        for (int r = 0; r < nt; ++r) {
            int_t *up = ptr + (int_t) r * nrbu, *uo = off + (int_t) r * nrbu;
            for (int_t jb = start[r]; jb < start[r+1]; ++jb) {
                if ( PCOL( jb, grid ) != mycol ) continue;
                int_t lk = LBj( jb, grid ), *index = Li[lk], nsupr = 0, q = BC_HEADER, row = 0;
                double *lusup = Lv[lk];
                if ( index ) {
                    nsupr = index[1];
                    for (int_t b = 0; b < index[0]; ++b) {
                        int_t gb = index[q], m = index[q+1], shift = ilsum[LBi( gb, grid )] - xsup[gb];
                        q += LB_DESCRIPTOR;
                        for (int_t i = 0; i < m; ++i) pos[shift + index[q++]] = row++;
                    }
                }
                for (int_t j = xsup[jb]; j < xsup[jb+1]; ++j) {
                    int_t jc = j - xsup[jb];
                    for (int_t i = xa[j]; i < xa[j+1]; ++i) {
                        int_t irow = asub[i], gb = supno[irow];
                        if ( PROW( gb, grid ) != myrow ) continue;
                        int_t lb = LBi( gb, grid );
                        if ( gb < jb ) {
                            int_t *ui = Ui[lb], k = -1;
                            if ( !ui ) continue;
                            while ( up[lb] < ui[2] && (k = ui[up[lb]]) < jb ) {
                                uo[lb] += ui[up[lb]+1];
                                up[lb] += UB_DESCRIPTOR + SuperSize( k );
                            }
                            if ( up[lb] >= ui[2] || k != jb ) continue;
                            int_t s = up[lb] + UB_DESCRIPTOR, o = uo[lb];
                            for (int_t c = 0; c < jc; ++c) o += xsup[gb+1] - ui[s + c];
                            if ( irow >= ui[s + jc] ) Uv[lb][o + irow - ui[s + jc]] = a[i];
                        } else if ( index ) {
                            int_t t = pos[ilsum[lb] + irow - xsup[gb]];
                            if ( t != SLU_EMPTY ) lusup[t + jc * nsupr] = a[i];
                        }
                    }
                }
                if ( index ) {
                    q = BC_HEADER;
                    for (int_t b = 0; b < index[0]; ++b) {
                        int_t gb = index[q], m = index[q+1], shift = ilsum[LBi( gb, grid )] - xsup[gb];
                        q += LB_DESCRIPTOR;
                        for (int_t i = 0; i < m; ++i) pos[shift + index[q++]] = SLU_EMPTY;
                    }
                }
            }
        }
        SUPERLU_FREE(pos);
    }
    SUPERLU_FREE(start); SUPERLU_FREE(ptr); SUPERLU_FREE(off);
    return nt;
}

float
slu_distribute_panels(superlu_dist_options_t *options, int_t n, SuperMatrix *A,
	     dScalePermstruct_t *ScalePermstruct,
	     Glu_freeable_t *Glu_freeable, dLUstruct_t *LUstruct,
	     gridinfo3d_t *grid3d, int defer_solve, slu_leaf_pipe *pipe)
/*
 * -- Distributed SuperLU routine (version 9.0) --
 * Lawrence Berkeley National Lab, Univ. of California Berkeley.
 * March 15, 2003
 *
 *
 * Purpose
 * =======
 *   Distribute the matrix onto the 2D process mesh on all girds based on superGridMap created by Piyush
 *
 * Arguments
 * =========
 *
 * options (input) superlu_dist_options_t*
 *        options->Fact Specifies whether or not the L and U structures will be re-used.
 *        = SamePattern_SameRowPerm: L and U structures are input, and
 *                                   unchanged on exit.
 *        = DOFACT or SamePattern: L and U structures are computed and output.
 *
 * n      (input) int
 *        Dimension of the matrix.
 *
 * A      (input) SuperMatrix*
 *	  The distributed input matrix A of dimension (A->nrow, A->ncol).
 *        A may be overwritten by diag(R)*A*diag(C)*Pc^T. The type of A can be:
 *        Stype = SLU_NR_loc; Dtype = SLU_D; Mtype = SLU_GE.
 *
 * ScalePermstruct (input) dScalePermstruct_t*
 *        The data structure to store the scaling and permutation vectors
 *        describing the transformations performed to the original matrix A.
 *
 * Glu_freeable (input) *Glu_freeable_t
 *        The global structure describing the graph of L and U.
 *
 * LUstruct (input) dLUstruct_t*
 *        Data structures for L and U factors.
 *
 * grid   (input) gridinfo_t*
 *        The 2D process mesh.
 *
 * Return value
 * ============
 *   > 0, working storage required (in bytes).
 *
 */
{
    gridinfo_t *grid = &(grid3d->grid2d);
    dtrf3Dpartition_t *trf3Dpart = LUstruct->trf3Dpart; /* Data structure containing 3D partition info */
    SupernodeToGridMap_t *superGridMap = trf3Dpart->superGridMap;
    Glu_persist_t *Glu_persist = LUstruct->Glu_persist;
    dLocalLU_t *Llu = LUstruct->Llu;
    int_t bnnz, fsupc, fsupc1, i, ii, irow, istart, j, ib, jb, jj, k, k1,
          len, len1, nsupc, masked;
	int_t lib;  /* local block row number */
	int_t nlb;  /* local block rows*/
    int_t ljb;  /* local block column number */
    int_t nrbl; /* number of L blocks in current block column */
    int_t nrbu; /* number of U blocks in current block column */
    int_t gb;   /* global block number; 0 < gb <= nsuper */
    int_t lb;   /* local block number; 0 < lb <= ceil(NSUPERS/Pr) */
	int_t ub,gik,iklrow,fnz;
	int iam, jbrow, kcol, krow, mycol, myrow, pc, pr;
    int_t mybufmax[NBUFFERS];
    NRformat_loc *Astore;
    double *a;
    int_t *asub, *xa;
    int_t *xa_begin, *xa_end;
    int_t *xsup = Glu_persist->xsup;    /* supernode and column mapping */
    int_t *supno = Glu_persist->supno;
    int_t *lsub, *xlsub, *usub, *usub1, *xusub;
    int_t nsupers;
    int_t next_lind;      /* next available position in index[*] */
    int_t next_lval;      /* next available position in nzval[*] */
    int_t *index;         /* indices consist of headers and row subscripts */
	int_t *index_srt;         /* indices consist of headers and row subscripts */
	int   *index1;        /* temporary pointer to array of int */
    double *lusup, *lusup_srt, *uval; /* nonzero values in L and U */

	double **Lnzval_bc_ptr;  /* size ceil(NSUPERS/Pc) */
	double *Lnzval_bc_dat;  /* size sum of sizes of Lnzval_bc_ptr[lk])                 */
    long int *Lnzval_bc_offset;  /* size ceil(NSUPERS/Pc)                 */

	int_t  **Lrowind_bc_ptr; /* size ceil(NSUPERS/Pc) */
	int_t *Lrowind_bc_dat;  /* size sum of sizes of Lrowind_bc_ptr[lk])                 */
    long int *Lrowind_bc_offset;  /* size ceil(NSUPERS/Pc)                 */

	int_t  **Lindval_loc_bc_ptr; /* size ceil(NSUPERS/Pc)                 */
	int_t *Lindval_loc_bc_dat;  /* size sum of sizes of Lindval_loc_bc_ptr[lk])                 */
    long int *Lindval_loc_bc_offset;  /* size ceil(NSUPERS/Pc)                 */

	int_t   *Unnz; /* size ceil(NSUPERS/Pc)                 */
	double **Unzval_br_ptr;  /* size ceil(NSUPERS/Pr) */
	double *Unzval_br_dat;  /* size sum of sizes of Unzval_br_ptr[lk])                 */
	long int *Unzval_br_offset;  /* size ceil(NSUPERS/Pr)    */
    long int Unzval_br_cnt=0;
	int_t  **Ufstnz_br_ptr;  /* size ceil(NSUPERS/Pr) */
    int_t   *Ufstnz_br_dat;  /* size sum of sizes of Ufstnz_br_ptr[lk])                 */
    long int *Ufstnz_br_offset;  /* size ceil(NSUPERS/Pr)    */
    long int Ufstnz_br_cnt=0;

	C_Tree  *LBtree_ptr;       /* size ceil(NSUPERS/Pc)                */
	C_Tree  *LRtree_ptr;		  /* size ceil(NSUPERS/Pr)                */
	C_Tree  *UBtree_ptr;       /* size ceil(NSUPERS/Pc)                */
	C_Tree  *URtree_ptr;		  /* size ceil(NSUPERS/Pr)                */
	int msgsize;

    /*-- Counts to be used in factorization. --*/
    int  *ToRecv, *ToSendD, **ToSendR;

    /*-- Counts to be used in lower triangular solve. --*/
    int  *fmod;          /* Modification count for L-solve.        */
    int  **fsendx_plist; /* Column process list to send down Xk.   */
    int  nfrecvx = 0;    /* Number of Xk I will receive.           */
    int  nfsendx = 0;    /* Number of Xk I will send               */
    int  kseen;

    /*-- Counts to be used in upper triangular solve. --*/
    int  *bmod;          /* Modification count for U-solve.        */
    int  **bsendx_plist; /* Column process list to send down Xk.   */
    int  nbrecvx = 0;    /* Number of Xk I will receive.           */
    int  nbsendx = 0;    /* Number of Xk I will send               */

    int_t  *ilsum;       /* starting position of each supernode in
		            the full array (local)                 */

    /*-- Auxiliary arrays; freed on return --*/
    int_t *rb_marker;  /* block hit marker; size ceil(NSUPERS/Pr)           */
    int_t *Urb_length; /* U block length; size ceil(NSUPERS/Pr)             */
    int_t *Urb_indptr; /* pointers to U index[]; size ceil(NSUPERS/Pr)      */
    int_t *Urb_fstnz;  /* # of fstnz in a block row; size ceil(NSUPERS/Pr)  */
    int_t *Ucbs;       /* number of column blocks in a block row            */
    int_t *Lrb_length; /* L block length; size ceil(NSUPERS/Pr)             */
    int_t *Lrb_number; /* global block number; size ceil(NSUPERS/Pr)        */
    int_t *Lrb_indptr; /* pointers to L index[]; size ceil(NSUPERS/Pr)      */
    int_t *Lrb_valptr; /* pointers to L nzval[]; size ceil(NSUPERS/Pr)      */
	int_t *ActiveFlag;
	int_t *ActiveFlagAll;
	int_t Iactive;
	int *ranks;
	int_t *idxs;
	int_t **nzrows;
	int rank_cnt,rank_cnt_ref,Root;
	double *dense, *dense_col; /* SPA */
    double zero = 0.0;
    int_t ldaspa;     /* LDA of SPA */
    int_t iword, dword;
    float mem_use = 0.0;
    float memTRS = 0.; /* memory allocated for storing the meta-data for triangular solve (positive number)*/

    int *mod_bit;
    int *frecv, *brecv;
    int_t *lloc;
    double **Linv_bc_ptr;  /* size ceil(NSUPERS/Pc) */
	double *Linv_bc_dat;  /* size sum of sizes of Linv_bc_ptr[lk])                 */
    long int *Linv_bc_offset;  /* size ceil(NSUPERS/Pc)                 */
    double **Uinv_bc_ptr;  /* size ceil(NSUPERS/Pc) */
	double *Uinv_bc_dat;  /* size sum of sizes of Uinv_bc_ptr[lk])                 */
    long int *Uinv_bc_offset;  /* size ceil(NSUPERS/Pc)     */
    int_t idx_indx,idx_lusup;
    int_t nbrow;
    int_t  ik, il, lk, rel, knsupc, idx_r;
    int_t  lptr1_tmp, idx_i, idx_v,m, uu;
    int_t nub;
    int tag;
#ifdef SLU_MI300A
    int fd_fast = (options->Fact != SamePattern_SameRowPerm) && slu_env("SLU_FASTDIST");
    int shared_u = 0;
    if (pipe && fd_fast) {
        shared_u = slu_env("SLU_SHARED_U");
    }
    int fd_flat_done = 0;
    int_t fd_nublk = 0;       /* number of (in-grid) U blocks on this process */
#endif


#if ( PRNTlevel>=1 )
    int_t nLblocks = 0, nUblocks = 0;
#endif
#if ( PROFlevel>=1 )
    double t, t_u, t_l;
    int_t u_blks;
#endif

    /* Initialization. */
    iam = grid->iam;
    myrow = MYROW( iam, grid );
    mycol = MYCOL( iam, grid );
    for (i = 0; i < NBUFFERS; ++i) mybufmax[i] = 0;
    nsupers  = supno[n-1] + 1;
    Astore   = (NRformat_loc *) A->Store;

//#if ( PRNTlevel>=1 )
    iword = sizeof(int_t);
    dword = sizeof(double);
//#endif

#if ( DEBUGlevel>=1 )
    CHECK_MALLOC(iam, "Enter pddistribute3d()");
#endif
#if ( PROFlevel>=1 )
    t = SuperLU_timer_();
#endif

    dReDistribute_A(A, ScalePermstruct, Glu_freeable, xsup, supno,
		      grid, &xa, &asub, &a);

#if ( PROFlevel>=1 )
    t = SuperLU_timer_() - t;
    if ( !iam ) printf("--------\n"
		       ".. Phase 1 - ReDistribute_A time: %.2f\t\n", t);
#endif

    if ( options->Fact == SamePattern_SameRowPerm && slu_reuse_fast() ) {

	/* The new values go into the existing L and U, in parallel. */
	int nt = slu_refill_values(nsupers, xsup, supno, Llu->ldalsum, Llu->ilsum, xa, asub, a, Llu, grid);
	mem_use += nt * (2.0 * CEILING( nsupers, grid->nprow ) + Llu->ldalsum) * iword;

    } else if ( options->Fact == SamePattern_SameRowPerm ) {

#if ( PROFlevel>=1 )
	t_l = t_u = 0; u_blks = 0;
#endif
	/* We can propagate the new values of A into the existing
	   L and U data structures.            */
	ilsum = Llu->ilsum;
	ldaspa = Llu->ldalsum;
	if ( !(dense = doubleCalloc_dist(ldaspa * sp_ienv_dist(3,options))) )
	    ABORT("Calloc fails for SPA dense[].");
	nrbu = CEILING( nsupers, grid->nprow ); /* No. of local block rows */
	if ( !(Urb_length = intCalloc_dist(nrbu)) )
	    ABORT("Calloc fails for Urb_length[].");
	if ( !(Urb_indptr = intMalloc_dist(nrbu)) )
	    ABORT("Malloc fails for Urb_indptr[].");
	Lrowind_bc_ptr = Llu->Lrowind_bc_ptr;
	Lindval_loc_bc_ptr = Llu->Lindval_loc_bc_ptr;
	Lnzval_bc_ptr = Llu->Lnzval_bc_ptr;
	Ufstnz_br_ptr = Llu->Ufstnz_br_ptr;
	Unzval_br_ptr = Llu->Unzval_br_ptr;
	Unnz = Llu->Unnz;

	mem_use += 2.0*nrbu*iword + ldaspa*sp_ienv_dist(3,options)*dword;

#if ( PROFlevel>=1 )
	t = SuperLU_timer_();
#endif

	/* Initialize Uval to zero. */
	for (lb = 0; lb < nrbu; ++lb) {
	    Urb_indptr[lb] = BR_HEADER; /* Skip header in U index[]. */
	    index = Ufstnz_br_ptr[lb];
	    if ( index ) {
		uval = Unzval_br_ptr[lb];
		len = index[1];
		for (i = 0; i < len; ++i) uval[i] = zero;
	    } /* if index != NULL */
	} /* for lb ... */

	for (jb = 0; jb < nsupers; ++jb) { /* Loop through each block column */
	    pc = PCOL( jb, grid );
	    if ( mycol == pc ) { /* Block column jb in my process column */
		fsupc = FstBlockC( jb );
		nsupc = SuperSize( jb );
		ljb = LBj( jb, grid ); /* Local block number */

 		/* Scatter A into SPA (for L), or into U directly. */
		for (j = fsupc, dense_col = dense; j < FstBlockC(jb+1); ++j) {
		    for (i = xa[j]; i < xa[j+1]; ++i) {
			irow = asub[i];
			gb = BlockNum( irow );
			if ( myrow == PROW( gb, grid ) ) {
			    lb = LBi( gb, grid );
 			    if ( gb < jb ) { /* in U */
					index = Ufstnz_br_ptr[lb];
					uval = Unzval_br_ptr[lb];
					if(index){
						while (  (k = index[Urb_indptr[lb]]) < jb ) {
							/* Skip nonzero values in this block */
							Urb_length[lb] += index[Urb_indptr[lb]+1];
							/* Move pointer to the next block */
							Urb_indptr[lb] += UB_DESCRIPTOR
							+ SuperSize( k );
						}
						/*assert(k == jb);*/
						/* start fstnz */
						istart = Urb_indptr[lb] + UB_DESCRIPTOR;
						len = Urb_length[lb];
						fsupc1 = FstBlockC( gb+1 );
						k = j - fsupc;
						/* Sum the lengths of the leading columns */
						for (jj = 0; jj < k; ++jj)
							len += fsupc1 - index[istart++];
						/*assert(irow>=index[istart]);*/
						uval[len + irow - index[istart]] = a[i];
					}
			    } else if ( Lrowind_bc_ptr[ljb] ) {
					/* in L; put in SPA first. A block column has no L
					   storage on a grid if superGridMap[jb] == NOT_IN_GRID:
					   nothing would gather and clear its SPA entries. */
					irow = ilsum[lb] + irow - FstBlockC( gb );
					dense_col[irow] = a[i];
  			    }
  			}
		    } /* for i ... */
  		    dense_col += ldaspa;
		} /* for j ... */

#if ( PROFlevel>=1 )
		t_u += SuperLU_timer_() - t;
		t = SuperLU_timer_();
#endif

		/* Gather the values of A from SPA into Lnzval[]. */
		index = Lrowind_bc_ptr[ljb];
		if ( index ) {
		    nrbl = index[0];   /* Number of row blocks. */
		    len = index[1];    /* LDA of lusup[]. */
		    lusup = Lnzval_bc_ptr[ljb];
		    next_lind = BC_HEADER;
		    next_lval = 0;
		    for (jj = 0; jj < nrbl; ++jj) {
			gb = index[next_lind++];
			len1 = index[next_lind++]; /* Rows in the block. */
			lb = LBi( gb, grid );
			for (bnnz = 0; bnnz < len1; ++bnnz) {
			    irow = index[next_lind++]; /* Global index. */
			    irow = ilsum[lb] + irow - FstBlockC( gb );
			    k = next_lval++;
			    for (j = 0, dense_col = dense; j < nsupc; ++j) {
				lusup[k] = dense_col[irow];
				dense_col[irow] = zero;
				k += len;
				dense_col += ldaspa;
			    }
			} /* for bnnz ... */
		    } /* for jj ... */
		} /* if index ... */
#if ( PROFlevel>=1 )
		t_l += SuperLU_timer_() - t;
#endif
	    } /* if mycol == pc */
	} /* for jb ... */

	SUPERLU_FREE(dense);
	SUPERLU_FREE(Urb_length);
	SUPERLU_FREE(Urb_indptr);
	mem_use -= 2.0*nrbu*iword + ldaspa*sp_ienv_dist(3,options)*dword;

#if ( PROFlevel>=1 )
	if ( !iam ) printf(".. 2nd distribute time: L %.2f\tU %.2f\tu_blks %d\tnrbu %d\n",
			   t_l, t_u, u_blks, nrbu);
#endif

    } else { /* fact is not SamePattern_SameRowPerm */
        /* ------------------------------------------------------------
	   FIRST TIME CREATING THE L AND U DATA STRUCTURES.
	   ------------------------------------------------------------*/

#if ( PROFlevel>=1 )
	t_l = t_u = 0; u_blks = 0;
#endif
	/* We first need to set up the L and U data structures and then
	 * propagate the values of A into them.
	 */
	lsub = Glu_freeable->lsub;    /* compressed L subscripts */
	xlsub = Glu_freeable->xlsub;
	usub = Glu_freeable->usub;    /* compressed U subscripts */
	xusub = Glu_freeable->xusub;

	if ( !(ToRecv = (int *) SUPERLU_MALLOC(nsupers * sizeof(int))) )
	    ABORT("Malloc fails for ToRecv[].");
	for (i = 0; i < nsupers; ++i) ToRecv[i] = 0;

	k = CEILING( nsupers, grid->npcol );/* Number of local column blocks */
	if ( !(ToSendR = (int **) SUPERLU_MALLOC(k*sizeof(int*))) )
	    ABORT("Malloc fails for ToSendR[].");
	j = k * grid->npcol;
	if ( !(index1 = SUPERLU_MALLOC(j * sizeof(int))) )
	    ABORT("Malloc fails for index[].");

	mem_use += (float) k*sizeof(int_t*) + (j + nsupers)*iword;

	for (i = 0; i < j; ++i) index1[i] = SLU_EMPTY;
	for (i = 0,j = 0; i < k; ++i, j += grid->npcol) ToSendR[i] = &index1[j];
	k = CEILING( nsupers, grid->nprow ); /* Number of local block rows */

	/* Pointers to the beginning of each block row of U. */
	if ( !(Unzval_br_ptr =
              (double**)SUPERLU_MALLOC(k * sizeof(double*))) )
	    ABORT("Malloc fails for Unzval_br_ptr[].");
	if ( !(Ufstnz_br_ptr = (int_t**)SUPERLU_MALLOC(k * sizeof(int_t*))) )
	    ABORT("Malloc fails for Ufstnz_br_ptr[].");


	if ( !(ToSendD = SUPERLU_MALLOC(k * sizeof(int))) )
	    ABORT("Malloc fails for ToSendD[].");
	for (i = 0; i < k; ++i) ToSendD[i] = NO;
	if ( !(ilsum = intMalloc_dist(k+1)) )
	    ABORT("Malloc fails for ilsum[].");

	/* Auxiliary arrays used to set up U block data structures.
	   They are freed on return. */
	if ( !(rb_marker = intCalloc_dist(k)) )
	    ABORT("Calloc fails for rb_marker[].");
	if ( !(Urb_length = intCalloc_dist(k)) )
	    ABORT("Calloc fails for Urb_length[].");
	if ( !(Urb_indptr = intMalloc_dist(k)) )
	    ABORT("Malloc fails for Urb_indptr[].");
	if ( !(Urb_fstnz = intCalloc_dist(k)) )
	    ABORT("Calloc fails for Urb_fstnz[].");
	if ( !(Ucbs = intCalloc_dist(k)) )
	    ABORT("Calloc fails for Ucbs[].");

	mem_use += 2.0*k*sizeof(int_t*) + (7*k+1)*iword;

	/* Compute ldaspa and ilsum[]. */
	ldaspa = 0;
	ilsum[0] = 0;
	for (gb = 0; gb < nsupers; ++gb) {
	    if ( myrow == PROW( gb, grid ) ) {
		i = SuperSize( gb );
		ldaspa += i;
		lb = LBi( gb, grid );
		ilsum[lb + 1] = ilsum[lb] + i;
	    }
	}

#if ( PROFlevel>=1 )
	t = SuperLU_timer_();
#endif
	/* ------------------------------------------------------------
	   COUNT NUMBER OF ROW BLOCKS AND THE LENGTH OF EACH BLOCK IN U.
	   THIS ACCOUNTS FOR ONE-PASS PROCESSING OF G(U).
	   ------------------------------------------------------------*/

#ifdef SLU_MI300A
        /* Until the U allocation loop, Urb_indptr is scratch. Count the
           segments separately so a late fallback keeps the exact lengths. */
        slu_u_plan ranges = {0};
        if (shared_u && ldaspa < INT_MAX && slu_env("SLU_PAR_U")) {
            slu_u_count(&ranges, nsupers, xsup, supno, xusub, usub, superGridMap,
                        Urb_length, Urb_indptr, Urb_fstnz, Ucbs, ToSendD, ToRecv, ToSendR, grid);
#if (PRNTlevel>=1)
            if (ranges.rows)
                for (lb = 0; lb < k; ++lb) nUblocks += Ucbs[lb];
#endif
        }
        if (shared_u && !ranges.rows) memset(Urb_indptr, 0, k*sizeof(int_t));
        if (!ranges.rows)
#endif
	/* Loop through each supernode column. */
	for (jb = 0; jb < nsupers; ++jb) {
	    pc = PCOL( jb, grid );
	    fsupc = FstBlockC( jb );
	    nsupc = SuperSize( jb );
	    /* Loop through each column in the block. */
	    for (j = fsupc; j < fsupc + nsupc; ++j) {
		/* usub[*] contains only "first nonzero" in each segment. */
		for (i = xusub[j]; i < xusub[j+1]; ++i) {
		    irow = usub[i]; /* First nonzero of the segment. */
		    gb = BlockNum( irow );
#ifdef SLU_MI300A
		    if ( gb >= jb ) fd_fast = 0; /* fast path assumes U blocks lie strictly above the diagonal */
#endif
		    kcol = PCOL( gb, grid );
		    ljb = LBj( gb, grid );
		    if ( mycol == kcol && mycol != pc ) ToSendR[ljb][pc] = YES;
		    pr = PROW( gb, grid );
		    lb = LBi( gb, grid );
		    if ( mycol == pc ) {
			if  ( myrow == pr ) {
			    ToSendD[lb] = YES;
			    /* Count nonzeros in entire block row. */
                            Urb_length[lb] += FstBlockC( gb+1 ) - irow;
#ifdef SLU_MI300A
                            if (shared_u) ++Urb_indptr[lb];
#endif
			    if (rb_marker[lb] <= jb) {/* First see the block */
				rb_marker[lb] = jb + 1;
				Urb_fstnz[lb] += nsupc;
				++Ucbs[lb]; /* Number of column blocks
					       in block row lb. */
#if ( PRNTlevel>=1 )
				++nUblocks;
#endif
			    }
			    ToRecv[gb] = 1;
			} else ToRecv[gb] = 2; /* Do I need 0, 1, 2 ? */
		    }
		} /* for i ... */
	    } /* for j ... */
	} /* for jb ... */

#ifdef SLU_MI300A
        const int request_leaves = pipe && grid->nprow * grid->npcol > 1 && slu_env("SLU_DIST_LEAVES") == 1;
        if (!fd_fast || ldaspa >= INT_MAX) shared_u = 0;
        // A block row is stored only on its owner process row. The final
        // CEILING slot may be padding, so iterate actual global row IDs.
        if (shared_u) {
            for (ib = myrow; ib < nsupers; ib += grid->nprow)
                if (Urb_indptr[LBi(ib, grid)] > INT_MAX / SuperSize(ib)) { shared_u = 0; break; }
        }
        if (!shared_u && ranges.rows) {
            free(ranges.rows);
            ranges.rows = NULL;  // retain unpadded counts if packed length overflowed
        }
        if (request_leaves) {
            // No rank can enter the batched exchange alone if another
            // rank fell back to ordinary distribution or skyline storage.
            int all_shared = 0;
            MPI_Allreduce(&shared_u, &all_shared, 1, MPI_INT, MPI_MIN, grid->comm);
            pipe->dist_leaves = all_shared;
        }
        if (shared_u) {
            for (ib = myrow; ib < nsupers; ib += grid->nprow) {
                lb = LBi(ib, grid);
                Urb_length[lb] = Urb_indptr[lb] * SuperSize(ib);
            }
            pipe->shared_u = 1;
        }
#endif
	/* Set up the initial pointers for each block row in U. */
	int idle_heap = 0;
	nrbu = CEILING( nsupers, grid->nprow );/* Number of local block rows */
#if defined(__GLIBC__)
	if ( slu_idle_on("SLU_IDLE_UHEAP") ) {
	    /* malloc() writes a header next to every block, so the loop below makes one thread
	       zero almost every page of U. Take the memory once, touch it with all threads and
	       give it back to the heap, which must not be trimmed until the loop has used it. */
	    size_t need = 0, page = (size_t) 1 << 12;
	    for (lb = 0; lb < nrbu; ++lb)
		if ( Urb_length[lb] )
		    need += Urb_length[lb]*dword + (Urb_fstnz[lb] + BR_HEADER + Ucbs[lb]*UB_DESCRIPTOR + 1)*iword + 64;
	    char *heap = need ? malloc(need) : NULL;
	    if ( heap && (((size_t *) heap)[-1] & 2) ) { /* mmap()ed: free() returns it to the system, nothing to gain */
		free(heap);
		heap = NULL;
	    }
	    if ( heap ) {
		mallopt(M_TRIM_THRESHOLD, -1);
#pragma omp parallel for schedule(static)
		for (size_t p = 0; p < need; p += page) heap[p] = 0;
		free(heap);
	    }
	    idle_heap = heap != NULL;
	}
#endif
	for (lb = 0; lb < nrbu; ++lb) {
		ib = myrow+lb*grid->nprow;  /* not sure */
	    len = Urb_length[lb];
	    rb_marker[lb] = 0; /* Reset block marker. */
	    if ( len ) {
			/* Add room for descriptors */
			len1 = Urb_fstnz[lb] + BR_HEADER + Ucbs[lb] * UB_DESCRIPTOR;
			mybufmax[2] = SUPERLU_MAX( mybufmax[2], len1 );
			mybufmax[3] = SUPERLU_MAX( mybufmax[3], len );

			if(superGridMap[ib]!= NOT_IN_GRID){ // YL: added supernode mask here
				if ( !(index = intMalloc_dist(len1+1)) )
					ABORT("Malloc fails for Uindex[].");
				Ufstnz_br_ptr[lb] = index;
				if ( !(Unzval_br_ptr[lb] = doubleMalloc_dist(len)) )
					ABORT("Malloc fails for Unzval_br_ptr[*][].");

				mem_use += len*dword + (len1+1)*iword;

				index[0] = Ucbs[lb]; /* Number of column blocks */
				index[1] = len;      /* Total length of nzval[] */
				index[2] = len1;     /* Total length of index[] */
				index[len1] = -1;    /* End marker */
#ifdef SLU_MI300A
				fd_nublk += Ucbs[lb];
#endif
			}else{
				Ufstnz_br_ptr[lb] = NULL;
				Unzval_br_ptr[lb] = NULL;
			}
	    } else {
		Ufstnz_br_ptr[lb] = NULL;
		Unzval_br_ptr[lb] = NULL;
	    }
	    Urb_length[lb] = 0; /* Reset block length. */
	    Urb_indptr[lb] = BR_HEADER; /* Skip header in U index[]. */
 	    Urb_fstnz[lb] = BR_HEADER;
	} /* for lb ... */

	SUPERLU_FREE(Ucbs);
#if defined(__GLIBC__)
	if ( idle_heap ) { /* back to the user's threshold (mallopt() takes an int), or to the default of glibc */
	    const char *e = getenv("GLIBC_TUNABLES");
	    e = e ? strstr(e, "glibc.malloc.trim_threshold=") : NULL;
	    unsigned long long trim = e ? strtoull(strchr(e, '=') + 1, NULL, 0) : 128 * 1024;
	    mallopt(M_TRIM_THRESHOLD, trim < INT_MAX ? (int) trim : INT_MAX);
	}
#endif

#if ( PROFlevel>=1 )
	t = SuperLU_timer_() - t;
	if ( !iam) printf(".. Phase 2 - setup U strut time: %.2f\t\n", t);
#endif
#ifdef SLU_MI300A
	if ( ldaspa >= INT_MAX ) fd_fast = 0; /* the fast path keeps 32-bit row maps */
#endif

        mem_use -= 2.0*k * iword;

	/* Auxiliary arrays used to set up L block data structures.
	   They are freed on return.
	   k is the number of local row blocks.   */
	if ( !(Lrb_length = intCalloc_dist(k)) )
	    ABORT("Calloc fails for Lrb_length[].");
	if ( !(Lrb_number = intMalloc_dist(k)) )
	    ABORT("Malloc fails for Lrb_number[].");
	if ( !(Lrb_indptr = intMalloc_dist(k)) )
	    ABORT("Malloc fails for Lrb_indptr[].");
	if ( !(Lrb_valptr = intMalloc_dist(k)) )
	    ABORT("Malloc fails for Lrb_valptr[].");
#ifdef SLU_MI300A
	if ( fd_fast ) dense = NULL; else /* the fast path needs no SPA */
#endif
	if ( !(dense = doubleCalloc_dist(ldaspa * sp_ienv_dist(3,options))) )
	    ABORT("Calloc fails for SPA dense[].");

	/* These counts will be used for triangular solves. */
	if ( !(fmod = int32Calloc_dist(k)) )
	    ABORT("Calloc fails for fmod[].");
	if ( !(bmod = int32Calloc_dist(k)) )
	    ABORT("Calloc fails for bmod[].");

	/* ------------------------------------------------ */
	mem_use += 6.0*k*iword + ldaspa*sp_ienv_dist(3,options)*dword;

	k = CEILING( nsupers, grid->npcol );/* Number of local block columns */

	/* Pointers to the beginning of each block column of L. */
	if ( !(Lnzval_bc_ptr =
              (double**)SUPERLU_MALLOC(k * sizeof(double*))) )
	    ABORT("Malloc fails for Lnzval_bc_ptr[].");
	Lnzval_bc_ptr[k-1] = NULL;
	if ( !(Lrowind_bc_ptr = (int_t**)SUPERLU_MALLOC(k * sizeof(int_t*))) )
	    ABORT("Malloc fails for Lrowind_bc_ptr[].");
	Lrowind_bc_ptr[k-1] = NULL;

	if ( !(Lindval_loc_bc_ptr =
				(int_t**)SUPERLU_MALLOC(k * sizeof(int_t*))) )
		ABORT("Malloc fails for Lindval_loc_bc_ptr[].");
	Lindval_loc_bc_ptr[k-1] = NULL;

	if ( !(Linv_bc_ptr =
				(double**)SUPERLU_MALLOC(k * sizeof(double*))) ) {
		fprintf(stderr, "Malloc fails for Linv_bc_ptr[].");
	}
	if ( !(Uinv_bc_ptr =
				(double**)SUPERLU_MALLOC(k * sizeof(double*))) ) {
		fprintf(stderr, "Malloc fails for Uinv_bc_ptr[].");
	}
	Linv_bc_ptr[k-1] = NULL;
	Uinv_bc_ptr[k-1] = NULL;

	if ( !(Unnz =
			(int_t*)SUPERLU_MALLOC(k * sizeof(int_t))) )
	ABORT("Malloc fails for Unnz[].");


	/* These lists of processes will be used for triangular solves. */
	if ( !(fsendx_plist = (int **) SUPERLU_MALLOC(k*sizeof(int*))) )
	    ABORT("Malloc fails for fsendx_plist[].");
	len = k * grid->nprow;
	if ( !(index1 = int32Malloc_dist(len)) )
	    ABORT("Malloc fails for fsendx_plist[0]");
	for (i = 0; i < len; ++i) index1[i] = SLU_EMPTY;
	for (i = 0, j = 0; i < k; ++i, j += grid->nprow)
	    fsendx_plist[i] = &index1[j];
	if ( !(bsendx_plist = (int **) SUPERLU_MALLOC(k*sizeof(int*))) )
	    ABORT("Malloc fails for bsendx_plist[].");
	if ( !(index1 = int32Malloc_dist(len)) )
	    ABORT("Malloc fails for bsendx_plist[0]");
	for (i = 0; i < len; ++i) index1[i] = SLU_EMPTY;
	for (i = 0, j = 0; i < k; ++i, j += grid->nprow)
	    bsendx_plist[i] = &index1[j];
	/* -------------------------------------------------------------- */
	mem_use += 4.0*k*sizeof(int_t*) + 2.0*len*iword;
	memTRS += k*sizeof(int_t*) + 2.0*k*sizeof(double*) + k*iword;  //acount for Lindval_loc_bc_ptr, Unnz, Linv_bc_ptr,Uinv_bc_ptr

	/*------------------------------------------------------------
	  PROPAGATE ROW SUBSCRIPTS AND VALUES OF A INTO L AND U BLOCKS.
	  THIS ACCOUNTS FOR ONE-PASS PROCESSING OF A, L AND U.
	  ------------------------------------------------------------*/
	long int Linv_bc_cnt=0;
	long int Uinv_bc_cnt=0;
	long int Lrowind_bc_cnt=0;
	long int Lnzval_bc_cnt=0;
	long int Lindval_loc_bc_cnt=0;
#ifdef SLU_MI300A
	if ( fd_fast ) {
	    /* ------------------------------------------------------------
	       Fast path. Produces the same L/U index and value arrays as
	       the loop below, and the L arrays already flattened (as
	       pdflatten_LDATA would leave them).
	       ------------------------------------------------------------*/
	    int_t nlbc = CEILING( nsupers, grid->npcol ); /* local block columns */
	    int_t nlbr = CEILING( nsupers, grid->nprow ); /* local block rows */
	    int_t *fd_ublk, *fd_ublkp, fd_q = 0;
	    int_t *fd_nrbl, *fd_len, fd_maxnrbl = 1;
	    int fd_nfs = 0, fd_nfr = 0;
	    double fd_mem = 0.0, fd_memtrs = 0.0;

	    for (lk = 0; lk < nlbc; ++lk) {
		Lrowind_bc_ptr[lk] = NULL;
		Lnzval_bc_ptr[lk] = NULL;
		Lindval_loc_bc_ptr[lk] = NULL;
		Linv_bc_ptr[lk] = NULL;
		Uinv_bc_ptr[lk] = NULL;
	    }

            if (ranges.rows) {
                slu_u_assemble(&ranges, nsupers, xsup, supno, xusub, usub, xa, asub, a,
                               Ufstnz_br_ptr, Unzval_br_ptr, bmod, grid,
                               bsendx_plist, &nbsendx, &nbrecvx);
            } else {
	    /* --- U, pass 1 (sequential, metadata only): same index[] as the
	       default loop; record where each U block starts in Unzval. --- */
	    if ( !(fd_ublk = intMalloc_dist(fd_nublk + 1)) )
		ABORT("Malloc fails for fd_ublk[].");
	    if ( !(fd_ublkp = intMalloc_dist(nlbc + 1)) )
		ABORT("Malloc fails for fd_ublkp[].");
	    for (jb = 0; jb < nsupers; ++jb) {
		pc = PCOL( jb, grid );
		if ( mycol != pc ) continue;
		fsupc = FstBlockC( jb );
		nsupc = SuperSize( jb );
		ljb = LBj( jb, grid );
		jbrow = PROW( jb, grid );
		fd_ublkp[ljb] = fd_q;
		kseen = 0;
		for (j = fsupc; j < FstBlockC( jb+1 ); ++j) {
		    for (i = xusub[j]; i < xusub[j+1]; ++i) {
			irow = usub[i];
			gb = BlockNum( irow );
			pr = PROW( gb, grid );
			if ( pr != jbrow && myrow == jbrow &&
			     bsendx_plist[ljb][pr] == SLU_EMPTY ) {
			    bsendx_plist[ljb][pr] = YES;
			    ++nbsendx;
			}
			if ( myrow != pr ) continue;
			lb = LBi( gb, grid );
			if ( superGridMap[gb] != NOT_IN_GRID ) {
			    index = Ufstnz_br_ptr[lb];
			    fsupc1 = FstBlockC( gb+1 );
			    if ( rb_marker[lb] <= jb ) { /* first time see the block */
				rb_marker[lb] = jb + 1;
				Urb_indptr[lb] = Urb_fstnz[lb];
				index[Urb_indptr[lb]] = jb; /* Descriptor */
				Urb_indptr[lb] += UB_DESCRIPTOR;
				Urb_fstnz[lb] = Urb_indptr[lb] + nsupc;
				len = Urb_indptr[lb];
				index[len-1] = 0;
				for (k = 0; k < nsupc; ++k) index[len+k] = fsupc1;
				if ( gb != jb ) ++bmod[lb];
				if ( kseen == 0 && myrow != jbrow ) {
				    ++nbrecvx;
				    kseen = 1;
				}
				if ( fd_q >= fd_nublk ) ABORT("Fast distribution: U block count mismatch");
				fd_ublk[fd_q++] = Urb_length[lb]; /* block start in Unzval */
			    } else {
				len = Urb_indptr[lb];
			    }
			    // A full segment is a valid skyline column and a packed
			    // column at once. Missing columns still have zero length.
			    if (shared_u) irow = FstBlockC(gb);
			    index[len + j - fsupc] = irow;
			    k = fsupc1 - irow;
			    index[len-1] += k;
			    Urb_length[lb] += k;
			} else {
			    if ( rb_marker[lb] <= jb ) {
				rb_marker[lb] = jb + 1;
				Urb_indptr[lb] = Urb_fstnz[lb] + UB_DESCRIPTOR;
				Urb_fstnz[lb] = Urb_indptr[lb] + nsupc;
				if ( gb != jb ) ++bmod[lb];
				if ( kseen == 0 && myrow != jbrow ) {
				    ++nbrecvx;
				    kseen = 1;
				}
			    }
			}
		    } /* for i */
		} /* for j */
	    } /* for jb */

	    /* --- U, pass 2 (parallel over block columns): values. Segments are
	       zeroed, then the entries of A are put in place. --- */
#pragma omp parallel
	    {
		int_t *segJ = (int_t *) malloc(4 * (size_t) nlbr * sizeof(int_t));
		int_t *cur, *base, *segF, t_, l_;
		if ( !segJ ) ABORT("Fast distribution: malloc fails for segJ");
		cur = segJ + nlbr; base = cur + nlbr; segF = base + nlbr;
		for (l_ = 0; l_ < nlbr; ++l_) segJ[l_] = -1;
#pragma omp for schedule(dynamic, 4)
		for (t_ = 0; t_ < nsupers; ++t_) {
		    int_t jb_ = nsupers - 1 - t_; /* big supernodes first */
		    int_t fs_, ls_, q_, j_, i_;
		    if ( PCOL( jb_, grid ) != mycol ) continue;
		    fs_ = FstBlockC( jb_ );
		    ls_ = FstBlockC( jb_+1 );
		    q_ = fd_ublkp[LBj( jb_, grid )];
		    for (j_ = fs_; j_ < ls_; ++j_) {
			for (i_ = xusub[j_]; i_ < xusub[j_+1]; ++i_) {
			    int_t r_ = usub[i_], g_ = BlockNum( r_ ), s_, kk_, ii_;
			    double *uv_;
			    if ( PROW( g_, grid ) != myrow || superGridMap[g_] == NOT_IN_GRID )
				continue;
			    l_ = LBi( g_, grid );
			    if ( segJ[l_] < fs_ || segJ[l_] >= ls_ ) /* first time in this jb */
				cur[l_] = fd_ublk[q_++];
			    segJ[l_] = j_;
			    s_ = cur[l_];
                            int_t origin_ = shared_u ? FstBlockC(g_) : r_;
                            kk_ = FstBlockC( g_+1 ) - origin_;
			    uv_ = Unzval_br_ptr[l_];
			    for (ii_ = 0; ii_ < kk_; ++ii_) uv_[s_ + ii_] = 0.0;
			    cur[l_] = s_ + kk_;
			    base[l_] = s_ - origin_;
			    segF[l_] = r_;
			}
			for (i_ = xa[j_]; i_ < xa[j_+1]; ++i_) {
			    int_t r_ = asub[i_], g_ = BlockNum( r_ );
			    if ( g_ >= jb_ || PROW( g_, grid ) != myrow ) continue;
			    l_ = LBi( g_, grid );
			    if ( segJ[l_] == j_ && r_ >= segF[l_] )
				Unzval_br_ptr[l_][base[l_] + r_] = a[i_];
			}
		    } /* for j_ */
		} /* omp for */
		free(segJ);
	    } /* omp parallel */
	    SUPERLU_FREE(fd_ublk);
	    SUPERLU_FREE(fd_ublkp);
            }

	    /* --- L, pass 1 (parallel): number of blocks and rows per block
	       column, plus the forward-solve counts. --- */
	    if ( !(fd_nrbl = intCalloc_dist(2 * nlbc)) )
		ABORT("Calloc fails for fd_nrbl[].");
	    fd_len = fd_nrbl + nlbc;
#pragma omp parallel reduction(+:fd_nfs,fd_nfr)
	    {
		int_t *mark = (int_t *) calloc((size_t) nlbr, sizeof(int_t));
		int_t t_;
		if ( !mark ) ABORT("Fast distribution: calloc fails for mark");
#pragma omp for schedule(dynamic, 16)
		for (t_ = 0; t_ < nsupers; ++t_) {
		    int_t jb_ = nsupers - 1 - t_, ljb_, fs_, i_, nrbl_ = 0, len_ = 0;
		    int jbrow_, kseen_ = 0;
		    if ( PCOL( jb_, grid ) != mycol ) continue;
		    ljb_ = LBj( jb_, grid );
		    fs_ = FstBlockC( jb_ );
		    jbrow_ = PROW( jb_, grid );
		    for (i_ = xlsub[fs_]; i_ < xlsub[fs_+1]; ++i_) {
			int_t r_ = lsub[i_], g_ = BlockNum( r_ ), l_;
			int p_ = PROW( g_, grid );
			if ( p_ != jbrow_ && myrow == jbrow_ &&
			     fsendx_plist[ljb_][p_] == SLU_EMPTY ) {
			    fsendx_plist[ljb_][p_] = YES;
			    ++fd_nfs;
			}
			if ( myrow != p_ ) continue;
			l_ = LBi( g_, grid );
			if ( mark[l_] != jb_ + 1 ) { /* first time see this block */
			    mark[l_] = jb_ + 1;
			    ++nrbl_;
			    if ( g_ != jb_ ) {
#pragma omp atomic
				++fmod[l_];
			    }
			    if ( kseen_ == 0 && myrow != jbrow_ ) {
				++fd_nfr;
				kseen_ = 1;
			    }
			}
			++len_;
		    }
		    fd_nrbl[ljb_] = nrbl_;
		    fd_len[ljb_] = len_;
		} /* omp for */
		free(mark);
	    } /* omp parallel */
	    nfsendx += fd_nfs;
	    nfrecvx += fd_nfr;

	    /* --- L, layout (sequential): offsets in the flattened arrays, in
	       the same order as pdflatten_LDATA. --- */
	    if ( !(Lnzval_bc_offset = (long int *) SUPERLU_MALLOC(nlbc * sizeof(long int))) )
		ABORT("Malloc fails for Lnzval_bc_offset[].");
	    if ( !(Lrowind_bc_offset = (long int *) SUPERLU_MALLOC(nlbc * sizeof(long int))) )
		ABORT("Malloc fails for Lrowind_bc_offset[].");
	    if ( !(Lindval_loc_bc_offset = (long int *) SUPERLU_MALLOC(nlbc * sizeof(long int))) )
		ABORT("Malloc fails for Lindval_loc_bc_offset[].");
	    if ( !(Linv_bc_offset = (long int *) SUPERLU_MALLOC(nlbc * sizeof(long int))) )
		ABORT("Malloc fails for Linv_bc_offset[].");
	    if ( !(Uinv_bc_offset = (long int *) SUPERLU_MALLOC(nlbc * sizeof(long int))) )
		ABORT("Malloc fails for Uinv_bc_offset[].");
	    Linv_bc_cnt = Uinv_bc_cnt = Lrowind_bc_cnt = Lnzval_bc_cnt = Lindval_loc_bc_cnt = 0;
	    for (lk = 0; lk < nlbc; ++lk) {
		Lnzval_bc_offset[lk] = Lrowind_bc_offset[lk] = Lindval_loc_bc_offset[lk] = -1;
		Linv_bc_offset[lk] = Uinv_bc_offset[lk] = -1;
		jb = mycol + lk * grid->npcol;
		if ( jb >= nsupers ) continue;
		nrbl = fd_nrbl[lk];
		if ( nrbl == 0 ) continue;
		len = fd_len[lk];
		nsupc = SuperSize( jb );
		len1 = len + BC_HEADER + nrbl * LB_DESCRIPTOR;
		mybufmax[0] = SUPERLU_MAX( mybufmax[0], len1 );
		mybufmax[1] = SUPERLU_MAX( mybufmax[1], len*nsupc );
		mybufmax[4] = SUPERLU_MAX( mybufmax[4], len );
#if ( PRNTlevel>=1 )
		nLblocks += nrbl;
#endif
		if ( superGridMap[jb] == NOT_IN_GRID ) continue;
		fd_maxnrbl = SUPERLU_MAX( fd_maxnrbl, nrbl );
		Lrowind_bc_offset[lk] = Lrowind_bc_cnt;         Lrowind_bc_cnt += len1;
		Lnzval_bc_offset[lk] = Lnzval_bc_cnt;           Lnzval_bc_cnt += len * nsupc;
		Lindval_loc_bc_offset[lk] = Lindval_loc_bc_cnt; Lindval_loc_bc_cnt += nrbl * 3;
		if ( myrow == PROW( jb, grid ) ) {
		    Linv_bc_offset[lk] = Linv_bc_cnt; Linv_bc_cnt += nsupc * nsupc;
		    Uinv_bc_offset[lk] = Uinv_bc_cnt; Uinv_bc_cnt += nsupc * nsupc;
		}
		fd_mem += (double) len*nsupc*dword + (double) len1*iword;
		fd_memtrs += nrbl*3.0*iword + 2.0*nsupc*nsupc*dword;
	    }
	    mem_use += fd_mem;
	    memTRS += fd_memtrs;
	    /* same sizes (+1 safe guard) as pdflatten_LDATA */
	    if ( !(Linv_bc_dat = (double *) SUPERLU_MALLOC((Linv_bc_cnt + 1) * sizeof(double))) )
		ABORT("Malloc fails for Linv_bc_dat[].");
	    if ( !(Uinv_bc_dat = (double *) SUPERLU_MALLOC((Uinv_bc_cnt + 1) * sizeof(double))) )
		ABORT("Malloc fails for Uinv_bc_dat[].");
	    if ( !(Lrowind_bc_dat = (int_t *) SUPERLU_MALLOC((Lrowind_bc_cnt + 1) * sizeof(int_t))) )
		ABORT("Malloc fails for Lrowind_bc_dat[].");
	    if ( !(Lindval_loc_bc_dat = (int_t *) SUPERLU_MALLOC((Lindval_loc_bc_cnt + 1) * sizeof(int_t))) )
		ABORT("Malloc fails for Lindval_loc_bc_dat[].");
	    if ( !(Lnzval_bc_dat = (double *) SUPERLU_MALLOC((Lnzval_bc_cnt + 1) * sizeof(double))) )
		ABORT("Malloc fails for Lnzval_bc_dat[].");
	    for (lk = 0; lk < nlbc; ++lk) {
		if ( Lrowind_bc_offset[lk] < 0 ) continue;
		Lrowind_bc_ptr[lk] = &Lrowind_bc_dat[Lrowind_bc_offset[lk]];
		Lnzval_bc_ptr[lk] = &Lnzval_bc_dat[Lnzval_bc_offset[lk]];
		Lindval_loc_bc_ptr[lk] = &Lindval_loc_bc_dat[Lindval_loc_bc_offset[lk]];
		if ( Linv_bc_offset[lk] >= 0 ) {
		    Linv_bc_ptr[lk] = &Linv_bc_dat[Linv_bc_offset[lk]];
		    Uinv_bc_ptr[lk] = &Uinv_bc_dat[Uinv_bc_offset[lk]];
		}
	    }

            int_t ready = 0;
            if (pipe && grid->nprow == 1 && grid->npcol == 1) {
                slu_leaf_plan(pipe, LUstruct, nsupers, fd_len, fd_nrbl, Ufstnz_br_ptr, options);
                ready = pipe->count;
            } else if (pipe && pipe->dist_leaves) {
                slu_dist_plan(pipe, LUstruct, grid, nsupers, fd_len,
                              Lnzval_bc_ptr, Ufstnz_br_ptr, Unzval_br_ptr);
                ready = pipe->count;
            }
	    /* --- L, pass 2 (parallel over block columns): index[] and values,
	       blocks directly in the final (sorted) order. --- */
#pragma omp parallel
	    {
		int *rowmap = (int *) malloc((size_t) ldaspa * sizeof(int));
		int_t *slot = (int_t *) malloc((size_t) nlbr * sizeof(int_t));
		fd_pair_t *ord = (fd_pair_t *) malloc((size_t) fd_maxnrbl * sizeof(fd_pair_t));
		int_t *bgb = (int_t *) malloc(4 * (size_t) fd_maxnrbl * sizeof(int_t));
		int_t *bcnt, *bind, *bval, t_, l_;
		if ( !rowmap || !slot || !ord || !bgb ) ABORT("Fast distribution: malloc fails in L pass 2");
		bcnt = bgb + fd_maxnrbl; bind = bcnt + fd_maxnrbl; bval = bind + fd_maxnrbl;
		for (l_ = 0; l_ < ldaspa; ++l_) rowmap[l_] = -1;
		for (l_ = 0; l_ < nlbr; ++l_) slot[l_] = -1;
                // The implicit barrier at the end of pass 0 publishes complete
                // L columns. Only the master submits HIP. Other threads can
                // start the disjoint columns immediately, without a second barrier.
                for (int pass = ready ? 0 : 1; pass <= 1; ++pass) {
                    int_t first = pass ? ready : 0, last = pass ? nsupers : ready;
#pragma omp for schedule(dynamic, 4)
		for (t_ = first; t_ < last; ++t_) {
                    int_t jb_ = ready ? pipe->order[t_] : nsupers - 1 - t_;
                    int_t ljb_, fs_, ns_, i0_, i1_, i_, nb_, nrbl_, len_;
		    int_t s0_, rr_, nl_, nv_, jj_, *idx_, *lloc_;
		    double *lus_;
		    if ( PCOL( jb_, grid ) != mycol ) continue;
		    ljb_ = LBj( jb_, grid );
		    idx_ = Lrowind_bc_ptr[ljb_];
		    if ( !idx_ ) continue;
		    lus_ = Lnzval_bc_ptr[ljb_];
		    lloc_ = Lindval_loc_bc_ptr[ljb_];
		    nrbl_ = fd_nrbl[ljb_];
		    len_ = fd_len[ljb_];
		    fs_ = FstBlockC( jb_ );
		    ns_ = SuperSize( jb_ );
		    i0_ = xlsub[fs_];
		    i1_ = xlsub[fs_+1];
		    /* blocks in first-seen order, with their row counts */
		    nb_ = 0;
		    for (i_ = i0_; i_ < i1_; ++i_) {
			int_t r_ = lsub[i_], g_ = BlockNum( r_ ), s_;
			if ( PROW( g_, grid ) != myrow ) continue;
			l_ = LBi( g_, grid );
			s_ = slot[l_];
			if ( s_ < 0 ) {
			    if ( nb_ >= nrbl_ ) ABORT("Fast distribution: L block count mismatch");
			    s_ = slot[l_] = nb_;
			    bgb[nb_] = g_;
			    bcnt[nb_] = 0;
			    ++nb_;
			}
			++bcnt[s_];
		    }
		    if ( nb_ != nrbl_ ) ABORT("Fast distribution: L block count mismatch");
		    /* the default path sorts blocks by local block number, keeping
		       the first (diagonal) block in place on the diagonal process row */
		    for (rr_ = 0; rr_ < nb_; ++rr_) { ord[rr_].gb = bgb[rr_]; ord[rr_].s = rr_; }
		    s0_ = ( myrow == PROW( jb_, grid ) ) ? 1 : 0;
		    if ( nb_ - s0_ > 1 )
			qsort(ord + s0_, nb_ - s0_, sizeof(fd_pair_t), fd_pair_cmp);
		    idx_[0] = nrbl_;
		    idx_[1] = len_;
		    nl_ = BC_HEADER;
		    nv_ = 0;
		    for (rr_ = 0; rr_ < nb_; ++rr_) {
			int_t s_ = ord[rr_].s, g_ = ord[rr_].gb, c_ = bcnt[s_];
			lloc_[rr_] = LBi( g_, grid );
			lloc_[rr_ + nrbl_] = nl_;
			lloc_[rr_ + 2*nrbl_] = nv_;
			idx_[nl_] = g_;
			idx_[nl_ + 1] = c_;
			bind[s_] = nl_ + LB_DESCRIPTOR;
			bval[s_] = nv_;
			nl_ += LB_DESCRIPTOR + c_;
			nv_ += c_;
		    }
		    /* row subscripts (lsub order inside each block) and row map */
		    for (i_ = i0_; i_ < i1_; ++i_) {
			int_t r_ = lsub[i_], g_ = BlockNum( r_ ), s_;
			if ( PROW( g_, grid ) != myrow ) continue;
			l_ = LBi( g_, grid );
			s_ = slot[l_];
			idx_[bind[s_]++] = r_;
			rowmap[ilsum[l_] + r_ - FstBlockC( g_ )] = (int) bval[s_]++;
		    }
		    /* values: zeros, then the entries of A */
		    memset(lus_, 0, (size_t) len_ * ns_ * sizeof(double));
		    for (jj_ = 0; jj_ < ns_; ++jj_) {
			int_t j_ = fs_ + jj_;
			double *dst_ = lus_ + jj_ * len_;
			for (i_ = xa[j_]; i_ < xa[j_+1]; ++i_) {
			    int_t r_ = asub[i_], g_ = BlockNum( r_ );
			    int p_;
			    if ( g_ < jb_ || PROW( g_, grid ) != myrow ) continue;
			    p_ = rowmap[ilsum[LBi( g_, grid )] + r_ - FstBlockC( g_ )];
			    if ( p_ >= 0 ) dst_[p_] = a[i_];
			}
		    }
                    if (!pass && pipe->distributed)
                        slu_dist_warm(pipe, t_, options->ReplaceTinyPivot == YES);
                    if (pipe && pipe->prepared)
                        slu_leaf_pack(pipe, t_, jb_, xsup, idx_, lus_,
                                      Ufstnz_br_ptr[jb_], Unzval_br_ptr[jb_]);
		    /* reset the thread-local maps */
		    for (i_ = i0_; i_ < i1_; ++i_) {
			int_t r_ = lsub[i_], g_ = BlockNum( r_ );
			if ( PROW( g_, grid ) != myrow ) continue;
			rowmap[ilsum[LBi( g_, grid )] + r_ - FstBlockC( g_ )] = -1;
		    }
		    for (rr_ = 0; rr_ < nb_; ++rr_) slot[LBi( bgb[rr_], grid )] = -1;
		} /* omp for */
                if (!pass) {
#pragma omp master
                    {
                        if (pipe->distributed)
                            slu_dist_launch(pipe, options->ReplaceTinyPivot == YES);
                        else
                            slu_leaf_launch(pipe, options->ReplaceTinyPivot == YES);
                    }
                }
                }
		free(rowmap); free(slot); free(ord); free(bgb);
	    } /* omp parallel */
            if (ready) {
                if (pipe->distributed) slu_dist_finish(pipe, grid);
                else slu_leaf_finish(pipe);
            }
	    SUPERLU_FREE(fd_nrbl);

	    /* what pdflatten_LDATA would store */
	    Llu->Lrowind_bc_dat = Lrowind_bc_dat;
	    Llu->Lrowind_bc_offset = Lrowind_bc_offset;
	    Llu->Lrowind_bc_cnt = Lrowind_bc_cnt;
	    Llu->Lindval_loc_bc_dat = Lindval_loc_bc_dat;
	    Llu->Lindval_loc_bc_offset = Lindval_loc_bc_offset;
	    Llu->Lindval_loc_bc_cnt = Lindval_loc_bc_cnt;
	    Llu->Lnzval_bc_dat = Lnzval_bc_dat;
	    Llu->Lnzval_bc_offset = Lnzval_bc_offset;
	    Llu->Lnzval_bc_cnt = Lnzval_bc_cnt;
	    Llu->Linv_bc_dat = Linv_bc_dat;
	    Llu->Linv_bc_offset = Linv_bc_offset;
	    Llu->Linv_bc_cnt = Linv_bc_cnt;
	    Llu->Uinv_bc_dat = Uinv_bc_dat;
	    Llu->Uinv_bc_offset = Uinv_bc_offset;
	    Llu->Uinv_bc_cnt = Uinv_bc_cnt;
	    fd_flat_done = 1;
	} else
#endif
	for (jb = 0; jb < nsupers; ++jb) { /* for each block column ... */
	    pc = PCOL( jb, grid );
	    if ( mycol == pc ) { /* Block column jb in my process column */
		fsupc = FstBlockC( jb );
		nsupc = SuperSize( jb );
		ljb = LBj( jb, grid ); /* Local block number */

		/* Scatter A into SPA. */
		for (j = fsupc, dense_col = dense; j < FstBlockC(jb+1); ++j) {
		    for (i = xa[j]; i < xa[j+1]; ++i) {
			irow = asub[i];
			gb = BlockNum( irow );
			if ( myrow == PROW( gb, grid ) ) {
			    lb = LBi( gb, grid );
			    irow = ilsum[lb] + irow - FstBlockC( gb );
			    dense_col[irow] = a[i];
			}
		    }
		    dense_col += ldaspa;
		} /* for j ... */

		jbrow = PROW( jb, grid );

		/*------------------------------------------------
		 * SET UP U BLOCKS.
		 *------------------------------------------------*/
#if ( PROFlevel>=1 )
		t = SuperLU_timer_();
#endif
		kseen = 0;
		dense_col = dense;
		/* Loop through each column in the block column. */
		for (j = fsupc; j < FstBlockC( jb+1 ); ++j) {
		    istart = xusub[j];
		    /* NOTE: Only the first nonzero index of the segment
		       is stored in usub[]. */
		    for (i = istart; i < xusub[j+1]; ++i) {
			irow = usub[i]; /* First nonzero in the segment. */
			gb = BlockNum( irow );
			pr = PROW( gb, grid );
			if ( pr != jbrow &&
			     myrow == jbrow &&  /* diag. proc. owning jb */
			     bsendx_plist[ljb][pr] == SLU_EMPTY ) {
			    bsendx_plist[ljb][pr] = YES;
			    ++nbsendx;
                        }
			if ( myrow == pr) { // YL: added supernode mask here, TODO: double check bmod
			    if(superGridMap[gb]!= NOT_IN_GRID){
					lb = LBi( gb, grid ); /* Local block number */
					index = Ufstnz_br_ptr[lb];
					uval = Unzval_br_ptr[lb];
					fsupc1 = FstBlockC( gb+1 );
					if (rb_marker[lb] <= jb) { /* First time see
								the block       */
					rb_marker[lb] = jb + 1;
					Urb_indptr[lb] = Urb_fstnz[lb];;
					index[Urb_indptr[lb]] = jb; /* Descriptor */
					Urb_indptr[lb] += UB_DESCRIPTOR;
					/* Record the first location in index[] of the
					next block */
					Urb_fstnz[lb] = Urb_indptr[lb] + nsupc;
					len = Urb_indptr[lb];/* Start fstnz in index */
					index[len-1] = 0;
					for (k = 0; k < nsupc; ++k)
						index[len+k] = fsupc1;
					if ( gb != jb )/* Exclude diagonal block. */
						++bmod[lb];/* Mod. count for back solve */
					if ( kseen == 0 && myrow != jbrow ) {
						++nbrecvx;
						kseen = 1;
					}
					} else { /* Already saw the block */
					len = Urb_indptr[lb];/* Start fstnz in index */
					}
					jj = j - fsupc;
					index[len+jj] = irow;
					/* Load the numerical values */
					k = fsupc1 - irow; /* No. of nonzeros in segment */
					index[len-1] += k; /* Increment block length in
							Descriptor */
					irow = ilsum[lb] + irow - FstBlockC( gb );
					for (ii = 0; ii < k; ++ii) {
					uval[Urb_length[lb]++] = dense_col[irow + ii];
				    dense_col[irow + ii] = zero;
					}
				}else{
					lb = LBi( gb, grid ); /* Local block number */
					uval = Unzval_br_ptr[lb];
					fsupc1 = FstBlockC( gb+1 );
					if (rb_marker[lb] <= jb) { /* First time see
								the block       */
					rb_marker[lb] = jb + 1;
					Urb_indptr[lb] = Urb_fstnz[lb];;
					Urb_indptr[lb] += UB_DESCRIPTOR;
					/* Record the first location in index[] of the
					next block */
					Urb_fstnz[lb] = Urb_indptr[lb] + nsupc;

					if ( gb != jb )/* Exclude diagonal block. */
						++bmod[lb];/* Mod. count for back solve */
					if ( kseen == 0 && myrow != jbrow ) {
						++nbrecvx;
						kseen = 1;
					}
					}
				}

			} /* if myrow == pr ... */
		    } /* for i ... */
                    dense_col += ldaspa;
		} /* for j ... */

#if ( PROFlevel>=1 )
		t_u += SuperLU_timer_() - t;
		t = SuperLU_timer_();
#endif
		/*------------------------------------------------
		 * SET UP L BLOCKS.
		 *------------------------------------------------*/

		/* Count number of blocks and length of each block. */
		nrbl = 0;
		len = 0; /* Number of row subscripts I own. */
		kseen = 0;
		istart = xlsub[fsupc];
		for (i = istart; i < xlsub[fsupc+1]; ++i) {
		    irow = lsub[i];
		    gb = BlockNum( irow ); /* Global block number */
		    pr = PROW( gb, grid ); /* Process row owning this block */
		    if ( pr != jbrow &&
			 myrow == jbrow &&  /* diag. proc. owning jb */
			 fsendx_plist[ljb][pr] == SLU_EMPTY /* first time */ ) {
			fsendx_plist[ljb][pr] = YES;
			++nfsendx;
                    }
		    if ( myrow == pr ) {
			lb = LBi( gb, grid );  /* Local block number */
			if (rb_marker[lb] <= jb) { /* First see this block */
			    rb_marker[lb] = jb + 1;
			    Lrb_length[lb] = 1;
			    Lrb_number[nrbl++] = gb;
			    if ( gb != jb ) /* Exclude diagonal block. */
				++fmod[lb]; /* Mod. count for forward solve */
			    if ( kseen == 0 && myrow != jbrow ) {
				++nfrecvx;
				kseen = 1;
			    }
#if ( PRNTlevel>=1 )
			    ++nLblocks;
#endif
			} else {
			    ++Lrb_length[lb];
			}
			++len;
		    }
		} /* for i ... */


		if ( nrbl) { /* Do not ensure the blocks are sorted! */
		    if(superGridMap[jb]!= NOT_IN_GRID){ // YL: added supernode mask here
				/* Set up the initial pointers for each block in
				index[] and nzval[]. */
				/* Add room for descriptors */
				len1 = len + BC_HEADER + nrbl * LB_DESCRIPTOR;
				if ( !(index = intMalloc_dist(len1)) )
				ABORT("Malloc fails for index[]");
				if (!(lusup = (double*)SUPERLU_MALLOC(len*nsupc * sizeof(double))))
				ABORT("Malloc fails for lusup[]");
				if ( !(Lindval_loc_bc_ptr[ljb] = intCalloc_dist(nrbl*3)) )
				ABORT("Malloc fails for Lindval_loc_bc_ptr[ljb][]");
				myrow = MYROW( iam, grid );
				krow = PROW( jb, grid );
				if(myrow==krow){   /* diagonal block */
					if (!(Linv_bc_ptr[ljb] = (double*)SUPERLU_MALLOC(nsupc*nsupc * sizeof(double))))
					ABORT("Malloc fails for Linv_bc_ptr[ljb][]");
					if (!(Uinv_bc_ptr[ljb] = (double*)SUPERLU_MALLOC(nsupc*nsupc * sizeof(double))))
					ABORT("Malloc fails for Uinv_bc_ptr[ljb][]");
				}else{
					Linv_bc_ptr[ljb] = NULL;
					Uinv_bc_ptr[ljb] = NULL;
				}

				mybufmax[0] = SUPERLU_MAX( mybufmax[0], len1 );
				mybufmax[1] = SUPERLU_MAX( mybufmax[1], len*nsupc );
				mybufmax[4] = SUPERLU_MAX( mybufmax[4], len );
				mem_use += len*nsupc*dword + (len1)*iword;
				memTRS += nrbl*3.0*iword + 2.0*nsupc*nsupc*dword;  //acount for Lindval_loc_bc_ptr[ljb],Linv_bc_ptr[ljb],Uinv_bc_ptr[ljb]
				index[0] = nrbl;  /* Number of row blocks */
				index[1] = len;   /* LDA of the nzval[] */
				next_lind = BC_HEADER;
				next_lval = 0;
				for (k = 0; k < nrbl; ++k) {
				gb = Lrb_number[k];
				lb = LBi( gb, grid );
				len = Lrb_length[lb];
				Lindval_loc_bc_ptr[ljb][k] = lb;
				Lindval_loc_bc_ptr[ljb][k+nrbl] = next_lind;
				Lindval_loc_bc_ptr[ljb][k+nrbl*2] = next_lval;
				Lrb_length[lb] = 0;  /* Reset vector of block length */
				index[next_lind++] = gb; /* Descriptor */
				index[next_lind++] = len;
				Lrb_indptr[lb] = next_lind;
				Lrb_valptr[lb] = next_lval;
				next_lind += len;
				next_lval += len;
				}
				/* Propagate the compressed row subscripts to Lindex[],
						and the initial values of A from SPA into Lnzval[]. */
				len = index[1];  /* LDA of lusup[] */
				for (i = istart; i < xlsub[fsupc+1]; ++i) {
				irow = lsub[i];
				gb = BlockNum( irow );
				if ( myrow == PROW( gb, grid ) ) {
					lb = LBi( gb, grid );
					k = Lrb_indptr[lb]++; /* Random access a block */
					index[k] = irow;
					k = Lrb_valptr[lb]++;
					irow = ilsum[lb] + irow - FstBlockC( gb );
					for (j = 0, dense_col = dense; j < nsupc; ++j) {
					lusup[k] = dense_col[irow];
					dense_col[irow] = zero;
					k += len;
					dense_col += ldaspa;
					}
				}
				} /* for i ... */

				Lrowind_bc_ptr[ljb] = index;
				Lnzval_bc_ptr[ljb] = lusup;

				/* sort Lindval_loc_bc_ptr[ljb], Lrowind_bc_ptr[ljb]
							and Lnzval_bc_ptr[ljb] here.  */
				if(nrbl>1){
					krow = PROW( jb, grid );
					if(myrow==krow){ /* skip the diagonal block */
						uu=nrbl-2;
						lloc = &Lindval_loc_bc_ptr[ljb][1];
					}else{
						uu=nrbl-1;
						lloc = Lindval_loc_bc_ptr[ljb];
					}
					quickSortM(lloc,0,uu,nrbl,0,3);
				}


				if ( !(index_srt = intMalloc_dist(len1)) )
					ABORT("Malloc fails for index_srt[]");
				if (!(lusup_srt = (double*)SUPERLU_MALLOC(len*nsupc * sizeof(double))))
					ABORT("Malloc fails for lusup_srt[]");

				idx_indx = BC_HEADER;
				idx_lusup = 0;
				for (jj=0;jj<BC_HEADER;jj++)
					index_srt[jj] = index[jj];

				for(i=0;i<nrbl;i++){
					nbrow = index[Lindval_loc_bc_ptr[ljb][i+nrbl]+1];
					for (jj=0;jj<LB_DESCRIPTOR+nbrow;jj++){
						index_srt[idx_indx++] = index[Lindval_loc_bc_ptr[ljb][i+nrbl]+jj];
					}

					Lindval_loc_bc_ptr[ljb][i+nrbl] = idx_indx - LB_DESCRIPTOR - nbrow;

					for (jj=0;jj<nbrow;jj++){
						k=idx_lusup;
						k1=Lindval_loc_bc_ptr[ljb][i+nrbl*2]+jj;
						for (j = 0; j < nsupc; ++j) {
							lusup_srt[k] = lusup[k1];
							k += len;
							k1 += len;
						}
						idx_lusup++;
					}
					Lindval_loc_bc_ptr[ljb][i+nrbl*2] = idx_lusup - nbrow;
				}

				SUPERLU_FREE(lusup);
				SUPERLU_FREE(index);

				Lrowind_bc_ptr[ljb] = index_srt;
				Lnzval_bc_ptr[ljb] = lusup_srt;

			}else{ //if(superGridMap[jb]!= NOT_IN_GRID)

				/* Set up the initial pointers for each block in
				index[] and nzval[]. */
				/* Add room for descriptors */
				len1 = len + BC_HEADER + nrbl * LB_DESCRIPTOR;

				myrow = MYROW( iam, grid );
				krow = PROW( jb, grid );

				mybufmax[0] = SUPERLU_MAX( mybufmax[0], len1 );
				mybufmax[1] = SUPERLU_MAX( mybufmax[1], len*nsupc );
				mybufmax[4] = SUPERLU_MAX( mybufmax[4], len );


				/* YL: need to zero out dense_col even if superGridMap[jb]== NOT_IN_GRID for this column. */
				for (i = istart; i < xlsub[fsupc+1]; ++i) {
				irow = lsub[i];
				gb = BlockNum( irow );
				if ( myrow == PROW( gb, grid ) ) {
				    lb = LBi( gb, grid );
				    irow = ilsum[lb] + irow - FstBlockC( gb );
				    for (j = 0, dense_col = dense; j < nsupc; ++j) {
					dense_col[irow] = zero;
					dense_col += ldaspa;
				    }
				}
				} /* for i ... */

				Lrowind_bc_ptr[ljb] = NULL;
				Lnzval_bc_ptr[ljb] = NULL;
				Linv_bc_ptr[ljb] = NULL;
				Uinv_bc_ptr[ljb] = NULL;
				Lindval_loc_bc_ptr[ljb] = NULL;
			}
		} else {
		    Lrowind_bc_ptr[ljb] = NULL;
		    Lnzval_bc_ptr[ljb] = NULL;
			Linv_bc_ptr[ljb] = NULL;
			Uinv_bc_ptr[ljb] = NULL;
			Lindval_loc_bc_ptr[ljb] = NULL;
		} /* if nrbl ... */
#if ( PROFlevel>=1 )
		t_l += SuperLU_timer_() - t;
#endif
	    } /* if mycol == pc */

	} /* for jb ... */

	/////////////////////////////////////////////////////////////////

	Llu->Lrowind_bc_ptr = Lrowind_bc_ptr;
	Llu->Lindval_loc_bc_ptr = Lindval_loc_bc_ptr;
	Llu->Lnzval_bc_ptr = Lnzval_bc_ptr;
	Llu->Ufstnz_br_ptr = Ufstnz_br_ptr;
	Llu->Unzval_br_ptr = Unzval_br_ptr;
	Llu->Unnz = Unnz;
	Llu->ToRecv = ToRecv;
	Llu->ToSendD = ToSendD;
	Llu->ToSendR = ToSendR;
	Llu->fmod = fmod;
	Llu->fsendx_plist = fsendx_plist;
	Llu->nfrecvx = nfrecvx;
	Llu->nfsendx = nfsendx;
	Llu->bmod = bmod;
	Llu->bsendx_plist = bsendx_plist;
	Llu->nbrecvx = nbrecvx;
	Llu->nbsendx = nbsendx;
	Llu->ilsum = ilsum;
	Llu->ldalsum = ldaspa;
	Llu->Linv_bc_ptr = Linv_bc_ptr;
	Llu->Uinv_bc_ptr = Uinv_bc_ptr;
        if (!defer_solve) mem_use += build_ucb(LUstruct, nsupers, grid, 0);

#if ( PRNTlevel>=1 )
	if ( !iam ) printf(".. # L blocks " IFMT "\t# U blocks " IFMT "\n",
			   nLblocks, nUblocks);
#endif

	SUPERLU_FREE(rb_marker);
	SUPERLU_FREE(Urb_fstnz);
	SUPERLU_FREE(Urb_length);
	SUPERLU_FREE(Urb_indptr);
	SUPERLU_FREE(Lrb_length);
	SUPERLU_FREE(Lrb_number);
	SUPERLU_FREE(Lrb_indptr);
	SUPERLU_FREE(Lrb_valptr);
#ifdef SLU_MI300A
	if ( dense )
#endif
	SUPERLU_FREE(dense);

	k = CEILING( nsupers, grid->nprow ); /* Number of local block rows */
	mem_use -=  (k*8)*iword+ldaspa*sp_ienv_dist(3,options)*dword;

	/* Find the maximum buffer size. */
	MPI_Allreduce(mybufmax, Llu->bufmax, NBUFFERS, mpi_int_t,
		      MPI_MAX, grid->comm);

	k = CEILING( nsupers, grid->nprow );/* Number of local block rows */
	if ( !(Llu->mod_bit = int32Malloc_dist(k)) )
	    ABORT("Malloc fails for mod_bit[].");

#if ( PROFlevel>=1 )
	if ( !iam ) printf(".. 1st distribute time:\n "
			   "\tL\t%.2f\n\tU\t%.2f\n"
			   "\tu_blks %d\tnrbu %d\n--------\n",
  			   t_l, t_u, u_blks, nrbu);
#endif

    } /* else fact != SamePattern_SameRowPerm */

    if ( xa[A->ncol] > 0 ) { /* may not have any entries on this process. */
        SUPERLU_FREE(asub);
        SUPERLU_FREE(a);
    }
    SUPERLU_FREE(xa);

    if ( options->Fact != SamePattern_SameRowPerm ) {
        // /* Flatten L metadata into one buffer. */
#ifdef SLU_MI300A
        if ( !fd_flat_done ) { /* the fast path has built L flattened already */
#endif
        pdflatten_LDATA(options, n, LUstruct, grid);
#ifdef SLU_MI300A
        }
#endif

        if (!defer_solve) build_trs(options, n, LUstruct, grid,
            pipe ? slu_grid_trs(n, LUstruct, grid) : NULL);
    }

#if ( DEBUGlevel>=1 )
    /* Memory allocated but not freed:
       ilsum, fmod, fsendx_plist, bmod, bsendx_plist  */
    CHECK_MALLOC(iam, "Exit pddistribute3d()");
#endif

    return (mem_use+memTRS);

} /* PDDISTRIBUTE3D */



/* Public API always returns fully constructed solve metadata. */
float
pddistribute3d(superlu_dist_options_t *options, int_t n, SuperMatrix *A,
	     dScalePermstruct_t *ScalePermstruct,
	     Glu_freeable_t *Glu_freeable, dLUstruct_t *LUstruct,
	     gridinfo3d_t *grid3d)
{
    return slu_distribute_panels(options, n, A, ScalePermstruct, Glu_freeable, LUstruct, grid3d, 0, NULL);
}
