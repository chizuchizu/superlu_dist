/* Parallel packed U assembly on a depth-one grid. Each range owns consecutive
   block columns. A row prefix sum gives ranges disjoint slices in the
   original column order, independent of the OpenMP schedule. */
#pragma once
typedef struct {
    int_t last, blocks, slots, segments, skyline;
    unsigned dest;  /* process columns containing this block row */
} slu_u_row;

typedef struct {
    int ranges;
    int_t cut[33];
    slu_u_row *rows;
} slu_u_plan;

static void slu_u_count(slu_u_plan *plan, int_t ns, int_t *xsup, int_t *supno,
                        int_t *xusub, int_t *usub, SupernodeToGridMap_t *map,
                        int_t *length, int_t *nseg, int_t *widths, int_t *nblocks,
                        int *send, int *recv, int **sendr, gridinfo_t *grid)
{
    const int mycol = MYCOL(grid->iam,grid), myrow = MYROW(grid->iam,grid);
    if (grid->npcol > 32) return;
    int parts = 1;
#ifdef _OPENMP
    parts = SUPERLU_MIN(32, omp_get_max_threads());
#endif
    // Bound scratch space and skip small cases. Keep the serial fallback
    // intact until the structural checks have passed.
    if (ns < 512 || parts < 2 || (size_t)ns > (256u<<20)/sizeof(slu_u_row)/parts) return;
    for (int_t k = 0; k < ns; ++k) if (map[k] == NOT_IN_GRID) return;
    slu_u_row *rows = calloc((size_t)ns * parts, sizeof(*rows));
    if (!rows) return;
    int_t nnz = xusub[xsup[ns]];
    plan->cut[0] = 0;
    for (int t = 1; t < parts; ++t) {
        int_t k = plan->cut[t-1];
        int_t target = (nnz / parts)*t + (nnz % parts)*t/parts;
        while (k < ns && xusub[xsup[k]] < target) ++k;
        plan->cut[t] = k;
    }
    plan->cut[parts] = ns;
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(|:bad)
    for (int t = 0; t < parts; ++t) {
        slu_u_row *row = rows + (size_t)t*ns;
        for (int_t k = plan->cut[t]; k < plan->cut[t+1]; ++k) {
            int pc = PCOL(k,grid);
            for (int_t i = xusub[xsup[k]]; i < xusub[xsup[k+1]]; ++i) {
                int_t r = usub[i], g = supno[r];
                if (g >= k) { bad = 1; continue; }
                slu_u_row *p = row + g;
                // Only the owner counts storage. Other ranks still need the
                // process-column mask for their send/receive schedules.
                p->dest |= 1u << pc;
                if (mycol != pc || PROW(g,grid) != myrow) continue;
                if (p->last != k+1) {
                    p->last = k+1;
                    p->blocks++;
                    p->slots += SuperSize(k);
                }
                p->segments++;
                p->skyline += xsup[g+1] - r;
            }
        }
    }
    if (bad) { free(rows); return; }
#pragma omp parallel for schedule(static)
    for (int_t g = 0; g < ns; ++g) {
        unsigned dest = 0;
        int_t nb = 0, w = 0, seg = 0, len = 0;
        for (int t = 0; t < parts; ++t) {
            slu_u_row *p = rows + (size_t)t*ns + g;
            int_t blocks = p->blocks, slots = p->slots, count = p->segments;
            dest |= p->dest;
            len += p->skyline;
            // Reuse counters as cursors for the assembly pass.
            p->slots = BR_HEADER + nb*UB_DESCRIPTOR + w;
            p->segments = seg;
            p->last = -1;
            nb += blocks; w += slots; seg += count;
        }
        if (PCOL(g,grid) == mycol)
            for (int pc = 0; pc < grid->npcol; ++pc)
                if (pc != mycol && (dest & (1u << pc))) sendr[LBj(g,grid)][pc] = YES;
        if (dest & (1u << mycol)) recv[g] = PROW(g,grid) == myrow ? 1 : 2;
        if (PROW(g,grid) != myrow) continue;
        int_t lb = LBi(g,grid);
        nblocks[lb] = nb;
        widths[lb] = w;
        nseg[lb] = seg;
        length[lb] = len;
        if (nb) send[lb] = YES;
    }
    plan->rows = rows;
    plan->ranges = parts;
}

static void slu_u_assemble(slu_u_plan *plan, int_t ns, int_t *xsup, int_t *supno,
                           int_t *xusub, int_t *usub, int_t *xa, int_t *asub, double *a,
                           int_t **idx, double **val, int *bmod, gridinfo_t *grid,
                           int **bsend, int *nsend, int *nrecv)
{
    const int mycol = MYCOL(grid->iam,grid), myrow = MYROW(grid->iam,grid);
    int sends = 0, recvs = 0;
#pragma omp parallel for schedule(static)
    for (int_t lb = 0; lb < CEILING(ns, grid->nprow); ++lb)
        bmod[lb] = idx[lb] ? idx[lb][0] : 0;
#pragma omp parallel for schedule(static) reduction(+:sends,recvs)
    for (int t = 0; t < plan->ranges; ++t) {
        slu_u_row *row = plan->rows + (size_t)t*ns;
        for (int_t k = plan->cut[t]; k < plan->cut[t+1]; ++k) {
            if (PCOL(k,grid) != mycol) continue;
            int root = PROW(k,grid), need = 0;
            int *peers = bsend[LBj(k,grid)];
            for (int_t j = xsup[k]; j < xsup[k+1]; ++j) {
                for (int_t i = xusub[j]; i < xusub[j+1]; ++i) {
                    int_t r = usub[i], g = supno[r], h = SuperSize(g);
                    slu_u_row *p = row + g;
                    int pr = PROW(g,grid);
                    if (pr != myrow) {
                        if (myrow == root && peers[pr] == SLU_EMPTY) {
                            peers[pr] = YES;
                            ++sends;
                        }
                        continue;
                    }
                    if (myrow != root) need = 1;
                    int_t *u = idx[LBi(g,grid)];
                    if (p->last < xsup[k]) {
                        u[p->slots] = k;
                        p->blocks = p->slots + UB_DESCRIPTOR;  // current first-row list
                        p->slots = p->blocks + SuperSize(k);
                        u[p->blocks-1] = 0;
                        for (int_t q = p->blocks; q < p->slots; ++q) u[q] = xsup[g+1];
                    }
                    u[p->blocks-1] += h;
                    u[p->blocks + (j-xsup[k])] = xsup[g];
                    memset(val[LBi(g,grid)] + (size_t)p->segments*h, 0, h*sizeof(double));
                    p->segments++;
                    p->last = j;
                    p->skyline = r;
                }
                for (int_t i = xa[j]; i < xa[j+1]; ++i) {
                    int_t r = asub[i], g = supno[r];
                    if (g >= k || PROW(g,grid) != myrow) continue;
                    slu_u_row *p = row + g;
                    if (p->last == j && r >= p->skyline)
                        val[LBi(g,grid)][(size_t)p->segments*SuperSize(g) - (xsup[g+1]-r)] = a[i];
                }
            }
            recvs += need;
        }
    }
    *nsend += sends;
    *nrecv += recvs;
    free(plan->rows);
}
