/* Symbolic factorization for symmetric patterns (SLU_SYM_FRONT=1). Eliminating a block makes its remaining rows
 * a clique. Pass this list once to its first remaining pivot. */
static int_t sym_front(SuperMatrix *A, int *relax_end, int limit, Glu_persist_t *P,
                       Glu_freeable_t *F, int *head, int *link, int *pos) {
    NCPformat *a = A->Store;
    int n = A->ncol;
    int_t *x = P->xsup, *s = P->supno, *l = F->lsub, *p = F->xlsub;
    int_t *u = F->usub, *q = F->xusub;
    /* Check structural symmetry after row/column permutations, including
       a structural diagonal. Bound the reverse lookup cost on dense hubs.
       Zero means retry with the generic DFS, including on storage overflow. */
    int bad = 0;
    /* Longest column the reverse lookup may scan (SLU_SYM_FRONT_MAXCOL). */
    const char *mc = getenv("SLU_SYM_FRONT_MAXCOL");
    int maxcol = mc ? atoi(mc) : 128;
#pragma omp parallel for reduction(| : bad) schedule(static)
    for (int j = 0; j < n; j++) {
        int diag = 0;
        head[j] = pos[j] = -1;
        for (int_t k = a->colbeg[j]; k < a->colend[j]; k++) {
            int i = a->rowind[k];
            if (i == j) {
                diag = 1;
                continue;
            }
            int_t b = a->colbeg[i], e = a->colend[i];
            if (e - b > maxcol) {
                bad |= 2;
                break;
            }
            while (b < e && a->rowind[b] != j)
                ++b;
            if (b == e) {
                bad |= 1;
                break;
            }
        }
        if (!diag)
            bad |= 4;
    }
    if (bad) {
        return 0;
    }
    int ns = 0;
    int_t tail = 0;
    p[0] = 0;
    for (int j = 0; j < n;) {
        int end = relax_end[j] < 0 ? j + 1 : relax_end[j] + 1;
        int prev = head[j];
        /* The previous front ends at tail. Its suffix still has valid
           positions, so testing membership needs only a lower bound.
           A multi-column relaxed leaf has its own pruning copy in DFS
           and must remain a separate block. */
        int extend = relax_end[j] < 0 && prev == ns - 1 && prev >= 0 &&
                     relax_end[x[prev]] <= x[prev] && j - x[prev] < limit;
        int_t start = tail;
        if (extend)
            start = p[x[prev]] + (j - x[prev]);
        /* Reserve a temporary suffix for any newly discovered rows. */
        int_t old = tail;
        for (int h = extend ? link[prev] : prev; h >= 0; h = link[h]) {
            for (int_t k = p[x[h]] + (x[h + 1] - x[h]); k < p[x[h] + 1]; k++) {
                int r = l[k];
                if (pos[r] < start) {
                    if (tail >= F->nzlmax)
                        return 0;
                    pos[r] = tail;
                    l[tail++] = r;
                }
            }
        }
        for (int c = j; c < end; c++) {
            for (int_t k = a->colbeg[c]; k < a->colend[c]; k++) {
                int r = a->rowind[k];
                if (r >= j && pos[r] < start) {
                    if (tail >= F->nzlmax)
                        return 0;
                    pos[r] = tail;
                    l[tail++] = r;
                }
            }
        }
        /* Extra rows force a new block. Copy the inherited suffix once,
           only at this boundary. Otherwise just advance the diagonal. */
        if (extend && tail != old) {
            if (old - start > F->nzlmax - tail)
                return 0;
            for (int_t k = start; k < old; k++) {
                int r = l[k];
                pos[r] = tail;
                l[tail++] = r;
            }
            extend = 0;
        }
        if (!extend)
            x[ns++] = j;
        x[ns] = end;
        for (int c = j; c < end; c++) {
            int_t dst = p[x[ns - 1]] + (c - x[ns - 1]), src = pos[c];
            if (src < dst || src >= tail)
                return 0;
            int r = l[dst];
            l[src] = r;
            pos[r] = src;
            l[dst] = c;
            pos[c] = dst;
            s[c] = ns - 1;
            p[c + 1] = tail;
        }
        int parent = n;
        for (int_t k = p[x[ns - 1]] + (end - x[ns - 1]); k < tail; k++)
            if (l[k] < parent)
                parent = l[k];
        if (parent < n) {
            link[ns - 1] = head[parent];
            head[parent] = ns - 1;
        }
        j = end;
    }
    s[n] = ns - 1;
    if (tail - n > F->nzumax)
        return 0;
    /* Transpose the off-diagonal supernodal pattern into U segments.
       All rows of a symmetric dense block start at its first column. */
    memset(q, 0, (n + 1) * sizeof(*q));
    int64_t total = 0;
    for (int h = 0; h < ns; h++) {
        int w = x[h + 1] - x[h];
        total += (int64_t)w * (2LL * (p[x[h] + 1] - p[x[h]]) - w);
        for (int_t k = p[x[h]] + w; k < p[x[h] + 1]; k++)
            q[l[k] + 1]++;
    }
    for (int j = 0; j < n; j++) {
        head[j] = q[j];
        q[j + 1] += q[j];
    }
    for (int h = 0; h < ns; h++)
        for (int_t k = p[x[h]] + (x[h + 1] - x[h]); k < p[x[h] + 1]; k++)
            u[head[l[k]]++] = x[h];
    F->nnzLU = total;
    return tail;
}
