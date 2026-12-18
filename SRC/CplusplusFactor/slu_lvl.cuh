// Level batching (SLU_LVL=1): small supernodes of the 3D GPU path, one launch per level.
//
// Supernodes of one elimination-tree level never update each other, so every small supernode of a
// level can be factored by ONE kernel launch (one workgroup per supernode: diagonal LU and both
// triangular solves with the diagonal block in LDS), followed by ONE launch for all their Schur
// updates (one workgroup per supernode: block products computed on the fly and added to the
// ancestor blocks with the atomic scatter mapping that the other GPU path uses). The kernels read
// and write the host panels directly, and the node list is a plain host array (HSA_XNACK=1).
#pragma once

#define SLU_LVL_NT 256   /* threads per workgroup; must be >= maxSuperSize (scatter index maps) */

// Diagonal LU of one supernode and the triangular solve for the L rows below it.
template <int W>
__device__ __forceinline__ void sluFactorL(double *L, int n, int rows, double a[][W+1],
                                          double thresh, int replaceTiny, int *tinyCount)
{
    const int tid = threadIdx.x, nt = blockDim.x;
    for (int i = tid; i < n * n; i += nt) a[i / n][i % n] = L[(size_t)(i / n) * rows + (i % n)];
    __syncthreads();
    for (int j = 0; j < n; ++j) {
        if (tid == 0) {
            double d = a[j][j];
            if (d == 0.0 || (replaceTiny && fabs(d) < thresh)) {
                a[j][j] = (d < 0) ? -thresh : thresh;
                atomicAdd(tinyCount, 1);
            }
        }
        __syncthreads();
        const double piv = a[j][j];
        for (int i = j + 1 + tid; i < n; i += nt) a[j][i] = a[j][i] / piv;
        __syncthreads();
        const int m = n - j - 1;
        for (int idx = tid; idx < m * m; idx += nt) {
            int ii = j + 1 + (idx % m), ll = j + 1 + (idx / m);
            a[ll][ii] = a[ll][ii] - a[j][ii] * a[ll][j];
        }
        __syncthreads();
    }
    for (int i = tid; i < n * n; i += nt) L[(size_t)(i / n) * rows + (i % n)] = a[i / n][i % n];

    /* L rows below the diagonal block (rows n..rows-1 of the panel, ld = rows): x * U = b */
    for (int r = n + tid; r < rows; r += nt) {
        for (int c = 0; c < n; ++c) {
            double v = L[(size_t)c * rows + r] / a[c][c];
            L[(size_t)c * rows + r] = v;
            for (int jj = c + 1; jj < n; ++jj) L[(size_t)jj * rows + r] -= v * a[jj][c];
        }
    }
}

/* One workgroup per supernode k = nodes[blockIdx.x] (width n <= W):
   1. load the n x n diagonal block into LDS, no-pivot LU with the same tiny/zero pivot
      replacement as diagBlkLU_kernel / xgstrf2, write it back;
   2. L panel rows below the diagonal block: x <- x * inv(U)   (one thread per row)
   3. U panel: B <- inv(L_unit) * B                            (one thread per column) */
template <int W>
__global__ __launch_bounds__(SLU_LVL_NT) void sluLvlPanel_kernel(xLUstructGPU_t<double> *dA, const int_t *nodes,
                                                                double thresh, int replaceTiny, int *tinyCount)
{
    __shared__ double a[W][W + 1];   /* a[col][row] */
    const int k = (int)nodes[blockIdx.x];
    xlpanelGPU_t<double> l = dA->lPanelVec[dA->g2lCol(k)];
    xupanelGPU_t<double> u = dA->uPanelVec[dA->g2lRow(k)];
    const int n = (int)dA->supersize(k);
    const int rows = (int)l.nzrows();
    const int cols = u.isEmpty() ? 0 : (int)u.nzcols();
    double *L = l.val;
    const int tid = threadIdx.x, nt = blockDim.x;

    sluFactorL<W>(L, n, rows, a, thresh, replaceTiny, tinyCount);
    /* U panel (n x cols, ld = n): L_unit * x = b */
    if (cols > 0) {
        double *U = u.val;
        for (int c = tid; c < cols; c += nt) {
            double *b = U + (size_t)c * n;
            for (int kk = 0; kk < n; ++kk) {
                double v = b[kk];
                for (int i = kk + 1; i < n; ++i) b[i] -= a[kk][i] * v;
            }
        }
    }
}

/* Schur update of supernode k for the L blocks [i0, i1) and the U blocks [j0, j1), by one workgroup
   (i1 < 0: all blocks): for every block pair (i >= 1 of L, j of U) the product L_i * U_j (n inner
   terms) is computed element by element and subtracted from the destination block with atomics;
   the row/column maps are the ones of scatterGPU_dev. */
__device__ __forceinline__ void sluLvlSchurRange(xLUstructGPU_t<double> *dA, int k, int i0, int i1, int j0, int j1, int *lds)
{
    xlpanelGPU_t<double> lpanel = dA->lPanelVec[dA->g2lCol(k)];
    xupanelGPU_t<double> upanel = dA->uPanelVec[dA->g2lRow(k)];
    if (upanel.isEmpty()) return;
    if (i1 < 0) { i1 = (int)lpanel.nblocks(); j1 = (int)upanel.nblocks(); }
    const int n = (int)dA->supersize(k), ldl = (int)lpanel.LDA(), ldu = (int)upanel.LDA();
    const int tid = threadIdx.x, nt = blockDim.x;
    const int maxSuperSize = dA->maxSuperSize;
    int *rowS2D = lds, *colS2D = rowS2D + maxSuperSize, *dstIdx = colS2D + maxSuperSize;

    for (int ii = i0; ii < i1; ++ii) {
        const int gi = (int)lpanel.gid(ii);
        const int nrows = (int)lpanel.nbrow(ii);
        const double *Lb = lpanel.blkPtr(ii);
        for (int jj = j0; jj < j1; ++jj) {
            const int gj = (int)upanel.gid(jj);
            double *Dst; int lddst, dstRowLen, dstColLen; int_t *dstRowList, *dstColList;
            if (gj > gi) {   /* destination in the U panel of gi */
                int li = (int)dA->g2lRow(gi);
                if (dA->uPanelVec[li].isEmpty()) continue;
                int lj = (int)dA->uPanelVec[li].find(gj);
                if (lj < 0) continue;
                Dst = dA->uPanelVec[li].blkPtr(lj);
                lddst = (int)dA->supersize(gi);
                dstRowLen = lddst; dstRowList = NULL;
                dstColLen = (int)dA->uPanelVec[li].nbcol(lj);
                dstColList = dA->uPanelVec[li].colList(lj);
            } else {         /* destination in the L panel of gj (diagonal block included) */
                int lj = (int)dA->g2lCol(gj);
                if (dA->lPanelVec[lj].isEmpty()) continue;
                int li = (int)dA->lPanelVec[lj].find(gi);
                if (li < 0) continue;
                Dst = dA->lPanelVec[lj].blkPtr(li);
                lddst = (int)dA->lPanelVec[lj].LDA();
                dstRowLen = (int)dA->lPanelVec[lj].nbrow(li);
                dstRowList = dA->lPanelVec[lj].rowList(li);
                dstColLen = (int)dA->supersize(gj); dstColList = NULL;
            }
            const int ncols = (int)upanel.nbcol(jj);
            computeIndirectMapGPU(rowS2D, nrows, lpanel.rowList(ii), dstRowLen, dstRowList, dstIdx);
            computeIndirectMapGPU(colS2D, ncols, upanel.colList(jj), dstColLen, dstColList, dstIdx);
            const double *Ub = upanel.blkPtr(jj);
            for (int z = tid; z < nrows * ncols; z += nt) {
                const int r = z % nrows, c = z / nrows;
                double s = 0.0;
                for (int t = 0; t < n; ++t) s += Lb[r + (size_t)ldl * t] * Ub[t + (size_t)ldu * c];
                atomicAddT<double>(&Dst[rowS2D[r] + (size_t)lddst * colS2D[c]], -s);
            }
            __syncthreads();   /* maps are rebuilt for the next block pair */
        }
    }
}

/* One workgroup per supernode k = nodes[blockIdx.x]. */
__global__ __launch_bounds__(SLU_LVL_NT) void sluLvlSchur_kernel(xLUstructGPU_t<double> *dA, const int_t *nodes)
{
    extern __shared__ int sluLvlSh[];
    sluLvlSchurRange(dA, (int)nodes[blockIdx.x], 1, -1, 0, -1, sluLvlSh);
}

/* Part of the update of one supernode. The block pairs of one workgroup run one after the other
   and the next level waits for the last workgroup, so a supernode with many block pairs is
   divided over several workgroups (SLU_LVL_SPLIT). */
struct sluLvlPart { int k, i0, i1, j0, j1; };
__global__ __launch_bounds__(SLU_LVL_NT) void sluLvlSchurPart_kernel(xLUstructGPU_t<double> *dA, const sluLvlPart *parts)
{
    extern __shared__ int sluLvlSh[];
    const sluLvlPart p = parts[blockIdx.x];
    sluLvlSchurRange(dA, p.k, p.i0, p.i1, p.j0, p.j1, sluLvlSh);
}

/* A supernode is batched if it is at most WMAX wide, with at most RMAX rows in L (including the
   diagonal block) and CMAX columns in U. A level is batched if it has at least MINB of them. */
#define SLU_LVL_WMAX 64
#define SLU_LVL_RMAX 512
#define SLU_LVL_CMAX 512
#define SLU_LVL_MINB 8
static inline bool sluLvlOn()
{
    static const bool on = sluEnvInt("SLU_LVL", 0) != 0;
    return on;
}
static inline bool sluLvlEligible(int_t width, int_t rows, int_t cols)
{
    return width <= SLU_LVL_WMAX && rows <= SLU_LVL_RMAX && cols <= SLU_LVL_CMAX;
}

static inline void sluLvlLaunchPanels(int w, int count, xLUstructGPU_t<double> *dA, const int_t *nodes,
                                      double thresh, int replaceTiny, int *tiny, gpuStream_t s)
{
    if (count <= 0) return;
    if (w <= 16)      sluLvlPanel_kernel<16><<<count, SLU_LVL_NT, 0, s>>>(dA, nodes, thresh, replaceTiny, tiny);
    else if (w <= 32) sluLvlPanel_kernel<32><<<count, SLU_LVL_NT, 0, s>>>(dA, nodes, thresh, replaceTiny, tiny);
    else              sluLvlPanel_kernel<64><<<count, SLU_LVL_NT, 0, s>>>(dA, nodes, thresh, replaceTiny, tiny);
    gpuErrchk(gpuGetLastError());
}
static inline void sluLvlLaunchSchur(int count, int maxSuperSize, xLUstructGPU_t<double> *dA, const int_t *nodes,
                                     gpuStream_t s)
{
    if (count <= 0) return;
    sluLvlSchur_kernel<<<count, SLU_LVL_NT, 3 * maxSuperSize * sizeof(int), s>>>(dA, nodes);
    gpuErrchk(gpuGetLastError());
}

static inline void sluLvlLaunchParts(int count, int maxSuperSize, xLUstructGPU_t<double> *dA, const sluLvlPart *parts,
                                     gpuStream_t s)
{
    if (count <= 0) return;
    sluLvlSchurPart_kernel<<<count, SLU_LVL_NT, 3 * maxSuperSize * sizeof(int), s>>>(dA, parts);
    gpuErrchk(gpuGetLastError());
}

/* SLU_LVL_SPLIT: most work of one workgroup in the batched Schur update, 0 = one workgroup per supernode. */
static inline int sluLvlSplitMost()
{
    static const int most = sluEnvInt("SLU_LVL_SPLIT", 64);
    return most;
}

/* Weight of a block pair: 1 for the index maps and barriers, plus its multiply-adds. */
static inline double sluLvlPairCost(double nrows, double ncols, double n) { return 1. + nrows * ncols * n / 16384.; }

/* Divide the updates of the supernodes nodes[0..cnt) into parts of a weight of at most about `most`.
   Returns false if no supernode needs more than one part; parts is then not used. */
template <typename LU>
static bool sluLvlSplit(LU &lu, const int_t *nodes, size_t cnt, double most, std::vector<sluLvlPart> &parts)
{
    bool any = false;
    for (size_t q = 0; q < cnt; ++q) {
        const int k = (int)nodes[q];
        auto &l = lu.lPanelVec[lu.g2lCol(k)];
        auto &u = lu.uPanelVec[lu.g2lRow(k)];
        if (u.isEmpty()) continue;
        const int nl = (int)l.nblocks(), nu = (int)u.nblocks();
        const double n = (double)lu.supersize(k), cols = (double)u.nzcols();
        if (nl < 2) continue;
        if ((nl - 1.) * nu + ((double)l.nzrows() - n) * cols * n / 16384. <= most) { parts.push_back({k, 1, nl, 0, nu}); continue; }
        any = true;
        double sum = 0;
        int i0 = 1;
        for (int i = 1; i < nl; ++i) {
            const double nr = (double)l.nbrow(i), row = nu + nr * cols * n / 16384.;
            if (sum > 0 && sum + row > most) { parts.push_back({k, i0, i, 0, nu}); sum = 0; i0 = i; }
            if (row <= most) { sum += row; continue; }
            int j0 = 0;                          /* one block row is too much: divide it by columns */
            double part = 0;
            for (int j = 0; j < nu; ++j) {
                const double c = sluLvlPairCost(nr, (double)u.nbcol(j), n);
                if (part > 0 && part + c > most) { parts.push_back({k, i, i + 1, j0, j}); part = 0; j0 = j; }
                part += c;
            }
            parts.push_back({k, i, i + 1, j0, nu});
            i0 = i + 1;
        }
        if (i0 < nl) parts.push_back({k, i0, nl, 0, nu});
    }
    return any;
}
