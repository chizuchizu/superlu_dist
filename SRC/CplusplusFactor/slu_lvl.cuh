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

/* One workgroup per supernode k = nodes[blockIdx.x]: for every block pair (i >= 1 of L, j of U)
   the product L_i * U_j (n inner terms) is computed element by element and subtracted from the
   destination block with atomics; the row/column maps are the ones of scatterGPU_dev. */
__global__ __launch_bounds__(SLU_LVL_NT) void sluLvlSchur_kernel(xLUstructGPU_t<double> *dA, const int_t *nodes)
{
    const int k = (int)nodes[blockIdx.x];
    xlpanelGPU_t<double> lpanel = dA->lPanelVec[dA->g2lCol(k)];
    xupanelGPU_t<double> upanel = dA->uPanelVec[dA->g2lRow(k)];
    if (upanel.isEmpty()) return;
    const int nlb = (int)lpanel.nblocks(), nub = (int)upanel.nblocks();
    const int n = (int)dA->supersize(k), ldl = (int)lpanel.LDA(), ldu = (int)upanel.LDA();
    const int tid = threadIdx.x, nt = blockDim.x;
    const int maxSuperSize = dA->maxSuperSize;
    extern __shared__ int sluLvlSh[];
    int *rowS2D = sluLvlSh, *colS2D = rowS2D + maxSuperSize, *dstIdx = colS2D + maxSuperSize;

    for (int ii = 1; ii < nlb; ++ii) {
        const int gi = (int)lpanel.gid(ii);
        const int nrows = (int)lpanel.nbrow(ii);
        const double *Lb = lpanel.blkPtr(ii);
        for (int jj = 0; jj < nub; ++jj) {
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
