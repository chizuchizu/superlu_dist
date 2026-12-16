// Factor the leaf panels on the GPU while the CPU still fills the other columns
// (interface: slu_leaf_pipe.h). Included at the end of LUgpuCHandle_interface_impl.cu.
#pragma once
#include "slu_leaf_pipe.h"
struct sluLeafDesc {
    double *l, *u;
    int w, rows, cols;
};
struct sluLeafStorage : sluPrepared<double> {
    std::vector<sluLeafDesc> desc;
    int_t bounds[4] = {};
};

extern "C" dLUgpu_Handle slu_create_prepared(int_t ns, int_t ldt, dLUstruct_t *lu,
    gridinfo3d_t *grid, SCT_t *sct, superlu_dist_options_t *opt, SuperLUStat_t *stat,
    int *info, slu_leaf_pipe *pipe)
{
    auto *p = static_cast<sluLeafStorage *>(pipe->prepared);
    auto *instance = new xLUstruct_t<double>(ns, ldt, lu->trf3Dpart, lu, grid, sct,
                                             opt, stat, pipe->thresh, info, p, pipe->shared_u);
    instance->distLeafWidth = pipe->dist_width;
    delete p;  // the panel arrays and their flat allocations now belong to instance
    pipe->prepared = nullptr;
    return reinterpret_cast<dLUgpu_Handle>(instance);
}

extern "C" void slu_leaf_plan(slu_leaf_pipe *pipe, dLUstruct_t *lu, int_t ns,
                              int_t *rows, int_t *blocks, int_t **Uidx,
                              superlu_dist_options_t *opt)
{
    if (!sluEnvInt("SLU_PIPE_LEAVES", 0)) return;
    auto *part = lu->trf3Dpart;
    auto *f = part->sForests[part->myTreeIdxs[0]];
    if (!sluLvlOn() || sp_ienv_dist(3, opt) > SLU_LVL_NT ||
        part->myZeroTrIdxs[0] || !f || f->nNodes != ns || f->topoInfo.numLvl < 2) return;
    for (int_t k = 0; k < ns; ++k)
        if (part->superGridMap[k] == NOT_IN_GRID || !blocks[k]) return;

    auto *xsup = lu->Glu_persist->xsup;
    auto *p = new sluLeafStorage;
    p->sharedU = pipe->shared_u;
    p->lo.resize(ns+1); p->uo.resize(ns+1); p->vo.resize(ns+1);
    std::vector<int_t> cols(ns, 0);
    // The same flat layout as in the xLUstruct_t constructor. Width is determined by the nonempty
    // skyline segments, independently of the numerical values.
    sluParFor(ns, 256, true, [&](long k) {
        p->lo[k+1] = LPANEL_HEADER_SIZE + 2*blocks[k] + 1 + rows[k];
        auto *u = Uidx[k];
        if (!u) return;
        int_t q = BR_HEADER, n = 0;
        if (p->sharedU) {
            cols[k] = u[1] / SuperSize(k);
            p->uo[k+1] = UPANEL_HEADER_SIZE + 2*u[0] + 1 + cols[k];
            return;
        }
        for (int_t b = 0; b < u[0]; ++b) {
            int_t width = SuperSize(u[q]);
            q += UB_DESCRIPTOR;
            for (int_t c = 0; c < width; ++c) n += u[q+c] != xsup[k+1];
            q += width;
        }
        cols[k] = n;
        p->uo[k+1] = UPANEL_HEADER_SIZE + 2*u[0] + 1 + n;
        p->vo[k+1] = (size_t)n * SuperSize(k);
    });
    for (int_t k = 0; k < ns; ++k) {
        p->lo[k+1] += p->lo[k]; p->uo[k+1] += p->uo[k]; p->vo[k+1] += p->vo[k];
    }
    p->l = new xlpanel_t<double>[ns];
    p->u = new xupanel_t<double>[ns];
    p->lidx = (int_t *)SUPERLU_MALLOC(sizeof(int_t)*(p->lo[ns]+1));
    p->uidx = (int_t *)SUPERLU_MALLOC(sizeof(int_t)*(p->uo[ns]+1));
    p->uval = p->sharedU ? nullptr : (double *)SUPERLU_MALLOC(sizeof(double)*(p->vo[ns]+1));
    if (!p->lidx || !p->uidx || (!p->sharedU && !p->uval)) ABORT("Leaf panel allocation failed");
    pipe->prepared = p;

    // While rocBLAS is still loading, the CPU factors the first supernodes instead.
    if (slu_warm_pending()) return;
    // Same eligibility as slu_lvl_loop.inc. Keep the other columns in
    // descending order to start larger tasks early on the OpenMP workers.
    std::vector<unsigned char> selected(ns, 0);
    for (int_t j = 0; j < f->topoInfo.eTreeTopLims[1]; ++j) {
        int_t k = f->nodeList[j], w = SuperSize(k);
        if (sluLvlEligible(w, rows[k], cols[k]))
            ++p->bounds[selected[k] = (w <= 16 ? 1 : w <= 32 ? 2 : 3)];
    }
    for (int c = 1; c <= 3; ++c) p->bounds[c] += p->bounds[c-1];
    if (p->bounds[3] < SLU_LVL_MINB) return;
    auto *order = (int_t *)malloc(sizeof(int_t)*ns);
    if (!order) return;
    int_t next[4] = {ns, 0, p->bounds[1], p->bounds[2]};
    for (int_t k = 0; k < ns; ++k)
        order[selected[k] ? next[selected[k]]++ : --next[0]] = k;
    pipe->order = order;
    pipe->count = p->leaves = p->bounds[3];
    p->desc.resize(pipe->count);
}

// One CPU worker owns each column. The first batch becomes immutable on
// the CPU before launch; subsequent workers write disjoint storage.
extern "C" void slu_leaf_pack(slu_leaf_pipe *pipe, int_t j, int_t k, int_t *xsup,
                              int_t *li, double *lv, int_t *ui, double *uv)
{
    auto *p = static_cast<sluLeafStorage *>(pipe->prepared);
    p->l[k] = xlpanel_t<double>(k, li, lv, xsup, 1, p->lidx + p->lo[k]);
    double *values = p->sharedU ? uv : p->uval + p->vo[k];
    if (ui) p->u[k] = xupanel_t<double>(k, ui, uv, xsup, p->uidx + p->uo[k], values);
    if (j < pipe->count)
        p->desc[j] = {lv, values, (int)SuperSize(k), (int)li[1],
                      ui ? (int)p->u[k].nzcols() : 0};
}

// No scatter here: ancestors can still be receiving values from the CPU.
template <int W>
__global__ __launch_bounds__(SLU_LVL_NT) void sluLeafPanel_kernel(
    const sluLeafDesc *desc, double thresh, int replace, int *tiny)
{
    __shared__ double a[W][W+1];
    auto d = desc[blockIdx.x];
    sluFactorL<W>(d.l, d.w, d.rows, a, thresh, replace, tiny);
    for (int c = threadIdx.x; c < d.cols; c += blockDim.x) {
        auto *b = d.u + (size_t)c*d.w;
        for (int j = 0; j < d.w; ++j) {
            double v = b[j];
            for (int i = j+1; i < d.w; ++i) b[i] -= a[j][i]*v;
        }
    }
}

extern "C" void slu_leaf_launch(slu_leaf_pipe *pipe, int replace)
{
    auto *p = static_cast<sluLeafStorage *>(pipe->prepared);
    for (int c = 0; c < 3; ++c) {
        auto *d = p->desc.data() + p->bounds[c];
        int n = p->bounds[c+1] - p->bounds[c];
        if (!n) continue;
#define SLU_LEAF_LAUNCH(W) sluLeafPanel_kernel<W><<<n, SLU_LVL_NT, 0, hipStreamPerThread>>>(d, pipe->thresh, replace, &pipe->tiny)
        if (c == 0) SLU_LEAF_LAUNCH(16);
        else if (c == 1) SLU_LEAF_LAUNCH(32);
        else SLU_LEAF_LAUNCH(64);
#undef SLU_LEAF_LAUNCH
        gpuErrchk(hipGetLastError());
    }
}

extern "C" void slu_leaf_finish(slu_leaf_pipe *pipe)
{
    gpuErrchk(hipStreamSynchronize(hipStreamPerThread));
    free(pipe->order);
    pipe->order = nullptr;
}

// Depth-one grid: the diagonal owner also owns part of the L column and
// U row. Solve both locally, exchange only the little diagonal factors, then
// solve the other ranks' parts. No Schur writes until all L columns exist.
struct sluGridLeaf {
    double *l, *u, *diag;
    int w, rows, cols;
};
struct sluGridBatch {
    std::vector<sluGridLeaf> owned, other;
    std::vector<int> count, offset;
    std::vector<int> warmSlot, done;
    std::vector<double> diagonal;
    std::vector<int_t> order;
};

extern "C" void slu_dist_plan(slu_leaf_pipe *pipe, dLUstruct_t *lu, gridinfo_t *grid,
                             int_t ns, int_t *rows, double **lv, int_t **ui, double **uv)
{
    auto *part = lu->trf3Dpart;
    auto *f = part->sForests[part->myTreeIdxs[0]];
    auto *xsup = lu->Glu_persist->xsup;
    const int me = grid->iam, np = grid->nprow * grid->npcol;
    constexpr int width = 32;
    int_t n = f && f->nNodes == ns && f->topoInfo.numLvl > 1 &&
              !part->myZeroTrIdxs[0] ? f->topoInfo.eTreeTopLims[1] : 0;
    auto owner = [&](int_t k) { return PNUM(PROW(k,grid), PCOL(k,grid), grid); };
    // Each rank has the same depth-one forest and xsup. Keep a bounded
    // receive buffer (<=256 MiB/rank), with MPI displacements in doubles.
    long long total = 0;
    int valid = n > 0;
    for (int_t j = 0; j < n; ++j) {
        int_t k = f->nodeList[j], w = SuperSize(k);
        if (w > width) continue;
        total += w*w;
        if (owner(k) == me && (!lv[LBj(k,grid)] || rows[LBj(k,grid)] < w)) valid = 0;
    }
    valid = valid && total > 0 && total <= (1LL<<25);
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, grid->comm);
    if (!valid) return;

    auto *b = new sluGridBatch;
    b->count.resize(np); b->offset.resize(np);
    b->diagonal.resize(total);
    std::vector<unsigned char> selected(ns);
    for (int_t j = 0; j < n; ++j) {
        int_t k = f->nodeList[j], w = SuperSize(k);
        if (w > width) continue;
        selected[k] = 1;
        b->count[owner(k)] += w*w;
        b->order.push_back(k);
    }
    pipe->count = b->order.size();
    for (int i = 1; i < np; ++i) b->offset[i] = b->offset[i-1] + b->count[i-1];
    // Only a diagonal owner can start LU without a message. Reserve
    // alternate leaves for the GPU so it can overlap the remaining fill.
    const bool warm = sluEnvInt("SLU_OVERLAP_WARM", 0);
    if (warm) b->warmSlot.assign(pipe->count, -1);
    auto next = b->offset;
    int_t pos = -1;
    for (int_t k : b->order) {
        ++pos;
        int root = owner(k), w = SuperSize(k);
        int_t l = LBj(k,grid), u = LBi(k,grid);
        bool hasL = PCOL(k,grid) == MYCOL(me,grid) && lv[l];
        bool hasU = PROW(k,grid) == MYROW(me,grid) && ui[u];
        double *d = b->diagonal.data() + next[root];
        next[root] += w*w;
        if (!hasL && !hasU) continue;
        sluGridLeaf item{hasL ? lv[l] : nullptr, hasU ? uv[u] : nullptr, d,
                         w, hasL ? (int)rows[l] : 0, hasU ? (int)(ui[u][1]/w) : 0};
        if (warm && root == me && b->owned.size() % 2 == 1)
            b->warmSlot[pos] = (int)b->owned.size();
        (root == me ? b->owned : b->other).push_back(item);
    }
    if (warm) b->done.assign(b->owned.size(), -1);
    for (int_t k = ns; k > 0; --k)
        if (!selected[k-1]) b->order.push_back(k-1);
    pipe->order = b->order.data();
    pipe->distributed = b;
    pipe->dist_width = width;
}

// Called by the worker that just filled the local L column. The U row
// is already packed. No ancestor or remote panel is touched here.
extern "C" void slu_dist_warm(slu_leaf_pipe *pipe, int_t pos, int replace)
{
    auto *b = static_cast<sluGridBatch *>(pipe->distributed);
    if (b->warmSlot.empty()) return;
    int slot = b->warmSlot[pos];
    if (slot < 0 || !slu_warm_pending()) return;
    const auto &d = b->owned[slot];
    const int n = d.w;
    int tiny = 0;
    // Same column-major no-pivot LU and pivot rule as sluFactorL. Eliminate
    // below the diagonal block at the same time (right triangular solve).
    for (int j = 0; j < n; ++j) {
        double *col = d.l + (size_t)j*d.rows;
        double pivot = col[j];
        if (pivot == 0.0 || (replace && fabs(pivot) < pipe->thresh)) {
            col[j] = pivot < 0 ? -pipe->thresh : pipe->thresh;
            ++tiny;
        }
        for (int i = j+1; i < d.rows; ++i) col[i] /= col[j];
        for (int k = j+1; k < n; ++k) {
            double *dst = d.l + (size_t)k*d.rows;
            for (int i = j+1; i < d.rows; ++i) dst[i] -= col[i]*dst[j];
        }
        for (int i = 0; i < n; ++i) d.diag[j*n+i] = col[i];
    }
    for (int c = 0; c < d.cols; ++c) {
        double *u = d.u + (size_t)c*n;
        for (int j = 0; j < n; ++j)
            for (int i = j+1; i < n; ++i) u[i] -= d.diag[j*n+i]*u[j];
    }
    b->done[slot] = tiny;
}

template<bool Owner>
__global__ __launch_bounds__(SLU_LVL_NT) void sluGridLeaf_kernel(
    const sluGridLeaf *items, double thresh, int replace, int *tiny)
{
    auto d = items[blockIdx.x];
    __shared__ double a[32][33];
    const int n = d.w, tid = threadIdx.x;
    if constexpr (Owner) {
        sluFactorL<32>(d.l, n, d.rows, a, thresh, replace, tiny);
        for (int i = tid; i < n*n; i += blockDim.x) d.diag[i] = a[i/n][i%n];
    } else {
        for (int i = tid; i < n*n; i += blockDim.x) a[i/n][i%n] = d.diag[i];
        __syncthreads();
        // The diagonal block is on another process row. Solve from row 0.
        for (int r = tid; r < d.rows; r += blockDim.x) {
            for (int j = 0; j < n; ++j) {
                double v = d.l[(size_t)j*d.rows+r] / a[j][j];
                d.l[(size_t)j*d.rows+r] = v;
                for (int c = j+1; c < n; ++c) d.l[(size_t)c*d.rows+r] -= v*a[c][j];
            }
        }
    }
    for (int c = tid; c < d.cols; c += blockDim.x) {
        double *u = d.u + (size_t)c*n;
        for (int j = 0; j < n; ++j) {
            double v = u[j];
            for (int i = j+1; i < n; ++i) u[i] -= a[j][i]*v;
        }
    }
}

extern "C" void slu_dist_launch(slu_leaf_pipe *pipe, int replace)
{
    auto *b = static_cast<sluGridBatch *>(pipe->distributed);
    // The first fill barrier publishes all CPU results. Compact the GPU
    // list without moving the factor data or changing MPI displacements.
    if (!b->done.empty()) {
        size_t next = 0;
        for (size_t i = 0; i < b->owned.size(); ++i) {
            if (b->done[i] < 0) b->owned[next++] = b->owned[i];
            else pipe->tiny += b->done[i];
        }
        b->owned.resize(next);
    }
    if (!b->owned.empty()) {
        sluGridLeaf_kernel<true><<<b->owned.size(), SLU_LVL_NT, 0, hipStreamPerThread>>>(
            b->owned.data(), pipe->thresh, replace, &pipe->tiny);
        gpuErrchk(hipGetLastError());
    }
}

extern "C" void slu_dist_finish(slu_leaf_pipe *pipe, gridinfo_t *grid)
{
    auto *b = static_cast<sluGridBatch *>(pipe->distributed);
    gpuErrchk(hipStreamSynchronize(hipStreamPerThread));
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, b->diagonal.data(), b->count.data(),
                   b->offset.data(), MPI_DOUBLE, grid->comm);
    if (!b->other.empty()) {
        sluGridLeaf_kernel<false><<<b->other.size(), SLU_LVL_NT, 0, hipStreamPerThread>>>(
            b->other.data(), 0., 0, nullptr);
        gpuErrchk(hipGetLastError());
        gpuErrchk(hipStreamSynchronize(hipStreamPerThread));
    }
    delete b;
    pipe->distributed = nullptr;
    pipe->order = nullptr;
}
