// Single-rank MI300A: the host panels are already in the final, GPU-visible
// layout. Commit complete supernodes in forest order until rocBLAS is ready.
// Only this thread updates ancestors. GPU work starts after this function.
#pragma once
#ifdef SLU_MI300A
extern "C" int slu_warm_active(void);
extern "C" int slu_warm_pending(void);
extern "C" void slu_warm_join(void);

static inline void sluWarmPrefix(xLUstruct_t<double> &lu, sForest_t *forest)
{
    const int limit = 8;  /* elimination-tree levels */
    auto &topo = forest->topoInfo;
    std::vector<double> tmp;
    // Keep the root on the normal path. Check readiness between nodes so a
    // wide leaf level never ties up the CPU once the helper has finished.
    for (int_t lvl = 0; lvl < limit && lvl + 1 < topo.numLvl; ++lvl) {
        const int_t end = topo.eTreeTopLims[lvl+1];
        for (int_t j = topo.eTreeTopLims[lvl]; j < end; ++j) {
            if (!slu_warm_pending()) return;
            int_t k = forest->nodeList[j], w = lu.supersize(k);
            auto &l = lu.lPanelVec[k];
            auto &u = lu.uPanelVec[k];
            if (l.isEmpty() || !l.haveDiag()) return;
            int_t m = l.nzrows() - w, n = u.isEmpty() ? 0 : u.nzcols();
            // Bound temporary storage and the maximum indivisible update.
            if (w > 128 || m > 2048 || n > 2048 || (double)m*n*w > 16000000) return;
            l.diagFactor(k, lu.dFBufs[0]->BlockUFactor, w, lu.thresh, lu.xsup,
                         lu.options, lu.stat, lu.info);
            if (n) u.panelSolve(w, l.blkPtr(0), l.LDA());
            if (m) l.panelSolve(w, l.blkPtr(0), l.LDA());
            // xgstrf2 already counts the diagonal LU; only add both TRSMs.
            lu.stat->ops[FACT] += (double)w*w*(m+n);
            if (m && n) {
                if (tmp.size() < (size_t)m*n) tmp.resize((size_t)m*n);
                superlu_gemm<double>("N", "N", m, n, w, 1., l.blkPtr(1), l.LDA(),
                                     u.blkPtr(0), u.LDA(), 0., tmp.data(), m);
                lu.stat->ops[FACT] += 2.0*m*n*w;
                for (int_t i = 1; i < l.nblocks(); ++i)
                    for (int_t b = 0; b < u.nblocks(); ++b)
                        lu.dScatter(l.nbrow(i), u.nbcol(b), l.gid(i), u.gid(b),
                                    tmp.data() + (l.stRow(i)-w) + (size_t)m*u.stCol(b),
                                    m, l.rowList(i), u.colList(b));
                ++lu.cpuSchur;
            }
            ++lu.cpuPanels;
            lu.warmNodes = j+1;
        }
    }
}
#endif
