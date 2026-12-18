// Level-ordered factorization loop, included in dsparseTreeFactorGPU (kernels: slu_lvl.cuh).
// One process per 2D layer and shared panels only; otherwise the usual pipeline runs.
// Per elimination-tree level:
//   1. if the level has supernodes that are not batched and asynchronous GPU work may still
//      write to panels, synchronize the device (the CPU panel path does not do it itself);
//   2. batched supernodes: one panel launch per width class, then one Schur launch, all on
//      stream 0 (stream order = dependency order), without a host synchronization;
//   3. the other supernodes, one by one: panel (dDFactPSolveGPU), then the full Schur update.
// Levels are processed in order, so the panels of a level have received every descendant update
// before they are factored. The first level with too few small supernodes, and all levels above
// it, are left to the look-ahead pipeline.
    if constexpr (std::is_same<Ftype, double>::value) {
        bool lvlOk = sluLvlOn() && Pr * Pc == 1 && nnodes > 0 && A_gpu.maxSuperSize <= SLU_LVL_NT;
        if (lvlOk) {
            xlpanel_t<Ftype> &first = lPanelVec[g2lCol(perm_c_supno[0])];
            lvlOk = !first.isEmpty() && first.gpuPanel.val == first.val;
        }
        if ((warmNodes || leafPanels) && !lvlOk) ABORT("Early panels need the level loop");
        if (lvlOk) {
            gpuStream_t s0 = A_gpu.cuStreams[0];
            /* node lists: plain host memory read by the GPU; each level writes its own
               segment, so entries in flight are never overwritten */
            int_t *hNodes = (int_t *)malloc(sizeof(int_t) * (size_t)nnodes + 64);
            if (!hNodes) ABORT("Malloc fails for hNodes[]");
            static int *tiny = nullptr;
            if (!tiny) { gpuErrchk(hipHostMalloc((void **)&tiny, sizeof(int), hipHostMallocCoherent)); *tiny = 0; }
            const int tiny0 = *tiny;
            const int replaceTiny = (options->ReplaceTinyPivot == YES) ? 1 : 0;
            size_t used = 0;
            long nLevels = 0, nParts = 0;
            std::vector<std::vector<sluLvlPart>> lvlParts;   /* read by the GPU until the synchronization below */
            std::vector<int_t> cls[3], rest;   /* width <= 16, 32, 64; not batched */
            bool handoff = false;
            for (int_t lvl = 0; lvl < maxTopoLevel; ++lvl) {
                int_t kb = eTreeTopLims[lvl], ke = eTreeTopLims[lvl + 1];
                if (ke <= warmNodes) continue;
                // Finish a level that the CPU has started here. The pipeline
                // can only start at an untouched level.
                bool partial = kb < warmNodes;
                if (partial) kb = warmNodes;
                cls[0].clear(); cls[1].clear(); cls[2].clear(); rest.clear();
                for (int_t j = kb; j < ke; ++j) {
                    int_t k = perm_c_supno[j];
                    xlpanel_t<Ftype> &lp = lPanelVec[g2lCol(k)];
                    xupanel_t<Ftype> &up = uPanelVec[g2lRow(k)];
                    int n = SuperSize(k);
                    if (!lp.isEmpty() && sluLvlEligible(n, lp.nzrows(), up.isEmpty() ? 0 : up.nzcols()))
                        cls[n <= 16 ? 0 : (n <= 32 ? 1 : 2)].push_back(k);
                    else
                        rest.push_back(k);
                }
                size_t nel = cls[0].size() + cls[1].size() + cls[2].size();
                const bool factored = lvl == 0 && leafPanels;   /* panels done during the distribution */
                if (factored && (warmNodes || nel != (size_t)leafPanels || nel < SLU_LVL_MINB))
                    ABORT("Leaf panels do not match the first level");
                if (nel < SLU_LVL_MINB && !partial) {
                    lvlK0 = kb; lvlL0 = lvl; handoff = true; break;
                }
                if (nel < SLU_LVL_MINB) {
                    for (auto &c : cls) rest.insert(rest.end(), c.begin(), c.end());
                    nel = 0;
                }
                if (!rest.empty() && slu_gpu_scatter_pending) {
                    gpuErrchk(gpuDeviceSynchronize());
                    slu_gpu_scatter_pending = false;
                }
                if (nel > 0) {
                    int_t *seg = hNodes + used;
                    size_t cnt = 0;
                    const int width[3] = {16, 32, 64};
                    for (int c = 0; c < 3; c++) {
                        if (cls[c].empty()) continue;
                        std::copy(cls[c].begin(), cls[c].end(), seg + cnt);
                        if (!factored)
                            sluLvlLaunchPanels(width[c], (int)cls[c].size(), dA_gpu, seg + cnt, (double)thresh,
                                               replaceTiny, tiny, s0);
                        cnt += cls[c].size();
                    }
                    std::vector<sluLvlPart> part;
                    if (sluLvlSplitMost() > 0 && sluLvlSplit(*this, seg, cnt, sluLvlSplitMost(), part)) {
                        nParts += part.size();
                        lvlParts.push_back(std::move(part));
                        sluLvlLaunchParts((int)lvlParts.back().size(), A_gpu.maxSuperSize, dA_gpu,
                                          lvlParts.back().data(), s0);
                    } else
                        sluLvlLaunchSchur((int)cnt, A_gpu.maxSuperSize, dA_gpu, seg, s0);
                    slu_gpu_scatter_pending = true;
                    used += cnt;
                    nLevels++;
                    for (size_t q = 0; q < cnt; q++) {   /* same operation counts as the other path */
                        int_t k = seg[q];
                        xlpanel_t<Ftype> &lp = lPanelVec[g2lCol(k)];
                        xupanel_t<Ftype> &up = uPanelVec[g2lRow(k)];
                        double n = SuperSize(k), rows = lp.nzrows(), cols = up.isEmpty() ? 0 : up.nzcols();
                        stat->ops[FACT] += 2.0 / 3.0 * n * n + n * n * cols + n * n * rows;
                        stat->ops[FACT] += 2.0 * (rows - n) * cols * n + (rows - n) * cols;
                    }
                }
                for (int_t k : rest) {
                    dDFactPSolveGPU(k, 0, dFBufs);
                    if (UidxSendCounts[k] > 0 && LidxSendCounts[k] > 0) {
                        xlpanel_t<Ftype> &lp = lPanelVec[g2lCol(k)];
                        xupanel_t<Ftype> &up = uPanelVec[g2lRow(k)];
                        dSchurCompUpLimitedMem(0, 1, lp.nblocks(), 0, up.nblocks(), k, lp, up);
                    }
                }
            }
            gpuErrchk(gpuDeviceSynchronize());
            slu_gpu_scatter_pending = false;
            stat->TinyPivots += *tiny - tiny0;
            free(hNodes);
            if (!iam && options->PrintStat == YES)
                printf("MI300A level batching: %zu of %ld supernodes in %ld levels, first %ld on the CPU, %ld split workgroups\n",
                       used, (long)nnodes, nLevels, (long)warmNodes, nParts);
            if (!handoff) return 0;
        }
    }
