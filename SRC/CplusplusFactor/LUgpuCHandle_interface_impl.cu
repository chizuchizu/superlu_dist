
#include "superlu_upacked.h"
// #include "lupanels.hpp"
#include "xlupanels.hpp"
#include "lupanels_impl.hpp"
#include "pdgstrf3d_upacked_impl.hpp" //unneeded?

#ifdef SLU_MI300A
#include <algorithm>
#include <system_error>
/* Warm-up thread (SLU_LVL_FIX=1). The first rocBLAS calls of a process load their kernels and
   take a few tenths of a second, which used to fall on the first GPU panel. This helper does the
   same kinds of calls on small dummy matrices while the main thread works on the symbolic
   factorization and the distribution. It also makes the streams and handles for
   setLUstruct_GPU. It never touches solver data. The main thread joins it before the GPU set-up. */
__global__ void slu_warm_kernel(int *p) { if (p) *p = 0; }
static std::thread *sluWarmThread = nullptr;  /* only the main thread reads or changes this */
static std::atomic<bool> sluWarmDone{true};
static int sluWarmPool = 0;
static std::vector<hipStream_t> sluWarmStreams;
static std::vector<hipblasHandle_t> sluWarmHandles;
extern "C" int slu_warm_active(void) { return sluWarmThread != nullptr; }
extern "C" int slu_warm_pending(void)
{
    return !sluWarmDone.load(std::memory_order_acquire);
}

static void sluWarmBody(int dev, int masterCpu)
{
    sluPinAway(masterCpu);
    hipSetDevice(dev);
    hipblasHandle_t h;
    hipStream_t s;
    hipblasCreate(&h);
    hipStreamCreateWithFlags(&s, hipStreamNonBlocking);
    hipblasSetStream(h, s);
    const int N = 256;
    const size_t bytes = sizeof(double) * N * N;
    std::vector<double> unit((size_t)N * N, 0.0);
    for (int i = 0; i < N; i++) unit[(size_t)i * N + i] = 1.0;
    double *A, *B, *C;
    hipMalloc(&A, bytes);
    hipMalloc(&B, bytes);
    hipMalloc(&C, bytes);
    hipMemcpy(A, unit.data(), bytes, hipMemcpyHostToDevice);
    hipMemcpy(B, unit.data(), bytes, hipMemcpyHostToDevice);
    hipMemset(C, 0, bytes);
    hipStreamSynchronize(s);
    double one = 1.0, zero = 0.0, mone = -1.0;
    for (int m : {8, 64, 256}) {
        hipblasDtrsm(h, HIPBLAS_SIDE_RIGHT, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_N, HIPBLAS_DIAG_NON_UNIT,
                     N, m, &one, A, N, B, N);
        hipblasDtrsm(h, HIPBLAS_SIDE_LEFT, HIPBLAS_FILL_MODE_LOWER, HIPBLAS_OP_N, HIPBLAS_DIAG_UNIT,
                     m, N, &one, A, N, B, N);
    }
    hipStreamSynchronize(s);
    const int gm[4][3] = {{8, 8, 8}, {64, 64, 32}, {256, 128, 64}, {256, 256, 256}};
    for (auto &g : gm)
        hipblasDgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, g[0], g[1], g[2], &one, A, N, B, N, &zero, C, N);
    hipblasDgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, 128, 128, 128, &mone, A, N, B, N, &one, C, N);
    hipStreamSynchronize(s);
    hipLaunchKernelGGL(slu_warm_kernel, dim3(1), dim3(1), 0, s, (int *)nullptr);
    hipStreamSynchronize(s);
    sluWarmStreams.resize(sluWarmPool); sluWarmHandles.resize(sluWarmPool);
    for (auto &q : sluWarmStreams) hipStreamCreate(&q);
    for (auto &q : sluWarmHandles) hipblasCreate(&q);
    hipFree(A); hipFree(B); hipFree(C);
    hipblasDestroy(h);
    hipStreamDestroy(s);
    sluWarmDone.store(true, std::memory_order_release);
}

extern "C" {
    int slu_warm_enabled(void) { return sluParSetup(); }
    void slu_warm_start(int nstreams)
    {
        if (sluWarmThread) return;
        sluWarmPool = nstreams < 0 ? 0 : 3 * std::min(nstreams, MAX_CUDA_STREAMS);  /* 3 per look-ahead stream */
        int dev = 0;
        hipGetDevice(&dev);
        sluWarmDone.store(false, std::memory_order_release);
        sluWarmThread = new std::thread(sluWarmBody, dev, sched_getcpu());
    }
    void slu_warm_join(void)
    {
        if (!sluWarmThread) return;
        sluWarmThread->join();
        delete sluWarmThread;
        sluWarmThread = nullptr;
        sluPoolStreams.insert(sluPoolStreams.end(), sluWarmStreams.begin(), sluWarmStreams.end());
        sluPoolHandles.insert(sluPoolHandles.end(), sluWarmHandles.begin(), sluWarmHandles.end());
        sluWarmStreams.clear(); sluWarmHandles.clear();
    }
    /* end of pdgssvx3d: destroy the streams and handles that were not used */
    void slu_warm_release(void)
    {
        for (auto s : sluPoolStreams) hipStreamDestroy(s);
        for (auto h : sluPoolHandles) hipblasDestroy(h);
        sluPoolStreams.clear(); sluPoolHandles.clear();
    }
}
#endif


extern "C"
{

    dLUgpu_Handle dCreateLUgpuHandle(int_t nsupers, int_t ldt_, dtrf3Dpartition_t *trf3Dpartition,
                                     dLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
                                     SCT_t *SCT_, superlu_dist_options_t *options_, SuperLUStat_t *stat,
                                     double thresh_, int *info_)
    {
#if (DEBUGlevel >= 1)
        CHECK_MALLOC(grid3d->iam, "Enter createLUgpuHandle");
#endif

        xLUstruct_t<double> *instance = new xLUstruct_t<double>(nsupers, ldt_, trf3Dpartition,
                                                                    LUstruct, grid3d,
                                                                    SCT_, options_, stat,
                                                                    thresh_, info_);

        return reinterpret_cast<dLUgpu_Handle>(instance);

#if (DEBUGlevel >= 1)
        CHECK_MALLOC(grid3d->iam, "Exit createLUgpuHandle");
#endif
    }

    void dDestroyLUgpuHandle(dLUgpu_Handle LuH)
    {
	// printf("\t... before delete luH\n"); fflush(stdout);

        delete reinterpret_cast<xLUstruct_t<double> *>(LuH);
	
        // printf("\t... after delete luH\n"); fflush(stdout);
    }

    // I think the following is not used 
    int dGatherFactoredLU3Dto2D(dLUgpu_Handle LuH);

    int dCopyLUGPU2Host(dLUgpu_Handle LuH, dLUstruct_t *LUstruct)
    {
        
        xLUstruct_t<double> *LU_v1 = reinterpret_cast<xLUstruct_t<double> *>(LuH);
        double tXferGpu2Host = SuperLU_timer_();
        if (LU_v1->superlu_acc_offload)
        {
#if defined(HAVE_CUDA) || defined(HAVE_HIP)
            gpuStreamSynchronize(LU_v1->A_gpu.cuStreams[0]); // in theory I don't need it
            LU_v1->copyLUGPUtoHost();
#endif
        }

        LU_v1->packedU2skyline(LUstruct);
        tXferGpu2Host = SuperLU_timer_() - tXferGpu2Host;
#if ( PRNTlevel >= 1 )	
        printf("Time to send data back= %g\n", tXferGpu2Host);
#endif
        return 0;
    }

    int pdgstrf3d_LUv1(dLUgpu_Handle LUHand) // pdgstrf3d_Upacked 
    {
        xLUstruct_t<double> *LU_v1 = reinterpret_cast<xLUstruct_t<double> *>(LUHand);
        return LU_v1->pdgstrf3d();
        
    }


#ifdef SLU_MI300A
    int_t *slu_grid_trs(int_t, dLUstruct_t *, gridinfo_t *);
    float slu_finish_dist(superlu_dist_options_t *, int_t, dLUstruct_t *, gridinfo_t *, int_t *);

    // Factor while a worker thread builds the metadata that only the solve needs.
    // The handle owns all factorization descriptors. Only the worker uses Llu's
    // column links and trees. Both threads read the immutable structure, and only
    // the factorization changes the numerical values.
    float slu_factor_with_dist(dLUgpu_Handle handle, superlu_dist_options_t *options,
                               int_t n, dLUstruct_t *lu, gridinfo_t *grid)
    {
        int cpu = sched_getcpu();
        float mem = 0;
        // Isolate solve Allgathers from factorization broadcasts. The tree
        // objects retain grid->comm for later solves, so only duplicate the
        // transient row and column communicators used by their construction.
        gridinfo_t solveGrid = *grid;
        int_t *extrema = slu_grid_trs(n, lu, grid);
        const bool distributed = !extrema && (grid->nprow > 1 || grid->npcol > 1);
        if (distributed) {
            MPI_Comm_dup(grid->rscp.comm, &solveGrid.rscp.comm);
            MPI_Comm_dup(grid->cscp.comm, &solveGrid.cscp.comm);
        }
        std::thread worker;
        try {
            worker = std::thread([&]() {
                sluPinAway(cpu);
                mem = slu_finish_dist(options, n, lu, &solveGrid, extrema);
            });
        } catch (const std::system_error &) {  // no thread: one after the other
            mem = slu_finish_dist(options, n, lu, &solveGrid, extrema);
        }
        pdgstrf3d_LUv1(handle);
        if (worker.joinable()) worker.join();
        if (distributed) {
            MPI_Comm_free(&solveGrid.rscp.comm);
            MPI_Comm_free(&solveGrid.cscp.comm);
        }
        return mem;
    }
#endif

    // Single precision:
    sLUgpu_Handle sCreateLUgpuHandle(int_t nsupers, int_t ldt_, strf3Dpartition_t *trf3Dpartition,
                                     sLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
                                     SCT_t *SCT_, superlu_dist_options_t *options_, SuperLUStat_t *stat,
                                     float thresh_, int *info_)
    {
        #if (DEBUGlevel >= 1)
        CHECK_MALLOC(grid3d->iam, "Enter createLUgpuHandle");
        #endif

        xLUstruct_t<float> *instance = new xLUstruct_t<float>(nsupers, ldt_, trf3Dpartition,
                                                                    LUstruct, grid3d,
                                                                    SCT_, options_, stat,
                                                                    thresh_, info_);
        
        return reinterpret_cast<sLUgpu_Handle>(instance);
    }

    void sDestroyLUgpuHandle(sLUgpu_Handle LuH)
    {
        //printf("\t... before delete luH\n"); fflush(stdout);
        delete reinterpret_cast<xLUstruct_t<float> *>(LuH);
	
	// printf("\t... after delete luH\n"); fflush(stdout);
    }

    // I think the following is not used
    int sGatherFactoredLU3Dto2D(sLUgpu_Handle LuH);

    int sCopyLUGPU2Host(sLUgpu_Handle LuH, sLUstruct_t *LUstruct)
    {
        
        xLUstruct_t<float> *LU_v1 = reinterpret_cast<xLUstruct_t<float> *>(LuH);
        double tXferGpu2Host = SuperLU_timer_();
        if (LU_v1->superlu_acc_offload)
        {
#if defined(HAVE_CUDA) || defined(HAVE_HIP)
            gpuStreamSynchronize(LU_v1->A_gpu.cuStreams[0]); // in theory I don't need it
            LU_v1->copyLUGPUtoHost();
#endif
        }

        LU_v1->packedU2skyline(LUstruct);
        tXferGpu2Host = SuperLU_timer_() - tXferGpu2Host;
#if ( PRNTlevel >= 1 )
        printf("Time to send data back= %g\n", tXferGpu2Host);
#endif
        return 0;
    }

    int psgstrf3d_LUv1(sLUgpu_Handle LUHand) // pdgstrf3d_Upacked 
    {
        
        xLUstruct_t<float> *LU_v1 = reinterpret_cast<xLUstruct_t<float> *>(LUHand);
        return LU_v1->pdgstrf3d();
        
    }


    //  Double Complex precision:
    zLUgpu_Handle zCreateLUgpuHandle(int_t nsupers, int_t ldt_, ztrf3Dpartition_t *trf3Dpartition,
                                     zLUstruct_t *LUstruct, gridinfo3d_t *grid3d,
                                     SCT_t *SCT_, superlu_dist_options_t *options_, SuperLUStat_t *stat,
                                     double thresh_, int *info_)
    {
        #if (DEBUGlevel >= 1)
        CHECK_MALLOC(grid3d->iam, "Enter createLUgpuHandle");
        #endif

        xLUstruct_t<doublecomplex> *instance = new xLUstruct_t<doublecomplex>(nsupers, ldt_, trf3Dpartition,
                                                                    LUstruct, grid3d,
                                                                    SCT_, options_, stat,
                                                                    thresh_, info_);
        
        return reinterpret_cast<zLUgpu_Handle>(instance);
    } 

    void zDestroyLUgpuHandle(zLUgpu_Handle LuH)
    {
        // printf("\t... before delete luH\n");  fflush(stdout);
	
        delete reinterpret_cast<xLUstruct_t<doublecomplex> *>(LuH);
	
        // printf("\t... after delete luH\n"); fflush(stdout);
    }

    // I think the following is not used
    int zGatherFactoredLU3Dto2D(zLUgpu_Handle LuH);

    int zCopyLUGPU2Host(zLUgpu_Handle LuH, zLUstruct_t *LUstruct)
    {
        
        xLUstruct_t<doublecomplex> *LU_v1 = reinterpret_cast<xLUstruct_t<doublecomplex> *>(LuH);
        double tXferGpu2Host = SuperLU_timer_();
        if (LU_v1->superlu_acc_offload)
        {
#if defined(HAVE_CUDA) || defined(HAVE_HIP)
            gpuStreamSynchronize(LU_v1->A_gpu.cuStreams[0]); // in theory I don't need it
            LU_v1->copyLUGPUtoHost();
#endif
        }

        LU_v1->packedU2skyline(LUstruct);
        tXferGpu2Host = SuperLU_timer_() - tXferGpu2Host;
#if ( PRNTlevel >= 1 )
        printf("Time to send data back= %g\n", tXferGpu2Host);
#endif
        return 0;
    }

    int pzgstrf3d_LUv1(zLUgpu_Handle LUHand) // pdgstrf3d_Upacked 
    {
        
        xLUstruct_t<doublecomplex> *LU_v1 = reinterpret_cast<xLUstruct_t<doublecomplex> *>(LUHand);
        return LU_v1->pdgstrf3d();
        
    }
}

#ifdef SLU_MI300A
#include "slu_leaf_pipe.cuh"
#endif
