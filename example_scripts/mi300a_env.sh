#!/bin/bash
# Run-time settings of the fast configuration on one AMD MI300A (README_MI300A.md).
#   source example_scripts/mi300a_env.sh            set the variables in this shell
#   example_scripts/mi300a_env.sh COMMAND ...       run one command with them
# A variable that is already set keeps its value. The library must be built with
# -Denable_mi300a=ON. "One process" below means one MPI process in total.

# --- system ---------------------------------------------------------------------
# GPU page-fault support. Required: the GPU reads and writes memory from malloc.
export HSA_XNACK=${HSA_XNACK:-1}
# One OpenMP thread per core of one APU, each fixed to its core.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-24}
export OMP_PLACES=${OMP_PLACES:-cores}
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}
# The BLAS is called from many threads at once, so each call uses one thread.
export BLIS_NUM_THREADS=${BLIS_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
# glibc malloc: grow the heap in steps of 256 MB, never use mmap, and keep freed memory.
# The large arrays then lie on 2 MB pages, which the GPU reads faster.
export GLIBC_TUNABLES=${GLIBC_TUNABLES:-glibc.malloc.top_pad=268435456:glibc.malloc.trim_threshold=4294967296:glibc.malloc.mmap_max=0}

# --- SuperLU_DIST options that also exist without the MI300A code -----------------
export SUPERLU_ACC_OFFLOAD=${SUPERLU_ACC_OFFLOAD:-1}   # use the GPU for the factorization
export GPU3DVERSION=${GPU3DVERSION:-1}                 # the C++ GPU factorization
export SUPERLU_ACC_SOLVE=${SUPERLU_ACC_SOLVE:-0}       # triangular solves on the CPU
export SUPERLU_MAXSUP=${SUPERLU_MAXSUP:-128}           # widest supernode (256 was faster on Serena and audikw_1)
export SUPERLU_MAX_BUFFER_SIZE=${SUPERLU_MAX_BUFFER_SIZE:-4000000}  # GPU work buffer, in matrix entries

# --- what the CPU does ------------------------------------------------------------
export SLU_V3_CPU_MAX=${SLU_V3_CPU_MAX:-64}            # supernodes up to this width are factored on the CPU
export SLU_V4_SCU_MAX=${SLU_V4_SCU_MAX:-32768}         # Schur updates with m*n*k up to this run on the CPU

# --- MI300A code, 1 = on ----------------------------------------------------------
export SLU_LVL=${SLU_LVL:-1}                           # one GPU launch for all small supernodes of a tree level
export SLU_LVL_FIX=${SLU_LVL_FIX:-1}                   # set up and free panels in parallel, load rocBLAS in the background
export SLU_LVL3=${SLU_LVL3:-1}                         # threads for serial steps around the factorization (slu_parallel.c)
export SLU_FASTDIST=${SLU_FASTDIST:-1}                 # threaded distribution of A into L and U
export SLU_SHARED_U=${SLU_SHARED_U:-1}                 # one copy of U for the factorization and the solve
export SLU_PAR_U=${SLU_PAR_U:-1}                       # fill U in parallel (needs SLU_SHARED_U)
export SLU_PIPE_LEAVES=${SLU_PIPE_LEAVES:-1}           # one process: GPU factors the leaves during the distribution
export SLU_OVERLAP_WARM=${SLU_OVERLAP_WARM:-1}         # one process: CPU factors the first panels while rocBLAS loads
export SLU_OVERLAP_DIST=${SLU_OVERLAP_DIST:-1}         # build the solve metadata during the factorization
export SLU_SYM_FRONT=${SLU_SYM_FRONT:-1}               # faster symbolic factorization for symmetric patterns
export SLU_SYM_FRONT_MAXCOL=${SLU_SYM_FRONT_MAXCOL:-1024}  # not used if a column has more entries than this

# --- GPU Schur updates ------------------------------------------------------------
# On by default. The GPU scatter of a block is split into workgroups of this many columns per
# thread. 0 = one workgroup per block, as in upstream.
export SLU_SCAT_S=${SLU_SCAT_S:-8}
# On by default. A supernode whose batched Schur update has more than about this much work
# (block pairs plus their multiply-adds / 16384) is divided over several workgroups.
# 0 = one workgroup per supernode.
export SLU_LVL_SPLIT=${SLU_LVL_SPLIT:-64}

# --- serial steps before and after the factorization ----------------------------
# On by default. Threads for the steps that still ran on one thread (slu_idle.h lists them).
# SLU_IDLE=0 turns all of them off, SLU_IDLE_<NAME>=0 one of them.
export SLU_IDLE=${SLU_IDLE:-1}

# --- repeated solves with the same pattern ---------------------------------------
# On by default. SamePattern uses the same fast path as the first solve; SamePattern_SameRowPerm
# refills L and U with all threads and factorizes in place. 0 = the path of upstream.
export SLU_REUSE_FAST=${SLU_REUSE_FAST:-1}

# --- answer check -----------------------------------------------------------------
# On by default. 0 switches off the check of the answer and the automatic second factorization.
export SLU_SAFE=${SLU_SAFE:-1}

# --- optional ---------------------------------------------------------------------
# Threaded ordering with mt-Metis, instead of METIS. Set the path of the shared library:
#   export SLU_MTMETIS_LIB=/path/to/libmtmetis.so
# SLU_MTMETIS_THREADS (default: OMP_NUM_THREADS) and SLU_MTMETIS_SEED are also read.
# Several APUs with one process layer (-d 1), both off by default:
#   SLU_DIST_LEAVES=1   factor the leaves during the distribution on a process grid
#   SLU_GRID_TRS=1      exchange the solve-tree data in one step before the factorization

if [[ ${BASH_SOURCE[0]} == "$0" && $# -gt 0 ]]; then exec "$@"; fi
