# SuperLU_DIST for AMD MI300A

On one AMD MI300A, this branch solves sparse linear systems with SuperLU_DIST
(`pdgssvx3d`, double precision) **2.7 to 11 times faster** than the fastest setup of
unmodified SuperLU_DIST. The CPU and the GPU work on the same L and U panels in their shared
memory instead of copying them, small tasks run on the CPU or are batched on the GPU, and the
serial steps around the factorization use threads.

![Speed-up of one solver call over the fastest upstream setup, 13 matrices](docs/speedup.png)

*One MI300A, one MPI process, double precision. Upstream is `master` (`d09b19d83`) with its
fastest setup for each matrix, measured in the same job on the same node. Median of 5 runs of
this branch and 3 runs of upstream, each after one warm-up run. Details below.*

This is [chizuchizu/superlu_dist-mi300a](https://github.com/chizuchizu/superlu_dist-mi300a): the
branch `main` (also `mi300a`) is the MI300A version, and `master` mirrors upstream.
It is an independent fork, not an official SuperLU_DIST release. It is based on commit
`d09b19d83` of [xiaoyeli/superlu_dist](https://github.com/xiaoyeli/superlu_dist) (after
version 9.4.0). Please report problems of this branch here and not to the upstream project.
Without the CMake option `enable_mi300a` the new code is not compiled, and the library
behaves like upstream.

## Results

### One solver call

![Time of one call to pdgssvx3d, upstream fastest setup against this branch, log scale](docs/solver_time.png)

| Matrix | Upstream setup | Upstream (s) | This branch (s) | Speed-up |
|---|---|--:|--:|--:|
| `G3_circuit` | CPU-only build, MMD | 23.7 (23.5–23.8) | 2.22 (2.18–2.26) | 10.7 |
| `audikw_1` | GPU, tuned, METIS | 60 (59.9–60.1) | 6.59 (6.41–6.76) | 9.1 |
| `apache2` | CPU-only build, MMD | 14.8 (14.7–15.2) | 1.93 (1.91–1.97) | 7.7 |
| `boneS10` | CPU-only build, METIS | 24.4 (24.2–24.4) | 3.32 (3.28–3.44) | 7.4 |
| `Serena` | GPU, tuned, METIS | 108 (108–109) | 16.4 (15.7–18) | 6.6 |
| `ldoor` | CPU-only build, MMD | 15.8 (15.7–15.9) | 2.49 (2.48–2.57) | 6.3 |
| `inline_1` | CPU-only build, METIS | 15.1 (15–15.1) | 2.66 (2.55–2.71) | 5.7 |
| `CoupCons3D` | CPU-only build, METIS | 14.1 (14.1–14.2) | 2.52 (2.46–2.7) | 5.6 |
| `offshore` | CPU-only build, METIS | 7.73 (7.66–7.78) | 1.51 (1.49–1.55) | 5.1 |
| `poisson2d_1000` | GPU build, GPU off, MMD | 5.31 (5.24–5.33) | 1.42 (1.39–1.45) | 3.7 |
| `poisson3d_50` | CPU-only build, MMD | 4.15 (4.09–4.2) | 1.23 (1.2–1.28) | 3.4 |
| `twotone` | GPU, tuned, refinement -i 2, METIS | 5.16 (5.14–5.18) | 1.78 (1.68–1.84) | 2.9 |
| `bbmat` | GPU, tuned, ReplaceTinyPivot, refinement -i 2, METIS | 3.58 (3.58–3.75) | 1.34 (1.28–1.8) | 2.7 |

Median (minimum–maximum) of 5 runs of this branch and 3 runs of upstream.

### Repeated solves with the same sparsity pattern

![Repeated solves with the same pattern on audikw_1 and Serena](docs/reuse.png)

When a matrix with the same pattern is solved again, `Fact = SamePattern` reuses the ordering
and `SamePattern_SameRowPerm` also reuses the row permutation and the storage of L and U.
With this commit both are faster than a solve from scratch. On `audikw_1`,
`SamePattern_SameRowPerm` takes 4.2 s, against 6.7 s for `DOFACT`, 13.0 s before this commit
and 32.6 s for upstream. On `Serena` it takes 12.3 s (36.5 s before, 67 s for upstream).
Measured with a small driver that solves a sequence of systems with the same pattern in one
process, with the values changed slightly between solves. Median of 3 solves of each kind;
`DOFACT` is one solve. Upstream on `Serena` is one solve of each kind from a separate job,
because its first attempt ran out of memory; its `DOFACT` bar includes the start of the GPU
runtime.

### Where the time went (older measurement)

![G3_circuit step by step, older measurement](docs/g3_steps.png)

An older measurement on `G3_circuit` (December 2026, upstream 9.3.0 with a build fix for HIP,
not the commit above) shows the order of the changes. Sharing the panels instead of copying
them saved 30 %. Small supernodes and small updates on the CPU saved another 37 %. The rest
came from many changes together, including mt-Metis instead of MMD for the ordering, so it is
not an effect of the shared memory alone.

### How the comparison was made

- Same node, same job, same input file. The order of the versions changed from run to run.
- Time of the whole call to `pdgssvx3d`, as printed by SuperLU_DIST in the line
  `[pdgssvx3d] phases ms: ... total`. Reading the matrix and starting the GPU runtime are not
  included.
- Upstream: for each matrix the setup that was fastest in our earlier sweeps over a CPU-only
  build, the GPU build with the GPU switched off, and the GPU build with default and tuned
  settings (`SUPERLU_RELAX=120`, 2 look-ahead panels), with METIS and MMD ordering (only METIS
  for `Serena`, `audikw_1`, `bbmat` and `twotone`). The sweeps are not repeated here; only the
  winner is run again. The setup of each matrix is in `docs/solver_time.csv`. 24 OpenMP
  threads, BLIS with one thread per call.
- This branch: the settings of `example_scripts/mi300a_env.sh` with mt-Metis.
- Upstream is run without iterative refinement (`-i 0`), except on `bbmat` and `twotone`:
  there its answer was poor without it (backward error 5e-6 and 5e-7), so it is run with
  refinement in double precision (`-i 2`), and on `bbmat` also with `ReplaceTinyPivot`, the only
  upstream setup that gave a correct answer. This branch checks its answer itself and, on
  `bbmat`, usually factors a second time with `ReplaceTinyPivot` (see the answer check below).
- The largest componentwise backward error of this branch was 9.3e-15.
- A large part of the difference is mt-Metis, the optional threaded ordering. With METIS the
  difference is smaller.

## Requirements

| | Tested with |
|---|---|
| GPU | one MI300A (`gfx942`), SPX / NPS1 mode |
| ROCm | 10.1.0 |
| Compiler | GCC 14.2 for C and C++, `amdclang++` from ROCm for HIP |
| MPI | Open MPI 5.0.10 |
| BLAS, LAPACK | AOCL 5.1 (BLIS and libFLAME) |
| METIS | 5.2.1, 32-bit indices |
| Kernel setting | transparent huge pages: `always` |
| Run time | `HSA_XNACK=1` is required. The program stops with a message without it. |
| mt-Metis (optional) | 0.7.2, see below |

## Build

Set these paths for your system:

```bash
export ROCM_PATH=/opt/rocm
export BLAS_LIB=/path/to/libblis.so
export LAPACK_LIB=/path/to/libflame.so
export METIS_DIR=/path/to/metis        # with include/metis.h, libmetis.a and libGKlib.a
```

Then build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/amdclang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx942 -DCMAKE_PREFIX_PATH=$ROCM_PATH \
  -DCMAKE_EXE_LINKER_FLAGS=-no-pie \
  -DTPL_ENABLE_HIPLIB=ON -Denable_mi300a=ON \
  -Denable_single=OFF -Denable_complex16=OFF -DXSDK_ENABLE_Fortran=OFF \
  -DTPL_BLAS_LIBRARIES=$BLAS_LIB \
  -DTPL_ENABLE_LAPACKLIB=ON -DTPL_LAPACK_LIBRARIES=$LAPACK_LIB \
  -DTPL_ENABLE_PARMETISLIB=OFF -DTPL_ENABLE_METISLIB=ON \
  -DTPL_METIS_INCLUDE_DIRS=$METIS_DIR/include \
  "-DTPL_METIS_LIBRARIES=$METIS_DIR/lib64/libmetis.a;$METIS_DIR/lib64/libGKlib.a"
cmake --build build -j 16
```

- Only `-Denable_mi300a=ON` belongs to this branch. The other options are those of upstream.
- If `amdclang++` picks the wrong GCC installation, add
  `-DCMAKE_HIP_FLAGS=--gcc-install-dir=<directory of your GCC>`.
- `enable_complex16=OFF` also avoids a build error of the upstream example `pzdrive3d_qcd`
  with HIP and `g++`.

### Optional: mt-Metis

mt-Metis is a threaded version of METIS. It makes the column ordering much shorter. It is
not part of this repository. Build it yourself as a shared library:

```bash
curl -fSLO https://dlasalle.github.io/mt-metis/releases/mt-metis-0.7.2.tar.gz
tar xzf mt-metis-0.7.2.tar.gz
cd mt-metis-0.7.2
# leave the command line tool out of the library, it needs a symbol that is not linked
sed -i '/^file(GLOB mtmetis_sources /a list(REMOVE_ITEM mtmetis_sources "${CMAKE_CURRENT_SOURCE_DIR}/mtmetis_bin.c")' src/CMakeLists.txt
echo 'target_link_libraries(mtmetis m)' >> src/CMakeLists.txt
cmake -S . -B build -DSHARED=ON -DDOMLIB_PATH=domlib -DWILDRIVER_PATH=wildriver -DMETIS_PATH=metis
cmake --build build --target mtmetis -j 16
export SLU_MTMETIS_LIB=$PWD/build/lib/libmtmetis.so
cd ..
```

The licence files in its archive say: mt-Metis and its parts domlib and wildriver use the
MIT licence, and its modified copy of METIS uses the Apache licence 2.0. SuperLU_DIST loads
the library at run time only if `SLU_MTMETIS_LIB` is set. If it cannot be loaded, METIS is
used and a message is printed.

## Run

```bash
source example_scripts/mi300a_env.sh
mpirun -np 1 --bind-to none numactl --cpunodebind=0 --membind=0 \
  build/EXAMPLE/pddrive3d -r 1 -c 1 -d 1 -s 1 -q 4 -i 0 -l 2 G3_circuit.mtx
```

`mi300a_env.sh` sets the run-time options of the fast configuration and explains each of
them. Without it the new code is mostly off. `numactl` keeps the process on one APU: use the
NUMA node of your GPU. `-q 4` selects METIS (or mt-Metis if it is set), `-i 0` means no
extra iterative refinement, `-l 2` is the number of look-ahead panels.
`G3_circuit` is in the [SuiteSparse Matrix Collection](https://sparse.tamu.edu/AMD/G3_circuit).

The program prints the time of the whole solver call in the line
`[pdgssvx3d] phases ms: ... total`. For `G3_circuit` (1,585,478 unknowns) it should be about
2.2 s with mt-Metis, and the line `SAFE: backward error ..., accepted` should follow.

To redraw the figures from the CSV files in `docs/`: `python3 docs/make_figures.py`.

## Answer check

Static pivoting can give a wrong answer without an error message when a pivot is zero or very
small. With `enable_mi300a=ON`, `pdgssvx3d` therefore always measures the backward error of
its answer. If the error is above 1e-14, the answer is refined. If it is still above 1e-10,
or if a zero pivot was found, the matrix is factored once more with the option
`ReplaceTinyPivot` switched. If this does not help either, `info > 0` is returned.

In 168 test runs on 16 matrices no wrong answer was returned without an error.
`bbmat` needed the second factorization in most runs, and `pre2` returned an error in all
5 runs. The check added 0.01 to 0.29 s (up to 7 %) in our timing on ten matrices.

`SLU_SAFE=0` switches the check off. It is also off for batches, for `SolveOnly`, for ILU
(approximate by design), and when the answer stays on the GPU (`GPURES`). When a factorization
or a pattern is reused (`Fact` is not `DOFACT`), the answer is checked but there is no second
factorization.

## Limits

- Tuned and measured for one process on one APU, double precision.
- Process grids 1x1x2, 1x1x4 and 2x2x1 were tested for correct answers on seven matrices.
  On the 2x2x1 grid, tuned upstream on the GPU was faster than our development version in an
  earlier measurement (`G3_circuit` 30.5 s against 42.9 s, `torso3` 10.1 against 12.8 s). On
  that grid most of the new code is not used. The options for grids, `SLU_DIST_LEAVES` and
  `SLU_GRID_TRS`, are off by default.
- When only the right-hand side changes (`Fact = FACTORED`), upstream is faster:
  0.26 s against 0.43 s on `audikw_1`, and 0.61 s against 0.85 s on `Serena`. This branch
  checks every answer and refines it once.
- The single and complex versions use some of the same code and were not tested. The CUDA
  build was not tested.
- Tested on one system with one ROCm version. Nobody outside the authors has reviewed the code.
- mt-Metis can return a different ordering in each run, so the results are not identical
  bit by bit from run to run. mt-Metis needs 32-bit indices.
- The widest supernode (`SUPERLU_MAXSUP`) must be at most 256 for level batching.
- The example `pddrive3d3` crashes at the end because it closes its input file twice. This is
  also the case in upstream.

## How it works

| Part | Where |
|---|---|
| L and U panels in shared memory, no copies | `SRC/CplusplusFactor/lupanels_GPU_impl.hpp` |
| Small supernodes and small Schur updates on the CPU | `dsparseTreeFactorGPU_impl.hpp`, `schurCompUpdate_impl.cuh` |
| One GPU launch for all small supernodes of a tree level; supernodes with many block pairs are split over workgroups | `slu_lvl.cuh`, `slu_lvl_loop.inc` |
| Parallel panel set-up, rocBLAS loaded in the background | `slu_threads.hpp`, `LUgpuCHandle_interface_impl.cu` |
| GPU scatter split over several workgroups | `schurCompUpdate_impl.cuh` |
| Threads for serial steps before and after the factorization | `SRC/prec-independent/slu_parallel.c`, `get_perm_c.c`, `SRC/include/slu_idle.h` |
| Faster distribution of A into L and U | `SRC/double/pddistribute3d.c`, `slu_u_ranges.h` |
| Fast path for repeated solves with the same pattern | `SRC/double/pddistribute3d.c`, `pdgssvx3d.c` |
| Faster symbolic factorization for symmetric patterns | `SRC/prec-independent/sym_front.h` |
| First panels factored during the GPU start-up and the distribution | `slu_warm_prefix.hpp`, `slu_leaf_pipe.cuh` |
| Answer check | `SRC/double/pdgssvx3d.c` |

## Authors and licence

Yuma Ochi ([@chizuchizu](https://github.com/chizuchizu)) and
[@komoriyuta](https://github.com/komoriyuta), based on SuperLU_DIST by its
[authors](https://github.com/xiaoyeli/superlu_dist). The batching by tree level follows an idea
from a version for another GPU by a member of the same team. The licence is that of
SuperLU_DIST, see `License.txt`.

---

# Original SuperLU_DIST README

The text below is the README of upstream SuperLU_DIST, unchanged.

# SuperLU_DIST (version 9.4.0)   <img align=center width="55" alt="superlu" src="https://user-images.githubusercontent.com/11741943/103982988-5a9a9d00-5139-11eb-9ac4-a55e80a79f8d.png">

[![Build Status](https://github.com/xiaoyeli/superlu_dist/actions/workflows/test.yml/badge.svg)](https://github.com/xiaoyeli/superlu_dist/actions/workflows/test.yml)
[Nightly tests](http://my.cdash.org/index.php?project=superlu_dist)

SuperLU_DIST contains a set of subroutines to solve a sparse linear system
A*X=B. It uses Gaussian elimination with static pivoting (GESP).
Static pivoting is a technique that combines the numerical stability of
partial pivoting with the scalability of Cholesky (no pivoting),
to run accurately and efficiently on large numbers of processors.
SuperLU_DIST is a parallel extension to the serial SuperLU library.
It is targeted for the distributed memory parallel machines.
SuperLU_DIST is implemented in ANSI C, with OpenMP for on-node parallelism
and MPI for off-node communications. Numerical LU factorization and triangular solvers can be performed on multiple GPU nodes
for NVIDIA (CUDA) and AMD (HIP) GPUs, including a batched interface for
factorizing/solving many independent systems at once, and optional NVSHMEM/ROCSHMEM
support for one-sided GPU communication.

The full documentation and publications can be found at this web site:
https://portal.nersc.gov/project/sparse/superlu/

In paticular, we highly recommend using the the latest 3D code, with example [EXAMPLE/pddrive3d.c](https://github.com/xiaoyeli/superlu_dist/blob/master/EXAMPLE/pddrive3d.c),
which significantly outpeforms the earlier 2D code (EXAMPLE/pddrive.c) both on GPUs and for strong scaling, 
because it contains the novel 3D communication-avoiding algorithms and extensive multi-GPU support for both sparse LU factorization and triangular solves.
This was released since Version 9.0.0. The [Release Note](https://github.com/xiaoyeli/superlu_dist/releases/tag/v9.0.0) and the companion [ACM TOMS paper](https://dl.acm.org/doi/full/10.1145/3577197)
should serve as the Users' Guide.

[EXAMPLE/README](EXAMPLE/README) shows how to run all the examples. 

Table of Contents
=================

* [SuperLU_DIST (version 9.4.0)   <a href="https://user-images.githubusercontent.com/11741943/103982988-5a9a9d00-5139-11eb-9ac4-a55e80a79f8d.png" target="_blank" rel="nofollow"><img align="center" width="55" alt="superlu" src="https://user-images.githubusercontent.com/11741943/103982988-5a9a9d00-5139-11eb-9ac4-a55e80a79f8d.png" style="max-width:100%;"></a>](#superlu_dist-version-930--)
* [Directory structure of the source code](#directory-structure-of-the-source-code)
* [Installation](#installation)
   * [Installation option 1: Using CMake build system.](#installation-option-1-using-cmake-build-system)
      * [Dependent external libraries: BLAS and ParMETIS](#dependent-external-libraries-blas-and-parmetis)
      * [Optional external libraries: CombBLAS, LAPACK](#optional-external-libraries-combblas-lapack)
      * [Use GPU](#use-gpu)
      * [Summary of the CMake definitions.](#summary-of-the-cmake-definitions)
   * [Installation option 2: Manual installation with makefile.](#installation-option-2-manual-installation-with-makefile)
      * [2.1 Edit the make.inc include file.](#21-edit-the-makeinc-include-file)
      * [2.2. The BLAS library.](#22-the-blas-library)
      * [2.3. External libraries.](#23-external-libraries)
         * [2.3.1 Metis and ParMetis.](#231-metis-and-parmetis)
         * [2.3.2 LAPACK.](#232-lapack)
         * [2.3.3 CombBLAS.](#233-combblas)
      * [2.4. C preprocessor definition CDEFS. (Replaced by cmake module FortranCInterface.)](#24-c-preprocessor-definition-cdefs-replaced-by-cmake-module-fortrancinterface)
      * [2.5. Multicore and GPU.](#25-multicore-and-gpu)
* [Summary of the environment variables.](#summary-of-the-environment-variables)
* [Windows Usage](#windows-usage)
* [Reading sparse matrix files](#reading-sparse-matrix-files)
* [REFERENCES](#references)
* [RELEASE VERSIONS](#release-versions)

Created by [gh-md-toc](https://github.com/ekalinin/github-markdown-toc)

# Directory structure of the source code

```
SuperLU_DIST/README    instructions on installation
SuperLU_DIST/CBLAS/    needed BLAS routines in C, not necessarily fast
	 	       (NOTE: this version is single threaded. If you use the
		       library with multiple OpenMP threads, performance
		       relies on a good multithreaded BLAS implementation.)
SuperLU_DIST/DOC/      the Users' Guide
SuperLU_DIST/FORTRAN/  Fortran90 wrapper functions
SuperLU_DIST/EXAMPLE/  example programs
SuperLU_DIST/INSTALL/  test machine dependent parameters
SuperLU_DIST/SRC/      C source code, to be compiled into libsuperlu_dist.a
	               (single/, double/, complex16/ hold the precision-specific
	               routines; cuda/ and hip/ hold the GPU kernels;
	               CplusplusFactor/ holds the C++ GPU batched
	               factorization/solve code; prec-independent/ holds the
	               routines shared across all precisions)
SuperLU_DIST/TEST/     testing code
SuperLU_DIST/PYTHON/   Python interface (mpi4py-based), see PYTHON/README
SuperLU_DIST/Makefile  top-level Makefile that does installation and testing
SuperLU_DIST/make.inc  compiler, compiler flags, library definitions and C
	               preprocessor definitions, included in all Makefiles.
	               (You may need to edit it to suit your system
	               before compiling the whole package.)
SuperLU_DIST/MAKE_INC/ sample machine-specific make.inc files
SuperLU_DIST/cmake/    CMake find-modules used by the CMake build
```

# Installation

There are two ways to install the package. The first method is to use
the CMake automatic build system. The other method requires users to
manually edit a makefile include file and invoke `make` directly.
The procedures are described below.

## Installation option 1: Using CMake build system.
You will need to create a build tree from which to invoke CMake.

### Dependent external libraries: BLAS and ParMETIS
If you have a BLAS library on your machine, you can link with it
with the following cmake definition:
```
-DTPL_BLAS_LIBRARIES="<BLAS library name>"
```
Otherwise, the CBLAS/ subdirectory contains the part of the C BLAS
(single threaded) needed by SuperLU_DIST, but they are not optimized.
You can compile and use it with the following cmake definition:
```
-DTPL_ENABLE_INTERNAL_BLASLIB=ON
```

The default sparsity ordering is METIS. But, in order to use parallel
symbolic factorization function, you
need to install ParMETIS parallel ordering package and define the
two environment variables: PARMETIS_ROOT and PARMETIS_BUILD_DIR

(Note: ParMETIS library also contains serial METIS library.)

```
export PARMETIS_ROOT=<Prefix directory of the ParMETIS installation>
export PARMETIS_BUILD_DIR=${PARMETIS_ROOT}/build/Linux-x86_64
```

### Optional external libraries: CombBLAS, LAPACK

In order to use parallel weighted matching HWPM (Heavy Weight
Perfect Matching) for numerical pre-pivoting, you need to install
CombBLAS and define the environment variable:

```
export COMBBLAS_ROOT=<Prefix directory of the CombBLAS installation>
export COMBBLAS_BUILD_DIR=${COMBBLAS_ROOT}/_build
```
Then, install with cmake option:
```
-DTPL_ENABLE_COMBBLASLIB=ON
```

By default, LAPACK is not needed. Only in triangular solve routine, we
may use LAPACK to explicitly invert the dense diagonal block to improve
speed. You can use it with the following cmake option:
```
-DTPL_ENABLE_LAPACKLIB=ON
```

### Use GPU
You can enable (NVIDIA) GPU with CUDA with the following cmake option:
```
-DTPL_ENABLE_CUDALIB=TRUE
```
You can enable (AMD) GPU with HIP with the following cmake option:
```
-DTPL_ENABLE_HIPLIB=TRUE
```

Once these needed third-party libraries are in place, the installation
can be done as follows at the top level directory:

For a simple installation with default setting, do:
(ParMETIS is needed, i.e., TPL_ENABLE_PARMETISLIB=ON)
```
mkdir build ; cd build;
cmake .. \
    -DTPL_PARMETIS_INCLUDE_DIRS="${PARMETIS_ROOT}/include;${PARMETIS_ROOT}/metis/include" \
    -DTPL_PARMETIS_LIBRARIES="${PARMETIS_BUILD_DIR}/libparmetis/libparmetis.a;${PARMETIS_BUILD_DIR}/libmetis/libmetis.a" \
```
For a more sophisticated installation including third-party libraries, do:
```
cmake .. \
    -DTPL_PARMETIS_INCLUDE_DIRS="${PARMETIS_ROOT}/include;${PARMETIS_ROOT}/metis/include" \
    -DTPL_PARMETIS_LIBRARIES="${PARMETIS_BUILD_DIR}/libparmetis/libparmetis.a;${PARMETIS_BUILD_DIR}/libmetis/libmetis.a" \
    -DTPL_ENABLE_COMBBLASLIB=ON \
    -DTPL_COMBBLAS_INCLUDE_DIRS="${COMBBLAS_ROOT}/_install/include;${COMBBLAS_R\
OOT}/Applications/BipartiteMatchings" \
    -DTPL_COMBBLAS_LIBRARIES="${COMBBLAS_BUILD_DIR}/libCombBLAS.a" \
    -DCMAKE_C_FLAGS="-std=c99 -g -DPRNTlevel=0 -DDEBUGlevel=0" \
    -DCMAKE_C_COMPILER=mpicc \
    -DCMAKE_CXX_COMPILER=mpicxx \
    -DCMAKE_CXX_FLAGS="-std=c++11" \
    -DTPL_ENABLE_INTERNAL_BLASLIB=OFF \
    -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_INSTALL_PREFIX=.

( see example cmake script: run_cmake_build.sh )
```

You can disable CombBLAS or LAPACK with the following cmake options:
```
-DTPL_ENABLE_LAPACKLIB=FALSE
-DTPL_ENABLE_COMBBLASLIB=FALSE
```

To actually build (compile), type:
`make`

To install the libraries, type:
`make install`

To run the installation test, type:
`ctest`
(The outputs are in file: `build/Testing/Temporary/LastTest.log`)
or,
`ctest -D Experimental`
or,
`ctest -D Nightly`

In build/EXAMPLE/ directory, you can also type:
'ctest'
to run the examples.


**NOTE:**
The parallel execution in ctest is invoked by "mpiexec" command which is
from MPICH environment. If your MPI is not MPICH/mpiexec based, the test
execution may fail. You can pass the definition option "-DMPIEXEC_EXECUTABLE"
to cmake. For example on Perlmutter at NERSC, you will need the following:
`-DMPIEXEC_EXECUTABLE=/usr/bin/srun`

Or, you can always go to TEST/ directory to perform testing manually.

### Summary of the CMake definitions.
The following list summarize the commonly used CMake definitions. In each case,
the first choice is the default setting. After running 'cmake' installation,
a configuration header file is generated in SRC/superlu_dist_config.h, which
contains the key CPP definitions used throughout the code.
```
    -Denable_single=ON | OFF
    -Denable_double=ON | OFF
    -Denable_complex16=ON | OFF
    -Denable_scomplex=OFF | ON
    -Denable_python=ON | OFF

    -TPL_ENABLE_PARMETISLIB=ON | OFF
    -DTPL_ENABLE_METISLIB=OFF | ON
    -DTPL_ENABLE_INTERNAL_BLASLIB=OFF | ON
    -DTPL_ENABLE_LAPACKLIB=OFF | ON
    -TPL_ENABLE_COMBBLASLIB=OFF | ON
    -DTPL_ENABLE_COLAMDLIB=OFF | ON
    -DTPL_ENABLE_CUDALIB=OFF | ON
    -DTPL_ENABLE_HIPLIB=OFF | ON
    -DTPL_ENABLE_NVSHMEM=OFF | ON
    -DTPL_ENABLE_ROCSHMEM=OFF | ON
    -DTPL_ENABLE_MAGMALIB=OFF | ON
    -DXSDK_INDEX_SIZE=32 | 64

    -DBUILD_SHARED_LIBS= OFF | ON
    -DCMAKE_INSTALL_PREFIX=<...>.
    -DCMAKE_C_COMPILER=<MPI C compiler>
    -DCMAKE_C_FLAGS="..."
    -DCMAKE_CXX_COMPILER=<MPI C++ compiler>
    -DMAKE_CXX_FLAGS="..."
    -DCMAKE_CUDA_FLAGS="..."
    -DHIP_HIPCC_FLAGS="..."
    -DXSDK_ENABLE_Fortran=OFF | ON
    -DCMAKE_Fortran_COMPILER=<MPI F90 compiler>
```

## Installation option 2: Manual installation with makefile.
Before installing the package, please examine the three things dependent
on your system setup:

### 2.1 Edit the make.inc include file.

This make include file is referenced inside each of the Makefiles
in the various subdirectories. As a result, there is no need to
edit the Makefiles in the subdirectories. All information that is
machine specific has been defined in this include file.

Sample machine-specific make.inc are provided in the MAKE_INC/
directory for several platforms, such as Cray XT5, Linux, Mac-OS, and CUDA.
When you have selected the machine to which you wish to install
SuperLU_DIST, copy the appropriate sample include file
(if one is present) into make.inc.

For example, if you wish to run SuperLU_DIST on a Cray XT5,  you can do
`cp MAKE_INC/make.xt5  make.inc`

For the systems other than listed above, some porting effort is needed
for parallel factorization routines. Please refer to the Users' Guide
for detailed instructions on porting.

The following CPP definitions can be set in CFLAGS.
```
-DXSDK_INDEX_SIZE=64
use 64-bit integers for indexing sparse matrices. (default 32 bit)

-DPRNTlevel=[0,1,2,...]
printing level to show solver's execution details. (default 0)

-DDEBUGlevel=[0,1,2,...]
diagnostic printing level for debugging purpose. (default 0)
```

### 2.2. The BLAS library.

The parallel routines in SuperLU_DIST use some BLAS routines on each MPI
process. Moreover, if you enable OpenMP with multiple threads, you need to
link with a multithreaded BLAS library. Otherwise performance will be poor.
A good public domain BLAS library is OpenBLAS (http://www.openblas.net),
which has OpenMP support.

If you have a BLAS library your machine, you may define the following in
the file make.inc:
```
BLASDEF = -DUSE_VENDOR_BLAS
BLASLIB = <BLAS library you wish to link with>
```
The CBLAS/ subdirectory contains the part of the C BLAS (single threaded)
needed by SuperLU_DIST package. However, these codes are intended for use
only if there is no faster implementation of the BLAS already
available on your machine. In this case, you should go to the
top-level SuperLU_DIST/ directory and do the following:

1) In make.inc, undefine (comment out) BLASDEF, and define:
` BLASLIB = ../lib/libblas$(PLAT).a`

2) Type: `make blaslib`
to make the BLAS library from the routines in the
` CBLAS/ subdirectory.`

### 2.3. External libraries.

  #### 2.3.1 Metis and ParMetis.

If you will use Metis or ParMetis for sparsity ordering, you will
need to install them yourself. Since ParMetis package already
contains the source code for the Metis library, you can just
download and compile ParMetis from:
[http://glaros.dtc.umn.edu/gkhome/metis/parmetis/download](http://glaros.dtc.umn.edu/gkhome/metis/parmetis/download)

After you have installed it, you should define the following in make.inc:
```
HAVE_PARMETIS = TRUE
METISLIB = -L<metis directory> -lmetis
PARMETISLIB = -L<parmetis directory> -lparmetis
I_PARMETIS = -I<parmetis directory>/include -I<parmetis directory>/metis/include
```
You can disable ParMetis with the following line in SRC/superlu_dist_config.h:
```
#undef HAVE_PARMETIS
```
Without ParMetis, Metis alone provides the METIS_AT_PLUS_A column ordering,
which is then also the default, instead of MMD_AT_PLUS_A. With CMake:
```
    -DTPL_ENABLE_PARMETISLIB=OFF \
    -DTPL_ENABLE_METISLIB=ON \
    -DTPL_METIS_LIBRARIES="<metis directory>/lib/libmetis.a"
```
With make.inc, define HAVE_METIS = TRUE and add METISLIB to the libraries.
  #### 2.3.2 LAPACK.
  Starting Version 6.0, the triangular solve routine can perform explicit
  inversion on the diagonal blocks, using LAPACK's xTRTRI inversion routine.
  To use this feature, you should define the following in make.inc:
```
SLU_HAVE_LAPACK = TRUE
LAPACKLIB = <lapack library you wish to link with>
```
You can disable LAPACK with the following line in SRC/superlu_dist_config.h:
```
#undef SLU_HAVE_LAPACK
```

 #### 2.3.3 CombBLAS.

You can use parallel approximate weight perfect matching (AWPM) algorithm
to perform numerical pre-pivoting for stability. The default pre-pivoting
is to use MC64 provided internally, which is an exact algorithm, but serial.
In order to use AWPM, you will need to install CombBLAS yourself, at the
download site:
[https://people.eecs.berkeley.edu/~aydin/CombBLAS/html/index.html](https://people.eecs.berkeley.edu/~aydin/CombBLAS/html/index.html)

After you have installed it, you should define the following in make.inc:
```
HAVE_COMBBLAS = TRUE
COMBBLASLIB = <combblas root>/_build/libCombBLAS.a
I_COMBBLAS=-I<combblas root>/_install/include -I<combblas root>/Applications/BipartiteMatchings
```
You can disable CombBLAS with the following line in SRC/superlu_dist_config.h:
```
#undef HAVE_COMBBLAS
```

### 2.4. C preprocessor definition CDEFS. (Replaced by cmake module FortranCInterface.)

In the header file SRC/include/superlu_FCnames.h, we use macros to determine how
C routines should be named so that they are callable by Fortran.
(Some vendor-supplied BLAS libraries do not have C interfaces. So the
re-naming is needed in order for the SuperLU BLAS calls (in C) to
interface with the Fortran-style BLAS.)
The possible options for CDEFS are:
```
-DAdd_: Fortran expects a C routine to have an underscore
  postfixed to the name;
  (This is set as the default)
-DNoChange: Fortran expects a C routine name to be identical to
      that compiled by C;
-DUpCase: Fortran expects a C routine name to be all uppercase.
```

### 2.5. Multicore and GPU.

To use OpenMP parallelism, need to link with an OpenMP library, and
set the number of threads you wish to use as follows (bash):

`export OMP_NUM_THREADS=<##>`

To enable NVIDIA GPU access, need to take the following step:
Add the CUDA library location in make.inc:
```
HAVE_CUDA=TRUE
INCS += -I<CUDA directory>/include
LIBS += -L<CUDA directory>/lib64 -lcublas -lcudart
endif
```
A Makefile is provided in each subdirectory. The installation can be done
completely automatically by simply typing "make" at the top level.


# Summary of the environment variables.
Several environment variables affect parallel execution.
```
    export OMP_NUM_THREADS=<...>
    export SUPERLU_ACC_OFFLOAD=1  // this enables use of GPU. Default is 1.
    export SUPERLU_ACC_SOLVE=1    // this enables GPU-accelerated triangular solve. Default is 0.
```
Several integer blocking parameters may affect performance. Most of them can be
set by the user through environment variables. Oherwise the default values
are provided. Various SuperLU routines call an environment inquiry function
to obtain these parameters. This function is provided in the file
SRC/prec-independent/sp_ienv.c.
Please consult that file for detailed description of the meanings.
```
    export NREL=<...>   // supernode relaxation parameter
    export NSUP=<...>   // maximum allowable supernode size, not to exceed 512
    export FILL=<...>   // estimated fill ratio of nonzeros(L+U)/nonzeros(A)
    export MAX_BUFFER_SIZE=<...>   // maximum buffer size on GPU for GEMM
```

# Windows Usage
Prerequisites: CMake, Visual Studio, Microsoft HPC Pack
This has been tested with Visual Studio 2017, without Parmetis,
without Fortran, and with OpenMP disabled.

The cmake configuration line used was
```
'/winsame/contrib-vs2017/cmake-3.9.4-ser/bin/cmake' \
  -DCMAKE_INSTALL_PREFIX:PATH=C:/winsame/volatile-vs2017/superlu_dist-master.r147-parcomm \
  -DCMAKE_BUILD_TYPE:STRING=Release \
  -DCMAKE_COLOR_MAKEFILE:BOOL=FALSE \
  -DCMAKE_VERBOSE_MAKEFILE:BOOL=TRUE \
  -Denable_openmp:BOOL=FALSE \
  -DCMAKE_C_COMPILER:FILEPATH='C:/Program Files (x86)/Microsoft Visual Studio/2017/Professional/VC/Tools/MSVC/14.11.25503/bin/HostX64/x64/cl.exe' \
  -DCMAKE_C_FLAGS:STRING='/DWIN32 /D_WINDOWS /W3' \
  -DTPL_ENABLE_PARMETISLIB:BOOL=FALSE \
  -DXSDK_ENABLE_Fortran=OFF \
  -G 'NMake Makefiles JOM' \
  C:/path/to/superlu_dist
```

After configuring, simply do
```
  jom # or nmake
  jom install  # or nmake install
```

Libraries will be installed under
C:/winsame/volatile-vs2017/superlu_dist-master.r147-parcomm/lib
for the above configuration.

If you wish to test:
  `ctest`

# Reading sparse matrix files

The SRC/double/ directory (and the corresponding single/, complex16/
directories for the other precisions) contains the following routines to
read different file formats, they all have the similar calling sequence.
```
$ ls -l dread*.c
dreadMM.c              : Matrix Market, files with suffix .mtx
dreadhb.c              : Harrell-Boeing, files with suffix .rua
dreadrb.c              : Rutherford-Boeing, files with suffix .rb
dreadtriple.c          : triplet, with header
dreadtriple_noheader.c : triplet, no header, which is also readable in Matlab
```

# REFERENCES

**[1]** X.S. Li and J.W. Demmel, "SuperLU_DIST: A Scalable Distributed-Memory
 Sparse Direct Solver for Unsymmetric Linear Systems", ACM Trans. on Math.
 Software, Vol. 29, No. 2, June 2003, pp. 110-140.
**[2]** L. Grigori, J. Demmel and X.S. Li, "Parallel Symbolic Factorization
 for Sparse LU with Static Pivoting", SIAM J. Sci. Comp., Vol. 29, Issue 3,
 1289-1314, 2007.
**[3]** P. Sao, R. Vuduc and X.S. Li, "A distributed CPU-GPU sparse direct
 solver", Proc. of EuroPar-2014 Parallel Processing, August 25-29, 2014.
 Porto, Portugal.
**[4]** P. Sao, X.S. Li, R. Vuduc, “A Communication-Avoiding 3D Factorization
 for Sparse Matrices”, Proc. of IPDPS, May 21–25, 2018, Vancouver.
**[5]** P. Sao, R. Vuduc, X. Li, "Communication-avoiding 3D algorithm for
 sparse LU factorization on heterogeneous systems", J. Parallel and
 Distributed Computing (JPDC), September 2019.
**[6]** Y. Liu, M. Jacquelin, P. Ghysels and X.S. Li, “Highly scalable
 distributed-memory sparse triangular solution algorithms”, Proc. of
 SIAM workshop on Combinatorial Scientific Computing, June 6-8, 2018,
 Bergen, Norway.
**[7]** N. Ding, S. Williams, Y. Liu, X.S. Li, "Leveraging One-Sided
 Communication for Sparse Triangular Solvers", Proc. of SIAM Conf. on
 Parallel Processing for Scientific Computing. Feb. 12-15, 2020.
**[8]** A. Azad, A. Buluc, X.S. Li, X. Wang, and J. Langguth,
"A distributed-memory algorithm for computing a heavy-weight perfect matching
on bipartite graphs", SIAM J. Sci. Comput., Vol. 42, No. 4, pp. C143-C168, 2020.\
**[9]** N. Ding, Y. Liu, S. Williams, X.S. Li,
"A Message-Driven, Multi-GPU Parallel Sparse Triangular Solver”,
Proceedings of SIAM Proceedings of ACDA21 conference, 2021.\
**[10]** Y. Liu, N. Ding, P. Sao, S. Williams, X.S. Li,
"Unified Communication Optimization Strategies for Sparse Triangular Solver on CPU and GPU Clusters", Proceedings of SC23, Nov. 2023 \
**[11]** X. Li, P. Lin, Y. Liu, P. Sao, “Newly Released Capabilities in Distributed-memory SuperLU Sparse Direct Solver”,
ACM Trans. Math. Software, Volume 49, No. 1, March 2023.
  https://dl.acm.org/doi/10.1145/3577197 \
**[12]** W. Boukaram, Y. Hong Y, Y. Liu, T. Shi, X.S. Li.
  "Batched sparse direct solver design and evaluation in SuperLU\_DIST".
  International Journal of High Performance Computing Applications. 2024;38(6):585-598.
  doi:10.1177/10943420241268200


**Xiaoye S. Li**, Lawrence Berkeley National Lab, [xsli@lbl.gov](xsli@lbl.gov)
**Gustavo Chavez**, Lawrence Berkeley National Lab, [gichavez@lbl.gov](gichavez@lbl.gov)
**Jim Demmel**, UC Berkeley, [demmel@cs.berkeley.edu](demmel@cs.berkeley.edu)
**Nan Ding**, Lawrence Berkeley National Lab, [nanding@lbl.gov](nanding@lbl.gov)
**John Gilbert**, UC Santa Barbara, [gilbert@cs.ucsb.edu](gilbert@cs.ucsb.edu)
**Laura Grigori**, EPFL, [laura.grigori@epfl.ch](laura.grigori@epfl.ch)
**Paul Lin**, Lawrence Berkeley National Lab, [paullin@lbl.gov](paullin@lbl.gov)
**Yang Liu**, Lawrence Berkeley National Lab, [liuyangzhuan@lbl.gov](liuyangzhuan@lbl.gov)
**Piyush Sao**, Oak Ridge National Lab, [saopk@ornl.gov](saopk@ornl.gov)
**Oguz Selvitopi**, Lawrence Berkeley National Lab, [roselvitopi@lbl.gov](roselvitopi@lbl.gov)
**Meiyue Shao**, Fudan Univ., [meiyue.shao@gmail.com](meiyue.shao@gmail.com)
**Tianyi Shi**, Lawrence Berkeley National Lab, [tianyishi@lbl.gov](tianyishi@lbl.gov)
**Ichitaro Yamazaki**, Sandia National Labs, [iyamaza@sandia.gov](iyamaza@sandia.gov)


# RELEASE VERSIONS
```
October 15, 2003    Version 2.0
October 1,  2007    Version 2.1
Feburary 20, 2008   Version 2.2
October 15, 2008    Version 2.3
June 9, 2010        Version 2.4
November 23, 2010   Version 2.5
March 31, 2013      Version 3.3
October 1, 2014     Version 4.0
July 15, 2014       Version 4.1
September 25, 2015  Version 4.2
December 31, 2015   Version 4.3
April 8, 2016       Version 5.0.0
May 15, 2016        Version 5.1.0
October 4, 2016     Version 5.1.1
December 31, 2016   Version 5.1.3
September 30, 2017  Version 5.2.0
January 28, 2018    Version 5.3.0
June 1, 2018        Version 5.4.0
September 22, 2018  Version 6.0.0
December 9, 2018    Version 6.1.0
February 8, 2019    Version 6.1.1
November 12, 2019   Version 6.2.0
February 23, 2020   Version 6.3.0
October 23, 2020    Version 6.4.0
May 10, 2021        Version 7.0.0
October 5, 2021     Version 7.1.0
October 18, 2021    Version 7.1.1
December 12, 2021   Version 7.2.0
May 22, 2022        Version 8.0.0
July 5, 2022        Version 8.1.0
October 1, 2022     Version 8.1.1
Novembe 9, 2023     Version 8.2.0
Novembe 17, 2023    Version 8.2.1
May 8, 2024         Version 9.0.0
November 10, 2024   Version 9.1.0
October 21, 2025    Version 9.2.0
December 9, 2025    Version 9.2.1
September 23, 2026  Version 9.3.0
December 5, 2026    Version 9.4.0
```
