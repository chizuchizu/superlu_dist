# SuperLU_DIST for AMD MI300A

This branch makes the double-precision LU factorization and solve of SuperLU_DIST
(`pdgssvx3d`) faster on one AMD MI300A. The CPU and the GPU of an MI300A share one memory.
SuperLU_DIST normally copies the L and U panels to the GPU and back. Here both sides work on
the same panels, small tasks run on the CPU or are batched on the GPU, and the serial steps
around the factorization use threads.

It is an independent fork, not an official SuperLU_DIST release. It is based on commit
`d09b19d83` of [xiaoyeli/superlu_dist](https://github.com/xiaoyeli/superlu_dist) (after
version 9.4.0). Please report problems of this branch here and not to the upstream project.

Without the CMake option `enable_mi300a` the new code is not compiled, and the library
behaves like upstream.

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

## Expected result

The program prints the time of the whole solver call in the line
`[pdgssvx3d] phases ms: ... total`. For `G3_circuit` (1,585,478 unknowns) it should be about
2.4 s, and the line `SAFE: backward error ..., accepted` should follow.

Time of the whole call to `pdgssvx3d` without reading the matrix:

| Matrix | This branch | Fastest unmodified setup |
|---|--:|--:|
| `G3_circuit` | 2.41 s (2.38 to 2.46) | 24.6 s |
| `boneS10` | 4.30 s (4.20 to 4.34) | 24.6 s |
| `poisson3d_50` (7-point Poisson, 50 x 50 x 50) | 1.28 s (1.25 to 1.32) | 4.36 s |
| `Serena` | 20.1 s (19.6 to 23.4) | 111 s |
| `Serena`, large buffer | 15.6 s (15.0 to 16.2) | |
| `audikw_1` | 9.49 s (9.09 to 10.7) | 60.4 s |
| `audikw_1`, large buffer | 8.98 s (8.76 to 9.81) | |
| `bbmat` | 9.34 s (6.58 to 11.5), usually factored twice | no correct answer with METIS or MMD |

- Conditions: one MI300A, one process, 24 threads, the software in the table above, one
  right-hand side.
- This branch: settings of `mi300a_env.sh` with mt-Metis. Median, minimum and maximum of
  5 runs after one warm-up run, December 2026. The largest componentwise backward error was
  7.6e-15.
- Large buffer: `SUPERLU_MAXSUP=256` and `SUPERLU_MAX_BUFFER_SIZE=64000000`. This is faster for
  matrices with large dense blocks.
- Unmodified setup: SuperLU_DIST 9.3.2 (`cbe6fa10e`) on the same type of node, measured in
  other jobs. The fastest of several CPU and GPU setups for each matrix, median of 3 or 5 runs.
  METIS and MMD orderings were tried, but only METIS for `Serena` and `audikw_1`. For these two
  the fastest setup used the GPU, for the first three matrices it used only the CPU.
- The times do not include the start and end of the GPU runtime. With it a GPU run takes 0.5 to
  0.8 s longer than a run of a CPU-only build. This matters for small matrices.
- A large part of the difference is mt-Metis. With the ordering of METIS it is smaller. The
  ordering changes from run to run, and the time changes with it.

## Answer check

Static pivoting can give a wrong answer without an error message when a pivot is zero or very
small. With `enable_mi300a=ON`, `pdgssvx3d` therefore always measures the backward error of
its answer. If the error is above 1e-14, the answer is refined. If it is still above 1e-10,
or if a zero pivot was found, the matrix is factored once more with the option
`ReplaceTinyPivot` switched. If this does not help either, `info > 0` is returned.

In 168 test runs on 16 matrices no wrong answer was returned without an error.
`bbmat` needed the second factorization in 17 of 20 runs, and `pre2` returned an error in all
5 runs. The check added 0.01 to 0.29 s (up to 7 %) in our timing on ten matrices.

`SLU_SAFE=0` switches the check off. It is also off for batches, for `SolveOnly`, for ILU
(approximate by design), and when the answer stays on the GPU (`GPURES`). When a factorization
or a pattern is reused (`Fact` is not `DOFACT`), the answer is checked but there is no second
factorization.

## Limits

- Tuned and measured for one process on one APU. Process grids 1x1x2, 1x1x4 and 2x2x1 were
  only tested for correct answers, on five matrices. The options for grids,
  `SLU_DIST_LEAVES` and `SLU_GRID_TRS`, are off by default.
- Repeated solves with the same pattern (`Fact = SamePattern_SameRowPerm`) are not tuned yet.
  They can be slower than a solve from scratch (`DOFACT`).
- Double precision only. The single and complex versions use some of the same code and were
  not tested.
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
| One GPU launch for all small supernodes of a tree level | `slu_lvl.cuh`, `slu_lvl_loop.inc` |
| Parallel panel set-up, rocBLAS loaded in the background | `slu_threads.hpp`, `LUgpuCHandle_interface_impl.cu` |
| GPU scatter split over several workgroups | `schurCompUpdate_impl.cuh` |
| Threads for serial steps before and after the factorization | `SRC/prec-independent/slu_parallel.c`, `get_perm_c.c` |
| Faster distribution of A into L and U | `SRC/double/pddistribute3d.c`, `slu_u_ranges.h` |
| Faster symbolic factorization for symmetric patterns | `SRC/prec-independent/sym_front.h` |
| First panels factored during the GPU start-up and the distribution | `slu_warm_prefix.hpp`, `slu_leaf_pipe.cuh` |
| Answer check | `SRC/double/pdgssvx3d.c` |

## Authors and licence

Yuma Ochi ([chizuchizu](https://github.com/chizuchizu)) and
[komoriyuta](https://github.com/komoriyuta), based on SuperLU_DIST by its
[authors](https://github.com/xiaoyeli/superlu_dist). The batching by tree level follows an idea
from a version for another GPU by a member of the same team. The licence is that of
SuperLU_DIST, see `License.txt`.
