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
