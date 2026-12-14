# HPC setup

The setup on Otus currently supports Julia 1.10 and 1.13 with system OpenMPI, parallel HDF5 and local CUDA 12.8.
[env.sh](env.sh) and the [preferences project](Project.toml) define the used toolchain and must be updated together.
See the [system MPI documentation](../docs/src/parallelization.md) for library requirements.

## Running pipelines

The [GitLab pipeline](../.gitlab-ci.yml) runs validation checks and scaling benchmarks on Otus.
It starts from the [GitHub workflow](../.github/workflows/hpc.yml), a PR command or the GitLab UI.
A weekly run on the default branch runs all checks and benchmarks and records the results.

Start a run on GitHub under Actions with `Run workflow` of the `HPC` workflow.
The inputs take `all` or the listed values joined by `+`, `checks` and `benchmarks` also take `none`.

| Input | Values | Default | GitLab variable |
|---|---|---|---|
| `checks` | `cpu`, `mpi`, `gpu` | `all` | `HPC_CHECKS` |
| `benchmarks` | `threads`, `mpi`, `gpu` | `none` | `HPC_BENCHMARKS` |
| `julia` | `1.10`, `1.13` | `all` | `HPC_JULIA` |

Maintainers can run reviewed PR commits with a comment on the PR.

```text
/hpc <commit>
/hpc <commit> <commit> checks=gpu julia=1.13
/hpc <commit> checks=none benchmarks=all
```

Commits are named by their full 40 character hash and must belong to the PR.

## Preparation

A prepare job per selected Julia version builds the environment that all compute jobs use.

| File | Role |
|---|---|
| [env.sh](env.sh) | Loads the modules and sets the Julia depot, load path, CPU target and the MPI settings. |
| [install_libraries.sh](install_libraries.sh) | Builds p4est and t8code from the pinned [CMake recipe](libraries/CMakeLists.txt) into the shared depot. |
| [prepare.jl](ci/prepare.jl) | Resolves the test environment under `run_hpc/<version>/test`. |
| [precompile_dependencies.jl](ci/precompile_dependencies.jl) | Precompiles all packages except Trixi and its extensions into the shared depot. |
| [check_environment.jl](check_environment.jl) | Verifies preferences, loaded native libraries, parallel HDF5 and driverless CUDA precompilation. |
| [check_compiled.jl](ci/check_compiled.jl) | Fails a compute job on Julia 1.10 before its run if a package would be compiled. |

The job publishes the environment files as an artifact.
The shared depot at a fixed location holds the packages, artifacts and caches of the dependencies.

Julia only reuses a cache that was compiled from the same source path, and it keeps only ten caches per package.
Cache file names depend on the project path, so the prepare job resolves the environment inside the pipeline depot, which keeps newer dependency versions from overwriting the caches of a running pipeline.
Each pipeline therefore develops a copy of Trixi in its own depot under `pipelines/<pipeline id>` and compiles Trixi and its extensions there, which takes about 50 MB per Julia version.
The prepare job makes this depot read only and removes the depots that are older than eight days, longer than the timeout of the compute jobs.

Compute jobs restore the artifacts and work offline.
An empty job depot comes first in their depot path, because Julia writes caches, packages and artifacts only into the first depot.
With Julia 1.13 the compute jobs run with `--compiled-modules=strict`, which fails on loading a package without a valid cache.
Julia 1.10 has no strict mode, so its jobs run the check script first.
A job also fails if it wrote any of these into its job depot, so it never changes the shared or the pipeline depot.

### Native libraries

The locally built p4est and t8code must match the JLL versions that P4est.jl and T8code.jl resolve, because their bindings are generated for one release.
The [preferences project](Project.toml) pins `P4est_jll` and `t8code_jll` to these versions, so the prepare job fails to resolve when a newer Trixi.jl requires another release.
To update a library, follow these steps.

1. Find the source of the new JLL version in its build recipe in [Yggdrasil](https://github.com/JuliaPackaging/Yggdrasil), `P/P4est/build_tarballs.jl` or `T/t8code/build_tarballs.jl`.
2. Pin this source in the [CMake recipe](libraries/CMakeLists.txt), for t8code together with the libsc, p4est and googletest commits of its `cmake/thirdparty.json`.
3. Update the JLL version in the comment of the CMake recipe and in the compat entry of the preferences project.
4. Replace the date in the installation path in [install_libraries.sh](install_libraries.sh) and in the library paths of the preferences project with the current date.

The installer refuses to reuse an existing installation of another recipe, because running jobs may still use it.

## Validation

The setup provides three short validation jobs.

| Check | Coverage |
|---|---|
| CPU | Run p4est and t8code advection serially and with four Polyester threads, using the items of [test_threaded.jl](../test/test_threaded.jl). |
| MPI | Run one rank per node on two nodes, collective HDF5 I/O and the existing p4est and t8code MPI advection items. |
| GPU | Run the existing CUDA item, then verify distinct GPUs, device buffer exchange and a distributed p4est solve with Float64 GPU storage. |

## Benchmarks

[benchmark/scaling](../benchmark/scaling) holds the scaling benchmarks.
Its `run.jl` measures the [performance index (PID)](../docs/src/performance.md) of a case, a file that names an existing elixir and its `trixi_include` overrides.
Each scaling point runs as its own job and writes its PID as a part `hpc-benchmarks/<suite name>/<part>.json`, for example `hpc-benchmarks/Threads 1.10 PID/threads=8.json`.
The GitHub workflow joins the parts of all jobs into one benchmark suite per series and Julia version.
Benchmarks run with `--check-bounds=auto` instead of the `yes` of the checks.

| Series | Points | Allocation |
|---|---|---|
| Threads | [euler_source_terms.jl](../benchmark/scaling/euler_source_terms.jl) with about 2.1 million degrees of freedom on 1, 8, 24, 48, 96 and 192 threads. | A whole node. |
| MPI | The same case on 8, 24, 48, 96 and 192 ranks of one node and 384 ranks on two nodes. | Whole nodes. |
| GPU | [taylor_green_vortex_cuda.jl](../benchmark/scaling/taylor_green_vortex_cuda.jl) on one and two H100 GPUs. | Two GPUs with 24 cores each. |

Because the benchmarks are memory bound, the smallest parallel point is one CCD of eight cores with one L3 cache domain.
The single thread measures the serial performance without saturated memory bandwidth, a single rank would repeat it.

The threads and ranks are pinned densely into the CCDs, they fill the first socket of 96 cores before the second.
The points with 192 threads or ranks fill one node, the point with 384 ranks fills two nodes.

The number of time steps is proportional to the count, to get a similar runtime for every core count.
The end time of every case lies beyond its steps, so `maxiters` ends each run and `run.jl` fails otherwise.

The fastest of three iterations is the measured result.

The published metric is the PID for every count.
Ideal scaling keeps the PID constant across all counts.
The problem size is fixed, so at high counts the working set fits into the combined L3 caches and the PID can drop below the one of eight cores.
These PIDs show the cache capacity rather than the parallel efficiency.

The history of the default branch is recorded on the `hpc-results` branch, a dashboard is not deployed yet.

The [benchmark configuration](../.github/hpc-benchmark.yml) assigns the alert and failure thresholds to the suites by their names, PR runs compare with the history without recording.

## Setup

Follow the [setup of `pc2/hpc-cb-workflow`](https://github.com/pc2/hpc-cb-workflow#setup) for GitLab mirroring, tokens and GitHub secrets.

The mirror is the GitLab project `pc2-ci/julia/trixi.jl` on `git.uni-paderborn.de` with `otus-shell` and `otus-slurm` runners.

The following variables are needed additionally.

| Variable | Where | Current value |
|---|---|---|
| `GITLAB_PROJECT_ID` | GitHub Actions repository variable | `10376` |
| `HPC_ACCOUNT` | GitLab CI/CD variable | `hpc-prf-cobentx` |
| `CPU_PARTITION` | GitLab CI/CD variable | `normal` |
| `GPU_PARTITION` | GitLab CI/CD variable | `gpu_h100` |
| `CI_DEPOT_ROOT` | GitLab CI/CD variable, optional | Default of [env.sh](env.sh) |
