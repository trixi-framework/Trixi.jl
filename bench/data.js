window.BENCHMARK_DATA = {
  "lastUpdate": 1797104077627,
  "repoUrl": "https://github.com/trixi-framework/Trixi.jl",
  "entries": {
    "GPU 1.10 PID": [
      {
        "commit": {
          "author": {
            "name": "Gerrit Pape",
            "username": "papeg",
            "email": "gerrit.pape@uni-paderborn.de"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "a86977aa32c6f896f71bb960e0736ed5a9c3220e",
          "message": "Continuous Benchmarking on Otus (#3460)\n\n* add Otus HPC setup\n\n* set up .gitlab-ci.yml\n\n* set jacamar job prefix\n\n* reduce GPU job time\n\n* update threaded tests\n\n* use /tmp on compute nodes\n\n* fix world age error\n\nhttps://docs.julialang.org/en/v1/manual/worldage/\n\n* configure MPI so MPI.jl likes it\n\n* update CI settings\n\nMPI on two nodes\nexpress queue for GPU (for now)\ndescriptive job name\n\n* use hpc-cb-workflow\n\n* update workflow including run form and check names\n\n* upload only each jobs own results\n\n* add scaling benchmarks for threads, MPI and GPU\n\n* scale benchmark steps with the count\n\n* push results to pages\n\n* check elixir result\n\n* some polish\n\n* change /tmp handling on compute nodes\n\n* document run_hpc\n\n* make CPU benchmarks more consistent\n\n- exclusive nodes\n- pin threads compactly\n- log the bindings\n- repeat and keep fastest repetition\n\n* more splits in HPC README\n\n* update hpc-cb-workflow to use reactions\n\n* GPU divergence is solved after rebase\n\n* update README\n\n* simplify preparation\n\n* update benchmark definitions and setup\n\n* update setup description\n\n* lower time limit and no more express queue\n\n* update hpc-cb-workflow\n\n- simpler benchmark configuration\n- additional permission check\n\n* Update hpc/README.md\n\nCo-authored-by: Hendrik Ranocha <ranocha@users.noreply.github.com>\n\n* use heterogeneous backend pattern for scaling cuda elixir\n\n* use history mode for results\n\n* set weekly schedule and default all for it\n\n* update external dependencies, pin the version to detect changes\n\n* update scaling points and scale gpu steps\n\n* update hpc-cb-workflow and drop efficiency as primary metric\n\n* harden depot setup\n\n* remove verbose flag from GPU benchmark elixirs\n\n* run only polyester\n\n* start GPU runs with one thread\n\n* no interactive thread for the threading benchmarks with julia 1.13\n\n* update slurm parameters\n\n* increase tspan, so that maxiters is reached\n\n---------\n\nCo-authored-by: Hendrik Ranocha <ranocha@users.noreply.github.com>",
          "timestamp": "2026-12-11T15:55:14Z",
          "url": "https://github.com/trixi-framework/Trixi.jl/commit/a86977aa32c6f896f71bb960e0736ed5a9c3220e"
        },
        "date": 1797104077620,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "taylor_green_vortex/gpus=2",
            "value": 9.112296352952887e-10,
            "unit": "s"
          }
        ]
      }
    ]
  }
}