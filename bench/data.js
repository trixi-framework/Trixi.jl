window.BENCHMARK_DATA = {
  "lastUpdate": 1797642991888,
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
      },
      {
        "commit": {
          "author": {
            "name": "Hendrik Ranocha",
            "username": "ranocha",
            "email": "ranocha@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "70c44df184415847bb87178ae7d41353bf6ccb72",
          "message": "use outward normal also for parabolic BCs on the TreeMesh (#3540)\n\n* use outward normal also for parabolic BCs on the TreeMesh\n\n* update comments",
          "timestamp": "2026-12-18T15:56:10Z",
          "url": "https://github.com/trixi-framework/Trixi.jl/commit/70c44df184415847bb87178ae7d41353bf6ccb72"
        },
        "date": 1797642881699,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "taylor_green_vortex/gpus=1",
            "value": 7.938866499704958e-10,
            "unit": "s"
          },
          {
            "name": "taylor_green_vortex/gpus=2",
            "value": 9.09018393902529e-10,
            "unit": "s"
          }
        ]
      }
    ],
    "MPI 1.10 PID": [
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
        "date": 1797104097517,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "euler_source_terms/ranks=192",
            "value": 8.861647665010762e-8,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=24",
            "value": 1.523813901258822e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=384",
            "value": 1.5308730802590346e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=48",
            "value": 1.456878554203675e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=8",
            "value": 1.4767655757393424e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=96",
            "value": 1.3577527577154802e-7,
            "unit": "s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Hendrik Ranocha",
            "username": "ranocha",
            "email": "ranocha@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "70c44df184415847bb87178ae7d41353bf6ccb72",
          "message": "use outward normal also for parabolic BCs on the TreeMesh (#3540)\n\n* use outward normal also for parabolic BCs on the TreeMesh\n\n* update comments",
          "timestamp": "2026-12-18T15:56:10Z",
          "url": "https://github.com/trixi-framework/Trixi.jl/commit/70c44df184415847bb87178ae7d41353bf6ccb72"
        },
        "date": 1797642921280,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "euler_source_terms/ranks=192",
            "value": 1.0179005980769573e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=24",
            "value": 1.449309564774715e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=384",
            "value": 1.5759551385143345e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=48",
            "value": 1.4306850745886213e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=8",
            "value": 1.4330244914377768e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=96",
            "value": 1.36506223552095e-7,
            "unit": "s"
          }
        ]
      }
    ],
    "MPI 1.13 PID": [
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
        "date": 1797104117676,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "euler_source_terms/ranks=192",
            "value": 1.0986492913363226e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=24",
            "value": 1.5365004250349636e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=384",
            "value": 1.9668049525453897e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=48",
            "value": 1.4563887545350636e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=8",
            "value": 1.4865480442197305e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=96",
            "value": 1.3423934836720022e-7,
            "unit": "s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Hendrik Ranocha",
            "username": "ranocha",
            "email": "ranocha@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "70c44df184415847bb87178ae7d41353bf6ccb72",
          "message": "use outward normal also for parabolic BCs on the TreeMesh (#3540)\n\n* use outward normal also for parabolic BCs on the TreeMesh\n\n* update comments",
          "timestamp": "2026-12-18T15:56:10Z",
          "url": "https://github.com/trixi-framework/Trixi.jl/commit/70c44df184415847bb87178ae7d41353bf6ccb72"
        },
        "date": 1797642941257,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "euler_source_terms/ranks=192",
            "value": 9.938369020581905e-8,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=24",
            "value": 1.465987781016696e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=384",
            "value": 2.1897459783167516e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=48",
            "value": 1.4278335861942137e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=8",
            "value": 1.4285989234503797e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/ranks=96",
            "value": 1.3645818062549305e-7,
            "unit": "s"
          }
        ]
      }
    ],
    "Threads 1.10 PID": [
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
        "date": 1797104136970,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "euler_source_terms/threads=1",
            "value": 5.52849599647522e-8,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=192",
            "value": 3.221774927187106e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=24",
            "value": 1.5500122522498547e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=48",
            "value": 1.6328146470926575e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=8",
            "value": 1.4745263765590398e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=96",
            "value": 2.1172523327756004e-7,
            "unit": "s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Hendrik Ranocha",
            "username": "ranocha",
            "email": "ranocha@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "70c44df184415847bb87178ae7d41353bf6ccb72",
          "message": "use outward normal also for parabolic BCs on the TreeMesh (#3540)\n\n* use outward normal also for parabolic BCs on the TreeMesh\n\n* update comments",
          "timestamp": "2026-12-18T15:56:10Z",
          "url": "https://github.com/trixi-framework/Trixi.jl/commit/70c44df184415847bb87178ae7d41353bf6ccb72"
        },
        "date": 1797642967784,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "euler_source_terms/threads=1",
            "value": 5.0545420932769776e-8,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=192",
            "value": 3.281007709906878e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=24",
            "value": 1.5010645889401747e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=48",
            "value": 1.6253429012572127e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=8",
            "value": 1.4044232883603555e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=96",
            "value": 2.0600237295939792e-7,
            "unit": "s"
          }
        ]
      }
    ],
    "Threads 1.13 PID": [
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
        "date": 1797104153941,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "euler_source_terms/threads=1",
            "value": 5.738416102091473e-8,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=192",
            "value": 3.302847133704794e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=24",
            "value": 1.538351321387229e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=48",
            "value": 1.6282784986831684e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=8",
            "value": 1.449154637554499e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=96",
            "value": 2.0558873302944322e-7,
            "unit": "s"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Hendrik Ranocha",
            "username": "ranocha",
            "email": "ranocha@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "70c44df184415847bb87178ae7d41353bf6ccb72",
          "message": "use outward normal also for parabolic BCs on the TreeMesh (#3540)\n\n* use outward normal also for parabolic BCs on the TreeMesh\n\n* update comments",
          "timestamp": "2026-12-18T15:56:10Z",
          "url": "https://github.com/trixi-framework/Trixi.jl/commit/70c44df184415847bb87178ae7d41353bf6ccb72"
        },
        "date": 1797642991878,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "euler_source_terms/threads=1",
            "value": 5.508330589930216e-8,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=192",
            "value": 3.215351874313926e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=24",
            "value": 1.4855307182929535e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=48",
            "value": 1.6310163974090537e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=8",
            "value": 1.382923190079336e-7,
            "unit": "s"
          },
          {
            "name": "euler_source_terms/threads=96",
            "value": 2.0476733785126033e-7,
            "unit": "s"
          }
        ]
      }
    ],
    "GPU 1.13 PID": [
      {
        "commit": {
          "author": {
            "name": "Hendrik Ranocha",
            "username": "ranocha",
            "email": "ranocha@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "70c44df184415847bb87178ae7d41353bf6ccb72",
          "message": "use outward normal also for parabolic BCs on the TreeMesh (#3540)\n\n* use outward normal also for parabolic BCs on the TreeMesh\n\n* update comments",
          "timestamp": "2026-12-18T15:56:10Z",
          "url": "https://github.com/trixi-framework/Trixi.jl/commit/70c44df184415847bb87178ae7d41353bf6ccb72"
        },
        "date": 1797642902285,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "taylor_green_vortex/gpus=1",
            "value": 7.750987824535065e-10,
            "unit": "s"
          },
          {
            "name": "taylor_green_vortex/gpus=2",
            "value": 9.072028595299945e-10,
            "unit": "s"
          }
        ]
      }
    ]
  }
}