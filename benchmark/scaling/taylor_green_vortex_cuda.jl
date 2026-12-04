# Taylor-Green vortex of the CUDA benchmark with one GPU per rank.

using CUDA

comm_node = Trixi.MPI.Comm_split_type(Trixi.mpi_comm(), Trixi.MPI.COMM_TYPE_SHARED,
                                      Trixi.mpi_rank())
KernelAbstractions.device!(CUDABackend(), Trixi.MPI.Comm_rank(comm_node) + 1)
elixir = joinpath(@__DIR__, "..", "CUDA", "elixir_euler_taylor_green_vortex.jl")
overrides = (; initial_refinement_level = 3, maxiters = 500, storage_type = CuArray,
             real_type = Float64, analysis_callback = TrivialCallback())
