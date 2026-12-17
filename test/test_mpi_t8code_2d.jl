@testsnippet MPIT8codeMesh2D begin
    EXAMPLES_DIR = joinpath(examples_dir(), "t8code_2d_dgsem")
end

@testitem "T8codeMesh MPI 2D: elixir_advection_basic.jl" setup=[Setup, MPIT8codeMesh2D] tags=[:mpi] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        # Expected errors are exactly the same as with TreeMesh!
                        l2=[8.311947673061856e-6],
                        linf=[6.627000273229378e-5])

    @testset "error-based step size control" begin
        mpi_isroot() && println("-"^100)
        mpi_isroot() &&
            println("elixir_advection_basic.jl with error-based step size control")

        # Use callbacks without stepsize_callback to test error-based step size control
        callbacks = CallbackSet(summary_callback, analysis_callback)
        sol = solve(ode, RDPK3SpFSAL35(); abstol = 1.0e-4, reltol = 1.0e-4,
                    ode_default_options()..., callback = callbacks)
        summary_callback()
        errors = analysis_callback(sol)
        if mpi_isroot()
            @test errors.l2≈[3.3022040342579066e-5] rtol=1.0e-4
            @test errors.linf≈[0.00011787417954578494] rtol=1.0e-4
        end
    end

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh MPI 2D: elixir_advection_nonconforming_flag.jl" setup=[
    Setup,
    MPIT8codeMesh2D
] tags=[:mpi] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_nonconforming_flag.jl"),
                        l2=[3.198940059144588e-5],
                        linf=[0.00030636069494005547])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh MPI 2D: elixir_advection_unstructured_flag.jl" setup=[
    Setup,
    MPIT8codeMesh2D
] tags=[:mpi] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_unstructured_flag.jl"),
                        l2=[0.0005379687442422346],
                        linf=[0.007438525029884735])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh MPI 2D: elixir_advection_unstructured_flag.jl (Gmsh boundary names)" setup=[
    Setup,
    MPIT8codeMesh2D,
    T8codeBoundaryNames
] tags=[:mpi] begin
    # Same as the serial test item in `test_t8code_2d.jl`.
    # TODO: Insert the reference values of the serial test item after the first run.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_unstructured_flag.jl"),
                        mesh_file=Trixi.download("https://media.githubusercontent.com/media/DLR-AMR/t8data/26728016e4cf414a17c9e2fd43ad2be5e2915c69/meshes/trixi/tests/square_boundary_names.msh",
                                                 joinpath(examples_dir(),
                                                          "t8code_2d_dgsem",
                                                          "square_boundary_names.msh")),
                        mapping_flag=nothing,
                        boundary_conditions=(; left = boundary_condition,
                                             top = boundary_condition,
                                             right = boundary_condition_do_nothing,
                                             bottom = boundary_condition_do_nothing),
                        l2=[NaN],
                        linf=[NaN])
    # Each rank checks the names of its boundaries. Before the boundary names were
    # indexed by the global tree id, the trees on ranks > 0 got the names of other trees.
    @test count_wrong_boundary_names(semi, (:left, :right, :bottom, :top)) == 0

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh MPI 2D: elixir_advection_amr_solution_independent.jl" setup=[
    Setup,
    MPIT8codeMesh2D
] tags=[:mpi] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_amr_solution_independent.jl"),
                        # Expected errors are exactly the same as with TreeMesh!
                        l2=[4.949660644033807e-5],
                        linf=[0.0004867846262313763])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh MPI 2D: elixir_advection_amr_unstructured_flag.jl" setup=[
    Setup,
    MPIT8codeMesh2D
] tags=[:mpi] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_amr_unstructured_flag.jl"),
                        l2=[0.0012808538770534917],
                        linf=[0.017526900166598143])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh MPI 2D: elixir_advection_restart.jl" setup=[Setup, MPIT8codeMesh2D] tags=[:mpi] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_restart.jl"),
                        l2=[4.507575525876275e-6],
                        linf=[6.21489667023134e-5])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh MPI 2D: elixir_euler_source_terms_nonconforming_unstructured_flag.jl" setup=[
    Setup,
    MPIT8codeMesh2D
] tags=[:mpi] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonconforming_unstructured_flag.jl"),
                        l2=[
                            0.0034516244508588046,
                            0.0023420334036925493,
                            0.0024261923964557187,
                            0.004731710454271893
                        ],
                        linf=[
                            0.04155789011775046,
                            0.024772109862748914,
                            0.03759938693042297,
                            0.08039824959535657
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh MPI 2D: check_axes" setup=[Setup, MPIT8codeMesh2D] tags=[:mpi] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_nonconforming_flag.jl"),
                        maxiters=1)
    mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
    u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)
    @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

    # Make sure that there are MPI interfaces and MPI mortars (on some rank)
    @test Trixi.MPI.Allreduce(Trixi.nmpiinterfaces(dg, cache), +,
                              Trixi.mpi_comm()) > 0
    @test Trixi.MPI.Allreduce(Trixi.nmpimortars(dg, cache), +, Trixi.mpi_comm()) > 0
    for container in (cache.elements, cache.interfaces, cache.mpi_interfaces,
                      cache.boundaries, cache.mortars, cache.mpi_mortars)
        @test Trixi.check_axes(container, equations, dg, cache) === nothing
    end
end
