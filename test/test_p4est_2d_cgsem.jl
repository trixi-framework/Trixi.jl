@testsnippet P4estMesh2DCGSEM begin
    using Trixi: AssemblyCGSEM, assemble_and_apply_jacobian_hyperbolic!,
                 assemble_and_apply_jacobian_parabolic!, l2_projection!,
                 nnodes_unique, local_nodes_of, eachinterface, index_to_start_step_2d

    EXAMPLES_DIR = joinpath(examples_dir(), "p4est_2d_cgsem")
    # Some test items run DGSEM elixirs with `solver = CGSEM(...)`
    EXAMPLES_DIR_DGSEM = joinpath(examples_dir(), "p4est_2d_dgsem")

    # Maximum absolute difference between the values of `u` on the two sides of an
    # interface, over all variables (the first index of `u`, e.g., also the auxiliary
    # variables), nodes, and interfaces in `cache.interfaces`. It is
    # zero if and only if `u` is continuous across all element interfaces; on a conforming
    # mesh, this implies continuity at all shared nodes, including those shared only
    # through a vertex. It does not use `AssemblyCGSEM` and thus also checks the numbering.
    # The interface nodes are iterated as in `prolong2interfaces!` for `P4estMesh{2}`.
    function max_interface_jump(u, mesh::P4estMesh{2}, equations, dg, cache)
        (; neighbor_ids, node_indices) = cache.interfaces
        index_range = eachnode(dg)

        jump = zero(eltype(u))
        for interface in eachinterface(dg, cache)
            primary_element = neighbor_ids[1, interface]
            secondary_element = neighbor_ids[2, interface]
            primary_indices = node_indices[1, interface]
            secondary_indices = node_indices[2, interface]

            i_primary, i_primary_step = index_to_start_step_2d(primary_indices[1],
                                                               index_range)
            j_primary, j_primary_step = index_to_start_step_2d(primary_indices[2],
                                                               index_range)
            i_secondary, i_secondary_step = index_to_start_step_2d(secondary_indices[1],
                                                                   index_range)
            j_secondary, j_secondary_step = index_to_start_step_2d(secondary_indices[2],
                                                                   index_range)

            for i in index_range
                for v in axes(u, 1)
                    jump = max(jump,
                               abs(u[v, i_primary, j_primary, primary_element] -
                                   u[v, i_secondary, j_secondary, secondary_element]))
                end
                i_primary += i_primary_step
                j_primary += j_primary_step
                i_secondary += i_secondary_step
                j_secondary += j_secondary_step
            end
        end

        return jump
    end

    # Convenience method for the solution vector of a CGSEM semidiscretization
    function max_interface_jump(u_ode::AbstractVector, semi)
        mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(u_ode, semi)
        return max_interface_jump(u, mesh, equations, solver.dg, cache)
    end

    # Curved mapping of [-1, 1]^2 onto itself that is the identity on the boundary and
    # hence compatible with periodic boundaries, cf.
    # `examples/p4est_2d_dgsem/elixir_advection_diffusion_periodic_curved.jl`.
    function mapping_periodic_curved(xi, eta)
        x = xi + 0.1 * sin(pi * xi) * sin(pi * eta)
        y = eta + 0.1 * sin(pi * xi) * sin(pi * eta)
        return SVector(x, y)
    end

    # DGSEM discretization of the compressible Euler equations on a periodic curved mesh,
    # the `CGSEM` wrapping its solver, and the corresponding gather-scatter data
    function setup_euler_periodic_curved(initial_condition; polydeg = 3,
                                         initial_refinement_level = 1)
        equations = CompressibleEulerEquations2D(1.4)
        solver = DGSEM(polydeg = polydeg, surface_flux = flux_lax_friedrichs)
        mesh = P4estMesh((4, 3); polydeg = 3, mapping = mapping_periodic_curved,
                         initial_refinement_level = initial_refinement_level,
                         periodicity = true)
        boundary_conditions = boundary_condition_periodic
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions)
        cgsem = CGSEM(solver)
        assembly = AssemblyCGSEM(mesh, equations, cgsem, semi.cache)
        return semi, cgsem, assembly
    end
end

@testitem "CGSEM 2D (P4estMesh): number of unique nodes" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    equations = LinearScalarAdvectionEquation2D((1.0, 1.0))
    trees_per_dimension = (3, 2)

    for polydeg in (1, 3), initial_refinement_level in (0, 1),
        periodicity in (true, false)

        mesh = P4estMesh(trees_per_dimension; polydeg = 1,
                         coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                         initial_refinement_level = initial_refinement_level,
                         periodicity = periodicity)
        solver = DGSEM(polydeg = polydeg)
        cache = Trixi.create_cache_hyperbolic(mesh, equations, solver, Float64, Float64)
        assembly = AssemblyCGSEM(mesh, equations, CGSEM(solver), cache)

        # `polydeg` distinct nodes per element and direction, plus one on a
        # nonperiodic boundary
        n_x, n_y = trees_per_dimension .* 2^initial_refinement_level .* polydeg
        expected = periodicity ? n_x * n_y : (n_x + 1) * (n_y + 1)
        @test nnodes_unique(assembly) == expected

        # Every element-local node belongs to exactly one global node
        @test length(assembly.copies) == Trixi.ndofs(mesh, solver, cache)
        @test assembly.offsets[end] == length(assembly.copies) + 1
        @test allunique(assembly.copies)

        # The rows of the global-to-local map are sorted by element id and partition
        # the element-local nodes; vertices are shared by four elements for a uniform
        # Cartesian mesh.
        rows = [local_nodes_of(n, assembly) for n in 1:nnodes_unique(assembly)]
        @test all(issorted, rows)
        @test reduce(vcat, rows) == assembly.copies
        @test maximum(length, rows) == 4
        @test minimum(length, rows) == (polydeg == 1 && periodicity ? 4 : 1)
        @test_throws BoundsError local_nodes_of(nnodes_unique(assembly) + 1, assembly)

        @test occursin("unique nodes", repr(assembly))
    end
end

@testitem "CGSEM 2D (P4estMesh): L2 projection" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # The initial condition is evaluated pointwise, so it is single-valued at the shared
    # nodes up to roundoff even if it is discontinuous. Add a different constant in each
    # element to obtain genuinely multi-valued data.
    semi, cgsem, assembly = setup_euler_periodic_curved(initial_condition_weak_blast_wave)
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    u_ode = compute_coefficients(0.0, semi)
    u = Trixi.wrap_array(u_ode, semi)
    for element in eachelement(solver, cache), j in eachnode(solver),
        i in eachnode(solver), v in eachvariable(equations)

        u[v, i, j, element] += 0.1 * sin(element)
    end
    @test max_interface_jump(u, mesh, equations, solver, cache) > 0.01
    integrals = Trixi.integrate(cons2cons, u_ode, semi)

    l2_projection!(u, assembly, mesh, equations, cgsem, cache)
    @test max_interface_jump(u, mesh, equations, solver, cache) == 0.0

    # The projection preserves the integral of every variable
    @test isapprox(Trixi.integrate(cons2cons, u_ode, semi), integrals, rtol = 1e-14)

    # The projection is idempotent up to roundoff errors
    u_ode_projected = copy(u_ode)
    l2_projection!(u, assembly, mesh, equations, cgsem, cache)
    @test maximum(abs, u_ode - u_ode_projected) <= 10 * eps() * maximum(abs, u_ode)

    # The projection changes smooth data only by roundoff
    u_ode_smooth = compute_coefficients(initial_condition_convergence_test, 0.0, semi)
    u_ode_smooth_before = copy(u_ode_smooth)
    l2_projection!(Trixi.wrap_array(u_ode_smooth, semi), assembly, mesh, equations,
                   cgsem, cache)
    @test maximum(abs, u_ode_smooth - u_ode_smooth_before) <=
          100 * eps() * maximum(abs, u_ode_smooth_before)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities); the threading macro may allocate a few bytes
    @test (@allocated l2_projection!(u, assembly, mesh, equations, cgsem, cache)) < 1000
end

@testitem "CGSEM 2D (P4estMesh): assembly" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    semi, cgsem, assembly = setup_euler_periodic_curved(initial_condition_weak_blast_wave)
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    (; weights) = solver.basis

    # Deterministic pseudo-random element-local residuals
    du_ode = compute_coefficients(0.0, semi)
    du_ode .= sin.(eachindex(du_ode))
    du_ode_raw = copy(du_ode)
    du = Trixi.wrap_array(du_ode, semi)
    du_raw = Trixi.wrap_array(du_ode_raw, semi)

    assemble_and_apply_jacobian_hyperbolic!(du, assembly, mesh, equations, cgsem, cache)
    @test max_interface_jump(du, mesh, equations, solver, cache) == 0.0

    # The assembled values satisfy sum_n (sum_k w J_k) du_n = -sum_k w du_k for every
    # global node, so the volume integral of the result equals minus the weighted sum of
    # the raw residuals
    integral = Trixi.integrate(cons2cons, du_ode, semi, normalize = false)
    expected = -sum(weights[i] * weights[j] *
                    Trixi.get_node_vars(du_raw, equations, solver, i, j, element)
                    for element in eachelement(solver, cache), j in eachnode(solver),
                        i in eachnode(solver))
    @test isapprox(integral, expected, rtol = 1e-13)

    # At interior nodes, the assembly is exactly `apply_jacobian!` of DGSEM
    du_ode_dg = copy(du_ode_raw)
    du_dg = Trixi.wrap_array(du_ode_dg, semi)
    Trixi.apply_jacobian!(nothing, du_dg, mesh, equations, solver, cache)
    interior = 2:(Trixi.nnodes(solver) - 1)
    @test view(du, :, interior, interior, :) == view(du_dg, :, interior, interior, :)

    # The parabolic assembly differs only by the sign, cf. `apply_jacobian_parabolic!`
    du_ode_parabolic = copy(du_ode_raw)
    du_parabolic = Trixi.wrap_array(du_ode_parabolic, semi)
    assemble_and_apply_jacobian_parabolic!(du_parabolic, assembly, mesh, equations,
                                           cgsem, cache)
    @test du_parabolic == -du

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities); the threading macro may allocate a few bytes
    @test (@allocated assemble_and_apply_jacobian_hyperbolic!(du, assembly, mesh, equations,
                                                              cgsem, cache)) < 1000
end

@testitem "CGSEM 2D (P4estMesh): assembly errors" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    equations = LinearScalarAdvectionEquation2D((1.0, 1.0))
    mesh = P4estMesh((2, 2); polydeg = 1,
                     coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                     initial_refinement_level = 1, periodicity = true)

    # Nonconforming meshes are not supported: refine the bottom left quadrant of each
    # tree once more (cf. `examples/p4est_2d_dgsem/elixir_advection_nonconforming_flag.jl`)
    function refine_fn(p4est, which_tree, quadrant)
        quadrant_obj = unsafe_load(quadrant)
        if quadrant_obj.x == 0 && quadrant_obj.y == 0
            return Cint(1)
        else
            return Cint(0)
        end
    end
    refine_fn_c = @cfunction(refine_fn, Cint,
                             (Ptr{Trixi.p4est_t}, Ptr{Trixi.p4est_topidx_t},
                              Ptr{Trixi.p4est_quadrant_t}))
    Trixi.refine_p4est!(mesh.p4est, false, refine_fn_c, C_NULL)

    solver = DGSEM(polydeg = 3)
    cache = Trixi.create_cache_hyperbolic(mesh, equations, solver, Float64, Float64)
    @test Trixi.nmortars(cache.mortars) > 0
    @test_throws ArgumentError AssemblyCGSEM(mesh, equations, CGSEM(solver), cache)
end

@testitem "CGSEM 2D (P4estMesh): elixir_advection_basic.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        l2=[0.0002815770105516991],
                        linf=[0.0015513438749037434])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # The solution stays continuous
    @test max_interface_jump(sol.u[end], semi) == 0.0

    # The summary shows the number of element-local (DGSEM) nodes of the 16 x 16 elements
    # and the number of unique (CGSEM) nodes of the periodic mesh, (16 * 3)^2
    summary_semi = repr(MIME"text/plain"(), semi)
    @test occursin(r"total DGSEM #DOFs per field:\W+4096\W", summary_semi)
    @test occursin(r"total unique CGSEM #DOFs per field:\W+2304\W", summary_semi)
    @test !occursin("total #DOFs per field", summary_semi)

    # Plotting and type adaptation are forwarded to the DGSEM solver
    @test PlotData2D(sol) isa Trixi.PlotData2DTriangulated
    @test PlotData1D(sol; slice = :y, point = (0.1, 0.2)) isa Trixi.PlotData1D
    u = Trixi.wrap_array(sol.u[end], semi)
    @test ScalarPlotData2D(u[1, :, :, :], semi) isa Trixi.PlotData2DTriangulated
    semi32 = Trixi.trixi_adapt(Array, Float32, semi)
    @test real(semi32.solver) == Float32
    @test real(semi32.solver.dg) == Float32
    @test eltype(semi32.cache.assembly.inverse_sum_jacobian) == Float32
end

@testitem "CGSEM 2D (P4estMesh): elixir_advection_basic.jl (convergence)" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # Observed order of convergence of the central CGSEM scheme on the curved mesh
    eocs, _ = convergence_test(@__MODULE__,
                               joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"), 3;
                               initial_refinement_level = 0, tspan = (0.0, 0.5))
    mean_convergence = Trixi.calc_mean_convergence(eocs)
    @test isapprox(mean_convergence[:l2], [3.858734049173437], rtol = 0.05)
    @test isapprox(mean_convergence[:linf], [3.647081230807921], rtol = 0.05)
end

@testitem "CGSEM 2D (P4estMesh): elixir_euler_free_stream.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # Free-stream preservation on the curved mesh with weakly imposed Dirichlet
    # boundary conditions and flux differencing: all errors are at roundoff level
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_free_stream.jl"),
                        l2=[
                            2.6102233325946257e-15,
                            1.1447479911078741e-14,
                            1.1079551626617037e-14,
                            1.16768963220328e-14
                        ],
                        linf=[
                            1.5987211554602254e-14,
                            1.2644052471699752e-13,
                            9.769962616701378e-14,
                            9.414691248821327e-14
                        ],
                        # roundoff-level values, cf. the DGSEM free-stream test
                        atol=2.0e-12)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # The solution stays continuous
    @test max_interface_jump(sol.u[end], semi) == 0.0

    # Surface integrals of the pressure: the boundaries `x_neg` (x = 0) and `y_neg`
    # (y = 0) of the mapping are straight segments of length 3 with outward normals
    # (-1, 0) and (0, -1), and the pressure of the free stream is 3.99
    u = Trixi.wrap_array(sol.u[end], semi)
    du = zero(u)
    drag = AnalysisSurfaceIntegral((:x_neg,),
                                   DragCoefficientPressure2D(0.0, 1.0, 1.0, 1.0))
    lift = AnalysisSurfaceIntegral((:y_neg,),
                                   LiftCoefficientPressure2D(0.0, 1.0, 1.0, 1.0))
    @test Trixi.analyze(drag, du, u, sol.t[end], semi) ≈ -3.99 * 3 / 0.5
    @test Trixi.analyze(lift, du, u, sol.t[end], semi) ≈ -3.99 * 3 / 0.5
end

@testitem "CGSEM 2D (P4estMesh): elixir_euler_source_terms.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_source_terms.jl"),
                        l2=[
                            0.000895262985930122,
                            0.0006580790353505263,
                            0.000658079035350117,
                            0.0014968204204355083
                        ],
                        linf=[
                            0.004949691922103039,
                            0.004873770026974311,
                            0.0048737700269609885,
                            0.008909059775469075
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # The solution stays continuous although the source terms are evaluated at node
    # coordinates that differ by roundoff between the copies of a node
    @test max_interface_jump(sol.u[end], semi) == 0.0

    # Observed order of convergence with source terms and Dirichlet boundary conditions
    eocs, _ = convergence_test(@__MODULE__,
                               joinpath(EXAMPLES_DIR, "elixir_euler_source_terms.jl"),
                               3; initial_refinement_level = 0, tspan = (0.0, 0.5))
    mean_convergence = Trixi.calc_mean_convergence(eocs)
    @test isapprox(mean_convergence[:l2],
                   [
                       3.681436079357308,
                       3.7363468691830493,
                       3.736346869177713,
                       3.812613300064779
                   ], rtol = 0.05)
end

@testitem "CGSEM 2D (P4estMesh): elixir_euler_ec.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_ec.jl"),
                        l2=[
                            0.1223818734047356,
                            0.09921498279250525,
                            0.09923553122903732,
                            0.4474479179138367
                        ],
                        linf=[
                            0.3017800167995779,
                            0.2879413580175879,
                            0.29050273964712503,
                            1.085125018348565
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # The solution stays continuous
    @test max_interface_jump(sol.u[end], semi) == 0.0

    # Flux differencing with an entropy-conservative two-point flux is entropy
    # conservative in the interior, which is the whole domain on this periodic mesh
    t = sol.t[end]
    u_ode = sol.u[end]
    du_ode = similar(u_ode)
    Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, t)
    u = Trixi.wrap_array(u_ode, semi)
    du = Trixi.wrap_array(du_ode, semi)
    @test abs(Trixi.analyze(Trixi.entropy_timederivative, du, u, t, semi)) < 1e-12
end

@testitem "CGSEM 2D (P4estMesh): elixir_euler_shockcapturing.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_shockcapturing.jl"),
                        l2=[
                            0.09143138442458294,
                            0.10434435741181056,
                            0.10434817762209272,
                            0.33607404448023165
                        ],
                        linf=[
                            0.20113968373283186,
                            0.34321185058998693,
                            0.34303766697132626,
                            0.7425324867387526
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # The solution stays continuous with the blended subcell finite volume method
    @test max_interface_jump(sol.u[end], semi) == 0.0

    # The shock-capturing indicator is available as an element variable for the
    # solution files
    element_variables = Dict{Symbol, Any}()
    Trixi.get_element_variables!(element_variables, sol.u[end], semi)
    @test haskey(element_variables, :indicator_shock_capturing)
end

@testitem "CGSEM 2D (P4estMesh): elixir_advection_diffusion_periodic_curved.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # The DGSEM elixir with CGSEM on a periodic curved mesh
    @test_trixi_include(joinpath(EXAMPLES_DIR_DGSEM,
                                 "elixir_advection_diffusion_periodic_curved.jl"),
                        solver=CGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs),
                        initial_refinement_level=1, tspan=(0.0, 0.5),
                        l2=[0.00048714345020574876], linf=[0.002413067509416944])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)

    # The solution stays continuous, and so does the parabolic time derivative, which
    # is assembled separately from the hyperbolic one
    @test max_interface_jump(sol.u[end], semi) == 0.0
    du_ode = similar(sol.u[end])
    Trixi.rhs_parabolic!(du_ode, sol.u[end], semi, sol.t[end])
    @test max_interface_jump(du_ode, semi) == 0.0

    # Observed order of convergence of the parabolic terms with element-local gradients
    eocs, _ = convergence_test(@__MODULE__,
                               joinpath(EXAMPLES_DIR_DGSEM,
                                        "elixir_advection_diffusion_periodic_curved.jl"),
                               3;
                               solver = CGSEM(polydeg = 3,
                                              surface_flux = flux_lax_friedrichs),
                               initial_refinement_level = 0, tspan = (0.0, 0.2))
    mean_convergence = Trixi.calc_mean_convergence(eocs)
    @test isapprox(mean_convergence[:l2], [3.9117512698919903], rtol = 0.05)
    @test isapprox(mean_convergence[:linf], [3.7411657034311125], rtol = 0.05)
end

@testitem "CGSEM 2D (P4estMesh): elixir_advection_diffusion_nonperiodic.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # Dirichlet conditions enter via the boundary lift of the gradients, Neumann
    # conditions via the boundary flux of the divergence
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_diffusion_nonperiodic.jl"),
                        initial_refinement_level=1, tspan=(0.0, 0.5),
                        l2=[0.0014219602663244557], linf=[0.029142318913821436])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)

    # The solution stays continuous
    @test max_interface_jump(sol.u[end], semi) == 0.0

    # The summary shows the number of element-local (DGSEM) nodes of the 8 x 8 elements
    # and the number of unique (CGSEM) nodes of the nonperiodic mesh, (8 * 3 + 1)^2
    summary_semi = repr(MIME"text/plain"(), semi)
    @test occursin(r"total DGSEM #DOFs per field:\W+1024\W", summary_semi)
    @test occursin(r"total unique CGSEM #DOFs per field:\W+625\W", summary_semi)
    @test !occursin("total #DOFs per field", summary_semi)

    # Observed order of convergence with weakly imposed Dirichlet and Neumann
    # conditions; the coarse meshes do not resolve the boundary layer at x = 0 yet
    eocs, _ = convergence_test(@__MODULE__,
                               joinpath(EXAMPLES_DIR,
                                        "elixir_advection_diffusion_nonperiodic.jl"), 3;
                               initial_refinement_level = 0, tspan = (0.0, 0.2))
    mean_convergence = Trixi.calc_mean_convergence(eocs)
    @test isapprox(mean_convergence[:l2], [2.824651630114246], rtol = 0.05)
    @test isapprox(mean_convergence[:linf], [2.3438612863901924], rtol = 0.05)
end

@testitem "CGSEM 2D (P4estMesh): elixir_advection_diffusion_gradient_source_terms.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # Parabolic source terms depending on the element-local gradients
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_diffusion_gradient_source_terms.jl"),
                        tspan=(0.0, 0.5),
                        l2=[0.0003400422802105387], linf=[0.001491344472279832])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)

    # The solution stays continuous although the source terms are evaluated with
    # gradients that differ between the copies of a node
    @test max_interface_jump(sol.u[end], semi) == 0.0
end

@testitem "CGSEM 2D (P4estMesh): elixir_navierstokes_convergence.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # The DGSEM elixir with CGSEM: manufactured solution with no-slip, adiabatic walls
    @test_trixi_include(joinpath(EXAMPLES_DIR_DGSEM, "elixir_navierstokes_convergence.jl"),
                        solver=CGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs),
                        initial_refinement_level=1, tspan=(0.0, 0.2),
                        l2=[
                            0.00046248537702963614,
                            0.0005980774767103366,
                            0.000879120672364965,
                            0.0015139835650366178
                        ],
                        linf=[
                            0.0022041858295689387,
                            0.008290255068034165,
                            0.00401140096396746,
                            0.013479280507835867
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)

    # The solution stays continuous
    @test max_interface_jump(sol.u[end], semi) == 0.0
end

@testitem "CGSEM 2D (P4estMesh): elixir_navierstokes_convergence.jl (convergence)" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # Observed order of convergence of the compressible Navier-Stokes equations
    eocs, _ = convergence_test(@__MODULE__,
                               joinpath(EXAMPLES_DIR_DGSEM,
                                        "elixir_navierstokes_convergence.jl"), 3;
                               solver = CGSEM(polydeg = 3,
                                              surface_flux = flux_lax_friedrichs),
                               initial_refinement_level = 0, tspan = (0.0, 0.1))
    mean_convergence = Trixi.calc_mean_convergence(eocs)
    @test isapprox(mean_convergence[:l2],
                   [
                       3.2456391652701724,
                       3.373945414898823,
                       3.1852665490312164,
                       3.66317725355332
                   ], rtol = 0.05)
end

@testitem "CGSEM 2D (P4estMesh): elixir_navierstokes_lid_driven_cavity.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # The DGSEM elixir with CGSEM. CGSEM has no interface dissipation, so an
    # entropy-conservative flux differencing volume integral is used for robustness.
    solver = CGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs,
                   volume_integral = VolumeIntegralFluxDifferencing(flux_ranocha))
    @test_trixi_include(joinpath(EXAMPLES_DIR_DGSEM,
                                 "elixir_navierstokes_lid_driven_cavity.jl"),
                        solver=solver, initial_refinement_level=1, tspan=(0.0, 0.5),
                        l2=[
                            0.0002628162008678956,
                            0.0488360717350896,
                            0.013832352074750896,
                            0.034356111536687814
                        ],
                        linf=[
                            0.0032379327225083854,
                            0.4328398938021231,
                            0.21504947195632723,
                            0.47774238089928645
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)

    # The solution stays continuous although the lid velocity is discontinuous at the
    # upper corners
    @test max_interface_jump(sol.u[end], semi) == 0.0
end

@testitem "CGSEM 2D (P4estMesh): elixir_mhd_alfven_wave.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    volume_integral = VolumeIntegralFluxDifferencing((flux_hindenlang_gassner,
                                                      flux_nonconservative_powell))
    solver_cgsem = CGSEM(polydeg = 4; volume_integral,
                         surface_flux = (flux_hlle, flux_nonconservative_powell))
    @test_trixi_include(joinpath(EXAMPLES_DIR_DGSEM, "elixir_mhd_alfven_wave.jl"),
                        solver=solver_cgsem,
                        l2=[
                            2.325470654173695e-6,
                            1.4138343619221645e-6,
                            1.4138343619231528e-6,
                            6.685054199254677e-6,
                            1.641587843470809e-6,
                            1.8339803486804891e-6,
                            1.8339803486940194e-6,
                            6.241201571284414e-6,
                            7.769804035852529e-7
                        ],
                        linf=[
                            6.880842949086308e-6,
                            5.88461163506665e-6,
                            5.884611632735182e-6,
                            2.8295320193744145e-5,
                            6.490915937962249e-6,
                            1.0308792041668902e-5,
                            1.0308792043778325e-5,
                            2.7409900856270597e-5,
                            3.677706463339515e-6
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # The solution stays continuous
    @test max_interface_jump(sol.u[end], semi) == 0.0

    # The element-boundary terms of the nonconservative flux cancel at the shared nodes,
    # so flux differencing with an entropy-conservative flux is entropy conservative on
    # this periodic mesh, as for the compressible Euler equations
    t = sol.t[end]
    u_ode = sol.u[end]
    du_ode = similar(u_ode)
    Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, t)
    u = Trixi.wrap_array(u_ode, semi)
    du = Trixi.wrap_array(du_ode, semi)
    @test abs(Trixi.analyze(Trixi.entropy_timederivative, du, u, t, semi)) < 1e-12
end

@testitem "CGSEM 2D (P4estMesh): elixir_advectionnonconservative_source_terms.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # Auxiliary variables enter the nonconservative volume flux, the weakly imposed
    # boundary conditions, the source terms, and the time step estimate
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionnonconservative_source_terms.jl"),
                        l2=[0.0011845187817003066],
                        linf=[0.008709607811409281])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # The solution stays continuous
    @test max_interface_jump(sol.u[end], semi) == 0.0

    # The auxiliary variables are single-valued at shared nodes
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    @test max_interface_jump(cache.aux_vars.aux, mesh, equations, solver.dg, cache) ==
          0.0

    summary_semi = repr(MIME"text/plain"(), semi)
    @test occursin(r"auxiliary variables:\W+aux_field\W", summary_semi)
    @test PlotData2D(sol) isa Trixi.PlotData2DTriangulated

    # Observed order of convergence on the curved mesh
    eocs, _ = convergence_test(@__MODULE__,
                               joinpath(EXAMPLES_DIR,
                                        "elixir_advectionnonconservative_source_terms.jl"),
                               3; initial_refinement_level = 1)
    mean_convergence = Trixi.calc_mean_convergence(eocs)
    @test isapprox(mean_convergence[:l2], [3.8507504858187245], rtol = 0.05)
    @test isapprox(mean_convergence[:linf], [3.592949778217111], rtol = 0.05)
end

@testitem "CGSEM 2D (P4estMesh): elixir_advectionconservative_shear_flow.jl" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # The DGSEM elixir with CGSEM: the advection velocity is stored as auxiliary
    # variables
    @test_trixi_include(joinpath(EXAMPLES_DIR_DGSEM,
                                 "elixir_advectionconservative_shear_flow.jl"),
                        solver=CGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs),
                        l2=[0.006499980870541825], linf=[0.02992173806805165])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # The solution and the auxiliary variables are continuous
    @test max_interface_jump(sol.u[end], semi) == 0.0
    mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
    @test max_interface_jump(cache.aux_vars.aux, mesh, equations, solver.dg, cache) == 0.0

    # An `aux_field` that is not periodic in y jumps from -1 to 1 across the periodic
    # boundary. The copies of the shared nodes there receive the average.
    aux_field_jump(x, equations) = SVector(x[2], zero(x[2]))
    semi_jump = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                             boundary_conditions = boundary_condition_periodic,
                                             aux_field = aux_field_jump)
    cache_jump = semi_jump.cache
    aux_jump = cache_jump.aux_vars.aux
    @test max_interface_jump(aux_jump, mesh, equations, solver.dg, cache_jump) == 0.0
    (; node_coordinates) = cache_jump.elements
    a1_boundary = [aux_jump[1, i, j, element]
                   for element in axes(aux_jump, 4), j in axes(aux_jump, 3),
                   i in axes(aux_jump, 2)
                   if abs(node_coordinates[2, i, j, element]) == 1]
    @test length(a1_boundary) == 32
    @test all(a -> isapprox(a, 0; atol = 1.0e-14), a1_boundary)

    # The velocity in x-direction does not depend on x, so the summation-by-parts
    # property in x-direction makes the central scheme energy conservative on this
    # periodic mesh
    t = sol.t[end]
    u_ode = sol.u[end]
    du_ode = similar(u_ode)
    Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, t)
    u = Trixi.wrap_array(u_ode, semi)
    du = Trixi.wrap_array(du_ode, semi)
    @test abs(Trixi.analyze(Trixi.entropy_timederivative, du, u, t, semi)) < 1e-12
end

@testitem "CGSEM 2D (P4estMesh): solver errors" setup=[
    Setup,
    P4estMesh2DCGSEM
] tags=[:p4est_part1] begin
    # Only Lobatto-Legendre nodes lie on the element faces
    @test_throws ArgumentError CGSEM(DGSEM(polydeg = 3,
                                           basis_type = GaussLegendreBasis))
    # With `polydeg = 0`, the only node lies in the element center
    @test_throws ArgumentError CGSEM(polydeg = 0)
    # The weak-form surface integral is required
    surface_integral = SurfaceIntegralStrongForm(flux_lax_friedrichs)
    @test_throws ArgumentError CGSEM(DGSEM(polydeg = 3; surface_integral))

    # Functionality that is not forwarded to the DGSEM solver, e.g., AMR, fails with
    # a `MethodError` instead of silently running the DGSEM code
    mesh = P4estMesh((2, 2); polydeg = 1,
                     coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                     initial_refinement_level = 0, periodicity = true)
    solver = CGSEM(polydeg = 3,
                   volume_integral = VolumeIntegralFluxDifferencing(flux_central))
    @test_throws MethodError Trixi.AdaptorAMR(mesh, solver)

    # Only the volume integral is forwarded to the DGSEM solver as a property
    @test solver.volume_integral === solver.dg.volume_integral
    @test hasproperty(solver, :volume_integral)
    @test !hasproperty(solver, :basis)
    @test !hasproperty(solver, :surface_integral)

    # The parabolic formulation only affects interface fluxes, which CGSEM does not
    # compute, so only BR1 is accepted
    equations = LinearScalarAdvectionEquation2D(1.0, 0.0)
    equations_parabolic = LaplaceDiffusion2D(0.1, equations)
    solver = CGSEM(polydeg = 3)
    boundary_conditions = (boundary_condition_periodic, boundary_condition_periodic)
    solver_parabolic = ParabolicFormulationLocalDG()
    semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                                 initial_condition_convergence_test,
                                                 solver; solver_parabolic,
                                                 boundary_conditions)
    u_ode = compute_coefficients(0.0, semi)
    du_ode = similar(u_ode)
    @test_throws ArgumentError Trixi.rhs_parabolic!(du_ode, u_ode, semi, 0.0)

    @test occursin("CGSEM{Float64}", repr(solver))
    @test occursin("CGSEM(polydeg=3)", summary(solver))
    @test occursin("volume integral", repr(MIME"text/plain"(), solver))
end
