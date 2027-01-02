@testsnippet P4estMesh2D begin
    EXAMPLES_DIR = joinpath(examples_dir(), "p4est_2d_dgsem")
end

@testitem "P4estMesh2D: characteristic far-field preserves the free stream" setup=[
    Setup, P4estMesh2D
] tags=[:p4est_part1] begin
    equations = CompressibleEulerEquations2D(1.4)
    freestream(x, t, equations) = prim2cons(SVector(1.0, 0.3, -0.2, 1.0), equations)
    mapping(x, y) = SVector(x + 0.1 * x * y, y + 0.1 * x^2)
    polydeg = 2
    mesh = P4estMesh((2, 2); polydeg, mapping, periodicity = false)
    solver = DGSEM(; polydeg, surface_flux = flux_lax_friedrichs)
    boundary_conditions = BoundaryConditionFarField(freestream)
    semi = SemidiscretizationHyperbolic(mesh, equations, freestream, solver;
                                        boundary_conditions)
    ode = semidiscretize(semi, (0.0, 0.1))
    du_ode = similar(ode.u0)
    ode.f(du_ode, ode.u0, ode.p, first(ode.tspan))
    @test maximum(abs, du_ode) < 100 * eps(eltype(du_ode))
end

@testitem "P4estMesh2D: elixir_advection_basic.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        # Expected errors are exactly the same as with TreeMesh!
                        l2=[8.311947673061856e-6],
                        linf=[6.627000273229378e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    semi32 = Trixi.trixi_adapt(Array, Float32, semi)
    @test real(semi32.solver) == Float32
    @test real(semi32.solver.basis) == Float32
    @test real(semi32.solver.mortar) == Float32
    # TODO: `mesh` is currently not `adapt`ed correctly
    @test real(semi32.mesh) == Float64
    @test eltype(semi32.equations.advection_velocity) == Float32
end

@testitem "P4estMesh2D: elixir_advection_basic.jl (Gauss-Legendre)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        solver=DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs,
                                     basis_type = GaussLegendreBasis),
                        cfl=0.8,
                        l2=[3.721398353159235e-6], linf=[1.8621131703255855e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advection_basic.jl (Float32)" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        # Expected errors are exactly the same as with TreeMesh!
                        l2=[Float32(8.311947673061856e-6)],
                        linf=[Float32(6.627000273229378e-5)],
                        RealT_for_test_tolerances=Float32,
                        real_type=Float32)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    # The elixir uses the adapted `semi` for the ODE problem and the time
    @test semi === ode.p
    @test eltype(ode.tspan) == Float32
    @test sol.t[end] isa Float32
    @test real(semi.solver) == Float32
    @test real(semi.solver.basis) == Float32
    @test real(semi.solver.mortar) == Float32
    # TODO: `mesh` is currently not `adapt`ed correctly
    @test real(semi.mesh) == Float64
end

@testitem "P4estMesh2D: elixir_advection_nonconforming_flag.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_nonconforming_flag.jl"),
                        l2=[3.198940059144588e-5],
                        linf=[0.00030636069494005547])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advection_flag_gauss_legendre.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_flag_gauss_legendre.jl"),
                        l2=[0.0004734270965231037], linf=[0.002206239481024719])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advection_unstructured_flag.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_unstructured_flag.jl"),
                        l2=[0.0005379687442422346],
                        linf=[0.007438525029884735])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advection_amr_solution_independent.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_amr_solution_independent.jl"),
                        # Expected errors are exactly the same as with StructuredMesh!
                        l2=[4.949660644033807e-5],
                        linf=[0.0004867846262313763])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advection_amr_unstructured_flag.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_amr_unstructured_flag.jl"),
                        l2=[0.0012808538770535593],
                        linf=[0.01752690016659812])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advection_amr_unstructured_flag.jl (Float32)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    # Ensure that AMR works with an `adapt`ed semidiscretization. In particular, the
    # adapted containers must still be `resize!`able on Julia v1.10.
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_amr_unstructured_flag.jl"),
                        l2=[Float32(0.0012809037565600584)],
                        linf=[Float32(0.01752687079023763)],
                        RealT_for_test_tolerances=Float32,
                        real_type=Float32)
    # The elixir adapts `semi` before creating the ODE problem
    @test semi === ode.p
    @test real(semi.solver) == Float32
    @test eltype(semi.cache.elements) == Float32
    @test eltype(sol.u[end]) == Float32
    @test Trixi.storage_type(semi.cache.interfaces) === Array
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advection_restart.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_restart.jl"),
                        l2=[4.507575525876275e-6],
                        linf=[6.21489667023134e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advection_restart_amr.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_restart_amr.jl"),
                        l2=[2.869137983727866e-6],
                        linf=[3.8353423270964804e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advection_coupled.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_coupled.jl"),
                        l2=[0.00013318279010717573, 0.00013318279010712838],
                        linf=[0.0009605782290112996, 0.0009605782290100784])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    let
        t = sol.t[end]
        u_ode = sol.u[end]
        du_ode = similar(u_ode)
        @test_broken (@allocated Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, t)) < 1000
    end

    # Ensure we cover the calculation of the node coordinates
    node_coordinates = typeof(parent_mesh.tree_node_coordinates)(undef, 2,
                                                                 ntuple(_ -> length(parent_mesh.nodes),
                                                                        2)...,
                                                                 length(mesh1.cell_ids))
    # Load the mesh file for code coverage.
    loaded_mesh = Trixi.load_mesh_serial(joinpath("out", "mesh.h5");
                                         RealT = typeof(parent_mesh).parameters[3])
end

@testitem "P4estMeshView: nonconforming parent mesh" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    mesh = P4estMesh((2, 2), polydeg = 3,
                     coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                     periodicity = true, initial_refinement_level = 1)
    equations = LinearScalarAdvectionEquation2D(1.0, 1.0)
    solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)

    # A view of a conforming parent mesh is fine
    mesh_view = P4estMeshView(mesh, [1, 2])
    cache_view = Trixi.create_cache_hyperbolic(mesh_view, equations, solver,
                                               nothing, Float64)
    @test Trixi.nmortars(cache_view.mortars) == 0

    # Refine the quadrant at the origin of each tree once
    function refine_fn(p4est, which_tree, quadrant)
        quadrant_obj = unsafe_load(quadrant)
        if quadrant_obj.x == 0 && quadrant_obj.y == 0 && quadrant_obj.level < 2
            return Cint(1)
        else
            return Cint(0)
        end
    end
    refine_fn_c = @cfunction(refine_fn, Cint,
                             (Ptr{Trixi.p4est_t}, Ptr{Trixi.p4est_topidx_t},
                              Ptr{Trixi.p4est_quadrant_t}))
    Trixi.refine_p4est!(mesh.p4est, false, refine_fn_c, C_NULL)

    mesh_view = P4estMeshView(mesh, [1, 2])
    message = "`P4estMeshView` requires a conforming parent mesh"
    @test_throws message Trixi.create_cache_hyperbolic(mesh_view, equations, solver,
                                                       nothing, Float64)
end

@testitem "P4estMesh2D: elixir_advection_basic.jl (initial_refinement_level=0)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        # Expected errors are exactly the same as with P4estMeshView!
                        l2=[0.00013773915040249946],
                        linf=[0.0010140184322192658],
                        initial_refinement_level=0)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_subsonic_constant.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_subsonic_constant.jl"),
                        l2=[
                            6.260574447038495e-15,
                            1.2180902845710478e-15,
                            1.2351435955913906e-15,
                            1.1710356682519835e-14
                        ],
                        linf=[
                            9.325873406851315e-15,
                            8.137967609537341e-15,
                            7.153388068243326e-15,
                            1.9984014443252818e-14
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_riemannproblem_quadrants.jl (IndicatorEntropyCorrection)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_riemannproblem_quadrants.jl"),
                        tspan=(0.0, 0.05),
                        l2=[
                            0.13734337677601663,
                            0.141545111874825,
                            0.14154511187482435,
                            0.5189638257807753
                        ],
                        linf=[
                            1.6514183303386551,
                            1.8583213243336623,
                            1.8583213243336616,
                            7.50677554433307
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_source_terms_nonconforming_unstructured_flag.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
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

@testitem "P4estMesh2D: elixir_euler_free_stream.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_free_stream.jl"),
                        l2=[
                            2.063350241405049e-15,
                            1.8571016296925367e-14,
                            3.1769447886391905e-14,
                            1.4104095258528071e-14
                        ],
                        linf=[1.9539925233402755e-14, 2e-12, 4.8e-12, 4e-12],
                        atol=2.0e-12)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_free_stream.jl (O2 full reconstruction)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_free_stream.jl"),
                        solver=DGSEM(polydeg = 3, surface_flux = flux_hllc,
                                     volume_integral = VolumeIntegralPureLGLFiniteVolumeO2(LobattoLegendreBasis(3),
                                                                                           volume_flux_fv = flux_hllc,
                                                                                           reconstruction_mode = reconstruction_O2_full,
                                                                                           slope_limiter = vanleer)),
                        l2=[
                            2.063350241405049e-15,
                            1.8571016296925367e-14,
                            3.1769447886391905e-14,
                            1.4104095258528071e-14
                        ],
                        linf=[
                            1.9539925233402755e-14,
                            1.1951967193724045e-12,
                            1.3014866961924554e-12,
                            9.272582701669307e-13
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_free_stream_hybrid_mesh.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_free_stream_hybrid_mesh.jl"),
                        l2=[
                            1.0174922714929637e-15,
                            5.053352600778435e-15,
                            7.358169131303026e-15,
                            5.999843977180112e-15
                        ],
                        linf=[
                            4.440892098500626e-15,
                            2.6117996654306808e-14,
                            4.246603069191224e-14,
                            5.861977570020827e-14
                        ],
                        atol=2.0e-12)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_shockcapturing_ec.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_shockcapturing_ec.jl"),
                        l2=[
                            9.53984675e-02,
                            1.05633455e-01,
                            1.05636158e-01,
                            3.50747237e-01
                        ],
                        linf=[
                            2.94357464e-01,
                            4.07893014e-01,
                            3.97334516e-01,
                            1.08142520e+00
                        ],
                        tspan=(0.0, 1.0))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_shockcapturing_ec.jl (flux_chandrashekar)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_shockcapturing_ec.jl"),
                        l2=[
                            0.09527896382082567,
                            0.10557894830184737,
                            0.10559379376154387,
                            0.3503791205165925
                        ],
                        linf=[
                            0.2733486454092644,
                            0.3877283966722886,
                            0.38650482703821426,
                            1.0053712251056308
                        ],
                        tspan=(0.0, 1.0),
                        volume_flux=flux_chandrashekar)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_shockcapturing_ec_float32.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_shockcapturing_ec_float32.jl"),
                        l2=[
                            0.09539953f0,
                            0.10563527f0,
                            0.105637245f0,
                            0.3507514f0
                        ],
                        linf=[
                            0.2930063f0,
                            0.4079147f0,
                            0.3972956f0,
                            1.0764117f0
                        ],
                        tspan=(0.0f0, 1.0f0),
                        rtol=10 * sqrt(eps(Float32)), # to make CI pass
                        RealT_for_test_tolerances=Float32)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_sedov.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov.jl"),
                        l2=[
                            3.76149952e-01,
                            2.46970327e-01,
                            2.46970327e-01,
                            1.28889042e+00
                        ],
                        linf=[
                            1.22139001e+00,
                            1.17742626e+00,
                            1.17742626e+00,
                            6.20638482e+00
                        ],
                        tspan=(0.0, 0.3))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_sedov_blast_wave_sc_subcell.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    using Trixi: Trixi, DGSEM, SemidiscretizationHyperbolic, semidiscretize, CallbackSet
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_sedov_blast_wave_sc_subcell.jl"),
                        l2=[
                            0.47190931746377907,
                            0.2920897887225935,
                            0.2920467598816456,
                            1.2907082371577956
                        ],
                        linf=[
                            1.7124020321888236,
                            1.832099426696378,
                            1.831470954824726,
                            6.286280900334769
                        ],
                        tspan=(0.0, 0.3))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 3.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)

    # Test `resize!`
    ode_alg = Trixi.SimpleSSPRK33(stage_callbacks = stage_callbacks)
    integrator = Trixi.init(ode, ode_alg, dt = 42.0, callback = callbacks)

    resize!(integrator, 42)
    @test length(integrator.u) == 42
    @test length(integrator.du) == 42
    @test length(integrator.u_tmp) == 42

    # Test `resize!` for non `VolumeIntegralSubcellLimiting`
    let
        solver = DGSEM(basis, surface_flux)
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions = boundary_condition_periodic)

        ode = semidiscretize(semi, tspan)
        ode_alg = Trixi.SimpleSSPRK33(stage_callbacks = (;))
        callbacks = CallbackSet(summary_callback)
        integrator = Trixi.init(ode, ode_alg, dt = 11.0, callback = callbacks)

        resize!(integrator, 4711)
        @test length(integrator.u) == 4711
        @test length(integrator.du) == 4711
        @test length(integrator.u_tmp) == 4711
    end
end

@testitem "P4estMesh2D: elixir_euler_sedov.jl with HLLC Flux" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov.jl"),
                        l2=[
                            0.4229948321239887,
                            0.2559038337457483,
                            0.2559038337457484,
                            1.2990046683564136
                        ],
                        linf=[
                            1.4989357969730492,
                            1.325456585141623,
                            1.3254565851416251,
                            6.331283015053501
                        ],
                        surface_flux=flux_hllc,
                        tspan=(0.0, 0.3))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_sedov.jl (HLLE)" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov.jl"),
                        l2=[
                            0.40853279043747015,
                            0.25356771650524296,
                            0.2535677165052422,
                            1.2984601729572691
                        ],
                        linf=[
                            1.3840909333784284,
                            1.3077772519086124,
                            1.3077772519086157,
                            6.298798630968632
                        ],
                        surface_flux=flux_hlle,
                        tspan=(0.0, 0.3))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_blast_wave_amr.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_blast_wave_amr.jl"),
                        l2=[
                            0.6321850210104147,
                            0.38691446170269167,
                            0.3868695626809587,
                            1.0657553825683956
                        ],
                        linf=[
                            2.7602280007469666,
                            2.3265993814913672,
                            2.3258078438689673,
                            2.1577683028925416
                        ],
                        tspan=(0.0, 0.3))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_wall_bc_amr.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_wall_bc_amr.jl"),
                        l2=[
                            0.01634023934753053,
                            0.014069761820947794,
                            0.009057860913480532,
                            0.041494832882935526
                        ],
                        linf=[
                            0.35327216004337436,
                            0.32763728948336474,
                            0.2335135546142649,
                            0.9264192624051251
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_wall_bc_amr.jl (VolumeIntegralAdaptive)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_wall_bc_amr.jl"),
                        volume_integral=VolumeIntegralAdaptive(indicator = IndicatorEntropyChange(maximum_entropy_increase = 5e-3),
                                                               volume_integral_default = VolumeIntegralWeakForm(),
                                                               volume_integral_stabilized = VolumeIntegralFluxDifferencing(volume_flux)),
                        l2=[
                            0.01639475415382147,
                            0.014138627120808742,
                            0.009078336553770081,
                            0.04163673630810899
                        ],
                        linf=[
                            0.3501012657587388,
                            0.3227548673032679,
                            0.21117103591611355,
                            0.9037300723841273
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_forward_step_amr.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_forward_step_amr.jl"),
                        l2=[
                            0.004191480950848891,
                            0.003781298410569231,
                            0.0013470418422981045,
                            0.03262817609394949
                        ],
                        linf=[
                            2.0581500751947113,
                            2.2051301367971288,
                            3.8502467979250254,
                            17.750333649853616
                        ],
                        tspan=(0.0, 0.0001),
                        rtol=1.0e-7)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_double_mach_amr.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_double_mach_amr.jl"),
                        l2=[
                            0.051359355290192046,
                            0.4266034859911273,
                            0.2438304855475594,
                            4.11487176105527
                        ],
                        linf=[
                            6.902000373057003,
                            53.95714139820832,
                            24.241610279839758,
                            561.0630401858057
                        ],
                        tspan=(0.0, 0.0001))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_double_mach_amr_adaptive_vol_int.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_double_mach_amr_adaptive_vol_int.jl"),
                        l2=[
                            0.046508656202994735,
                            0.38925590603007865,
                            0.22337270373046914,
                            3.7509064689285547
                        ],
                        linf=[
                            6.773181572561935,
                            54.16833175380782,
                            24.617192749059083,
                            549.5957500288448
                        ],
                        tspan=(0.0, 0.0001))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_double_mach_amr_sc_subcell.jl (low-order bounds)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_double_mach_amr_sc_subcell.jl"),
                        l2=[
                            0.06271302966285255,
                            0.5407756863926857,
                            0.3106668060406049,
                            5.294575302120173
                        ],
                        linf=[
                            5.698367428688572,
                            51.15963932568652,
                            29.39850032797133,
                            504.99453727191934
                        ],
                        tspan=(0.0, 5.0e-5))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    # deviations wrt positivity bounds due to use of smoothness indicator
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh2D: elixir_euler_double_mach_amr_sc_subcell.jl (bar state bounds)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_double_mach_amr_sc_subcell.jl"),
                        bar_states=true,
                        cfl=0.9,
                        l2=[
                            0.06245129073049684,
                            0.5384256820081852,
                            0.30929598115795415,
                            5.2719822326212284
                        ],
                        linf=[
                            5.667889243229501,
                            50.38179234178468,
                            29.91013326368365,
                            495.1613261328342
                        ],
                        tspan=(0.0, 5.0e-5))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    # deviations wrt positivity bounds due to use of smoothness indicator
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh2D: elixir_euler_supersonic_cylinder.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_supersonic_cylinder.jl"),
                        l2=[
                            0.02676082999794676,
                            0.05110830068968181,
                            0.03205164257040607,
                            0.1965981012724311
                        ],
                        linf=[
                            3.6830683476364476,
                            4.284442685012427,
                            6.857777546171545,
                            31.749285097390576
                        ],
                        tspan=(0.0, 0.001))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_supersonic_cylinder_scO2.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_supersonic_cylinder_scO2.jl"),
                        l2=[
                            0.02952388632922144,
                            0.05371261793410487,
                            0.035384060637794805,
                            0.21588602773829588
                        ],
                        linf=[
                            4.163159992186843,
                            4.2267168297270725,
                            7.332852278485849,
                            34.243826868270645
                        ],
                        adaptive=false, dt=1e-5,
                        tspan=(0.0, 0.001))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_supersonic_cylinder_sc_subcell.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_supersonic_cylinder_sc_subcell.jl"),
                        l2=[
                            0.11163992541968377,
                            0.2350631387580329,
                            0.13564300628421277,
                            0.7980084592670804
                        ],
                        linf=[
                            2.989883077745637,
                            4.207096825195049,
                            6.2234038811645425,
                            24.1559851625766
                        ],
                        tspan=(0.0, 0.02),
                        # Results are sensitive to round-off errors, e.g., caused by
                        # code coverage in CI
                        atol=5e-7)
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh2D: elixir_euler_NACA6412airfoil_mach2.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_NACA6412airfoil_mach2.jl"),
                        l2=[
                            0.19107654776276498, 0.3545913719444839,
                            0.18492730895077583, 0.817927213517244
                        ],
                        linf=[
                            2.5397624311491946, 2.7075156425517917, 2.200980534211764,
                            9.031153939238115
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_rayleigh_taylor_instability.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_rayleigh_taylor_instability.jl"),
                        l2=[
                            0.007290831134233476,
                            0.00032168283766678804,
                            0.0009191166290059234,
                            0.005932490752668048
                        ],
                        linf=[
                            0.2009479114319186,
                            0.0029037572745886633,
                            0.011238185106232687,
                            0.03789118403273761
                        ],
                        adaptive=false, dt=1e-4,
                        tspan=(0.0, 0.01))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_eulergravity_convergence.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_eulergravity_convergence.jl"),
                        l2=[
                            0.00024871265138964204,
                            0.0003370077102132591,
                            0.0003370077102131964,
                            0.0007231525513793697
                        ],
                        linf=[
                            0.0015813032944647087,
                            0.0020494288423820173,
                            0.0020494288423824614,
                            0.004793821195083758
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_eulermulti_shock.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_eulermulti_shock.jl"),
                        l2=[
                            0.09392590739498288,
                            0.000519863005517788,
                            0.23011748498524512,
                            0.091956231455822,
                            0.27181243143352474
                        ],
                        linf=[
                            0.6833040767968239,
                            0.021738072256959836,
                            1.7070169261949442,
                            1.1396854377361927,
                            4.370269641899181
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh2D: elixir_mhd_alfven_wave.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_alfven_wave.jl"),
                        l2=[1.1352754093168244e-5, 1.1131529892221448e-6,
                            1.1131529891813284e-6, 1.5243969617431071e-6,
                            1.0425407379995559e-6, 7.001768084036413e-7,
                            7.001768084099316e-7, 1.0339820547514278e-6,
                            8.08244866214506e-7],
                        linf=[4.748215060512706e-5, 1.0143434492272674e-5,
                            1.014343449205063e-5, 1.2038055884816545e-5,
                            4.137108093660302e-6, 5.418929141742801e-6,
                            5.4189291411876894e-6, 9.162969510839725e-6,
                            3.6873861564200604e-6])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_mhd_alfven_wave_curved_sc.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_alfven_wave_curved_sc.jl"),
                        l2=[
                            8.762167862520603e-5,
                            7.05905887595568e-5,
                            7.334894856446015e-5,
                            9.911569295620568e-5,
                            0.00010564489518327517,
                            7.594560574299906e-5,
                            7.690818761245861e-5,
                            9.895216717595809e-5,
                            7.544688014219283e-5
                        ],
                        linf=[
                            0.0007031573960396553,
                            0.0006429467332684999,
                            0.0008025686718367772,
                            0.0006269172484432012,
                            0.0008786631104723552,
                            0.0006990568070077696,
                            0.000675882912106629,
                            0.000625087643515175,
                            0.0006552559320849271
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh2D: elixir_mhd_alfven_wave_nonconforming.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_mhd_alfven_wave_nonconforming.jl"),
                        l2=[
                            0.03218873485054769,
                            0.036104237528919156,
                            0.03565782684252082,
                            0.05290171901682014,
                            0.03363060793396599,
                            0.03881219835771841,
                            0.03870276636879549,
                            0.05291025814280089,
                            0.022494653302015218
                        ],
                        linf=[
                            0.17957235749398837,
                            0.1403110675224628,
                            0.13219291731458857,
                            0.21691023663331951,
                            0.11730522693720624,
                            0.1452058059708733,
                            0.144259629027772,
                            0.21753737360583258,
                            0.07672851650342119
                        ],
                        tspan=(0.0, 0.25))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_mhd_alfven_wave_nonconforming.jl (combined fluxes)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    # Load the fluxes combining conservative and nonconservative terms,
    # which are equivalent to the fluxes used in the elixir below.
    # We do not need to run this simulation, so we replace `sol = solve(...)`
    # by `sol = nothing`.
    trixi_include(@__MODULE__,
                  joinpath(EXAMPLES_DIR,
                           "elixir_mhd_alfven_wave_combined_fluxes_nonperiodic.jl"),
                  sol = nothing)

    # Use the same reference values as for the separate fluxes
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_mhd_alfven_wave_nonconforming.jl"),
                        l2=[
                            0.03218873485054769,
                            0.036104237528919156,
                            0.03565782684252082,
                            0.05290171901682014,
                            0.03363060793396599,
                            0.03881219835771841,
                            0.03870276636879549,
                            0.05291025814280089,
                            0.022494653302015218
                        ],
                        linf=[
                            0.17957235749398837,
                            0.1403110675224628,
                            0.13219291731458857,
                            0.21691023663331951,
                            0.11730522693720624,
                            0.1452058059708733,
                            0.144259629027772,
                            0.21753737360583258,
                            0.07672851650342119
                        ],
                        solver=DGSEM(polydeg = 3,
                                     surface_flux = flux_hlle_nonconservative_powell,
                                     volume_integral = VolumeIntegralFluxDifferencing(flux_hindenlang_gassner_nonconservative_powell)),
                        tspan=(0.0, 0.25))

    # Make sure that the combined fluxes are used at mortars
    @test Trixi.nmortars(semi.solver, semi.cache) > 0

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_mhd_rotor.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_rotor.jl"),
                        l2=[0.15077720513548795, 0.40971672165769757, 0.39929779245008895,
                            0.0,
                            0.35419782031671293, 0.060941724778874995, 0.1010717121078255,
                            0.0,
                            0.0007111513401867172],
                        linf=[3.7551368898150956, 8.050018281646318, 4.896322852173753,
                            0.0,
                            8.18212387717509, 1.0737243649810042, 1.9039664986949623,
                            0.0,
                            0.04316282709001302],
                        tspan=(0.0, 0.01))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_mhd_rotor_cfl_ramp.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_rotor_cfl_ramp.jl"),
                        l2=[
                            0.3821690174916908,
                            0.8366689809107847,
                            0.8060797790316684,
                            0.0,
                            0.9025254931125389,
                            0.0974357603641039,
                            0.14800041427896216,
                            0.0,
                            0.002712360241945285
                        ],
                        linf=[
                            6.299067656504776,
                            11.711631456457077,
                            7.766819215724736,
                            0.0,
                            12.510217233050808,
                            1.1880818154256676,
                            1.6966831604586603,
                            0.0,
                            0.11131714196431378
                        ],
                        tspan=(0.0, 0.02), max_level=4)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_linearizedeuler_gaussian_source.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_linearizedeuler_gaussian_source.jl"),
                        l2=[
                            0.006047938590548741,
                            0.0040953286019907035,
                            0.004222698522497298,
                            0.006269492499336128
                        ],
                        linf=[
                            0.06386175207349379,
                            0.0378926444850457,
                            0.041759728067967065,
                            0.06430136016259067
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_subsonic_cylinder.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_subsonic_cylinder.jl"),
                        l2=[
                            0.00011914390523852561,
                            0.00010776028621724485,
                            6.139954358305467e-5,
                            0.0003067693731825959
                        ],
                        linf=[
                            0.1653075586200805,
                            0.1868437275544909,
                            0.09772818519679008,
                            0.4311796171737692
                        ], tspan=(0.0, 0.001))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    u_ode = copy(sol.u[end])
    du_ode = zero(u_ode) # Just a placeholder in this case

    u = Trixi.wrap_array(u_ode, semi)
    du = Trixi.wrap_array(du_ode, semi)
    drag = Trixi.analyze(drag_coefficient, du, u, tspan[2], mesh, equations, solver,
                         semi.cache, semi)
    lift = Trixi.analyze(lift_coefficient, du, u, tspan[2], mesh, equations, solver,
                         semi.cache, semi)

    @test isapprox(lift, -6.501138753497174e-15, atol = 1e-13)
    @test isapprox(drag, 2.588589856781827, atol = 1e-13)
end

# Forces computation test in an AMR code
@testitem "P4estMesh2D: elixir_euler_NACA0012airfoil_mach085.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_NACA0012airfoil_mach085.jl"),
                        l2=[
                            5.56114097044427e-7, 6.62284247153255e-6,
                            1.0823259724601275e-5, 0.000659804574787503
                        ],
                        linf=[
                            0.002157589754528455, 0.039163189253511164,
                            0.038386804399707625, 2.6685831417913914
                        ],
                        amr_interval=1,
                        base_level=0, med_level=1, max_level=1,
                        tspan=(0.0, 0.0001),
                        adapt_initial_condition=false,
                        adapt_initial_condition_only_refine=false)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    u_ode = copy(sol.u[end])
    du_ode = zero(u_ode) # Just a placeholder in this case

    u = Trixi.wrap_array(u_ode, semi)
    du = Trixi.wrap_array(du_ode, semi)
    drag = Trixi.analyze(drag_coefficient, du, u, tspan[2], mesh, equations, solver,
                         semi.cache, semi)
    lift = Trixi.analyze(lift_coefficient, du, u, tspan[2], mesh, equations, solver,
                         semi.cache, semi)

    @test isapprox(lift, 0.029094009322876882, atol = 1e-13)
    @test isapprox(drag, 0.13579200776643238, atol = 1e-13)
end

@testitem "P4estMesh2D: elixir_euler_blast_wave_pure_fv.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    using Trixi: Trixi
    @test_trixi_include(joinpath(pkgdir(Trixi, "examples", "tree_2d_dgsem"),
                                 "elixir_euler_blast_wave_pure_fv.jl"),
                        l2=[
                            0.39957047631960346,
                            0.21006912294983154,
                            0.21006903549932,
                            0.6280328163981136
                        ],
                        linf=[
                            2.20417889887697,
                            1.5487238480003327,
                            1.5486788679247812,
                            2.4656795949035857
                        ],
                        tspan=(0.0, 0.5),
                        mesh=P4estMesh((64, 64), polydeg = 3,
                                       coordinates_min = (-2.0, -2.0),
                                       coordinates_max = (2.0, 2.0),
                                       periodicity = true))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_weak_blast_wave_amr_sc_subcell.jl (positivity limiting)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_amr_sc_subcell.jl"),
                        l2=[
                            0.0991558673455626,
                            0.10539254959118191,
                            0.10539254959118213,
                            0.5692107524015582
                        ],
                        linf=[
                            0.9626407805450317,
                            1.409309142670554,
                            1.4093091426705529,
                            3.8134410690466587
                        ],
                        tspan=(0.0, 0.05))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh2D: elixir_euler_weak_blast_wave_amr_sc_subcell.jl (local limiting, low-order bounds)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_amr_sc_subcell.jl"),
                        # The results depend on the CPU of the CI runner: round-off
                        # differences between CPUs are amplified by the subcell limiting.
                        # The reference values are from an AMD EPYC 7763; on Intel Xeon
                        # and AMD EPYC 9V45 runners, the errors differ by up to 2e-5
                        # (relative).
                        # See https://github.com/trixi-framework/Trixi.jl/issues/3060.
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        max_iterations_newton=30,
                        cfl=0.3,
                        l2=[
                            0.06985937990427045,
                            0.09053970181446959,
                            0.09053837578963767,
                            0.5062783236808645
                        ],
                        linf=[
                            0.4643054056085869,
                            0.8203144943807607,
                            0.8203381992020402,
                            3.2419422486634364
                        ],
                        tspan=(0.0, 0.05))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-11

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh2D: elixir_euler_weak_blast_wave_amr_sc_subcell.jl (local limiting, bar state bounds)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_amr_sc_subcell.jl"),
                        # The results depend on the CPU of the CI runner: round-off
                        # differences between CPUs are amplified by the subcell limiting.
                        # The reference values are from an AMD EPYC 7763; on Intel Xeon
                        # and AMD EPYC 9V45 runners, the errors differ by up to 2e-6
                        # (relative).
                        # See https://github.com/trixi-framework/Trixi.jl/issues/3060.
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        max_iterations_newton=30,
                        bar_states=true,
                        cfl=0.9,
                        l2=[
                            0.08333611617872727,
                            0.0957514043114439,
                            0.09575134236703457,
                            0.5279881752019971
                        ],
                        linf=[
                            0.6682978832621844,
                            1.0009226024742235,
                            1.000922674943448,
                            3.4342485467720723
                        ],
                        tspan=(0.0, 0.05))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh2D: elixir_euler_weak_blast_wave_amr_sc_subcell.jl (conservation)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_amr_sc_subcell.jl"),
                        tspan=(0.0, 0.1),
                        pure_low_order=true)
    # Check for conservation
    state_integrals = Trixi.integrate(sol.u[2], semi)
    initial_state_integrals = analysis_callback.affect!.initial_state_integrals

    @test isapprox(state_integrals[1], initial_state_integrals[1], atol = 1e-12)
    @test isapprox(state_integrals[2], initial_state_integrals[2], atol = 1e-13)
    @test isapprox(state_integrals[3], initial_state_integrals[3], atol = 1e-13)
    @test isapprox(state_integrals[4], initial_state_integrals[4], atol = 1e-12)
end

@testitem "P4estMesh2D: elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl"),
                        # The results depend on the CPU of the CI runner: round-off
                        # differences between CPUs are amplified by the subcell limiting.
                        # The reference values are from an AMD EPYC 7763; on some Intel
                        # Xeon runners, the errors differ by up to 6e-5 (relative).
                        # See https://github.com/trixi-framework/Trixi.jl/issues/3060.
                        l2=[
                            0.011979626570633044,
                            0.021268862536288978,
                            0.021937890822309188,
                            0.1115731212756058
                        ],
                        linf=[
                            0.2947042040540111,
                            0.4913235442262579,
                            0.4813916778138945,
                            2.230880058539989
                        ])
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that this test actually exercises mortars whose large-element face
    # is traversed in the opposite direction of the mortar nodes.
    dg = semi.solver
    cache = semi.cache
    flipped_mortars = filter(Trixi.eachmortar(dg, cache)) do mortar
        NodeIndex.IBackward in cache.mortars.node_indices[2, mortar]
    end
    @test !isempty(flipped_mortars)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

# Write a standard Abaqus mesh file of a Cartesian mesh of [-1, 1]^2 with 3 x 3 trees,
# whose local coordinate systems are rotated differently. This allows testing the
# handling of the relative orientations of trees at mortars separately from the geometry.
@testsnippet P4estMesh2DRotatedCartesian begin
    # With `rotate = false`, all trees are aligned with the coordinate axes, which yields
    # the same physical mesh with identical tree indices.
    function write_rotated_cartesian_square_inp(mesh_file; rotate = true)
        n_cells = 3

        # All 4 proper rotations of the reference square. Improper rotations would yield
        # trees with the wrong orientation.
        rotations = ([1 0; 0 1], [0 -1; 1 0], [-1 0; 0 -1], [0 1; -1 0])

        # Reference coordinates of the corners in the node order of Abaqus `CPS4` elements
        corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        node_id(i, j) = 1 + i + (n_cells + 1) * j

        open(mesh_file, "w") do io
            println(io, "*Heading")
            println(io, " Cartesian square with rotated trees")
            println(io, "*NODE")
            for j in 0:n_cells, i in 0:n_cells
                x = -1 + 2 * i / n_cells
                y = -1 + 2 * j / n_cells
                println(io, node_id(i, j), ", ", x, ", ", y, ", ", 0.0)
            end
            println(io, "******* E L E M E N T S *************")
            println(io, "*ELEMENT, type=CPS4, ELSET=Surface1")
            cells = Iterators.product(0:(n_cells - 1), 0:(n_cells - 1))
            for (tree, cell) in enumerate(cells)
                # Use all rotations for neighboring trees (`3` and `4` are coprime)
                if rotate
                    rotation = rotations[mod1(3 * tree, length(rotations))]
                else
                    rotation = [1 0; 0 1]
                end
                # The corner `corner` of the reference element is mapped to the physical
                # corner `cell + (rotation * corner + 1) / 2` (in units of cells).
                element_nodes = map(corners) do corner
                    offset = (rotation * collect(corner) .+ 1) .÷ 2
                    return node_id((cell .+ Tuple(offset))...)
                end
                println(io, tree, ", ", join(element_nodes, ", "))
            end
        end

        return mesh_file
    end

    # Weak blast wave of the elixir with a linear instead of a constant density. Outside
    # of the blast, the pressure is constant and the velocity is zero, so the background is
    # in equilibrium. Now, the density varies along all mortar faces. Thus, using a wrong
    # node at a flipped mortar changes the local bounds of the density. In contrast to the
    # elixir, the blast is placed such that its initial discontinuity crosses the two
    # mortars with flipped large sides at the corner (-1/3, -1/3) of the mesh of
    # `write_rotated_cartesian_square_inp` (and further non-flipped mortars).
    function initial_condition_weak_blast_wave_linear_density(x, t,
                                                              equations::CompressibleEulerEquations2D)
        inicenter = SVector(-0.2, -0.18)
        r = sqrt(sum(abs2, x - inicenter))
        rho = 1.1 + 0.1 * (x[1] + 2 * x[2])
        p = r > 0.25 ? 1.0 : 2.0
        return prim2cons(SVector(rho, 0.0, 0.0, p), equations)
    end

    # Map every node of `semi_a` to the node of `semi_b` at the same physical position.
    # The elements and nodes of both semidiscretizations may be ordered differently (e.g.,
    # because of differently rotated trees). Elements are matched by their centers and
    # nodes by their coordinates. Also return the maximum distance of the matched nodes,
    # which must be at the level of round-off.
    function match_nodes_by_position(semi_a, semi_b)
        x_a = semi_a.cache.elements.node_coordinates
        x_b = semi_b.cache.elements.node_coordinates
        size(x_a) == size(x_b) ||
            throw(ArgumentError("the meshes have different numbers of elements"))
        n_elements = size(x_a)[end]
        x_a = reshape(x_a, size(x_a, 1), :, n_elements)
        x_b = reshape(x_b, size(x_b, 1), :, n_elements)

        element_center(x, element) = vec(sum(view(x, :, :, element), dims = 2)) /
                                     size(x, 2)
        centers_b = [element_center(x_b, element) for element in axes(x_b, 3)]

        mapping = Matrix{Tuple{Int, Int}}(undef, size(x_a, 2), n_elements)
        max_distance = 0.0
        for element_a in axes(x_a, 3)
            center_a = element_center(x_a, element_a)
            element_b = argmin(element -> maximum(abs, centers_b[element] - center_a),
                               axes(x_b, 3))
            for node_a in axes(x_a, 2)
                function distance(node)
                    maximum(abs,
                            view(x_b, :, node, element_b) -
                            view(x_a, :, node_a, element_a))
                end
                node_b = argmin(distance, axes(x_b, 2))
                max_distance = max(max_distance, distance(node_b))
                mapping[node_a, element_a] = (node_b, element_b)
            end
        end

        return mapping, max_distance
    end

    # Maximum difference of two nodal arrays with `n_variables` entries per node, whose
    # nodes are matched by `mapping` (see `match_nodes_by_position`)
    function max_difference_by_position(mapping, array_a, array_b, n_variables)
        n_nodes, n_elements = size(mapping)
        a = reshape(array_a, n_variables, n_nodes, n_elements)
        b = reshape(array_b, n_variables, n_nodes, n_elements)
        max_difference = 0.0
        for element_a in 1:n_elements, node_a in 1:n_nodes
            node_b, element_b = mapping[node_a, element_a]
            max_difference = max(max_difference,
                                 maximum(abs,
                                         view(b, :, node_b, element_b) -
                                         view(a, :, node_a, element_a)))
        end
        return max_difference
    end

    # Compute the first stage and the first time step of the `elixir` on the meshes
    # `mesh_file_a` and `mesh_file_b`, which describe the same physical mesh. Return
    # the maximum differences of the right-hand side, the low-order state, and the
    # local bounds of the first stage, and of the solution after the first time step,
    # as well as the semidiscretization of `mesh_file_b`. The quantities of the first
    # stage depend on the relative orientation of the trees at the mortars, but not yet
    # on the limiting. The time step includes the limiting and the correction at the
    # mortars. The subcell limiting amplifies round-off differences (e.g., from a
    # different order of floating-point operations), so the solutions after the time
    # step agree only up to a larger tolerance.
    function first_step_differences(mod, elixir, mesh_file_a, mesh_file_b, refine_fn_c;
                                    bar_states, dt = 1.0e-3)
        semis = map((mesh_file_a, mesh_file_b)) do mesh_file
            # Store `semi` right away, since the next run overwrites the global variables.
            # Including both runs into the same module reuses the compiled code.
            trixi_include(mod, elixir; mesh_file = mesh_file, refine_fn_c = refine_fn_c,
                          bar_states = bar_states,
                          initial_condition = initial_condition_weak_blast_wave_linear_density,
                          max_iterations_newton = 60, sol = nothing)
            return getfield(mod, :semi)
        end
        # The elixir defines new methods (e.g., the initial condition), so continue in the
        # latest world age
        return Base.invokelatest(_first_step_differences, semis..., dt)
    end

    function _first_step_differences(semi_a, semi_b, dt)
        mapping, max_distance = match_nodes_by_position(semi_a, semi_b)
        n_variables = Trixi.nvariables(semi_a.equations)

        stages = map((semi_a, semi_b)) do semi
            u_ode = compute_coefficients(0.0, semi)
            du_ode = similar(u_ode)
            Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, 0.0)
            u_low_ode = u_ode + dt * du_ode
            # Compute the local bounds (with bar states, they are already computed in the
            # right-hand side) and apply the limiting to a copy of the low-order state
            SubcellLimiterIDPCorrection()(copy(u_low_ode), semi, 0.0, dt,
                                          semi.solver.volume_integral)
            (; limiter) = semi.solver.volume_integral
            (; variable_bounds) = limiter.cache.subcell_limiter_coefficients
            return (; du_ode, u_low_ode,
                    bounds = Dict(key => copy(value)
                                  for (key, value) in variable_bounds))
        end
        stage_a, stage_b = stages

        max_difference_du = max_difference_by_position(mapping, stage_a.du_ode,
                                                       stage_b.du_ode, n_variables)
        max_difference_u_low = max_difference_by_position(mapping, stage_a.u_low_ode,
                                                          stage_b.u_low_ode, n_variables)
        max_difference_bounds = maximum(keys(stage_a.bounds)) do key
            return max_difference_by_position(mapping, stage_a.bounds[key],
                                              stage_b.bounds[key], 1)
        end

        # Perform one complete time step with the fixed time step size `dt` (without the
        # `StepsizeCallback`, whose time step size may differ by round-off)
        u_step = map((semi_a, semi_b)) do semi
            ode = semidiscretize(semi, (0.0, dt))
            alg = Trixi.SimpleSSPRK33(stage_callbacks = (SubcellLimiterIDPCorrection(),))
            sol = Trixi.solve(ode, alg; dt = dt)
            return sol.u[end]
        end
        max_difference_u_step = max_difference_by_position(mapping, u_step...,
                                                           n_variables)

        return (; max_distance, max_difference_du, max_difference_u_low,
                max_difference_bounds, max_difference_u_step, semi_b)
    end
end

@testitem "P4estMesh2D: elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl (Cartesian)" setup=[
    Setup,
    P4estMesh2D,
    P4estMesh2DRotatedCartesian
] tags=[:p4est_part1] begin
    # Cartesian mesh with differently rotated trees instead of the unstructured mesh of
    # the elixir. This checks the handling of the relative orientations at mortars
    # separately from the geometry.
    mesh_file_cartesian = write_rotated_cartesian_square_inp(joinpath(mktempdir(),
                                                                      "square_cartesian_rotated.inp"))

    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl"),
                        mesh_file=mesh_file_cartesian,
                        initial_condition=initial_condition_weak_blast_wave_linear_density)

    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that this test actually exercises mortars whose large-element face
    # is traversed in the opposite direction of the mortar nodes.
    dg = semi.solver
    cache = semi.cache
    flipped_mortars = filter(Trixi.eachmortar(dg, cache)) do mortar
        NodeIndex.IBackward in cache.mortars.node_indices[2, mortar]
    end
    @test !isempty(flipped_mortars)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh2D: elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl (Cartesian, low-order bounds)" setup=[
    Setup,
    P4estMesh2D,
    P4estMesh2DRotatedCartesian
] tags=[:p4est_part1] begin
    # Same as the test above, but without bar states. Then, the local bounds at mortars
    # are computed from the neighboring nodes across the mortar
    # (`calc_bounds_twosided_mortar!` and `calc_bounds_onesided_mortar!`), which depends
    # on the relative orientation of the trees as well.
    mesh_file_cartesian = write_rotated_cartesian_square_inp(joinpath(mktempdir(),
                                                                      "square_cartesian_rotated.inp"))

    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl"),
                        mesh_file=mesh_file_cartesian,
                        initial_condition=initial_condition_weak_blast_wave_linear_density,
                        bar_states=false, cfl=0.3, max_iterations_newton=60)

    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh2D: elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl (rotation invariance)" setup=[
    Setup,
    P4estMesh2D,
    P4estMesh2DRotatedCartesian
] tags=[:p4est_part1] begin
    # Compute the first stage and the first time step of the elixir on the same physical
    # Cartesian mesh twice: once with aligned trees and once with differently rotated trees.
    # Only the relative orientations of the trees at the mortars differ, so the right-hand
    # side, the low-order state, and the local bounds must agree up to round-off, and the
    # solution after the time step (including the limiting and the correction at the
    # mortars, only with bar states, see below) up to a small tolerance. In contrast to the
    # bounds check, this also detects orientation errors that still result in attainable
    # bounds, e.g., wrong mortar fluxes, bounds that are too wide, or a correction with the
    # antidiffusive flux of a wrong node.
    mesh_file_aligned = write_rotated_cartesian_square_inp(joinpath(mktempdir(),
                                                                    "square_cartesian_aligned.inp");
                                                           rotate = false)
    mesh_file_rotated = write_rotated_cartesian_square_inp(joinpath(mktempdir(),
                                                                    "square_cartesian_rotated.inp"))

    # The elixir refines a corner child of the trees in local coordinates. Its physical
    # position depends on the rotation of the tree. Instead, refine all children of every
    # tree with an even (zero-based) index, which yields the same physical mesh for both
    # orientations. With 3 x 3 trees, these trees form a checkerboard, so all inner tree
    # faces are mortars.
    refine_even_trees = @cfunction((p4est, which_tree, quadrant)->begin
                                       quadrant_obj = unsafe_load(quadrant)
                                       return Cint(iseven(convert(Int, which_tree)) &&
                                                   quadrant_obj.level < 1)
                                   end,
                                   Cint,
                                   (Ptr{Trixi.p4est_t}, Ptr{Trixi.p4est_topidx_t},
                                    Ptr{Trixi.p4est_quadrant_t}))

    elixir = joinpath(EXAMPLES_DIR,
                      "elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl")

    # The local bounds are computed differently at mortars with bar states and with the
    # low-order solution, so check both
    for bar_states in (true, false)
        differences = first_step_differences(@__MODULE__, elixir, mesh_file_aligned,
                                             mesh_file_rotated, refine_even_trees;
                                             bar_states)
        @test differences.max_distance <= 1.0e-14
        @test differences.max_difference_du <= 1.0e-11
        @test differences.max_difference_u_low <= 1.0e-13
        @test differences.max_difference_bounds <= 1.0e-13
        # With low-order bounds, the density at some nodes is exactly at its local bound.
        # Then, the two-sided Zalesak-type limiter at mortars switches the whole mortar to
        # low order for an antidiffusive flux at the level of round-off, but not for an
        # exactly vanishing one. This amplifies round-off differences to about 1e-4 in 2D.
        # Thus, compare the solutions after the time step only with bar states.
        if bar_states
            @test differences.max_difference_u_step <= 1.0e-12
        end

        # Ensure that the rotated mesh contains mortars whose large-element face is
        # traversed in the opposite direction of the mortar nodes
        (; solver, cache) = differences.semi_b
        @test Trixi.nmortars(solver, cache) == 12
        @test any(Trixi.eachmortar(solver, cache)) do mortar
            return NodeIndex.IBackward in cache.mortars.node_indices[2, mortar]
        end
    end
end

@testitem "P4estMesh2D: elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl (curved)" setup=[
    Setup,
    P4estMesh2D,
    P4estMesh2DRotatedCartesian
] tags=[:p4est_part1] begin
    # Curved version of the Cartesian mesh with differently rotated trees.
    # The IDP mortars do not support curvilinear meshes yet: the low-order mortar flux
    # uses the normal vectors of the small elements for the large element as well
    # (see `calc_mortar_flux_low_order!`), which is only exact for straight faces.
    # Therefore, the bounds are violated.
    mesh_file_cartesian = write_rotated_cartesian_square_inp(joinpath(mktempdir(),
                                                                      "square_cartesian_rotated.inp"))

    # Keep the boundary of [-1, 1]^2 and warp the interior
    function mapping_curved(x, y)
        perturbation = 0.1 * sin(pi * x) * sin(pi * y)
        return SVector(x + perturbation, y - perturbation)
    end

    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl"),
                        mesh_file=mesh_file_cartesian,
                        mesh=P4estMesh{2}(mesh_file_cartesian, polydeg = 3,
                                          mapping = mapping_curved,
                                          initial_refinement_level = 0))

    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    # TODO: Support curvilinear meshes with IDP mortars
    @test_broken maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh2D: elixir_euler_weak_blast_wave_amr.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weak_blast_wave_amr.jl"),
                        l2=[
                            0.11134260363848127,
                            0.11752357091804219,
                            0.11829112104640764,
                            0.7557891142955036
                        ],
                        linf=[
                            0.5728647031475109,
                            0.8353132977670252,
                            0.8266797080712205,
                            3.9792506230548317
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    # Check for conservation
    state_integrals = Trixi.integrate(sol.u[2], semi)
    initial_state_integrals = analysis_callback.affect!.initial_state_integrals

    @test isapprox(state_integrals[1], initial_state_integrals[1], atol = 1e-13)
    @test isapprox(state_integrals[2], initial_state_integrals[2], atol = 1e-13)
    @test isapprox(state_integrals[3], initial_state_integrals[3], atol = 1e-13)
    @test isapprox(state_integrals[4], initial_state_integrals[4], atol = 1e-13)
end

@testitem "P4estMesh2D: elixir_euler_SD7003airfoil.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    using Trixi: SemidiscretizationHyperbolic, AnalysisCallback
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_navierstokes_SD7003airfoil.jl"),
                        semi=SemidiscretizationHyperbolic(mesh, equations,
                                                          initial_condition, solver;
                                                          boundary_conditions = boundary_conditions_hyp),
                        analysis_callback=AnalysisCallback(semi,
                                                           interval = analysis_interval,
                                                           output_directory = "out",
                                                           save_analysis = true),
                        l2=[
                            9.316117984455285e-5,
                            4.539266936628966e-5,
                            8.381576796590632e-5,
                            0.00023437941500203496
                        ],
                        linf=[
                            0.31274105032407307,
                            0.2793016762668701,
                            0.22256470161743136,
                            0.7906704256076251
                        ],
                        tspan=(0.0, 5e-3))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_density_wave_tracers.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_density_wave_tracers.jl"),
                        l2=[
                            0.0012704690524147188,
                            0.00012704690527390463,
                            0.00025409381047976197,
                            3.17617263147723e-5,
                            0.0527467468452892,
                            0.052788143280791185
                        ],
                        linf=[
                            0.0071511674295154926,
                            0.0007151167435655859,
                            0.0014302334865533006,
                            0.00017877918656949987,
                            0.2247919517756231,
                            0.2779841048041337
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_tracers_slip_walls.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_tracers_slip_walls.jl"),
                        l2=[
                            0.06200019000308978,
                            0.1691060686668429,
                            0.08542366933964743,
                            0.21893144674396867,
                            0.028487506971673588,
                            0.03296348008092221
                        ],
                        linf=[
                            0.15829429669870665,
                            0.2559287492800888,
                            0.14691082428968222,
                            0.56586646320181,
                            0.13412256151504687,
                            0.1288301635303165
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # Mass, energy, and the mass of each tracer are conserved in the closed box
    integrals(u) = Trixi.integrate((u_node, equations) -> u_node, u, semi)
    integrals_initial = integrals(sol.u[1])
    integrals_final = integrals(sol.u[end])
    for v in (1, 4, 5, 6)
        @test isapprox(integrals_final[v], integrals_initial[v]; atol = 1.0e-13)
    end
end

@testitem "P4estMesh2D: elixir_euler_cylinder_bowshock_mach3.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_cylinder_bowshock_mach3.jl"),
                        tspan=(0.0, 1e-3),
                        l2=[
                            0.03787745781612722,
                            0.03339276348608649,
                            0.05301001151898993,
                            0.2868802674001281
                        ],
                        linf=[
                            2.5347156069842978,
                            2.6657123832452414,
                            3.786891603220761,
                            21.305497055838977
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_euler_therm_perf_cylinder_bowshock_mach6.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_therm_perf_cylinder_bowshock_mach6.jl"),
                        tspan=(0.0, 2.5e-5),
                        l2=[
                            0.001535265172205195,
                            0.9783586381139161,
                            1.2223660002978178,
                            2844.719011755218
                        ],
                        linf=[
                            0.020749645838631935,
                            18.784248590971956,
                            19.62431896571734,
                            40439.50749003372
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: Unified mesh constructor signatures (P4estMesh)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    # 2D: reference (trees_per_dimension) positional
    mesh_ref = P4estMesh((4, 4); polydeg = 1,
                         coordinates_min = (-1.0, -1.0),
                         coordinates_max = (1.0, 1.0))

    # 2D: using refinement_level (polydeg defaults to 1)
    mesh_kw = P4estMesh(; coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                        refinement_level = 2)
    @test mesh_kw isa P4estMesh{2}
    @test size(mesh_kw.tree_node_coordinates, ndims(mesh_kw) + 2) == 1  # 1 macro-tree
    @test_throws ArgumentError P4estMesh(; coordinates_min = (-1.0, -1.0),
                                         coordinates_max = (1.0, 1.0, 1.0),
                                         refinement_level = 2)
end

@testitem "P4estMesh2D: elixir_euler_imex_warm_bubble.jl" setup=[Setup, P4estMesh2D] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_imex_warm_bubble.jl"),
                        l2=[
                            2.5906685915145214e-5,
                            0.001327868084047019,
                            0.0013043939534472446,
                            2.1316157151842505
                        ],
                        linf=[
                            0.0003013316385283016,
                            0.013751491038817676,
                            0.011904250984857088,
                            19.010794903791975
                        ],
                        tspan=(0.0, 0.1),
                        # The IMEX solution depends on the LinearSolve.jl version and the
                        # environment at the 1e-7 level. Since the errors span several
                        # orders of magnitude here, relax the relative error tolerance
                        # (an absolute one would render the check on the first component
                        # meaningless).
                        rtol=1e-6)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_stiff!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_nonstiff!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advectionconservative_shear_flow.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionconservative_shear_flow.jl"),
                        l2=[0.00538396786215058],
                        linf=[0.021196710151645703])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advectionconservative_source_terms_nonconforming.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionconservative_source_terms_nonconforming.jl"),
                        l2=[0.0063968890644693814],
                        linf=[0.042584955404490143])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advectionconservative_source_terms_nonconforming.jl (flux differencing)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    # The central flux of the linear equation results in the same discretization as the
    # weak form volume integral (up to round-off errors)
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionconservative_source_terms_nonconforming.jl"),
                        solver=DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs,
                                     volume_integral = VolumeIntegralFluxDifferencing(flux_central)),
                        l2=[0.0063968890644693814],
                        linf=[0.042584955404490143])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advectionconservative_source_terms_nonconforming.jl (FluxTurbo)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    # In 2D, `FluxTurbo` falls back to the wrapped flux, also with auxiliary variables,
    # and results in the same discretization as the plain `flux_central`, see the test above
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionconservative_source_terms_nonconforming.jl"),
                        solver=DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs,
                                     volume_integral = VolumeIntegralFluxDifferencing(FluxTurbo(flux_central))),
                        l2=[0.0063968890644693814],
                        linf=[0.042584955404490143])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advectionnonconservative_source_terms_nonconforming.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionnonconservative_source_terms_nonconforming.jl"),
                        l2=[0.0020945051403072766],
                        linf=[0.01650967141933235])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advectionnonconservative_source_terms_nonconforming.jl (FluxTurbo)" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    # In 2D, `FluxTurbo` falls back to the wrapped fluxes, also with auxiliary variables,
    # and results in the same discretization as the plain tuple of fluxes, see the test above
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionnonconservative_source_terms_nonconforming.jl"),
                        volume_flux=FluxTurbo(flux_central, flux_nonconservative_central),
                        l2=[0.0020945051403072766],
                        linf=[0.01650967141933235])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advectionnonconservative_combined_fluxes_nonconforming.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    # Use the same reference values as for the separate fluxes
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionnonconservative_combined_fluxes_nonconforming.jl"),
                        l2=[0.0020945051403072766],
                        linf=[0.01650967141933235])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh2D: elixir_advectionnonconservative_free_stream_nonconforming.jl" setup=[
    Setup,
    P4estMesh2D
] tags=[:p4est_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionnonconservative_free_stream_nonconforming.jl"),
                        l2=[3.303220339577821e-16],
                        linf=[3.9968028886505635e-15])
    # The velocity is discontinuous at interfaces and mortars
    (; aux_interface, aux_mortar) = semi.cache.aux_vars
    @test !(aux_interface[1, :, :, :] ≈ aux_interface[2, :, :, :])
    @test !(aux_mortar[1, :, :, :, :] ≈ aux_mortar[2, :, :, :, :])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end
