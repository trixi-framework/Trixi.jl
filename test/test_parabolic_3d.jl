@testsnippet Parabolic3D begin
    EXAMPLES_DIR = examples_dir()
end

@testitem "Parabolic3D: DGMulti: elixir_navierstokes_convergence.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "dgmulti_3d",
                                 "elixir_navierstokes_convergence.jl"),
                        cells_per_dimension=(4, 4, 4), tspan=(0.0, 0.1),
                        l2=[
                            0.0005532846479614563,
                            0.000659263463988067,
                            0.0007776436003494915,
                            0.000659263463988129,
                            0.0038073624941206956
                        ],
                        linf=[
                            0.001703986341275776,
                            0.0026285618026252733,
                            0.00353105737957371,
                            0.002628561802588858,
                            0.015587831432887
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: DGMulti: elixir_navierstokes_convergence.jl (LDG)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "dgmulti_3d",
                                 "elixir_navierstokes_convergence.jl"),
                        cells_per_dimension=(4, 4, 4), tspan=(0.0, 0.1),
                        solver_parabolic=ParabolicFormulationLocalDG(),
                        l2=[
                            0.000581148759002787,
                            0.0006403938184617871,
                            0.0007753248509682902,
                            0.0006403938184615315,
                            0.003844674958266223
                        ],
                        linf=[
                            0.001753131140737274,
                            0.002478557609825738,
                            0.003628561231888594,
                            0.002478557609826515,
                            0.015120632131051082
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: DGMulti: elixir_navierstokes_convergence_curved.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "dgmulti_3d",
                                 "elixir_navierstokes_convergence_curved.jl"),
                        cells_per_dimension=(4, 4, 4), tspan=(0.0, 0.1),
                        l2=[
                            0.0014027227340680359,
                            0.0021322235583299425,
                            0.002787374145873934,
                            0.002458747307842109,
                            0.009978368214450204
                        ],
                        linf=[
                            0.006341750448945582,
                            0.010306014425485621,
                            0.015207402553448324,
                            0.010968264060799426,
                            0.04745438898236998
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: DGMulti: elixir_navierstokes_taylor_green_vortex.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "dgmulti_3d",
                                 "elixir_navierstokes_taylor_green_vortex.jl"),
                        cells_per_dimension=(4, 4, 4), tspan=(0.0, 0.25),
                        l2=[
                            0.00018257125088549987,
                            0.015589736346235174,
                            0.015589736346235415,
                            0.021943924698669025,
                            0.019273688367502154
                        ],
                        linf=[
                            0.0006268461326666142,
                            0.03218881686243058,
                            0.03218881686357877,
                            0.053872494644958,
                            0.05183811394229565
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: DGMulti: elixir_advection_diffusion_nonperiodic.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "dgmulti_3d",
                                 "elixir_advection_diffusion_nonperiodic.jl"),
                        tspan=(0.0, 0.001), time_int_tol=1.0e-11,
                        l2=[0.0003246577885828051],
                        linf=[0.011752351728940073])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_convergence.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_convergence.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.1),
                        l2=[
                            0.0019582188528520267,
                            0.002653449504302849,
                            0.002898264205184317,
                            0.0026534495043028534,
                            0.009511572365092744
                        ],
                        linf=[
                            0.013680656759089693,
                            0.03569104501543785,
                            0.023526343547761893,
                            0.03569104501543733,
                            0.11482570604049513
                        ])
    reference_solution = copy(sol.u[end])

    # The specific gas constant only changes the conversion from pressure to
    # temperature. Thus, the solution in conserved variables must be independent
    # of R (unless a temperature-dependent viscosity is used, e.g., Sutherland's law).
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_convergence.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.1),
                        equations_parabolic=CompressibleNavierStokesDiffusion3D(equations,
                                                                                mu = mu(),
                                                                                Prandtl = prandtl_number(),
                                                                                R = 2.0))
    @test sol.u[end] ≈ reference_solution

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_convergence.jl (isothermal walls)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_convergence.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.1),
                        heat_bc_top_bottom=Isothermal((x, t, equations) -> Trixi.temperature(initial_condition_navier_stokes_convergence_test(x,
                                                                                                                                              t,
                                                                                                                                              equations),
                                                                                             equations)),
                        l2=[
                            0.001954686519653731,
                            0.0026554367897028506,
                            0.0028927304027240026,
                            0.0026554367897028437,
                            0.00959635179660988
                        ],
                        linf=[
                            0.013680508110646583,
                            0.03567344635942522,
                            0.024024936779738822,
                            0.035673446359425674,
                            0.11839497110814179
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_convergence.jl (Entropy gradient variables)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_convergence.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.1),
                        gradient_variables=GradientVariablesEntropy(),
                        l2=[
                            0.0019770444875097737,
                            0.002652475094640119,
                            0.0029086003083239236,
                            0.002652475094640097,
                            0.009509568981441823
                        ],
                        linf=[
                            0.013879361129145007,
                            0.035262606093049195,
                            0.02355419709739138,
                            0.03526260609304984,
                            0.11719963716518933
                        ])
    reference_solution = copy(sol.u[end])

    # The specific gas constant only changes the conversion from pressure to
    # temperature. Thus, the solution in conserved variables must be independent
    # of R (unless a temperature-dependent viscosity is used, e.g., Sutherland's law).
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_convergence.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.1),
                        equations_parabolic=CompressibleNavierStokesDiffusion3D(equations,
                                                                                mu = mu(),
                                                                                Prandtl = prandtl_number(),
                                                                                R = 2.0,
                                                                                gradient_variables = GradientVariablesEntropy()))
    @test sol.u[end] ≈ reference_solution

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_convergence.jl (Entropy gradient variables, isothermal walls)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_convergence.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.1),
                        gradient_variables=GradientVariablesEntropy(),
                        heat_bc_top_bottom=Isothermal((x, t, equations) -> Trixi.temperature(initial_condition_navier_stokes_convergence_test(x,
                                                                                                                                              t,
                                                                                                                                              equations),
                                                                                             equations)),
                        l2=[
                            0.0019746314233993435,
                            0.0026547682591448896,
                            0.0029070310636460494,
                            0.0026547682591448922,
                            0.00958779288300152
                        ],
                        linf=[
                            0.013879193801400458,
                            0.03524408452641245,
                            0.023986146220843566,
                            0.035244084526412915,
                            0.1200505651257302
                        ])
    reference_solution = copy(sol.u[end])

    # At an isothermal wall, the last entropy variable is -1 / (R * T).
    # Therefore, changing R changes the prescribed temperature but must not
    # change the solution in conserved variables.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_convergence.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.1),
                        equations_parabolic=CompressibleNavierStokesDiffusion3D(equations,
                                                                                mu = mu(),
                                                                                Prandtl = prandtl_number(),
                                                                                R = 2.0,
                                                                                gradient_variables = GradientVariablesEntropy()),
                        heat_bc_top_bottom=Isothermal((x, t, equations) -> Trixi.temperature(initial_condition_navier_stokes_convergence_test(x,
                                                                                                                                              t,
                                                                                                                                              equations),
                                                                                             equations)))
    @test sol.u[end] ≈ reference_solution

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_convergence.jl (flux differencing)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_convergence.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.1),
                        volume_integral=VolumeIntegralFluxDifferencing(flux_central),
                        l2=[
                            0.0019582188528208754,
                            0.0026534495043017935,
                            0.002898264205195059,
                            0.0026534495043017917,
                            0.009511572364832972
                        ],
                        linf=[
                            0.013680656758958687,
                            0.03569104501523916,
                            0.02352634354684648,
                            0.03569104501523987,
                            0.11482570603774533
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_convergence.jl (Refined mesh)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_convergence.jl"),
                        tspan=(0.0, 0.0))
    LLID = Trixi.local_leaf_cells(mesh.tree)
    num_leaves = length(LLID)
    @assert num_leaves % 16 == 0
    Trixi.refine!(mesh.tree, LLID[1:Int(num_leaves / 16)])
    tspan = (0.0, 0.25)
    semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                                 initial_condition, solver;
                                                 boundary_conditions = (boundary_conditions,
                                                                        boundary_conditions_parabolic),
                                                 source_terms = source_terms_navier_stokes_convergence_test)
    ode = semidiscretize(semi, tspan)
    analysis_callback = AnalysisCallback(semi, interval = analysis_interval)
    callbacks = CallbackSet(summary_callback, alive_callback, analysis_callback)
    sol = solve(ode, RDPK3SpFSAL49(); abstol = time_int_tol, reltol = time_int_tol,
                dt = 1e-5,
                ode_default_options()..., callback = callbacks)
    l2_error, linf_error = analysis_callback(sol)
    @test l2_error ≈
          [0.00031093362536287433;
           0.0006473493036800964;
           0.0007705277238221976;
           0.0006280517917194624;
           0.0009039277899421355]
    @test linf_error ≈
          [0.0023694155363713776;
           0.01063493262248095;
           0.006772070862041679;
           0.010640551561807883;
           0.019256819037817507]
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_taylor_green_vortex.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_taylor_green_vortex.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.25),
                        l2=[
                            0.00024173250389635442,
                            0.015684268393762454,
                            0.01568426839376248,
                            0.021991909545192333,
                            0.02825413672911425
                        ],
                        linf=[
                            0.0008410587892853094,
                            0.04740176181772552,
                            0.04740176181772507,
                            0.07483494924031157,
                            0.150181591534448
                        ])

    # For testing other solution functionals
    u_ode = copy(sol.u[end])
    du_ode = zero(u_ode)
    u = Trixi.wrap_array(u_ode, semi)
    du = Trixi.wrap_array(du_ode, semi)

    enstrophy_ = Trixi.analyze(enstrophy, du, u, tspan[end], semi)
    @test isapprox(enstrophy_, 0.3773381126096875, atol = 1e-13)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_taylor_green_vortex.jl (GradientVariablesEntropy)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_taylor_green_vortex.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.25),
                        gradient_variables=GradientVariablesEntropy(),
                        l2=[
                            0.000241730983009407,
                            0.015684271361255244,
                            0.015684271361255223,
                            0.021991915828078544,
                            0.028253810752858436
                        ],
                        linf=[
                            0.0008410544911241491,
                            0.04740230181893817,
                            0.047402301818937974,
                            0.07483473947005896,
                            0.15017808325123383
                        ])

    # For testing other solution functionals
    u_ode = copy(sol.u[end])
    du_ode = zero(u_ode)
    u = Trixi.wrap_array(u_ode, semi)
    du = Trixi.wrap_array(du_ode, semi)

    enstrophy_ = Trixi.analyze(enstrophy, du, u, tspan[end], semi)
    @test isapprox(enstrophy_, 0.37731523193564825, atol = 1e-13)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_taylor_green_vortex.jl (Refined mesh)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_taylor_green_vortex.jl"),
                        tspan=(0.0, 0.0))
    LLID = Trixi.local_leaf_cells(mesh.tree)
    num_leaves = length(LLID)
    @assert num_leaves % 32 == 0
    Trixi.refine!(mesh.tree, LLID[1:Int(num_leaves / 32)])
    tspan = (0.0, 0.1)
    semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                                 initial_condition, solver;
                                                 boundary_conditions = (boundary_condition_periodic,
                                                                        boundary_condition_periodic))
    ode = semidiscretize(semi, tspan)
    analysis_callback = AnalysisCallback(semi, interval = analysis_interval,
                                         save_analysis = true,
                                         extra_analysis_integrals = (energy_kinetic,
                                                                     energy_internal,
                                                                     enstrophy))
    callbacks = CallbackSet(summary_callback, alive_callback, analysis_callback)
    # Use CarpenterKennedy2N54 since `RDPK3SpFSAL49` gives slightly different results on different machines
    sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
                dt = 5e-3,
                ode_default_options()..., callback = callbacks)
    l2_error, linf_error = analysis_callback(sol)
    @test l2_error ≈ [
        7.314319856736271e-5,
        0.006266480163542894,
        0.006266489911815533,
        0.008829222305770226,
        0.0032859166842329228
    ]
    @test linf_error ≈ [
        0.0002943968186086554,
        0.013876261980614757,
        0.013883619864959451,
        0.025201279960491936,
        0.018679364985388247
    ]
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 100)
    @test_allocations(Trixi.Trixi.rhs_parabolic!, semi, sol, 100)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_taylor_green_vortex_adaptive_vol_int.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_taylor_green_vortex_adaptive_vol_int.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.25),
                        l2=[
                            0.00025800573172892296,
                            0.015878675665016953,
                            0.015878675665016915,
                            0.022155261837700068,
                            0.03444127194430855
                        ],
                        linf=[
                            0.0011435012451959103,
                            0.055120912982969096,
                            0.05512091298296796,
                            0.07988480693544064,
                            0.22511095832379624
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_advection_diffusion_nonperiodic.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_advection_diffusion_nonperiodic.jl"),
                        l2=[0.0041950763210371915], linf=[0.057507386584005046],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: parabolic boundary conditions as functions" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    trixi_include(@__MODULE__,
                  joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                           "elixir_advection_diffusion_nonperiodic.jl"),
                  tspan = (0.0, 0.1))

    # Same as `BoundaryConditionDirichlet(initial_condition)` but as a plain function,
    # which `calc_boundary_flux!` must specialize on (see the type parameter `BC`)
    function boundary_condition_function(flux_inner, u_inner,
                                         normal_direction::AbstractVector, x, t,
                                         operator_type::Trixi.Gradient,
                                         equations_parabolic)
        return initial_condition_eriksson_johnson(x, t, equations_parabolic)
    end
    function boundary_condition_function(flux_inner, u_inner,
                                         normal_direction::AbstractVector, x, t,
                                         operator_type::Trixi.Divergence,
                                         equations_parabolic)
        return flux_inner
    end
    semi_function = Trixi.remake(semi;
                                 boundary_conditions_parabolic = boundary_condition_function)

    u_ode = sol.u[end]
    du_ode = similar(u_ode)
    du_ode_function = similar(u_ode)
    Trixi.rhs_parabolic!(du_ode, u_ode, semi, sol.t[end])
    Trixi.rhs_parabolic!(du_ode_function, u_ode, semi_function, sol.t[end])
    @test du_ode_function == du_ode
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_parabolic!, semi_function, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_advectionconservative_diffusion_nonperiodic.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    # The advection velocity is constant, so the errors are the same as for
    # `elixir_advection_diffusion_nonperiodic.jl`
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_advectionconservative_diffusion_nonperiodic.jl"),
                        l2=[0.0041950763210371915], linf=[0.057507386584005046],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

# Diffusion with the coefficient `aux[1]`, which receives the auxiliary variables
# `(a1, a2, a3)` of `ConservativeLinearScalarAdvectionEquation3D`.
# With `aux = (1 + x, y, 0)` and `u = x^2`, the exact parabolic right-hand side
# `div(aux[1] * grad(u)) = 2 + 4x` is a polynomial that DGSEM with `polydeg = 3`
# reproduces exactly on a Cartesian mesh. The boundary condition and the source term
# only give the exact values if they receive the auxiliary variables of the node.
@testsnippet ParabolicAuxDiffusion3D begin
    using Trixi: AbstractEquationsParabolic, GradientVariablesConservative, Gradient,
                 Divergence

    struct AuxDiffusion3D{E} <: AbstractEquationsParabolic{3, 1,
                                      GradientVariablesConservative}
        equations_hyperbolic::E
    end

    Trixi.nauxvariables(::AuxDiffusion3D) = 3

    # The equations do not store any data depending on the real type
    Base.similar(equations::AuxDiffusion3D, ::Type) = equations

    function Trixi.flux(u, aux, gradients, orientation::Integer, ::AuxDiffusion3D)
        return aux[1] * gradients[orientation]
    end

    # The parabolic time step uses the diffusivity `aux[1]` of each node
    Trixi.have_constant_diffusivity(::AuxDiffusion3D) = Trixi.False()
    Trixi.max_diffusivity(u, aux, ::AuxDiffusion3D) = aux[1]

    aux_field(x, ::ConservativeLinearScalarAdvectionEquation3D) = SVector(1 + x[1], x[2],
                                                                          zero(x[1]))
    initial_condition(x, t, ::ConservativeLinearScalarAdvectionEquation3D) = SVector(x[1]^2)

    function boundary_condition_aux(flux_inner, u_inner, aux_inner,
                                    normal_direction::AbstractVector, x, t,
                                    ::Gradient, ::AuxDiffusion3D)
        return SVector((aux_inner[1] - 1)^2)
    end
    function boundary_condition_aux(flux_inner, u_inner, aux_inner,
                                    normal_direction::AbstractVector, x, t,
                                    ::Divergence, ::AuxDiffusion3D)
        return flux_inner
    end

    source_terms_aux(u, aux, gradients, x, t, ::AuxDiffusion3D) = SVector(aux[2] - x[2])

    mesh = P4estMesh((2, 2, 2), polydeg = 1, coordinates_min = (-1.0, -1.0, -1.0),
                     coordinates_max = (1.0, 1.0, 1.0), periodicity = false)

    function semidiscretization_parabolic_aux_3d(mesh)
        equations = ConservativeLinearScalarAdvectionEquation3D()
        equations_parabolic = AuxDiffusion3D(equations)
        solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)
        return SemidiscretizationHyperbolicParabolic(mesh,
                                                     (equations, equations_parabolic),
                                                     initial_condition, solver;
                                                     source_terms_parabolic = source_terms_aux,
                                                     boundary_conditions = (BoundaryConditionDirichlet(initial_condition),
                                                                            boundary_condition_aux),
                                                     aux_field)
    end
end

@testitem "Parabolic3D: P4estMesh3D: auxiliary variables in the parabolic terms" setup=[
    Setup,
    ParabolicAuxDiffusion3D
] tags=[:parabolic_part3] begin
    # Refine one element to test the mortars
    mesh_nonconforming = P4estMesh((1, 1, 1), polydeg = 1, initial_refinement_level = 1,
                                   coordinates_min = (-1.0, -1.0, -1.0),
                                   coordinates_max = (1.0, 1.0, 1.0),
                                   periodicity = false)
    function refine_fn(p8est, which_tree, quadrant)
        quadrant_obj = unsafe_load(quadrant)
        if quadrant_obj.x == 0 && quadrant_obj.y == 0 && quadrant_obj.z == 0 &&
           quadrant_obj.level < 2
            # return true (refine)
            return Cint(1)
        else
            # return false (don't refine)
            return Cint(0)
        end
    end
    refine_fn_c = @cfunction(refine_fn, Cint,
                             (Ptr{Trixi.p8est_t}, Ptr{Trixi.p4est_topidx_t},
                              Ptr{Trixi.p8est_quadrant_t}))
    Trixi.refine_p4est!(mesh_nonconforming.p4est, true, refine_fn_c, C_NULL)

    semi_nonconforming = semidiscretization_parabolic_aux_3d(mesh_nonconforming)
    # Make sure that the mesh is actually nonconforming
    @test Trixi.nmortars(semi_nonconforming.solver, semi_nonconforming.cache) > 0

    for semi in (semidiscretization_parabolic_aux_3d(mesh), semi_nonconforming)
        u_ode = compute_coefficients(0.0, semi)
        du_ode = similar(u_ode)
        Trixi.rhs_parabolic!(du_ode, u_ode, semi, 0.0)
        du = GC.@preserve du_ode Array(Trixi.wrap_array(du_ode, semi))
        x = semi.cache.elements.node_coordinates
        @test isapprox(du[1, :, :, :, :], 2 .+ 4 .* x[1, :, :, :, :], atol = 1.0e-12)
        # Ensure that we do not have excessive memory allocations
        # (e.g., from type instabilities)
        @test (@allocated Trixi.rhs_parabolic!(du_ode, u_ode, semi, 0.0)) < 1000
    end

    # On the Cartesian mesh, the largest diffusivity `aux[1] = 1 + x = 2` determines the
    # time step, as for a constant diffusivity of 2
    semi = semidiscretization_parabolic_aux_3d(mesh)
    u_ode = compute_coefficients(0.0, semi)
    GC.@preserve u_ode begin
        u = Trixi.wrap_array(u_ode, semi)
        dt = Trixi.max_dt(u, 0.0, semi.mesh, Trixi.False(), semi.equations,
                          semi.equations_parabolic, semi.solver, semi.cache)
        dt_constant = Trixi.max_dt(u, 0.0, semi.mesh, Trixi.True(), semi.equations,
                                   LaplaceDiffusion3D(2.0, semi.equations), semi.solver,
                                   semi.cache)
        @test dt ≈ dt_constant
    end
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_convergence.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_convergence.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.1),
                        l2=[
                            0.00026599105557723507,
                            0.00046187779448444603,
                            0.0005424899076194272,
                            0.00046187779448445546,
                            0.0015846392584275121
                        ],
                        linf=[
                            0.0025241668964857134,
                            0.006308461684409397,
                            0.004334939668473314,
                            0.006308461684396753,
                            0.03176343483364796
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_convergence.jl (Float32)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    # Only set up the semidiscretization without time integration
    trixi_include(@__MODULE__,
                  joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                           "elixir_navierstokes_convergence.jl"),
                  initial_refinement_level = 1, tspan = (0.0, 0.01), sol = nothing)
    semi32 = trixi_adapt(semi; real_type = Float32, storage_type = Array)
    ode = semidiscretize(semi32, tspan)
    @test real(semi32.solver) == Float32
    @test typeof(semi32.equations_parabolic.mu) == Float32
    @test ode.u0 isa Vector{Float32}
    @test eltype(ode.tspan) == Float32
    parabolic_container = semi32.cache_parabolic.parabolic_container
    @test parabolic_container.u_transformed isa Array{Float32, 5}
    @test all(x -> x isa Array{Float32, 5}, parabolic_container.gradients)
    @test all(x -> x isa Array{Float32, 5}, parabolic_container.flux_parabolic)

    # The right-hand side agrees with the one of the original `Float64` semidiscretization
    t = 0.005
    u_ode = compute_coefficients(t, semi)
    du_ode = similar(u_ode)
    u_ode32 = Float32.(u_ode)
    du_ode32 = similar(u_ode32)
    Trixi.rhs_parabolic!(du_ode, u_ode, semi, t)
    Trixi.rhs_parabolic!(du_ode32, u_ode32, semi32, Float32(t))
    @test du_ode32 ≈ du_ode
    Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, t)
    Trixi.rhs_hyperbolic!(du_ode32, u_ode32, semi32, Float32(t))
    @test du_ode32 ≈ du_ode
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_taylor_green_vortex.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_taylor_green_vortex.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.25),
                        surface_flux=FluxHLL(min_max_speed_naive),
                        l2=[
                            0.0001547509861140407,
                            0.015637861347119624,
                            0.015637861347119687,
                            0.022024699158522523,
                            0.009711013505930812
                        ],
                        linf=[
                            0.0006696415247340326,
                            0.03442565722527785,
                            0.03442565722577423,
                            0.06295407168705314,
                            0.032857472756916195
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_taylor_green_vortex.jl (Parabolic CFL)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_taylor_green_vortex.jl"),
                        tspan=(0.0, 0.1),
                        mu=0.5, # render flow diffusion-dominated
                        callbacks=CallbackSet(summary_callback, analysis_callback,
                                              alive_callback,
                                              StepsizeCallback(cfl = 2.3,
                                                               cfl_parabolic = 0.2)),
                        adaptive=false, # respect CFL
                        l2=[
                            0.00010224058587038077,
                            0.0495497587993557,
                            0.049549758799355706,
                            0.005853982640046797,
                            0.0916112529095154
                        ],
                        linf=[
                            0.0003928487183817442,
                            0.14026305742660394,
                            0.14026305742644074,
                            0.01700334211890316,
                            0.28234595971707677
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_advection_diffusion_amr.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_advection_diffusion_amr.jl"),
                        initial_refinement_level=2,
                        base_level=2,
                        med_level=3,
                        max_level=4,
                        l2=[0.0003687746805397333],
                        linf=[0.0015844326511498252])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_advection_diffusion_amr.jl (LDG)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_advection_diffusion_amr.jl"),
                        solver_parabolic=ParabolicFormulationLocalDG(),
                        initial_refinement_level=2,
                        base_level=2,
                        med_level=3,
                        max_level=4,
                        l2=[0.00036862382924645736],
                        linf=[0.0015952118405399007])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_advection_diffusion_gradient_source_terms.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_advection_diffusion_gradient_source_terms.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.4), polydeg=3,
                        l2=[0.0012820684787807487], linf=[0.014093588253177747])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_advection_diffusion_nonperiodic.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_advection_diffusion_nonperiodic.jl"),
                        l2=[0.0012693198031094855],
                        linf=[0.02141674958866828],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_advection_diffusion_nonperiodic.jl (LDG)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_advection_diffusion_nonperiodic.jl"),
                        solver_parabolic=ParabolicFormulationLocalDG(),
                        l2=[0.0011310586750760295], linf=[0.0198739968844466],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_advection_diffusion_nonconforming.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_advection_diffusion_nonconforming.jl"),
                        l2=[0.0012693197275735304], linf=[0.021416749588802506],
                        tspan=(0.0, 0.1))
    # Make sure that the mesh is actually nonconforming
    @test Trixi.nmortars(solver, semi.cache) > 0
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_advection_diffusion_nonconforming.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_advection_diffusion_nonconforming.jl"),
                        # same errors as for TreeMesh3D
                        l2=[0.0012693197275735304], linf=[0.021416749588802506],
                        tspan=(0.0, 0.1))
    # Make sure that the mesh is actually nonconforming
    @test Trixi.nmortars(solver, semi.cache) > 0
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D/P4estMesh3D: elixir_advection_diffusion_nonconforming.jl (linear solution)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    # The parabolic terms must vanish for a linear solution, in particular
    # at nonconforming interfaces (mortars)
    initial_condition_linear(x, t, equations) = SVector(1 + x[1] + 2 * x[2] + 3 * x[3])

    function max_abs_rhs_parabolic(semi, ode)
        u_ode = copy(ode.u0)
        du_ode = similar(u_ode)
        Trixi.rhs_parabolic!(du_ode, u_ode, semi, 0.0)
        return maximum(abs, du_ode)
    end

    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_advection_diffusion_nonconforming.jl"),
                        initial_condition=initial_condition_linear,
                        tspan=(0.0, 0.0))
    @test Trixi.nmortars(solver, semi.cache) > 0
    @test max_abs_rhs_parabolic(semi, ode) < 1.0e-9

    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_advection_diffusion_nonconforming.jl"),
                        initial_condition=initial_condition_linear,
                        solver_parabolic=ParabolicFormulationLocalDG(),
                        tspan=(0.0, 0.0))
    @test Trixi.nmortars(solver, semi.cache) > 0
    @test max_abs_rhs_parabolic(semi, ode) < 1.0e-9

    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_advection_diffusion_nonconforming.jl"),
                        initial_condition=initial_condition_linear,
                        tspan=(0.0, 0.0))
    @test Trixi.nmortars(solver, semi.cache) > 0
    @test max_abs_rhs_parabolic(semi, ode) < 1.0e-9

    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_advection_diffusion_nonconforming.jl"),
                        initial_condition=initial_condition_linear,
                        solver_parabolic=ParabolicFormulationLocalDG(),
                        tspan=(0.0, 0.0))
    @test Trixi.nmortars(solver, semi.cache) > 0
    @test max_abs_rhs_parabolic(semi, ode) < 1.0e-9
end

@testitem "Parabolic3D: TreeMesh3D/P4estMesh3D: Neumann and adiabatic wall BCs (linear solution)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    using LinearAlgebra: dot, norm

    # The parabolic terms must vanish for a linear solution with the corresponding
    # nonzero fluxes in outward normal direction prescribed at the boundaries. Since the
    # surface Jacobians of the `P4estMesh` are not one, this also checks that the
    # prescribed normal fluxes are scaled correctly.
    function rhs_parabolic(mesh, solver, equations, equations_parabolic,
                           initial_condition, boundary_conditions_parabolic,
                           boundary_condition_hyperbolic)
        boundary_conditions = map(_ -> boundary_condition_hyperbolic,
                                  boundary_conditions_parabolic)
        semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                                     initial_condition, solver;
                                                     boundary_conditions = (boundary_conditions,
                                                                            boundary_conditions_parabolic))
        u_ode = Trixi.compute_coefficients(0.0, semi)
        du_ode = similar(u_ode)
        Trixi.rhs_parabolic!(du_ode, u_ode, semi, 0.0)
        return du_ode
    end
    max_abs_rhs_parabolic(args...) = maximum(abs, rhs_parabolic(args...))

    mesh = P4estMesh((2, 3, 2), polydeg = 3, coordinates_min = (-1.0, 0.0, 0.0),
                     coordinates_max = (0.0, 0.5, 2.0), periodicity = false)
    mesh_tree = TreeMesh((-1.0, -0.5, 0.0), (0.0, 0.5, 1.0), initial_refinement_level = 1,
                         periodicity = false)
    solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)

    # Neumann BCs prescribing the outward normal flux of `diffusivity * grad(u)`
    diffusivity = 0.7
    equations = LinearScalarAdvectionEquation3D(0.0, 0.0, 0.0)
    equations_parabolic = LaplaceDiffusion3D(diffusivity, equations)
    initial_condition_linear(x, t, equations) = SVector(1 + 2 * x[1] + 3 * x[2] - x[3])
    neumann(normal_flux) = BoundaryConditionNeumann((x, t, equations) -> SVector(normal_flux))
    boundary_conditions_neumann = (; x_neg = neumann(-2 * diffusivity),
                                   x_pos = neumann(2 * diffusivity),
                                   y_neg = neumann(-3 * diffusivity),
                                   y_pos = neumann(3 * diffusivity),
                                   z_neg = neumann(diffusivity),
                                   z_pos = neumann(-diffusivity))
    @test max_abs_rhs_parabolic(mesh, solver, equations, equations_parabolic,
                                initial_condition_linear, boundary_conditions_neumann,
                                BoundaryConditionDirichlet(initial_condition_linear)) <
          1.0e-9

    # The same boundary condition can be used at all boundaries if the flux is computed
    # from the outward normal direction. The gradient variables are set to `NaN` if the
    # normal direction points into the domain.
    function boundary_condition_normal(flux_inner, u_inner, normal_direction, x, t,
                                       operator_type::Trixi.Gradient, equations_parabolic)
        is_outward = dot(normal_direction, x - SVector(-0.5, 0.0, 0.5)) > 0
        return is_outward ? u_inner : NaN * u_inner
    end
    function boundary_condition_normal(flux_inner, u_inner, normal_direction, x, t,
                                       operator_type::Trixi.Divergence, equations_parabolic)
        return SVector(diffusivity * dot(SVector(2, 3, -1), normal_direction))
    end
    boundary_conditions_normal = map(_ -> boundary_condition_normal,
                                     boundary_conditions_neumann)
    for boundary_conditions_parabolic in (boundary_conditions_neumann,
                                          boundary_conditions_normal)
        @test max_abs_rhs_parabolic(mesh_tree, solver, equations, equations_parabolic,
                                    initial_condition_linear, boundary_conditions_parabolic,
                                    BoundaryConditionDirichlet(initial_condition_linear)) <
              1.0e-9
    end

    # Robin-type boundary conditions prescribing the state-dependent outward normal flux
    # `diffusivity * du/dn = diffusivity * du_exact/dn - alpha * (u - u_exact)` with the
    # linear solution `u_exact`, based on `boundary_condition_normal` above. They require
    # the solution `u_inner` at the boundary node in the `Divergence` stage. The parabolic
    # terms vanish only if the solution at the correct boundary node is passed
    # (interpolated to the boundary for Gauss-Legendre bases). The `Gradient` stage does
    # not use `boundary_condition_normal`, which checks the outward normal only for the
    # domain of the `TreeMesh`.
    function boundary_condition_robin(flux_inner, u_inner, normal_direction, x, t,
                                      operator_type::Trixi.Gradient, equations_parabolic)
        return u_inner
    end
    function boundary_condition_robin(flux_inner, u_inner, normal_direction, x, t,
                                      operator_type::Trixi.Divergence, equations_parabolic)
        alpha = 5
        u_exact = initial_condition_linear(x, t, equations_parabolic)
        return (boundary_condition_normal(flux_inner, u_inner, normal_direction, x, t,
                                          operator_type, equations_parabolic) -
                alpha * (u_inner - u_exact) * norm(normal_direction))
    end
    boundary_conditions_robin = map(_ -> boundary_condition_robin,
                                    boundary_conditions_neumann)
    for mesh_ in (mesh, mesh_tree)
        @test max_abs_rhs_parabolic(mesh_, solver, equations, equations_parabolic,
                                    initial_condition_linear, boundary_conditions_robin,
                                    BoundaryConditionDirichlet(initial_condition_linear)) <
              1.0e-9
    end

    # Fluid at rest with constant density and linear temperature; adiabatic walls
    # prescribing the outward normal heat flux `kappa * dT/dn`
    equations = CompressibleEulerEquations3D(1.4)
    mu = 0.01
    equations_parabolic = CompressibleNavierStokesDiffusion3D(equations; mu,
                                                              Prandtl = 0.72)
    (; R) = equations_parabolic
    kappa = 1.4 * mu * R / ((1.4 - 1) * 0.72)
    temperature(x) = 2 + 0.3 * x[1] - 0.2 * x[2] + 0.1 * x[3]
    function initial_condition_rest(x, t, equations)
        return prim2cons(SVector(1, 0, 0, 0, R * temperature(x)), equations)
    end
    function wall(velocity_bc, normal_heat_flux)
        return BoundaryConditionNavierStokesWall(velocity_bc,
                                                 Adiabatic((x, t, equations) -> normal_heat_flux))
    end
    for velocity_bc in (NoSlip((x, t, equations) -> (0.0, 0.0, 0.0)), Slip())
        boundary_conditions_parabolic = (; x_neg = wall(velocity_bc, -0.3 * kappa),
                                         x_pos = wall(velocity_bc, 0.3 * kappa),
                                         y_neg = wall(velocity_bc, 0.2 * kappa),
                                         y_pos = wall(velocity_bc, -0.2 * kappa),
                                         z_neg = wall(velocity_bc, -0.1 * kappa),
                                         z_pos = wall(velocity_bc, 0.1 * kappa))
        @test max_abs_rhs_parabolic(mesh, solver, equations, equations_parabolic,
                                    initial_condition_rest, boundary_conditions_parabolic,
                                    boundary_condition_slip_wall) < 1.0e-9
    end

    # Moving adiabatic walls: The viscous stresses of the linear velocity are constant,
    # so only the viscous dissipation
    # `tau_12 * dv1/dy + tau_23 * dv2/dz + tau_13 * dv3/dx` remains.
    velocity(x) = SVector(0.5 + 0.4 * x[2], -0.1 + 0.2 * x[3], 0.3 + 0.1 * x[1])
    function initial_condition_moving(x, t, equations)
        return prim2cons(SVector(1, velocity(x)..., R * temperature(x)), equations)
    end
    velocity_bc = NoSlip((x, t, equations) -> velocity(x))
    boundary_conditions_parabolic = (; x_neg = wall(velocity_bc, -0.3 * kappa),
                                     x_pos = wall(velocity_bc, 0.3 * kappa),
                                     y_neg = wall(velocity_bc, 0.2 * kappa),
                                     y_pos = wall(velocity_bc, -0.2 * kappa),
                                     z_neg = wall(velocity_bc, -0.1 * kappa),
                                     z_pos = wall(velocity_bc, 0.1 * kappa))
    du_ode = rhs_parabolic(mesh_tree, solver, equations, equations_parabolic,
                           initial_condition_moving, boundary_conditions_parabolic,
                           boundary_condition_slip_wall)
    du = reshape(du_ode, nvariables(equations), :)
    @test maximum(abs, du .- SVector(0, 0, 0, 0, mu * (0.4^2 + 0.2^2 + 0.1^2))) < 1.0e-9
end

@testitem "Parabolic3D: P4estMesh3D: elixir_advection_diffusion_nonperiodic.jl (LDG)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_advection_diffusion_nonperiodic.jl"),
                        solver_parabolic=ParabolicFormulationLocalDG(),
                        cfl_parabolic=0.07,
                        l2=[0.003716716813495243], linf=[0.054293109163683385],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_advection_diffusion_amr_curved.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_advection_diffusion_amr_curved.jl"),
                        l2=[0.0006785557451556785], linf=[0.023547876662300293])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_advection_diffusion_amr_curved.jl (LDG)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_advection_diffusion_amr_curved.jl"),
                        solver_parabolic=ParabolicFormulationLocalDG(),
                        l2=[0.0006785619715702293], linf=[0.023550427965182474])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_freestream_boundaries.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_freestream_boundaries.jl"),
                        tspan=(0.0, 0.1),
                        l2=[
                            1.050376383380673e-16,
                            1.0175313793753473e-16,
                            1.158489273890016e-16,
                            2.0654608507933775e-16,
                            3.3590256030698164e-15
                        ],
                        linf=[
                            1.7763568394002505e-15,
                            1.0130785099704553e-15,
                            1.3322676295501878e-15,
                            2.4424906541753444e-15,
                            4.263256414560601e-14
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_freestream_symmetry.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_freestream_symmetry.jl"),
                        tspan=(0.0, 0.1),
                        l2=[
                            1.0252320654466589e-15,
                            1.3318297113844456e-15,
                            1.711094657112791e-15,
                            1.2162632724921277e-15,
                            2.6801455578221708e-15
                        ],
                        linf=[
                            5.46229728115577e-14,
                            3.824279604760554e-14,
                            7.105427357601002e-14,
                            5.09852174219878e-14,
                            1.3367085216486885e-13
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_freestream_symmetry.jl (GradientVariablesEntropy)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_freestream_symmetry.jl"),
                        tspan=(0.0, 0.1),
                        gradient_variables=GradientVariablesEntropy(),
                        l2=[
                            1.034080393302434e-15,
                            1.330253747609625e-15,
                            1.7187390349902388e-15,
                            1.2151591229508492e-15,
                            2.6832252213455377e-15
                        ],
                        linf=[
                            5.551115123125783e-14,
                            3.827402063213771e-14,
                            7.149836278586008e-14,
                            5.130880881629417e-14,
                            1.3455903058456897e-13
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_taylor_green_vortex_amr.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_taylor_green_vortex_amr.jl"),
                        initial_refinement_level=0,
                        max_level=2,
                        tspan=(0.0, 0.1),
                        l2=[
                            0.0011069115461970517,
                            0.013872454764036899,
                            0.013872454764036934,
                            0.012060120516483785,
                            0.14491993697252206
                        ],
                        linf=[
                            0.004408900543641403,
                            0.05154019471576565,
                            0.051540194715650245,
                            0.035283556918085636,
                            0.6804810816393854
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_taylor_green_vortex_amr.jl static AMR" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_taylor_green_vortex_amr.jl"),
                        tspan=(0.0, 1.0),
                        amr_indicator=IndicatorNodalFunction((u, x, t) -> (((x[1] < 0) &&
                                                                            (x[2] < 0) &&
                                                                            (x[3] < 0)) ||
                                                                           ((x[1] > 0) &&
                                                                            (x[2] > 0) &&
                                                                            (x[3] > 0))) ?
                                                                          1.0 : 0, semi),
                        amr_controller=ControllerThreeLevel(semi, amr_indicator;
                                                            base_level = 0,
                                                            med_level = 1,
                                                            med_threshold = 0.5,
                                                            max_level = 2,
                                                            max_threshold = 0.9),
                        amr_callback=AMRCallback(semi,
                                                 amr_controller;
                                                 interval = typemax(Int),                 # no further AMR
                                                 adapt_initial_condition = true,
                                                 adapt_initial_condition_only_refine = true),
                        l2=[
                            0.0006637594883202791,
                            0.062295743182778154,
                            0.06229574318277938,
                            0.08448667599418809,
                            0.058798827271134974
                        ],
                        linf=[
                            0.0036219316198519147,
                            0.16880158998510142,
                            0.16880158998540223,
                            0.2879428620376759,
                            0.4153493826983663
                        ])
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_viscous_shock.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_viscous_shock.jl"),
                        l2=[
                            0.0002576235757916208,
                            0.00014336914033937938,
                            3.361746364570895e-17,
                            3.1399702631471645e-17,
                            0.00017369856897561295
                        ],
                        linf=[
                            0.0016731997562187129,
                            0.0010638567566626511,
                            1.733671234158084e-16,
                            1.9060786274399122e-16,
                            0.001149518946967798
                        ])
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_viscous_shock.jl (R = 42)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_viscous_shock.jl"),
                        equations_parabolic=CompressibleNavierStokesDiffusion3D(equations,
                                                                                mu = mu_deviatoric(),
                                                                                Prandtl = prandtl_number(),
                                                                                R = 42.0),
                        # Exact same errors as for the R = 1 case above
                        l2=[
                            0.0002576235757916208,
                            0.00014336914033937938,
                            3.361746364570895e-17,
                            3.1399702631471645e-17,
                            0.00017369856897561295
                        ],
                        linf=[
                            0.0016731997562187129,
                            0.0010638567566626511,
                            1.733671234158084e-16,
                            1.9060786274399122e-16,
                            0.001149518946967798
                        ])
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_blast_wave_amr.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_blast_wave_amr.jl"),
                        tspan=(0.0, 0.01),
                        l2=[
                            0.009449128357291949,
                            0.0017931928932586325,
                            0.0017931928932586338,
                            0.0017931928932586317,
                            0.0243286083201861
                        ],
                        linf=[
                            0.6811442563137919,
                            0.17743743207940846,
                            0.17743743207940837,
                            0.17743743207940813,
                            1.7402302034258548
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_viscous_shock.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_viscous_shock.jl"),
                        l2=[
                            0.0002576235461250765,
                            0.0001433693418567713,
                            1.5583069105517042e-16,
                            1.257551423107977e-16,
                            0.00017369872990116004
                        ],
                        linf=[
                            0.0016731930282756213,
                            0.0010638586882356638,
                            2.738015991633e-15,
                            3.281831854493919e-15,
                            0.0011495231318404686
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_viscous_shock.jl (boundary_condition_do_nothing)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_viscous_shock.jl"),
                        boundary_conditions_parabolic=(;
                                                       x_neg = boundary_condition_parabolic,
                                                       x_pos = boundary_condition_do_nothing),
                        l2=[
                            0.00027945591127695517,
                            0.0002755238848946782,
                            3.033704809468294e-16,
                            3.0202730499657954e-16,
                            0.0005302743241007478
                        ],
                        linf=[
                            0.0016733609148595896,
                            0.0010781000557647732,
                            1.2227603033712467e-14,
                            1.1696915895613902e-14,
                            0.002801090985516508
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_viscous_shock_dirichlet_bc.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_viscous_shock_dirichlet_bc.jl"),
                        l2=[
                            0.0002576236289909761,
                            0.00014336952925040063,
                            1.446929414778897e-16,
                            1.1843685819074592e-16,
                            0.00017369912976070335
                        ],
                        linf=[
                            0.0016731934566309725,
                            0.0010638647433908188,
                            2.9923988317619584e-15,
                            3.501658589636682e-15,
                            0.0011495334919645606
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_crm.jl" setup=[Setup, Parabolic3D] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_crm.jl"),
                        l2=[
                            2.2353998537135728e-10,
                            6.438248564149087e-8,
                            4.8158393932278836e-8,
                            6.287149707414103e-8,
                            7.591822518308327e-5
                        ],
                        linf=[
                            0.36753460935979454,
                            209.1460932734352,
                            51.303610073892436,
                            41.45867326162659,
                            113004.34493505303
                        ],
                        tspan=(0.0, 1e-10))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_channel_flow.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_channel_flow.jl"),
                        trees_per_dimension=(4, 4, 4), polydeg=3,
                        tspan=(0.0, 0.05),
                        l2=[
                            0.003939635110399122,
                            1.0695929417657242,
                            1.4173287669016148,
                            2.4874474658823496,
                            232.67336541239894
                        ],
                        linf=[
                            0.01058260189585103,
                            5.7281836817226335,
                            5.892734820122236,
                            8.743830441704457,
                            574.7607753368648
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_euler_laplace_diffusion.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_euler_laplace_diffusion.jl"),
                        l2=[
                            0.013299230512542162,
                            0.0073025819009651,
                            0.007302581900965106,
                            0.007300042097573285,
                            0.04888085245959731
                        ],
                        linf=[
                            0.31714843611640464,
                            0.23586839231625517,
                            0.23586839231625506,
                            0.23698123351744782,
                            1.1174271158464726
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_taylor_green_vortex_les.jl" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_taylor_green_vortex_les.jl"),
                        tspan=(0.0, 0.5),
                        callbacks=CallbackSet(summary_callback, analysis_callback,
                                              alive_callback,
                                              StepsizeCallback(cfl = 1.0,
                                                               cfl_parabolic = 0.2)),
                        adaptive=false, # respect CFL
                        l2=[
                            0.0003488736296997958,
                            0.031232395741124963,
                            0.03123239574112537,
                            0.04351906367556956,
                            0.01677383093129396
                        ],
                        linf=[
                            0.0013867463127559265,
                            0.07297677505799283,
                            0.07297677505959543,
                            0.12675658558003797,
                            0.08089821349278736
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)

    # The eddy viscosity is saved
    eddy_viscosity = Trixi.get_node_variable(Val(:diffusion_model), nothing, mesh,
                                             equations, solver, semi.cache,
                                             equations_parabolic, semi.cache_parabolic)
    @test size(eddy_viscosity) == (4, 4, 4, 512)
    @test all(>=(0), eddy_viscosity)
    @test maximum(eddy_viscosity) > 1.0e-4
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_convergence.jl (DiffusionModelSmagorinsky)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    # Without eddy viscosity, the results are the same as for the
    # `CompressibleNavierStokesDiffusion3D`
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_convergence.jl"),
                        equations_parabolic=DiffusionModelSmagorinsky(CompressibleNavierStokesDiffusion3D(CompressibleEulerEquations3D(1.4),
                                                                                                          mu = 0.01,
                                                                                                          Prandtl = 0.72),
                                                                      C_s = 0.0),
                        initial_refinement_level=2, tspan=(0.0, 0.1),
                        l2=[
                            0.00026599105557723507,
                            0.00046187779448444603,
                            0.0005424899076194272,
                            0.00046187779448445546,
                            0.0015846392584275121
                        ],
                        linf=[
                            0.0025241668964857134,
                            0.006308461684409397,
                            0.004334939668473314,
                            0.006308461684396753,
                            0.03176343483364796
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: P4estMesh3D: elixir_navierstokes_channel_flow.jl (DiffusionModelSmagorinsky)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_3d_dgsem",
                                 "elixir_navierstokes_channel_flow.jl"),
                        equations_parabolic=DiffusionModelSmagorinsky(CompressibleNavierStokesDiffusion3D(CompressibleEulerEquations3D(1.4),
                                                                                                          mu = 1 /
                                                                                                               180,
                                                                                                          Prandtl = 0.72)),
                        trees_per_dimension=(4, 4, 4), polydeg=3,
                        tspan=(0.0, 0.05),
                        l2=[
                            0.003289749488970147,
                            1.3468835973503654,
                            1.3976601308298122,
                            2.4432233464185553,
                            193.35111592257005
                        ],
                        linf=[
                            0.01192671168191839,
                            6.5564123565300045,
                            5.528992100319494,
                            9.185726388422239,
                            489.37575976360677
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end

@testitem "Parabolic3D: TreeMesh3D: elixir_navierstokes_taylor_green_vortex.jl (diffusion models)" setup=[
    Setup,
    Parabolic3D
] tags=[:parabolic_part3] begin
    # Artificial viscosity in 3D
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_3d_dgsem",
                                 "elixir_navierstokes_taylor_green_vortex.jl"),
                        equations_parabolic=DiffusionModelNavierStokes(CompressibleNavierStokesDiffusion3D(CompressibleEulerEquations3D(1.4),
                                                                                                           mu = 6.25e-4,
                                                                                                           Prandtl = 0.72),
                                                                       ViscosityIndicatorWithScaling(CompressibleEulerEquations3D(1.4),
                                                                                                     IndicatorHennemannGassner(CompressibleEulerEquations3D(1.4),
                                                                                                                               LobattoLegendreBasis(3),
                                                                                                                               alpha_max = 1.0,
                                                                                                                               alpha_min = 0.001,
                                                                                                                               alpha_smooth = false,
                                                                                                                               variable = density_pressure),
                                                                                                     viscosity_scaling = 0.5)),
                        initial_refinement_level=2, tspan=(0.0, 0.25),
                        l2=[
                            0.00024173250389643525,
                            0.015684268393762107,
                            0.015684268393762125,
                            0.021991909545192968,
                            0.028254136729124316
                        ],
                        linf=[
                            0.0008410587892859755,
                            0.047401761817722196,
                            0.04740176181772235,
                            0.07483494924031382,
                            0.1501815915347322
                        ])

    # The enstrophy is computed for the wrapped equations
    u_ode = copy(sol.u[end])
    du_ode = zero(u_ode)
    u = Trixi.wrap_array(u_ode, semi)
    du = Trixi.wrap_array(du_ode, semi)
    @test Trixi.analyze(enstrophy, du, u, tspan[end], semi) > 0

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
end
