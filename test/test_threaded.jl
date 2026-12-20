@testsnippet ThreadedExamples begin
    EXAMPLES_DIR = examples_dir()
end

@testitem "Threaded TreeMesh: elixir_advection_restart.jl" setup=[Setup, ThreadedExamples] tags=[:threaded] begin
    elixir = joinpath(EXAMPLES_DIR, "tree_2d_dgsem",
                      "elixir_advection_extended.jl")
    mpi_isroot() && println("═"^100)
    mpi_isroot() && println(elixir)
    trixi_include(@__MODULE__, elixir, tspan = (0.0, 10.0))
    l2_expected, linf_expected = analysis_callback(sol)

    elixir = joinpath(EXAMPLES_DIR, "tree_2d_dgsem",
                      "elixir_advection_restart.jl")
    mpi_isroot() && println("═"^100)
    mpi_isroot() && println(elixir)
    # Errors are exactly the same as in the elixir_advection_extended.jl
    trixi_include(@__MODULE__, elixir)
    l2_actual, linf_actual = analysis_callback(sol)

    mpi_isroot() && @test l2_actual == l2_expected
    mpi_isroot() && @test linf_actual == linf_expected

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

# This test covers some of the code paths for the old controller interface in OrdinaryDiffEqCore < v4,
# which is still supported for backward compatibility.
@testitem "Threaded TreeMesh: elixir_advection_restart.jl with adaptive time integration" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    # Perform a standard simulation
    using OrdinaryDiffEqSSPRK: SSPRK43
    using OrdinaryDiffEqLowStorageRK: RDPK3SpFSAL49
    mod = @__MODULE__
    # SSPRK43 uses PIController, RDPK3SpFSAL49 uses PIDController
    for alg in (SSPRK43(), RDPK3SpFSAL49())
        println("═"^100)
        base_elixir = joinpath(EXAMPLES_DIR, "tree_2d_dgsem",
                               "elixir_advection_timeintegration_adaptive.jl")
        println(base_elixir)
        trixi_include(mod,
                      base_elixir, alg = alg, tspan = (0.0, 10.0))
        l2_expected, linf_expected = @invokelatest mod.analysis_callback(@invokelatest mod.sol)

        # Perform a simulation restarting from an intermediate state
        println("═"^100)
        elixir = joinpath(EXAMPLES_DIR, "tree_2d_dgsem",
                          "elixir_advection_restart.jl")
        println(elixir)
        trixi_include(mod,
                      elixir, alg = alg,
                      base_elixir = base_elixir)
        l2_actual, linf_actual = @invokelatest mod.analysis_callback(@invokelatest mod.sol)

        # Check whether the errors are exactly the same as in the uninterrupted run
        # using the default SSPRK or low-storage RK method with error-based step size control.
        @test l2_actual == l2_expected
        @test linf_actual == linf_expected
    end
end

@testitem "Threaded TreeMesh: elixir_advection_restart.jl with threaded time integration" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_2d_dgsem",
                                 "elixir_advection_restart.jl"),
                        alg=CarpenterKennedy2N54(williamson_condition = false,
                                                 thread = Trixi.Threaded()),
                        # Expected errors are exactly the same as in the serial test!
                        l2=[8.005068880114254e-6],
                        linf=[6.39093577996519e-5])
end

@testitem "Threaded TreeMesh: elixir_advection_amr_refine_twice.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_2d_dgsem",
                                 "elixir_advection_amr_refine_twice.jl"),
                        l2=[0.00020547512522578292],
                        linf=[0.007831753383083506])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded TreeMesh: elixir_advection_amr_coarsen_twice.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_2d_dgsem",
                                 "elixir_advection_amr_coarsen_twice.jl"),
                        l2=[0.0014321062757891826],
                        linf=[0.0253454486893413])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded TreeMesh: elixir_euler_source_terms_nonperiodic.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_2d_dgsem",
                                 "elixir_euler_source_terms_nonperiodic.jl"),
                        l2=[
                            2.259440511766445e-6,
                            2.318888155713922e-6,
                            2.3188881557894307e-6,
                            6.3327863238858925e-6
                        ],
                        linf=[
                            1.498738264560373e-5,
                            1.9182011928187137e-5,
                            1.918201192685487e-5,
                            6.0526717141407005e-5
                        ],
                        rtol=0.001)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    if VERSION >= v"1.12"
        @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 7500)
    else
        @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
    end
end

@testitem "Threaded TreeMesh: elixir_euler_ec.jl" setup=[Setup, ThreadedExamples] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_2d_dgsem",
                                 "elixir_euler_ec.jl"),
                        l2=[
                            0.061751715597716854,
                            0.05018223615408711,
                            0.05018989446443463,
                            0.225871559730513
                        ],
                        linf=[
                            0.29347582879608825,
                            0.31081249232844693,
                            0.3107380389947736,
                            1.0540358049885143
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded TreeMesh: elixir_euler_positivity.jl" setup=[Setup, ThreadedExamples] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_2d_dgsem",
                                 "elixir_euler_positivity.jl"),
                        l2=[
                            0.48862067511841695,
                            0.16787541578869494,
                            0.16787541578869422,
                            0.6184319933114926
                        ],
                        linf=[
                            2.6766520821013002,
                            1.2910938760258996,
                            1.2910938760258899,
                            6.473385481404865
                        ],
                        tspan=(0.0, 1.0))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    if VERSION >= v"1.12"
        @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 7500)
    else
        @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
    end
end

@testitem "Threaded TreeMesh: elixir_advection_diffusion.jl" setup=[Setup, ThreadedExamples] tags=[:threaded] begin
    using OrdinaryDiffEqLowStorageRK: RDPK3SpFSAL49
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_2d_dgsem",
                                 "elixir_advection_diffusion.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.4), polydeg=5,
                        alg=RDPK3SpFSAL49(thread = Trixi.Threaded()),
                        l2=[4.0915532997994255e-6],
                        linf=[2.3040850347877395e-5])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

# Catches `@threaded` loops capturing local variables that shadow global functions,
# which errors on aarch64 (see `flux_parabolic_x` in `dg_1d_parabolic.jl`)
@testitem "Threaded TreeMesh: elixir_advection_diffusion.jl (1D)" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    # The errors depend on the version of OrdinaryDiffEqNonlinearSolve.jl, which changed
    # the Newton iterations of `KenCarp4` in v2.12.0 (SciML/OrdinaryDiffEq.jl#4882).
    # The `downgrade` CI job uses an older version.
    if get(ENV, "TRIXI_TEST", "") == "downgrade"
        l2_expected = [8.40483031802723e-6]
        linf_expected = [2.8990878868540015e-5]
    else
        l2_expected = [8.390649658996408e-6]
        linf_expected = [2.8517427847984944e-5]
    end
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_1d_dgsem",
                                 "elixir_advection_diffusion.jl"),
                        initial_refinement_level=4, tspan=(0.0, 0.4), polydeg=3,
                        l2=l2_expected, linf=linf_expected)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded TreeMesh: FDSBP, elixir_advection_extended.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_2d_fdsbp",
                                 "elixir_advection_extended.jl"),
                        l2=[2.898644263922225e-6],
                        linf=[8.491517930142578e-6],
                        rtol=1.0e-7) # These results change a little bit and depend on the CI system

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded TreeMesh: FDSBP, elixir_euler_convergence.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "tree_2d_fdsbp",
                                 "elixir_euler_convergence.jl"),
                        l2=[
                            1.7088389997042244e-6,
                            1.7437997855125774e-6,
                            1.7437997855350776e-6,
                            5.457223460127621e-6
                        ],
                        linf=[
                            9.796504903736292e-6,
                            9.614745892783105e-6,
                            9.614745892783105e-6,
                            4.026107182575345e-5
                        ],
                        tspan=(0.0, 0.1))

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    if VERSION >= v"1.12"
        @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
    else
        @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
    end
end

@testitem "Threaded StructuredMesh: elixir_advection_restart.jl with waving flag mesh" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "structured_2d_dgsem",
                                 "elixir_advection_restart.jl"),
                        l2=[0.00016265538265929818],
                        linf=[0.0015194252169410394],
                        rtol=5.0e-5, # Higher tolerance to make tests pass in CI (in particular with macOS)
                        elixir_file="elixir_advection_waving_flag.jl",
                        restart_file="restart_000000021.h5")

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded StructuredMesh: elixir_mhd_ec.jl" setup=[Setup, ThreadedExamples] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "structured_2d_dgsem",
                                 "elixir_mhd_ec.jl"),
                        l2=[0.04933104425405548, 0.06115966545280778,
                            0.06095935716042677, 0.031535344983242605,
                            0.23174010718715246, 0.024756245423285066,
                            0.02454330651313403, 0.03540888614254055,
                            0.003198990190614683],
                        linf=[0.23699011258872849, 0.3010922751593751,
                            0.39031674641843217, 0.22168707174529842,
                            0.9835232760382162, 0.1229163010648412,
                            0.13977781294096125, 0.17663469078477922,
                            0.08083790569368657],
                        tspan=(0.0, 0.3))

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded UnstructuredMesh: elixir_acoustics_gauss_wall.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "unstructured_2d_dgsem",
                                 "elixir_acoustics_gauss_wall.jl"),
                        l2=[0.029330394861252995, 0.029345079728907965,
                            0.03803795043486467, 0.0,
                            7.175152371650832e-16, 1.4350304743301665e-15,
                            1.4350304743301665e-15],
                        linf=[0.36236334472179443, 0.3690785638275256,
                            0.8475748723784078, 0.0,
                            8.881784197001252e-16, 1.7763568394002505e-15,
                            1.7763568394002505e-15],
                        tspan=(0.0, 5.0))

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded P4estMesh: elixir_advection_basic.jl" setup=[Setup, ThreadedExamples] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_2d_dgsem",
                                 "elixir_advection_basic.jl"),
                        l2=[8.311947673061856e-6],
                        linf=[6.627000273229378e-5])

    # Thread scheduling contributes allocations to the RHS call.
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded P4estMesh: elixir_euler_source_terms_nonconforming_unstructured_flag.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_2d_dgsem",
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
    if VERSION >= v"1.12"
        @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 7500)
    else
        @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
    end
end

@testitem "Threaded P4estMesh: elixir_eulergravity_convergence.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "p4est_2d_dgsem",
                                 "elixir_eulergravity_convergence.jl"),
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
end

@testitem "Threaded T8codeMesh: elixir_advection_basic.jl" setup=[Setup, ThreadedExamples] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "t8code_2d_dgsem",
                                 "elixir_advection_basic.jl"),
                        l2=[8.311947673061856e-6],
                        linf=[6.627000273229378e-5])

    # Thread scheduling contributes allocations to the RHS call.
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded T8codeMesh: elixir_euler_source_terms_nonconforming_unstructured_flag.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "t8code_2d_dgsem",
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
end

@testitem "Threaded T8codeMesh: elixir_eulergravity_convergence.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "t8code_2d_dgsem",
                                 "elixir_eulergravity_convergence.jl"),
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
end

@testitem "Threaded DGMulti: elixir_euler_weakform.jl (SBP, EC)" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "dgmulti_2d",
                                 "elixir_euler_weakform.jl"),
                        cells_per_dimension=(4, 4),
                        volume_integral=VolumeIntegralFluxDifferencing(flux_ranocha),
                        surface_integral=SurfaceIntegralWeakForm(flux_ranocha),
                        approximation_type=SBP(),
                        l2=[
                            0.006400337855843578,
                            0.005303799804137764,
                            0.005303799804119745,
                            0.013204169007030144
                        ],
                        linf=[
                            0.03798302318566282,
                            0.05321027922532284,
                            0.05321027922605448,
                            0.13392025411839015
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded DGMulti: elixir_euler_curved.jl with threaded time integration" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    using OrdinaryDiffEqLowStorageRK: RDPK3SpFSAL49
    @test_trixi_include(joinpath(EXAMPLES_DIR, "dgmulti_2d",
                                 "elixir_euler_curved.jl"),
                        alg=RDPK3SpFSAL49(thread = Trixi.Threaded()),
                        l2=[
                            1.720916434676505e-5,
                            1.5928649356300228e-5,
                            1.5928649356913923e-5,
                            4.896339454587786e-5
                        ],
                        linf=[
                            0.00010525404319960963,
                            0.00010003768703459315,
                            0.00010003768696797977,
                            0.0003642622844073351
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded DGMulti: elixir_euler_triangulate_pkg_mesh.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "dgmulti_2d",
                                 "elixir_euler_triangulate_pkg_mesh.jl"),
                        l2=[
                            2.344076909832665e-6,
                            1.8610002398709756e-6,
                            2.4095132179484066e-6,
                            6.37330249340445e-6
                        ],
                        linf=[
                            2.509979394305084e-5,
                            2.2683711321080935e-5,
                            2.6180377720841363e-5,
                            5.575278031910713e-5
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded DGMulti: max_dt" setup=[Setup, ThreadedExamples] tags=[:threaded] begin
    # Compare the reductions over all elements to the minimum over single elements
    using Trixi: StartUpDG, max_dt, max_abs_speeds, max_diffusivity, have_constant_speed,
                 have_constant_diffusivity
    import ForwardDiff

    dg = DGMulti(polydeg = 3, element_type = Tri(), approximation_type = Polynomial(),
                 surface_integral = SurfaceIntegralWeakForm(flux_lax_friedrichs),
                 volume_integral = VolumeIntegralWeakForm())
    # Elements with different sizes such that the first element does not attain the minimum
    (vertices_x, vertices_y), EToV = StartUpDG.uniform_mesh(Tri(), 4)
    mesh = DGMultiMesh(dg, (vertices_x .- 0.1 .* vertices_x .^ 2, vertices_y), EToV)
    h(e) = StartUpDG.estimate_h(e, dg.basis, mesh.md)
    @test !isapprox(minimum(h, 1:(mesh.md.num_elements)), h(1), rtol = 1.0e-2)
    dt_reference(speeds) = 2 / 4 *
                           minimum(e -> h(e) / sum(speeds(e)), 1:(mesh.md.num_elements))

    # variable speeds and diffusivity
    equations = CompressibleEulerEquations2D(1.4)
    equations_parabolic = CompressibleNavierStokesDiffusion2D(equations, mu = 0.5,
                                                              Prandtl = 0.72)
    semi = SemidiscretizationHyperbolic(mesh, equations,
                                        initial_condition_convergence_test, dg;
                                        boundary_conditions = (;
                                                               entire_boundary = BoundaryConditionDirichlet(initial_condition_convergence_test)))
    u = Trixi.wrap_array(compute_coefficients(0.0, semi), semi)
    node_maximum(f, e) = reduce((a, b) -> max.(a, b), f.(view(u, :, e)))
    speeds(e) = node_maximum(u_node -> max_abs_speeds(u_node, equations), e)
    diffusivity(e) = node_maximum(u_node -> max_diffusivity(u_node, equations_parabolic), e)
    @test max_dt(u, 0.0, mesh, have_constant_speed(equations), equations, dg,
                 semi.cache) ≈ dt_reference(speeds)
    @test max_dt(u, 0.0, mesh, have_constant_diffusivity(equations_parabolic), equations,
                 equations_parabolic, dg, semi.cache) ≈
          dt_reference(e -> max.(speeds(e), diffusivity(e) / h(e)))

    # The results must not depend on the type of `t`, which can differ from the type of
    # the time step, e.g., when using automatic differentiation
    @test max_dt(u, 0.0f0, mesh, have_constant_speed(equations), equations, dg,
                 semi.cache) ≈ dt_reference(speeds)
    function perturbed_dt(energy_perturbation)
        u_perturbed = map(u_node -> u_node + SVector(0, 0, 0, energy_perturbation), u)
        return max_dt(u_perturbed, 0.0, mesh, have_constant_speed(equations), equations,
                      dg, semi.cache)
    end
    dt_derivative = ForwardDiff.derivative(perturbed_dt, 0.0)
    dt_difference = (perturbed_dt(1.0e-5) - perturbed_dt(-1.0e-5)) / 2.0e-5
    @test abs(dt_difference) > 1.0e-4
    @test isapprox(dt_derivative, dt_difference, rtol = 1.0e-6)

    # constant speeds and diffusivity
    equations = LinearScalarAdvectionEquation2D(1.5, 1.0)
    equations_parabolic = LaplaceDiffusion2D(0.5, equations)
    @test max_dt(u, 0.0, mesh, have_constant_speed(equations), equations, dg,
                 semi.cache) ≈ dt_reference(e -> max_abs_speeds(equations))
    @test max_dt(u, 0.0, mesh, have_constant_diffusivity(equations_parabolic), equations,
                 equations_parabolic, dg, semi.cache) ≈
          dt_reference(e -> max.(max_abs_speeds(equations), 0.5 / h(e)))
end

@testitem "Threaded DGMulti: elixir_euler_fdsbp_periodic.jl (2D)" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "dgmulti_2d",
                                 "elixir_euler_fdsbp_periodic.jl"),
                        l2=[
                            1.3333320340010056e-6,
                            2.044834627970641e-6,
                            2.044834627855601e-6,
                            5.282189803559564e-6
                        ],
                        linf=[
                            2.7000151718858945e-6,
                            3.988595028259212e-6,
                            3.9885950273710336e-6,
                            8.848583042286862e-6
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

@testitem "Threaded DGMulti: elixir_euler_fdsbp_periodic.jl (3D)" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "dgmulti_3d/elixir_euler_fdsbp_periodic.jl"),
                        l2=[
                            7.561468750241556e-5,
                            6.882819932057486e-5,
                            6.882819932056578e-5,
                            6.882819932056221e-5,
                            0.0002010869398143227
                        ],
                        linf=[
                            0.00013375688549710496,
                            0.00011568674101658516,
                            0.00011568674101614107,
                            0.00011568674101658516,
                            0.0003446273444156489
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "Threaded DGMulti: elixir_advection_diffusion.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "dgmulti_2d",
                                 "elixir_advection_diffusion.jl"),
                        cells_per_dimension=(4, 4), tspan=(0.0, 0.1),
                        l2=[0.2485803335154642],
                        linf=[1.079606969242132])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end

# Covers the `NonAffine` method of `calc_volume_integral_divergence!`
@testitem "Threaded DGMulti: elixir_navierstokes_convergence_curved.jl" setup=[
    Setup,
    ThreadedExamples
] tags=[:threaded] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "dgmulti_2d",
                                 "elixir_navierstokes_convergence_curved.jl"),
                        cells_per_dimension=(4, 4), tspan=(0.0, 0.1),
                        l2=[
                            0.0042551020940351444,
                            0.011118489080358264,
                            0.011281831362358863,
                            0.035736565778376306
                        ],
                        linf=[
                            0.015071709836357083,
                            0.04103131887989486,
                            0.03990424032494211,
                            0.13094018584692968
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 5000)
end
