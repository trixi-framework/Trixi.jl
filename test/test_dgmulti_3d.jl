@testsnippet DGMulti3D begin
    EXAMPLES_DIR = joinpath(examples_dir(), "dgmulti_3d")
end

# 3d tet/hex tests
@testitem "DGMulti3D: elixir_euler_weakform.jl" setup=[Setup, DGMulti3D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        l2=[
                            0.000354593110864001, 0.00041301573702385284,
                            0.00037934556184883277, 0.0003525767114354012,
                            0.0013917457634530887
                        ],
                        linf=[
                            0.0036608123230692513, 0.005625540942772123,
                            0.0030565781898950206, 0.004158099048202857,
                            0.01932716837214299
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_weakform.jl (EC)" setup=[Setup, DGMulti3D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        surface_integral=SurfaceIntegralWeakForm(flux_ranocha),
                        volume_integral=VolumeIntegralFluxDifferencing(flux_ranocha),
                        # division by sqrt(8.0) corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.014932088450136542,
                            0.017080219613061526,
                            0.016589517840793006,
                            0.015905000907070196,
                            0.03903416208587798
                        ] ./ sqrt(8),
                        linf=[
                            0.06856547797256729,
                            0.08225664880340489,
                            0.06925055630951782,
                            0.06913016119820181,
                            0.19161418499621874
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_weakform.jl (Hexahedral elements)" setup=[
    Setup,
    DGMulti3D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        element_type=Hex(),
                        surface_integral=SurfaceIntegralWeakForm(FluxHLL(min_max_speed_naive)),
                        # division by sqrt(8.0) corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.00030580190715769566,
                            0.00040146357607439464,
                            0.00040146357607564597,
                            0.000401463576075708,
                            0.0015749412434154315
                        ] ./ sqrt(8),
                        linf=[
                            0.00036910287847780054,
                            0.00042659774184228283,
                            0.0004265977427213574,
                            0.00042659774250686233,
                            0.00143803344597071
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_freestream.jl" setup=[Setup, DGMulti3D] tags=[:unstructured_dgmulti] begin
    # @test_trixi_include errors due to an @info call by StartUpDG.jl during
    # Gmsh file parsing. To avoid this, we directly call trixi_include.
    # We pass @__MODULE__ to ensure that variables defined during the test
    # are visible inside the @testitem block.
    trixi_include(@__MODULE__,
                  joinpath(EXAMPLES_DIR, "elixir_euler_freestream.jl"),
                  tspan = (0.0, 0.25))
    l2, linf = analysis_callback(sol)
    @test isapprox(l2,
                   [
                       1.0434176815721138e-14,
                       5.937118560513734e-14,
                       6.418715956754907e-14,
                       9.943321647688689e-14,
                       1.2303475435124671e-13
                   ], atol = 1e-12)
    @test isapprox(linf,
                   [
                       9.192646643896296e-14,
                       4.597433544972773e-13,
                       4.331535130575048e-13,
                       6.818989817247711e-13,
                       1.0746958878371515e-12
                   ], atol = 1e-12)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_curved.jl (Hex elements, SBP, flux differencing)" setup=[
    Setup,
    DGMulti3D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_curved.jl"),
                        l2=[
                            0.0019393929700612259,
                            0.003213659298633126,
                            0.003203104361527826,
                            0.0019407707245105426,
                            0.0109274471764788
                        ],
                        linf=[
                            0.01914151956454324,
                            0.0270195960766606,
                            0.026891238631389536,
                            0.019817504336972602,
                            0.09645660501766873
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_curved.jl (Hex elements, GaussSBP, flux differencing)" setup=[
    Setup,
    DGMulti3D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_curved.jl"),
                        approximation_type=GaussSBP(),
                        l2=[
                            0.0026311315195097097, 0.002914422404496567,
                            0.0029138891106640368, 0.002615140832315232,
                            0.006881528610616624
                        ],
                        linf=[
                            0.02099611487415931, 0.021314522450152307,
                            0.021288322783027613, 0.020273381695449455,
                            0.05259874039006007
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_weakform_periodic.jl" setup=[Setup, DGMulti3D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform_periodic.jl"),
                        l2=[
                            0.00036475807571383924, 0.00043404536371780537,
                            0.0003985850214093045, 0.0003683451584072326,
                            0.00143503620472638
                        ],
                        linf=[
                            0.0032278615418719347, 0.005620238272054934,
                            0.0030514261010661237, 0.0039871165455998,
                            0.019282771780667396
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_weakform_periodic.jl (Hexahedral elements)" setup=[
    Setup,
    DGMulti3D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform_periodic.jl"),
                        element_type=Hex(),
                        surface_integral=SurfaceIntegralWeakForm(FluxHLL(min_max_speed_naive)),
                        # division by sqrt(8.0) corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.00034230612468547436,
                            0.00044397204714598747,
                            0.0004439720471461567,
                            0.0004439720471464591,
                            0.0016639410646990126
                        ] ./ sqrt(8),
                        linf=[
                            0.0003674374460325147,
                            0.0004253921341716982,
                            0.0004253921340786615,
                            0.0004253921340831024,
                            0.0014333414071048267
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_weakform_periodic.jl (Hexahedral elements, SBP, EC)" setup=[
    Setup,
    DGMulti3D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform_periodic.jl"),
                        element_type=Hex(),
                        volume_integral=VolumeIntegralFluxDifferencing(flux_ranocha),
                        surface_integral=SurfaceIntegralWeakForm(flux_ranocha),
                        approximation_type=SBP(),
                        # division by sqrt(8.0) corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.001712443468716032,
                            0.002491315550718859,
                            0.0024913155507195303,
                            0.002491315550720031,
                            0.008585818982343299
                        ] ./ sqrt(8),
                        linf=[
                            0.003810078279323559,
                            0.004998778644230928,
                            0.004998778643986235,
                            0.0049987786444081195,
                            0.016455044373650196
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_taylor_green_vortex.jl" setup=[Setup, DGMulti3D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_taylor_green_vortex.jl"),
                        polydeg=3, tspan=(0.0, 1.0), cells_per_dimension=(2, 2, 2),
                        l2=[
                            0.00036128264902931644,
                            0.06219350570157671,
                            0.062193505701565316,
                            0.08121963725209637,
                            0.0708269605813566
                        ],
                        linf=[
                            0.0007893500666786846,
                            0.14819541663164099,
                            0.14819541663231595,
                            0.148472950090691,
                            0.2131352319423172
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_taylor_green_vortex.jl (GaussSBP)" setup=[
    Setup,
    DGMulti3D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_taylor_green_vortex.jl"),
                        polydeg=3, approximation_type=GaussSBP(), tspan=(0.0, 1.0),
                        cells_per_dimension=(2, 2, 2),
                        l2=[
                            0.0003612826490291416,
                            0.06219350570157282,
                            0.06219350570156088,
                            0.08121963725209767,
                            0.07082696058040763
                        ],
                        linf=[
                            0.0007893500666356079,
                            0.14819541663140268,
                            0.14819541663222624,
                            0.14847295009030398,
                            0.21313523192395678
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_weakform_periodic.jl (FD SBP)" setup=[Setup, DGMulti3D] tags=[:unstructured_dgmulti] begin
    using Trixi: SummationByPartsOperators, derivative_operator
    global D = derivative_operator(SummationByPartsOperators.MattssonNordström2004(),
                                   derivative_order = 1,
                                   accuracy_order = 2,
                                   xmin = 0.0, xmax = 1.0,
                                   N = 8)
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform_periodic.jl"),
                        element_type=Hex(),
                        cells_per_dimension=(2, 2, 2),
                        approximation_type=D,
                        l2=[
                            0.0024092707138829925,
                            0.003318758964118284,
                            0.0033187589641182386,
                            0.003318758964118252,
                            0.012689348410504253
                        ],
                        linf=[
                            0.006118565824207778,
                            0.008486456080185167,
                            0.008486456080180282,
                            0.008486456080185611,
                            0.035113544599208346
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_weakform_periodic.jl (FD SBP, EC)" setup=[
    Setup,
    DGMulti3D
] tags=[:unstructured_dgmulti] begin
    using Trixi: SummationByPartsOperators, derivative_operator
    global D = derivative_operator(SummationByPartsOperators.MattssonNordström2004(),
                                   derivative_order = 1,
                                   accuracy_order = 2,
                                   xmin = 0.0, xmax = 1.0,
                                   N = 8)
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform_periodic.jl"),
                        element_type=Hex(),
                        cells_per_dimension=(2, 2, 2),
                        approximation_type=D,
                        volume_integral=VolumeIntegralFluxDifferencing(flux_ranocha),
                        surface_integral=SurfaceIntegralWeakForm(flux_ranocha),
                        l2=[
                            0.0034543609010604407,
                            0.004944363692625066,
                            0.0049443636926250435,
                            0.004944363692625037,
                            0.01788695279620914
                        ],
                        linf=[
                            0.013861851418853988,
                            0.02126572106620328,
                            0.021265721066209053,
                            0.021265721066210386,
                            0.0771455289446683
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_fdsbp_periodic.jl" setup=[Setup, DGMulti3D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_fdsbp_periodic.jl"),
                        N=8,
                        l2=[
                            0.002185087935179595,
                            0.0021985878136213353,
                            0.0021985878136213588,
                            0.002198587813621343,
                            0.006911667548137964
                        ],
                        linf=[
                            0.0034358445996525155,
                            0.003728543352167435,
                            0.0037285433521714317,
                            0.0037285433521709876,
                            0.011530662012638082
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # Test spectral analysis postprocessing
    _, energy_spectrum = @inferred compute_kinetic_energy_spectrum(sol)
    @test energy_spectrum[1:6]≈[
        2.9990297742578704,
        2.268161833677494e-31,
        0.0009716043949720252,
        2.2476478160620453e-7,
        3.257756218102617e-30,
        1.0540654523593192e-7
    ] rtol=1.0e-12
end

@testitem "DGMulti3D: elixir_advection_tensor_wedge.jl" setup=[Setup, DGMulti3D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_tensor_wedge.jl"),
                        l2=[0.00019628065112031162],
                        linf=[0.0005420629601815552],
                        tspan=(0.0, 0.25))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # Load the mesh file for code coverage.
    loaded_mesh = Trixi.load_mesh_serial(joinpath("out", "mesh.h5"),
                                         RealT = Float64)
end

@testitem "DGMulti3D: elixir_linearizedeuler_convergence_wedge_sbp.jl" setup=[
    Setup,
    DGMulti3D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_linearizedeuler_convergence_wedge_sbp.jl"),
                        l2=[
                            0.042338716904439,
                            0.02938678768590326,
                            0.02938678768590165,
                            0.05366713484796156,
                            0.042338716904439
                        ],
                        linf=[
                            0.14541529091809738,
                            0.0803925306482336,
                            0.08039253064821161,
                            0.05836726520098989,
                            0.14541529091809738
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_advection_tensor_wedge.jl (scalar polydeg)" setup=[
    Setup,
    DGMulti3D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_tensor_wedge.jl"),
                        polydeg=3,
                        tspan=(0.0, 0.25),
                        l2=[0.0001980989159518296],
                        linf=[0.0005822780561473007],
                        atol=1e-10) # MacOS and Ubuntu differ here
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # Load the mesh file for code coverage.
    loaded_mesh = Trixi.load_mesh_serial(joinpath("out", "mesh.h5"),
                                         RealT = Float64)
end

@testitem "DGMulti3D: elixir_euler_shockcapturing.jl (Hex, GaussSBP)" setup=[
    Setup,
    DGMulti3D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_shockcapturing.jl"),
                        cells_per_dimension=(4, 4, 4), tspan=(0.0, 0.1),
                        l2=[1.33894396e-02, 7.62751979e-03, 7.62751979e-03,
                            7.62751979e-03, 4.93582917e-02],
                        linf=[2.18776976e-01, 1.04524872e-01, 1.04524872e-01,
                            1.04524872e-01, 8.01212059e-01])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti3D: elixir_euler_sedov_tet_sbp.jl (Tet, SBP)" setup=[
    Setup,
    DGMulti3D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov_tet_sbp.jl"),
                        tspan=(0.0, 0.01),
                        l2=[
                            0.004096323398094394,
                            0.010554357684667497,
                            0.01066102143752279,
                            0.010624369257751886,
                            0.09465104661024444
                        ],
                        linf=[
                            0.14824138842005652,
                            0.46347508845919133,
                            0.457061729582537,
                            0.4905769630869368,
                            3.74591492716464
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # The shock capturing is active, i.e., the low-order method is used
    @test maximum(indicator_sc.cache.alpha) > 0
end

@testitem "DGMulti3D: load mesh file (Tet, SBP)" setup=[Setup, DGMulti3D] tags=[:unstructured_dgmulti] begin
    using SummationByParts: SummationByParts

    diagE_nodes = StartUpDG.SummationByPartsDiagE{StartUpDG.LobattoFaceNodes}
    # The default quadrature degree is `2 * polydeg - 1 = 3`
    for approximation_type in (SBP(), SBP(diagE_nodes(quadrature_degree = 4)))
        dg = DGMulti(; polydeg = 2, element_type = Tet(), approximation_type)
        mesh = DGMultiMesh(dg, (2, 2, 2))
        mktempdir() do dir
            mesh_file = Trixi.save_mesh_file(mesh, dg.basis, dir)
            loaded_mesh = Trixi.load_mesh_serial(mesh_file, RealT = Float64)
            @test all(loaded_mesh.md.xyz .≈ mesh.md.xyz)
        end

        str = Trixi.get_approximation_type_string(dg.basis.approximation_type)
        @test Trixi.get_approximation_type_from_string(str) == dg.basis.approximation_type
    end

    # String representation in files written by Trixi.jl v0.18.14 and earlier
    str = "SBP{StartUpDG.SummationByPartsDiagE{StartUpDG.LobattoFaceNodes}}"
    @test Trixi.get_approximation_type_from_string(str) == SBP(diagE_nodes())
end
