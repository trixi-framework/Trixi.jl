@testsnippet T8codeMesh2D begin
    EXAMPLES_DIR = joinpath(examples_dir(), "t8code_2d_dgsem")
end

@testitem "T8codeMesh2D: test load mesh from path" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    using Trixi: T8codeMesh
    mktempdir() do path
        @test_throws "Unknown file extension: .unknown_ext" begin
            mesh = T8codeMesh(touch(joinpath(path, "dummy.unknown_ext")), 2)
        end
    end
end

@testitem "T8codeMesh2D: test check_for_negative_volumes" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    @test_throws "Discovered negative volumes" begin
        using Trixi: Trixi, T8codeMesh
        # Unstructured mesh with six cells which have left-handed node ordering.
        mesh_file = Trixi.download("https://gist.githubusercontent.com/jmark/bfe0d45f8e369298d6cc637733819013/raw/cecf86edecc736e8b3e06e354c494b2052d41f7a/rectangle_with_negative_volumes.msh",
                                   joinpath(EXAMPLES_DIR,
                                            "rectangle_with_negative_volumes.msh"))

        # This call should throw a warning about negative volumes detected.
        mesh = T8codeMesh(mesh_file, 2)
    end
end

@testitem "T8codeMesh2D: test t8code mesh from p4est connectivity" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    @test begin
        using Trixi: Trixi, T8codeMesh
        # Here we use the connectivity constructor from `P4est.jl` since the
        # method dispatch works only on `Ptr{p4est_connectivity}` which
        # actually is `Ptr{P4est.LibP4est.p4est_connectivity}`.
        conn = Trixi.P4est.LibP4est.p4est_connectivity_new_brick(2, 3, 1, 1)
        mesh = T8codeMesh(conn)
        Trixi.p4est_connectivity_destroy(conn)
        all(size(mesh.tree_node_coordinates) .== (2, 2, 2, 6))
    end
end

@testitem "T8codeMesh2D: test t8code mesh from ABAQUS HOHQMesh file" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    @test begin
        using Trixi: Trixi, T8codeMesh
        # Unstructured ABAQUS mesh file created with HOHQMesh..
        file_path = Trixi.download("https://gist.githubusercontent.com/jmark/9e0da4306e266617eeb19bc56b0e7feb/raw/e6856e1deb648a807f6bb6d6dcacff9e55d94e2a/round_2d_tank.inp",
                                   joinpath(EXAMPLES_DIR, "round_2d_tank.inp"))
        mesh = T8codeMesh(file_path, 2)
        all(size(mesh.tree_node_coordinates) .== (2, 4, 4, 340))
    end
end

@testitem "T8codeMesh2D: coarsen only complete families marked for coarsening" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    using Trixi: Trixi, T8codeMesh

    # A single tree refined once, i.e., one family of four elements.
    # Each element of the family has to be marked for coarsening
    # (indicator value -1), as on the `P4estMesh`.
    function adapt_family(indicators)
        mesh = T8codeMesh((1, 1), polydeg = 1,
                          coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                          initial_refinement_level = 1)
        difference = Trixi.trixi_t8_adapt!(mesh, indicators)
        return Trixi.ncells(mesh), difference
    end

    @test adapt_family([-1, -1, -1, -1]) == (1, [-1, -1, -1, -1])
    @test adapt_family([-1, 0, 0, 0]) == (4, [0, 0, 0, 0])
    @test adapt_family([0, -1, -1, -1]) == (4, [0, 0, 0, 0])
    @test adapt_family([-1, -1, -1, 1]) == (7, [0, 0, 0, 1])
end

@testitem "T8codeMesh2D: elixir_advection_basic.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        # Expected errors are exactly the same as with TreeMesh!
                        l2=[8.311947673061856e-6],
                        linf=[6.627000273229378e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_nonconforming_flag.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_nonconforming_flag.jl"),
                        l2=[3.198940059144588e-5],
                        linf=[0.00030636069494005547])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_unstructured_flag.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_unstructured_flag.jl"),
                        l2=[0.0005379687442422346],
                        linf=[0.007438525029884735])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_amr_unstructured_flag.jl" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_amr_unstructured_flag.jl"),
                        l2=[0.0012808538770534917],
                        linf=[0.017526900166598143])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_amr_solution_independent.jl" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_amr_solution_independent.jl"),
                        # Expected errors are exactly the same as with StructuredMesh!
                        l2=[4.949660644033807e-5],
                        linf=[0.0004867846262313763])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_restart.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_restart.jl"),
                        l2=[4.507575525876275e-6],
                        linf=[6.21489667023134e-5])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_restart_amr.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_restart_amr.jl"),
                        l2=[2.869137983727866e-6],
                        linf=[3.8353423270964804e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_euler_source_terms_nonconforming_unstructured_flag.jl" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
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

@testitem "T8codeMesh2D: elixir_euler_source_terms_nonconforming_unstructured_flag.jl (O2 inner reconstruction)" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonconforming_unstructured_flag.jl"),
                        solver=DGSEM(polydeg = 3, surface_flux = flux_hll,
                                     volume_integral = VolumeIntegralPureLGLFiniteVolumeO2(LobattoLegendreBasis(3),
                                                                                           volume_flux_fv = flux_hll,
                                                                                           reconstruction_mode = reconstruction_O2_inner,
                                                                                           slope_limiter = vanleer)),
                        l2=[
                            0.01872951597687948,
                            0.01146844899089883,
                            0.014258199256512774,
                            0.031637508582254815
                        ],
                        linf=[
                            0.057283852256227785,
                            0.03992615300124713,
                            0.04871972163845162,
                            0.11212570929707955
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_euler_free_stream.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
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

@testitem "T8codeMesh2D: elixir_euler_shockcapturing_ec.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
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

@testitem "T8codeMesh2D: elixir_euler_sedov.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl` besides minor
    # deviations in the expected error norms.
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

@testitem "T8codeMesh2D: elixir_euler_ONERA_OAT15A_gmsh.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_ONERA_OAT15A_gmsh.jl"),
                        l2=[
                            4.458072183979384e-5,
                            0.010103585444193326,
                            0.013356836056042256,
                            13.629547619690825
                        ],
                        linf=[
                            0.78098741700494,
                            233.16042963548452,
                            193.16139083414458,
                            258525.5838110352
                        ],
                        tspan=(0.0, 5.0e-7))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_mhd_alfven_wave.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_alfven_wave.jl"),
                        l2=[1.135275409344563e-5, 1.1131529892185112e-6,
                            1.1131529891853978e-6, 1.5243969617557254e-6,
                            1.0425407379970379e-6, 7.001768083966741e-7,
                            7.001768084007916e-7, 1.0339820547486087e-6,
                            8.082448662048011e-7],
                        linf=[4.7482150605904216e-5, 1.0143434492182468e-5,
                            1.014343449248778e-5, 1.2038055884802668e-5,
                            4.137108093882347e-6, 5.41892914218689e-6,
                            5.418929141076667e-6, 9.162969510631558e-6,
                            3.68738615623937e-6])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_mhd_rotor.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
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

@testitem "T8codeMesh2D: elixir_euler_weak_blast_wave_amr.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weak_blast_wave_amr.jl"),
                        l2=[
                            0.11134260363848145,
                            0.1175235709180422,
                            0.11829112104640771,
                            0.7557891142955037
                        ],
                        linf=[
                            0.5728647031475103,
                            0.835313297767029,
                            0.8266797080712254,
                            3.979250623054833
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

@testitem "T8codeMesh2D: Unified mesh constructor signatures (T8codeMesh)" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    using Trixi: T8codeMesh
    # polydeg = 1 at default for T8codeMesh
    mesh_ref = T8codeMesh((4, 4);
                          coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0))
    mesh_kw = T8codeMesh(; coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                         refinement_level = 2)
    @test mesh_kw isa T8codeMesh{2}
    @test size(mesh_kw.tree_node_coordinates, ndims(mesh_kw) + 2) == 1
    @test_throws ArgumentError T8codeMesh(; coordinates_min = (-1.0, -1.0),
                                          coordinates_max = (1.0, 1.0, 1.0),
                                          refinement_level = 2)
end
