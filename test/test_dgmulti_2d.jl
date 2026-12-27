@testsnippet DGMulti2D begin
    EXAMPLES_DIR = joinpath(examples_dir(), "dgmulti_2d")
end

@testitem "DGMulti2D: elixir_euler_weakform.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        cells_per_dimension=(4, 4),
                        surface_integral=SurfaceIntegralWeakForm(FluxHLL(min_max_speed_naive)),
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.0013536930300254945,
                            0.0014315603442106193,
                            0.001431560344211359,
                            0.0047393341007602625
                        ] ./ 2.0,
                        linf=[
                            0.001514260921466004,
                            0.0020623991944839215,
                            0.002062399194485476,
                            0.004897700392503701
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # Load the mesh file for code coverage
    loaded_mesh = Trixi.load_mesh_serial(joinpath("out", "mesh.h5"),
                                         RealT = Float64)
end

@testitem "DGMulti2D: elixir_euler_weakform.jl (SBP)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        cells_per_dimension=(4, 4),
                        approximation_type=SBP(),
                        surface_integral=SurfaceIntegralWeakForm(FluxHLL(min_max_speed_naive)),
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.0074706882014934735,
                            0.005306220583603261,
                            0.005306220583613591,
                            0.014724842607716771
                        ] ./ 2.0,
                        linf=[
                            0.021563604940952885,
                            0.01359397832530762,
                            0.013593978324845324,
                            0.03270995869587523
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: Kubatko Legendre-face-node SBP" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        cells_per_dimension=(4, 4),
                        approximation_type=SBP{StartUpDG.Kubatko{StartUpDG.LegendreFaceNodes}}(),
                        surface_integral=SurfaceIntegralWeakForm(FluxHLL(min_max_speed_naive)),
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.01005590903586074,
                            0.007578995273560596,
                            0.007578995273550845,
                            0.021022516884288217
                        ] ./ 2.0,
                        linf=[
                            0.02614966265293317,
                            0.02263375213018981,
                            0.02263375212915042,
                            0.03802561273137961
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_weakform.jl (Quadrilateral elements)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        cells_per_dimension=(4, 4),
                        element_type=Quad(),
                        surface_integral=SurfaceIntegralWeakForm(FluxHLL(min_max_speed_naive)),
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.00031892254415307093,
                            0.00033637562986771894,
                            0.0003363756298680649,
                            0.0011100259064243145
                        ] ./ 2.0,
                        linf=[
                            0.001073298211445639,
                            0.0013568139808282087,
                            0.0013568139808290969,
                            0.0032249020004324613
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_weakform.jl (EC) " setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        cells_per_dimension=(4, 4),
                        volume_integral=VolumeIntegralFluxDifferencing(flux_ranocha),
                        surface_integral=SurfaceIntegralWeakForm(flux_ranocha),
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.007801417730672109,
                            0.00708583561714128,
                            0.0070858356171393,
                            0.015217574294198809
                        ] ./ 2.0,
                        linf=[
                            0.011572828457858897,
                            0.013965298735070686,
                            0.01396529873508534,
                            0.04227683691807904
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_weakform.jl (SBP, EC)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        cells_per_dimension=(4, 4),
                        volume_integral=VolumeIntegralFluxDifferencing(flux_ranocha),
                        surface_integral=SurfaceIntegralWeakForm(flux_ranocha),
                        approximation_type=SBP(),
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.01280067571168776,
                            0.010607599608273302,
                            0.010607599608239775,
                            0.026408338014056548
                        ] ./ 2.0,
                        linf=[
                            0.037983023185674814,
                            0.05321027922533417,
                            0.05321027922608157,
                            0.13392025411844033
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_weakform.jl (Quadrilateral elements, SBP, EC)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        cells_per_dimension=(4, 4),
                        element_type=Quad(),
                        volume_integral=VolumeIntegralFluxDifferencing(flux_ranocha),
                        surface_integral=SurfaceIntegralWeakForm(flux_ranocha),
                        approximation_type=SBP(),
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.0029373718090697975,
                            0.0030629360605489465,
                            0.003062936060545615,
                            0.0068486089344859755
                        ] ./ 2.0,
                        linf=[
                            0.01360165305316885,
                            0.01267402847925303,
                            0.012674028479251254,
                            0.02210545278615017
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_bilinear.jl (Bilinear quadrilateral elements, SBP, flux differencing)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_bilinear.jl"),
                        l2=[
                            1.0267413589968656e-5,
                            9.03069720963081e-6,
                            9.030697209721065e-6,
                            2.7436672091049314e-5
                        ],
                        linf=[
                            7.36251369879426e-5,
                            6.874041557969335e-5,
                            6.874041552329402e-5,
                            0.00019123932693609902
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_curved.jl (Quadrilateral elements, SBP, flux differencing)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_curved.jl"),
                        l2=[
                            1.7209164346836478e-5,
                            1.5928649356474767e-5,
                            1.5928649356802847e-5,
                            4.8963394546089164e-5
                        ],
                        linf=[
                            0.00010525404319428056,
                            0.00010003768703326088,
                            0.00010003768694910598,
                            0.0003642622844113319
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_curved.jl (Quadrilateral elements, GaussSBP, flux differencing)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_curved.jl"),
                        approximation_type=GaussSBP(),
                        surface_integral=SurfaceIntegralWeakForm(FluxHLL(min_max_speed_naive)),
                        l2=[
                            3.4664508443541302e-6,
                            3.4389354928807557e-6,
                            3.438935492692069e-6,
                            1.0965259031107001e-5
                        ],
                        linf=[
                            1.1326776948594741e-5,
                            1.1343379410666543e-5,
                            1.1343379308081936e-5,
                            3.679395547040443e-5
                        ],
                        rtol=2 * sqrt(eps()))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_curved.jl (Triangular elements, Polynomial, weak formulation)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_curved.jl"),
                        element_type=Tri(), approximation_type=Polynomial(),
                        volume_integral=VolumeIntegralWeakForm(),
                        surface_integral=SurfaceIntegralWeakForm(FluxHLL(min_max_speed_naive)),
                        l2=[
                            7.906577233358824e-6,
                            8.733496764180975e-6,
                            8.733496764698532e-6,
                            2.911852322169076e-5
                        ],
                        linf=[
                            3.298755256198049e-5,
                            4.0322966492922774e-5,
                            4.032296598488472e-5,
                            0.00012013778942154829
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_hohqmesh.jl (Quadrilateral elements, SBP, flux differencing)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_hohqmesh.jl"),
                        l2=[
                            0.0008153911341539523,
                            0.0007768159702011952,
                            0.0004790260681142826,
                            0.0015551846076274918
                        ],
                        linf=[
                            0.002930113136531798,
                            0.003442705146861069,
                            0.002872156984277563,
                            0.011125365075300486
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_weakform.jl (convergence)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    using Trixi: convergence_test
    eocs, _ = convergence_test(@__MODULE__,
                               joinpath(EXAMPLES_DIR,
                                        "elixir_euler_weakform.jl"), 2)
    mean_convergence = Trixi.calc_mean_convergence(eocs)
    @test isapprox(mean_convergence[:l2],
                   [
                       4.243843382379403,
                       4.128314378833922,
                       4.128314378397532,
                       4.081366752807379
                   ], rtol = 0.05)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_weakform_periodic.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform_periodic.jl"),
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.0007492755162295128, 0.0007641875305302599,
                            0.0007641875305306243, 0.0024232389721009447
                        ],
                        linf=[
                            0.0015060064614331736, 0.0019371156800773726,
                            0.0019371156800769285, 0.004742431684202408
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_triangulate_pkg_mesh.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_triangulate_pkg_mesh.jl"),
                        l2=[
                            2.344076909832665e-6, 1.8610002398709756e-6,
                            2.4095132179484066e-6, 6.37330249340445e-6
                        ],
                        linf=[
                            2.509979394305084e-5, 2.2683711321080935e-5,
                            2.6180377720841363e-5, 5.575278031910713e-5
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_gmsh_square_cylinder.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    # @test_trixi_include errors due to an @info call by StartUpDG.jl during
    # Gmsh file parsing. To avoid this, we directly call trixi_include.
    # We pass @__MODULE__ to ensure that variables defined during the test
    # are visible inside the @testitem block.
    trixi_include(@__MODULE__,
                  joinpath(EXAMPLES_DIR, "elixir_euler_gmsh_square_cylinder.jl"),
                  polydeg = 2, adaptive = false, tspan = (0.0, 1e-3))
    l2, linf = analysis_callback(sol)
    @test isapprox(l2,
                   [0.00045183371974862654,
                       0.0007998516394109878,
                       2.403266230266081e-6,
                       0.002038430442692283
                   ])
    @test isapprox(linf,
                   [
                       0.07545111051588993,
                       0.17675880534000976,
                       0.0009860446254600203,
                       0.3387072029369502
                   ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_triangulate_scramjet.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    # Note: these test values were generated using Julia v1.10.11~x64. Running this on v1.12
    # using an M-series MacBook Pro resulted in test values with an O(1e-7) difference.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_triangulate_scramjet.jl"),
                        h=0.1, tspan=(0.0, 0.1),
                        l2=[
                            0.1488492018818559,
                            0.26446506325057373,
                            0.17695453531831165,
                            0.6616384812227014
                        ],
                        linf=[
                            0.9552904687417887,
                            1.314272268006107,
                            1.1087793021195171,
                            3.646845979512987
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_sedov_limiter_zhang_shu.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov_limiter_zhang_shu.jl"),
                        tspan=(0.0, 0.5),
                        l2=[
                            0.16923634910484825,
                            0.0859225614319878,
                            0.08592256143198823,
                            0.1959704363125734
                        ],
                        linf=[
                            1.0131838858004771,
                            0.5694608876418334,
                            0.5694608876418359,
                            0.821550942518871
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # The limiter is applied after every Runge-Kutta stage, so the final solution
    # satisfies the bounds at all nodes
    u = Trixi.wrap_array(sol.u[end], semi)
    for (threshold, variable) in zip(limiter!.thresholds, limiter!.variables)
        @test minimum(variable(u[i], equations) for i in eachindex(u)) >=
              threshold * (1 - 1.0e-8)
    end
end

@testitem "DGMulti2D: modal coefficients for IndicatorHennemannGassner (Tri, SBP)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    # The indicator compares the energy of the modes of the highest degrees with the
    # total energy. Thus, the modal coefficients must be sorted by their total degree:
    # only the first `nmodes(k, Tri())` ones are nonzero for a polynomial of degree `k`.
    for polydeg in 2:4
        basis = DGMultiBasis(Tri(), polydeg, approximation_type = SBP())
        inverse_vandermonde = Trixi.calc_inverse_vandermonde(basis)
        (; r, s) = basis
        for k in 0:polydeg, l in 0:k
            modal = inverse_vandermonde * (@. r^l * s^(k - l))
            modes_degree_k = (Trixi.nmodes(k - 1, Tri()) + 1):Trixi.nmodes(k, Tri())
            modes_higher_degree = (Trixi.nmodes(k, Tri()) + 1):length(modal)
            @test maximum(abs, view(modal, modes_degree_k)) > 1.0e-2
            @test maximum(abs, view(modal, modes_higher_degree); init = 0.0) < 1.0e-13
        end
    end
end

@testitem "DGMulti2D: compute_u_mean and limiter_zhang_shu! (SBP)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    equations = CompressibleEulerEquations2D(1.4)
    thresholds = (1.0e-8, 1.0e-8)
    variables = (Trixi.density, pressure)
    limiter! = PositivityPreservingLimiterZhangShu(thresholds = thresholds,
                                                   variables = variables)

    # Flux differencing SBP solvers store the solution as `Matrix{SVector}`,
    # weak form solvers as `StructArray`
    for volume_integral in (VolumeIntegralFluxDifferencing(flux_ranocha),
                            VolumeIntegralWeakForm())
        dg = DGMulti(polydeg = 3, element_type = Tri(), approximation_type = SBP(),
                     surface_integral = SurfaceIntegralWeakForm(flux_lax_friedrichs),
                     volume_integral = volume_integral)
        mesh = DGMultiMesh(dg, (2, 2); periodicity = true)
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_constant,
                                            dg;
                                            boundary_conditions = boundary_condition_periodic)
        (; cache) = semi
        u_ode = compute_coefficients(0.0, semi)
        u = Trixi.wrap_array(u_ode, semi)

        # The mean of a constant state is the state itself
        u_constant = u[1, 1]
        for element in Trixi.eachelement(mesh, dg, cache)
            @test Trixi.compute_u_mean(u, element, mesh, equations, dg, cache) ≈
                  u_constant
        end

        # The mean of a non-constant state is the volume-weighted average of the
        # nodal values
        (; wJq, xq, yq) = mesh.md
        for element in Trixi.eachelement(mesh, dg, cache)
            for i in Trixi.each_quad_node(mesh, dg, cache)
                u[i, element] = u_constant *
                                (1 + 0.25 * xq[i, element] - 0.5 * yq[i, element])
            end
            u_mean_expected = sum(wJq[i, element] * u[i, element]
                                  for i in Trixi.each_quad_node(mesh, dg, cache)) /
                              sum(view(wJq, :, element))
            @test Trixi.compute_u_mean(u, element, mesh, equations, dg, cache) ≈
                  u_mean_expected
        end

        # Make the density and the pressure negative at one node of one element and
        # check that the limiter restores the bounds while preserving the cell average
        element = 2
        u[1, element] = SVector(-0.1, 0.1, -0.1, -0.5)
        @test Trixi.density(u[1, element], equations) < 0
        @test pressure(u[1, element], equations) < 0
        u_mean_before = Trixi.compute_u_mean(u, element, mesh, equations, dg, cache)
        u_other_before = copy(u[:, 1])

        limiter!(u_ode, nothing, semi, 0.0)

        @test isapprox(Trixi.compute_u_mean(u, element, mesh, equations, dg, cache),
                       u_mean_before, atol = 1.0e-14)
        for (threshold, variable) in zip(thresholds, variables)
            @test minimum(variable(u[i, element], equations)
                          for i in Trixi.each_quad_node(mesh, dg, cache)) >=
                  threshold * (1 - 1.0e-8)
        end
        # Elements without bound violations are not changed
        @test u[:, 1] == u_other_before
    end
end

@testitem "DGMulti2D: elixir_advection_limiter_liu_zhang.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_limiter_liu_zhang.jl"),
                        l2=[0.6909675649954785], linf=[1.1693574503936377])
    # The global cell-average limiter was activated
    @test length(global_limiter!.history_davis_yin_iterations) > 0
    # The solution respects the threshold at all nodes
    u = Trixi.wrap_array(sol.u[end], semi)
    @test minimum(u[i][1] for i in eachindex(u)) > 1e-3 - 10 * eps()
    # The limiters are conservative
    u_initial = Trixi.wrap_array(compute_coefficients(0.0, semi), semi)
    mass(u) = sum(mesh.md.wJq[i] * u[i][1] for i in eachindex(u))
    @test isapprox(mass(u), mass(u_initial), rtol = 1.0e-10)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: get_cell_volume, set_u_mean!, and limiter_liu_zhang (SBP)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    equations = CompressibleEulerEquations2D(1.4)
    dg = DGMulti(polydeg = 3, element_type = Tri(), approximation_type = SBP(),
                 surface_integral = SurfaceIntegralWeakForm(flux_lax_friedrichs),
                 volume_integral = VolumeIntegralFluxDifferencing(flux_ranocha))
    cells_per_dimension = (2, 2)
    mesh = DGMultiMesh(dg, cells_per_dimension;
                       coordinates_min = (-1.0, -1.0), coordinates_max = (3.0, 1.0),
                       periodicity = true)
    semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_constant, dg;
                                        boundary_conditions = boundary_condition_periodic)
    (; cache) = semi
    u_ode = compute_coefficients(0.0, semi)
    u = Trixi.wrap_array(u_ode, semi)

    # The cell volumes sum up to the area of the domain
    cell_volumes = [Trixi.get_cell_volume(element, mesh, equations, dg, cache)
                    for element in Trixi.eachelement(mesh, dg, cache)]
    @test all(cell_volumes .> 0)
    @test sum(cell_volumes) ≈ 8.0

    # Changing the cell average by a constant shift
    element = 3
    u_mean_old = Trixi.compute_u_mean(u, element, mesh, equations, dg, cache)
    u_mean_new = u_mean_old + SVector(0.1, -0.2, 0.3, 0.4)
    Trixi.set_u_mean!(u, u_mean_new, u_mean_old, element, mesh, equations, dg, cache)
    @test Trixi.compute_u_mean(u, element, mesh, equations, dg, cache) ≈ u_mean_new

    # The global limiter restores admissible cell averages while conserving the
    # total mass, momentum, and energy, and the local limiter enforces nodal bounds
    thresholds = (1.0e-8, 1.0e-8)
    variables = (Trixi.density, pressure)
    local_limiter! = PositivityPreservingLimiterZhangShu(thresholds = thresholds,
                                                         variables = variables)
    global_limiter! = PositivityPreservingLimiterLiuZhang(local_limiter!, semi;
                                                          record_davis_yin_iterations = true)
    # inadmissible cell average with negative density in one element
    for i in Trixi.each_quad_node(mesh, dg, cache)
        u[i, element] = SVector(-0.5, 0.1, -0.2, 1.0)
    end
    total_before = sum(cell_volumes[e] *
                       Trixi.compute_u_mean(u, e, mesh, equations, dg, cache)
                       for e in Trixi.eachelement(mesh, dg, cache))

    global_limiter!(u_ode, nothing, semi, 0.0)

    @test length(global_limiter!.history_davis_yin_iterations) == 1
    total_after = sum(cell_volumes[e] *
                      Trixi.compute_u_mean(u, e, mesh, equations, dg, cache)
                      for e in Trixi.eachelement(mesh, dg, cache))
    @test isapprox(total_after, total_before, rtol = 1.0e-12)
    # The projection to the admissible set is exact up to an arithmetic tolerance
    rho_floor, rho_e_floor = global_limiter!.projection_thresholds
    arithmetic_tol = Trixi.euler_arithmetic_tol(rho_floor, rho_e_floor)
    for e in Trixi.eachelement(mesh, dg, cache)
        u_mean = Trixi.compute_u_mean(u, e, mesh, equations, dg, cache)
        @test Trixi.density(u_mean, equations) >= rho_floor - arithmetic_tol
        @test energy_internal(u_mean, equations) >= rho_e_floor - arithmetic_tol
    end
    for (threshold, variable) in zip(thresholds, variables)
        @test minimum(variable(u[i], equations) for i in eachindex(u)) >=
              threshold * (1 - 1.0e-8)
    end
end

@testitem "DGMulti2D: elixir_euler_kelvin_helmholtz_instability.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability.jl"),
                        cells_per_dimension=(32, 32), tspan=(0.0, 0.2),
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.11140378947116614,
                            0.06598161188703612,
                            0.10448953167839563,
                            0.16023209181809595
                        ] ./ 2.0,
                        linf=[
                            0.24033843177853664,
                            0.1659992245272325,
                            0.1235468309508845,
                            0.26911424973147735
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_kelvin_helmholtz_instability.jl (Quadrilateral elements, GaussSBP)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability.jl"),
                        cells_per_dimension=(32, 32), element_type=Quad(),
                        approximation_type=GaussSBP(), tspan=(0.0, 0.2),
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.11141270656347146,
                            0.06598888014584121,
                            0.1044902203749932,
                            0.16023037364774995
                        ] ./ 2.0,
                        linf=[
                            0.2414760062126462,
                            0.1662111846065654,
                            0.12344140473946856,
                            0.26978428189564774
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_kelvin_helmholtz_instability_adaptive_vol_int.jl" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability_adaptive_vol_int.jl"),
                        maximum_entropy_increase=0.0,
                        tspan=(0.0, 0.2),
                        l2=[
                            0.05570371489805444,
                            0.03299286402646503,
                            0.05224508023471742,
                            0.08011545946002244
                        ],
                        linf=[
                            0.24323216643032874,
                            0.1685158282708948,
                            0.12357902305982191,
                            0.26981068435988087
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_kelvin_helmholtz_instability_adaptive_vol_int.jl (SBP, entropy correction)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    # Entropy correction of the weak form with the algebraic low-order method on the
    # SBP nodes of the triangles
    equations = CompressibleEulerEquations2D(1.4)
    surface_flux = flux_lax_friedrichs
    basis = DGMultiBasis(Tri(), 3, approximation_type = SBP())
    # The names differ from the ones in the elixir, which are overwritten by `trixi_include`
    indicator_ec = IndicatorEntropyCorrection(equations, basis)
    volume_integral_ec = VolumeIntegralAdaptive(indicator_ec,
                                                VolumeIntegralWeakForm(),
                                                VolumeIntegralPureLGLFiniteVolume(surface_flux))
    dg_ec = DGMulti(basis, surface_integral = SurfaceIntegralWeakForm(surface_flux),
                    volume_integral = volume_integral_ec)
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability_adaptive_vol_int.jl"),
                        dg=dg_ec, tspan=(0.0, 0.2),
                        l2=[
                            0.055705280539865246,
                            0.032996309920560046,
                            0.05224815309818023,
                            0.08011541837270784
                        ],
                        linf=[
                            0.24422317302753682,
                            0.1667771720433348,
                            0.12360158779970301,
                            0.2699502313349198
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    # The entropy correction is active in many elements with blending factors well above
    # round-off errors (about 7e-5 at the end of this run)
    @test maximum(indicator_ec.cache.alpha) > 1.0e-6
end

@testitem "DGMulti2D: elixir_euler_kelvin_helmholtz_instability_adaptive_vol_int.jl (SBP, entropy correction and shock capturing)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    equations = CompressibleEulerEquations2D(1.4)
    surface_flux = flux_lax_friedrichs
    basis = DGMultiBasis(Tri(), 3, approximation_type = SBP())
    indicator_sc = IndicatorHennemannGassner(equations, basis,
                                             alpha_max = 0.5,
                                             alpha_min = 0.001,
                                             alpha_smooth = true,
                                             variable = density_pressure)
    indicator_ec = IndicatorEntropyCorrection(equations, basis)
    indicator_combined = IndicatorEntropyCorrectionShockCapturingCombined(indicator_shock_capturing = indicator_sc,
                                                                          indicator_entropy_correction = indicator_ec)
    volume_integral_combined = VolumeIntegralAdaptive(indicator_combined,
                                                      VolumeIntegralWeakForm(),
                                                      VolumeIntegralPureLGLFiniteVolume(surface_flux))
    dg_combined = DGMulti(basis, surface_integral = SurfaceIntegralWeakForm(surface_flux),
                          volume_integral = volume_integral_combined)
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability_adaptive_vol_int.jl"),
                        dg=dg_combined, tspan=(0.0, 0.2),
                        l2=[
                            0.05570414098799065,
                            0.0329966067434786,
                            0.05224813158372537,
                            0.08011459019518968
                        ],
                        linf=[
                            0.24422317329894527,
                            0.16677717204094966,
                            0.12360158779971125,
                            0.26998677214377187
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    # The final blending factors are stored in the shock capturing indicator
    @test maximum(indicator_sc.cache.alpha) > 0
end

@testitem "DGMulti2D: elixir_euler_weakform.jl (SBP, entropy correction with flux differencing)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    # Entropy correction of flux differencing with a kinetic energy preserving but not
    # entropy conservative volume flux. This elixir also uses source terms, which are
    # evaluated directly at the SBP nodes.
    equations = CompressibleEulerEquations2D(1.4)
    surface_flux = flux_lax_friedrichs
    basis = DGMultiBasis(Tri(), 3, approximation_type = SBP())
    # The names differ from the ones in the elixir, which are overwritten by `trixi_include`
    indicator_ec = IndicatorEntropyCorrection(equations, basis)
    volume_integral_ec = VolumeIntegralAdaptive(indicator_ec,
                                                VolumeIntegralFluxDifferencing(flux_shima_etal),
                                                VolumeIntegralPureLGLFiniteVolume(surface_flux))
    dg_ec = DGMulti(basis, surface_integral = SurfaceIntegralWeakForm(surface_flux),
                    volume_integral = volume_integral_ec)
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        dg=dg_ec, cells_per_dimension=(4, 4),
                        l2=[
                            0.0038279004897085016,
                            0.0027681616023258067,
                            0.0027681616023408134,
                            0.007535300280592164
                        ],
                        linf=[
                            0.01893328873932254,
                            0.014474783280037373,
                            0.014474783279706305,
                            0.03554924646477442
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    @test maximum(indicator_ec.cache.alpha) > 0
end

@testitem "DGMulti2D: VolumeIntegralAdaptive with IndicatorEntropyCorrection (SBP)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    equations = CompressibleEulerEquations2D(1.4)
    surface_flux = flux_lax_friedrichs
    basis = DGMultiBasis(Tri(), 3, approximation_type = SBP())

    # Discontinuous state with jumps in all variables such that the weak form produces
    # entropy. The velocity must not vanish; otherwise, the entropy residual of the
    # weak form is identically zero.
    function initial_condition_discontinuous(x, t,
                                             equations::CompressibleEulerEquations2D)
        rho = x[2] > 0 ? 2.0 : 1.0
        v1 = x[2] > 0 ? 0.5 : -0.5
        v2 = 0.1 * sin(2 * pi * x[1])
        p = x[1] > 0 ? 2.5 : 1.0
        return prim2cons(SVector(rho, v1, v2, p), equations)
    end

    # Flux differencing with a kinetic energy preserving but not entropy conservative
    # volume flux produces entropy as well
    for volume_integral_default in (VolumeIntegralWeakForm(),
                                    VolumeIntegralFluxDifferencing(flux_shima_etal)),
        scaling in (true, 2)

        indicator = IndicatorEntropyCorrection(equations, basis; scaling)
        volume_integral = VolumeIntegralAdaptive(indicator,
                                                 volume_integral_default,
                                                 VolumeIntegralPureLGLFiniteVolume(surface_flux))
        dg = DGMulti(basis, surface_integral = SurfaceIntegralWeakForm(surface_flux),
                     volume_integral = volume_integral)
        mesh = DGMultiMesh(dg, (4, 4); coordinates_min = (-2.0, -2.0),
                           coordinates_max = (2.0, 2.0), periodicity = true)

        # Free-stream preservation: a constant state yields a zero right-hand side
        # (up to round-off errors from the cancellation of the volume and surface
        # terms, scaled by the inverse quadrature weights) without any entropy
        # correction beyond round-off errors
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_constant,
                                            dg;
                                            boundary_conditions = boundary_condition_periodic)
        u_ode = compute_coefficients(0.0, semi)
        du_ode = similar(u_ode)
        Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, 0.0)
        du = Trixi.wrap_array(du_ode, semi)
        @test maximum(maximum(abs, du[i]) for i in eachindex(du)) < 1.0e-10
        @test maximum(indicator.cache.alpha) < 1.0e-10

        # The blended volume integral does not produce entropy in any element
        semi = SemidiscretizationHyperbolic(mesh, equations,
                                            initial_condition_discontinuous, dg;
                                            boundary_conditions = boundary_condition_periodic)
        (; cache) = semi
        u_ode = compute_coefficients(0.0, semi)
        u = Trixi.wrap_array(u_ode, semi)
        du_ode = similar(u_ode)
        du = Trixi.wrap_array(du_ode, semi)
        fill!(du, zero(eltype(du)))
        Trixi.calc_volume_integral!(du, u, mesh,
                                    Trixi.have_nonconservative_terms(equations),
                                    equations, dg.volume_integral, dg, cache)
        @test maximum(indicator.cache.alpha) > 0
        for element in Trixi.eachelement(mesh, dg, cache)
            dS_volume_integral = -Trixi.entropy_change_reference_element(view(du, :,
                                                                              element),
                                                                         view(u, :,
                                                                              element),
                                                                         mesh,
                                                                         equations,
                                                                         dg, cache)
            dS_true = Trixi.surface_integral_reference_element(entropy_potential, u,
                                                               element, mesh, equations,
                                                               dg, cache)
            @test dS_volume_integral - dS_true <= 1.0e-12
        end
    end

    # For an entropy conservative volume flux, the default volume integral does not
    # produce entropy. Thus, the entropy correction is not active beyond round-off errors
    # and the result agrees with the one of pure flux differencing.
    volume_integral_fd = VolumeIntegralFluxDifferencing(flux_ranocha)
    indicator_ec = IndicatorEntropyCorrection(equations, basis)
    volume_integral_ec = VolumeIntegralAdaptive(indicator_ec, volume_integral_fd,
                                                VolumeIntegralPureLGLFiniteVolume(surface_flux))
    du_odes = map((volume_integral_ec, volume_integral_fd)) do volume_integral_
        dg = DGMulti(basis, surface_integral = SurfaceIntegralWeakForm(surface_flux),
                     volume_integral = volume_integral_)
        mesh = DGMultiMesh(dg, (4, 4); coordinates_min = (-2.0, -2.0),
                           coordinates_max = (2.0, 2.0), periodicity = true)
        semi = SemidiscretizationHyperbolic(mesh, equations,
                                            initial_condition_discontinuous, dg;
                                            boundary_conditions = boundary_condition_periodic)
        u_ode = compute_coefficients(0.0, semi)
        du_ode = similar(u_ode)
        Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, 0.0)
        return du_ode
    end
    # The comparison is elementwise; some entries vanish up to round-off errors.
    @test maximum(indicator_ec.cache.alpha) < 1.0e-10
    @test isapprox(du_odes[1], du_odes[2]; atol = 1.0e-10)

    # Unsupported stabilized volume integral
    indicator_unsupported = IndicatorEntropyCorrection(equations, basis)
    volume_integral_unsupported = VolumeIntegralAdaptive(indicator_unsupported,
                                                         VolumeIntegralWeakForm(),
                                                         VolumeIntegralFluxDifferencing(flux_ranocha))
    dg_unsupported = DGMulti(basis,
                             surface_integral = SurfaceIntegralWeakForm(surface_flux),
                             volume_integral = volume_integral_unsupported)
    mesh = DGMultiMesh(dg_unsupported, (2, 2); periodicity = true)
    @test_throws ArgumentError SemidiscretizationHyperbolic(mesh, equations,
                                                            initial_condition_constant,
                                                            dg_unsupported;
                                                            boundary_conditions = boundary_condition_periodic)
end

@testitem "DGMulti2D: elixir_euler_rayleigh_taylor_instability.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_rayleigh_taylor_instability.jl"),
                        cells_per_dimension=(8, 8), tspan=(0.0, 0.2),
                        l2=[
                            0.07097806924106471,
                            0.005168545523460976,
                            0.013820905434253445,
                            0.03243358478653133
                        ],
                        linf=[
                            0.4783395366569936,
                            0.022446258588973853,
                            0.04023354591166624,
                            0.08515791118082117
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_brown_minion_vortex.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_brown_minion_vortex.jl"),
                        cells_per_dimension=4, tspan=(0.0, 0.1),
                        l2=[
                            0.006680001611078062,
                            0.02151676347585447,
                            0.010696524235364626,
                            0.15052841129694647
                        ],
                        linf=[
                            0.01544756362800248,
                            0.09517304772476806,
                            0.021957154972646383,
                            0.33773439650806303
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_shockcapturing.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_shockcapturing.jl"),
                        cells_per_dimension=4, tspan=(0.0, 0.1),
                        l2=[
                            0.04459267863712344,
                            0.04466070180923881,
                            0.044660701809239055,
                            0.16853101962882136
                        ],
                        linf=[
                            0.18547384414190626,
                            0.20141544103810083,
                            0.20141544103810224,
                            0.6954971316946836
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_shockcapturing.jl (SBP)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_shockcapturing.jl"),
                        cells_per_dimension=4, tspan=(0.0, 0.1),
                        basis=DGMultiBasis(Quad(), 3, approximation_type = SBP()),
                        l2=[
                            0.03901629442791245,
                            0.03830525262399631,
                            0.03830525262399637,
                            0.14746814850975215
                        ],
                        linf=[
                            0.16680108480009226,
                            0.21077037377694813,
                            0.2107703737769464,
                            0.6400748796169138
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_shockcapturing_curved.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_shockcapturing_curved.jl"),
                        cells_per_dimension=4, tspan=(0.0, 0.1),
                        l2=[
                            0.055659339125865195,
                            0.042323245380073364,
                            0.042323245380073315,
                            0.20642426004746467
                        ],
                        linf=[
                            0.23633597150568753,
                            0.16929779869845438,
                            0.16929779869845438,
                            0.8587814448153765
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_weakform.jl (FD SBP)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    using Trixi: SummationByPartsOperators, derivative_operator
    global D = derivative_operator(SummationByPartsOperators.MattssonNordström2004(),
                                   derivative_order = 1,
                                   accuracy_order = 4,
                                   xmin = 0.0, xmax = 1.0,
                                   N = 12)
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        cells_per_dimension=(2, 2),
                        element_type=Quad(),
                        cfl=1.0,
                        approximation_type=D,
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.0008966318978421226,
                            0.0011418826379110242,
                            0.001141882637910878,
                            0.0030918374335671393
                        ] ./ 2.0,
                        linf=[
                            0.0015281525343109337,
                            0.00162430960401716,
                            0.0016243096040242655,
                            0.004447503691245913
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_weakform.jl (FD SBP, EC)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    using Trixi: SummationByPartsOperators, derivative_operator
    global D = derivative_operator(SummationByPartsOperators.MattssonNordström2004(),
                                   derivative_order = 1,
                                   accuracy_order = 4,
                                   xmin = 0.0, xmax = 1.0,
                                   N = 12)
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weakform.jl"),
                        cells_per_dimension=(2, 2),
                        element_type=Quad(),
                        cfl=1.0,
                        approximation_type=D,
                        volume_integral=VolumeIntegralFluxDifferencing(flux_ranocha),
                        surface_integral=SurfaceIntegralWeakForm(flux_ranocha),
                        # division by 2.0 corresponds to normalization by the square root of the size of the domain
                        l2=[
                            0.0014018725496871129,
                            0.0015887007320868913,
                            0.001588700732086329,
                            0.003870926821031202
                        ] ./ 2.0,
                        linf=[
                            0.0029541996523780867,
                            0.0034520465226108854,
                            0.003452046522624652,
                            0.007677153211004928
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_fdsbp_periodic.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_fdsbp_periodic.jl"),
                        l2=[
                            1.333332033888785e-6, 2.044834627786368e-6,
                            2.0448346278315884e-6, 5.282189803437435e-6
                        ],
                        linf=[
                            2.7000151703315822e-6, 3.988595025372632e-6,
                            3.9885950240403645e-6, 8.848583036513702e-6
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # Test Spectral Analysis Post Processing
    _, energy_spectrum = @inferred compute_kinetic_energy_spectrum(sol)
    @test energy_spectrum[1:6]≈[
        1.9993746355056,
        0.0006253399291566656,
        2.6902140946235064e-32,
        2.4561773100445993e-8,
        3.952257929835444e-12,
        9.766774928701462e-32
    ] rtol=1.0e-12
end

@testitem "DGMulti2D: elixir_euler_cgsbp_periodic.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_cgsbp_periodic.jl"),
                        l2=[
                            1.2713306233672395e-4, 1.5304132439425007e-4,
                            1.5304132439424308e-4, 3.192754742776865e-4
                        ],
                        linf=[
                            3.6081264672516156e-4, 3.4235010781946684e-4,
                            3.423501078176905e-4, 9.824814197632037e-4
                        ])
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_fdsbp_periodic.jl (arbitrary reference domain)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_fdsbp_periodic.jl"),
                        xmin=-200.0, xmax=100.0, #= parameters for reference interval =#
                        surface_flux=FluxHLL(min_max_speed_naive),
                        l2=[
                            1.333332034149886e-6,
                            2.0448346280892024e-6,
                            2.0448346279766305e-6,
                            5.282189803510037e-6
                        ],
                        linf=[
                            2.700015170553627e-6,
                            3.988595024262409e-6,
                            3.988595024928543e-6,
                            8.84858303740188e-6
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_fdsbp_periodic.jl (arbitrary reference and physical domains)" setup=[
    Setup,
    DGMulti2D
] tags=[:unstructured_dgmulti] begin
    using Trixi: periodic_derivative_operator
    global D = periodic_derivative_operator(derivative_order = 1,
                                            accuracy_order = 4,
                                            xmin = -200.0,
                                            xmax = 100.0,
                                            N = 100)
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_fdsbp_periodic.jl"),
                        approximation_type=D,
                        coordinates_min=(-3.0, -4.0), coordinates_max=(0.0, -1.0),
                        surface_flux=FluxHLL(min_max_speed_naive),
                        l2=[
                            0.07318831033918516,
                            0.10039910610067465,
                            0.1003991061006748,
                            0.2642450566234564
                        ],
                        linf=[
                            0.36081081739439735,
                            0.5244468027020845,
                            0.5244468027020814,
                            1.2210130256735705
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_euler_fdsbp_periodic.jl (CGSEM)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    using Trixi: SummationByPartsOperators
    D_local = SummationByPartsOperators.legendre_derivative_operator(xmin = 0.0,
                                                                     xmax = 1.0,
                                                                     N = 4)
    mesh_local = SummationByPartsOperators.UniformPeriodicMesh1D(xmin = -1.0,
                                                                 xmax = 1.0,
                                                                 Nx = 10)
    global D = SummationByPartsOperators.couple_continuously(D_local, mesh_local)
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_fdsbp_periodic.jl"),
                        approximation_type=D,
                        surface_flux=FluxHLL(min_max_speed_naive),
                        l2=[
                            1.5440402410017893e-5,
                            1.4913189903083485e-5,
                            1.4913189902797073e-5,
                            2.6104615985156992e-5
                        ],
                        linf=[
                            4.16334345412217e-5,
                            5.067812788173143e-5,
                            5.067812786885284e-5,
                            9.887976803746312e-5
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_mhd_weak_blast_wave_fdsbp.jl" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_weak_blast_wave_fdsbp.jl"),
                        l2=[
                            0.03495794264095348, 0.04240103345087587,
                            0.04205136667079541, 0.01925408663717691,
                            0.1732995800768458, 0.01856540837463353,
                            0.018586812245144548, 0.026284873768154294,
                            1.079548082252828e-15
                        ],
                        linf=[
                            0.23398293991397878, 0.28323148085023403,
                            0.2746017086187053, 0.15562956908433284,
                            1.1262822505392922, 0.09490223392801811,
                            0.09557389384038739, 0.17186851619246546,
                            3.391485632737473e-15
                        ])
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_mhd_weak_blast_wave.jl (Quad)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_weak_blast_wave.jl"),
                        cells_per_dimension=4,
                        l2=[0.039091535200788965, 0.049217312577367896,
                            0.04921731257736775, 0.026594341545075586,
                            0.18034138465336133, 0.019166557728741023,
                            0.019166557728741113, 0.027850656942459345,
                            0.0013660915231672739],
                        linf=[0.1648375077719213, 0.2447486471994749,
                            0.24474864719947226, 0.11973528137161284,
                            0.7462190389443926, 0.06255357856962829, 0.06255357856962629,
                            0.10598955213420524,
                            0.005479326561072239])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_mhd_weak_blast_wave.jl (Tri)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_weak_blast_wave.jl"),
                        cells_per_dimension=4, element_type=Tri(),
                        l2=[0.033741897756833054, 0.03970052829352274,
                            0.0397005282935231, 0.021429968279037207,
                            0.1508252509560477, 0.01569455532354766,
                            0.01569455532354838, 0.022367148396328973,
                            0.0009192660131835225],
                        linf=[0.1627394234671269, 0.22555285090820132,
                            0.22555285090820598, 0.09456523569849458,
                            0.6908653987588877, 0.05306785716547657,
                            0.05306785716548679, 0.08841434418016336,
                            0.004783782367906971])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "DGMulti2D: elixir_mhd_weak_blast_wave_SBP.jl (Quad)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    # These setups do not pass CI reliably, see
    # https://github.com/trixi-framework/Trixi.jl/pull/880 and
    # https://github.com/trixi-framework/Trixi.jl/issues/881
    @test_skip @test_trixi_include(joinpath(EXAMPLES_DIR,
                                            "elixir_mhd_weak_blast_wave_SBP.jl"),
                                   cells_per_dimension=4,
                                   # division by 2.0 corresponds to normalization by the square root of the size of the domain
                                   l2=[0.15825983698241494, 0.19897219694837923,
                                       0.19784182473275247, 0.10482833997417325,
                                       0.7310752391255246, 0.07374056714564853,
                                       0.07371172293240634, 0.10782032253431281,
                                       0.004921676235111545] ./ 2.0,
                                   linf=[0.1765644464978685, 0.2627803272865769,
                                       0.26358136695848144, 0.12347681727447984,
                                       0.7733289736898254, 0.06695360844467957,
                                       0.06650382120802623, 0.10885097000919097,
                                       0.007212567638078835])
end

@testitem "DGMulti2D: elixir_mhd_weak_blast_wave_SBP.jl (Tri)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    # These setups do not pass CI reliably, see
    # https://github.com/trixi-framework/Trixi.jl/pull/880 and
    # https://github.com/trixi-framework/Trixi.jl/issues/881
    @test_skip @test_trixi_include(joinpath(EXAMPLES_DIR,
                                            "elixir_mhd_weak_blast_wave_SBP.jl"),
                                   cells_per_dimension=4, element_type=Tri(),
                                   tspan=(0.0, 0.2),
                                   # division by 2.0 corresponds to normalization by the square root of the size of the domain
                                   l2=[0.13825044764021147, 0.15472815448314997,
                                       0.1549093274293255, 0.053103596213755405,
                                       0.7246162776815603, 0.07730777596615901,
                                       0.07733438386480523, 0.109893463921706,
                                       0.00617678167062838] ./ 2.0,
                                   linf=[0.22701306227317952, 0.2905255794821543,
                                       0.2912409425436937, 0.08051361477962096,
                                       1.0842974228656006, 0.07866000368926784,
                                       0.0786646354518149, 0.1614896380292925,
                                       0.010358210347485542])
end

@testitem "DGMulti2D: divergence of the magnetic field" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    # B = (3x, 5y) has the constant divergence 8. The Jacobian of the elements
    # differs from one so that a missing division by the Jacobian is detected.
    equations = IdealGlmMhdEquations2D(1.4)
    function initial_condition(x, t, equations)
        prim = SVector(1.0, 0.0, 0.0, 0.0, 1.0, 3 * x[1], 5 * x[2], 0.0, 0.0)
        return prim2cons(prim, equations)
    end
    for element_type in (Quad(), Tri())
        dg = DGMulti(polydeg = 3, element_type = element_type,
                     approximation_type = Polynomial(),
                     surface_integral = SurfaceIntegralWeakForm(flux_hll),
                     volume_integral = VolumeIntegralWeakForm())
        mesh = DGMultiMesh(dg, (4, 4), periodicity = true,
                           coordinates_min = (-1.5, -1.5), coordinates_max = (1.5, 1.5))
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, dg;
                                            boundary_conditions = boundary_condition_periodic)
        @test !isapprox(mesh.md.J[1, 1], 1)
        u_ode = compute_coefficients(0.0, semi)
        u = Trixi.wrap_array(u_ode, semi)
        @test Trixi.analyze(Val(:l2_divb), nothing, u, 0.0, semi) ≈ 8
        @test Trixi.analyze(Val(:linf_divb), nothing, u, 0.0, semi) ≈ 8
    end
end

@testitem "DGMulti2D: elixir_mhd_reflective_wall.jl (Quad)" setup=[Setup, DGMulti2D] tags=[:unstructured_dgmulti] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_reflective_wall.jl"),
                        cells_per_dimension=4,
                        l2=[
                            0.0036013573297894643,
                            0.0018398413617796326,
                            0.008374136877096457,
                            0.0,
                            0.027689802238139317,
                            0.001988197382204466,
                            0.0019795938055607457,
                            0.0,
                            0.0006742609092500588
                        ],
                        linf=[
                            0.016927353291238845,
                            0.009792648515242393,
                            0.04145109288733115,
                            0.0,
                            0.11584334763578852,
                            0.01134527433868121,
                            0.010729044272455468,
                            0.0,
                            0.011288437481174208
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end
