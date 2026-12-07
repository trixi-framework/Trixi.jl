@testsnippet TreeMesh3DMHD begin
    EXAMPLES_DIR = joinpath(examples_dir(), "tree_3d_dgsem")
end

@testitem "TreeMesh3D MHD: elixir_mhd_ec.jl" setup=[Setup, TreeMesh3DMHD] tags=[:tree_part5] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_ec.jl"),
                        l2=[
                            0.017590099293094203,
                            0.017695875823827714,
                            0.017695875823827686,
                            0.017698038279620777,
                            0.07495006099352074,
                            0.010391801950005755,
                            0.010391801950005759,
                            0.010393502246627087,
                            2.524766553484067e-16
                        ],
                        linf=[
                            0.28173002819718196,
                            0.3297583616136297,
                            0.32975836161363004,
                            0.356862935505337,
                            1.2893514981209626,
                            0.10950981489747313,
                            0.10950981489747136,
                            0.11517234329681891,
                            2.0816911067714202e-15
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh3D MHD: elixir_mhd_ec.jl with initial_condition=initial_condition_constant" setup=[
    Setup,
    TreeMesh3DMHD
] tags=[:tree_part5] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_ec.jl"),
                        l2=[
                            4.270231310667203e-16,
                            2.4381208042014784e-15,
                            5.345107673575357e-15,
                            3.00313882171883e-15,
                            1.7772703118758417e-14,
                            1.0340110783830874e-15,
                            1.1779095371939702e-15,
                            9.961878521814573e-16,
                            8.1201730630719145e-16
                        ],
                        linf=[
                            2.4424906541753444e-15,
                            2.881028748902281e-14,
                            2.4646951146678475e-14,
                            2.3092638912203256e-14,
                            2.3447910280083306e-13,
                            1.7763568394002505e-14,
                            1.0436096431476471e-14,
                            2.042810365310288e-14,
                            7.057203733035201e-15
                        ],
                        atol=1000 * eps(),
                        initial_condition=initial_condition_constant)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh3D MHD: elixir_mhd_alfven_wave.jl" setup=[Setup, TreeMesh3DMHD] tags=[:tree_part5] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_alfven_wave.jl"),
                        l2=[
                            0.0032217291057246157,
                            0.009511644936958913,
                            0.004217358459420256,
                            0.011591709179125335,
                            0.009456218722393708,
                            0.00916500047763897,
                            0.005069863732625444,
                            0.011503011541926135,
                            0.003988175543749985
                        ],
                        linf=[
                            0.01188593784273051,
                            0.03638015998373141,
                            0.01568200398945724,
                            0.04666974730787579,
                            0.031235294705421968,
                            0.03316343064943483,
                            0.011539436992528018,
                            0.04896687646520839,
                            0.018714054039927555
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh3D MHD: elixir_mhd_alfven_wave.jl with flux_derigs_etal" setup=[
    Setup,
    TreeMesh3DMHD
] tags=[:tree_part5] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_alfven_wave.jl"),
                        l2=[
                            0.003755235939722358,
                            0.009062519246840721,
                            0.004096299856228109,
                            0.011429935838448906,
                            0.006897420817511043,
                            0.00900886245212482,
                            0.004926537542780259,
                            0.01153285554590683,
                            0.0037842060148666886
                        ],
                        linf=[
                            0.012982853115883541,
                            0.0320228076558316,
                            0.011575276754611022,
                            0.04425778643430531,
                            0.02478109022285846,
                            0.03198699034954189,
                            0.009761077061886558,
                            0.04433669321441455,
                            0.01618905441148782
                        ],
                        volume_flux=(flux_derigs_etal, flux_nonconservative_powell))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh3D MHD: elixir_mhd_alfven_wave_mortar.jl" setup=[Setup, TreeMesh3DMHD] tags=[:tree_part5] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_alfven_wave_mortar.jl"),
                        l2=[
                            0.001825595431156803,
                            0.006704952637255114,
                            0.0032689948314189236,
                            0.008839117764253565,
                            0.007421340121668998,
                            0.007121882971535935,
                            0.003041955872652162,
                            0.008790658450244933,
                            0.0035358746414560173
                        ],
                        linf=[
                            0.012328446140822846,
                            0.0404672076353733,
                            0.021921896752253252,
                            0.04854167266538096,
                            0.035992117175998484,
                            0.03907674891996049,
                            0.020814341861545516,
                            0.05584437875861905,
                            0.02103994468781535
                        ],
                        tspan=(0.0, 0.25))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh3D MHD: elixir_mhd_alfven_wave.jl with Orszag-Tang setup + flux_hlle" setup=[
    Setup,
    TreeMesh3DMHD
] tags=[:tree_part5] begin
    using Trixi: prim2cons, flux_hlle, flux_nonconservative_powell, flux_central,
                 SVector
    # Note: This setup does not make much sense and is only used to exercise all components of the
    # flux_hlle implementation
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_alfven_wave.jl"),
                        l2=[
                            0.004391143689111404,
                            0.04144737547475548,
                            0.041501307637678286,
                            0.04150353006408862,
                            0.03693135855995625,
                            0.021125605214031118,
                            0.03295607553556973,
                            0.03296235755245784,
                            7.16035229384135e-6
                        ],
                        linf=[
                            0.017894703320895378,
                            0.08486850681397005,
                            0.0891044523165206,
                            0.08492024792056754,
                            0.10448301878352373,
                            0.05381260695579509,
                            0.0884774018719996,
                            0.07784546966765199,
                            7.71609149516089e-5
                        ],
                        initial_condition=function initial_condition_orszag_tang(x, t,
                                                                                 equations::IdealGlmMhdEquations3D)
                            # The classical Orszag-Tang vortex test case adapted to 3D. Setup is taken from
                            # Table 4 of the paper
                            # - M. Bohm, A. R. Winters, G. J. Gassner, D. Derigs, F. Hindenlang, & J. Saur (2020)
                            #   An entropy stable nodal discontinuous Galerkin method for the resistive MHD
                            #   equations. Part I: Theory and numerical verification
                            #   [arXiv: 1802.07341](https://arxiv.org/abs/1802.07341)
                            #   [DOI: 10.1016/j.jcp.2018.06.027](https://doi.org/10.1016/j.jcp.2018.06.027)
                            # Domain must be [0, 1]^3 , γ = 5/3
                            rho = 25.0 / (36.0 * pi)
                            v1 = -sin(2.0 * pi * x[3])
                            v2 = sin(2.0 * pi * x[1])
                            v3 = sin(2.0 * pi * x[2])
                            p = 5.0 / (12.0 * pi)
                            B1 = -sin(2.0 * pi * x[3]) / (4.0 * pi)
                            B2 = sin(4.0 * pi * x[1]) / (4.0 * pi)
                            B3 = sin(4.0 * pi * x[2]) / (4.0 * pi)
                            psi = 0.0
                            return prim2cons(SVector(rho, v1, v2, v3, p, B1, B2, B3,
                                                     psi), equations)
                        end,
                        surface_flux=(flux_hlle,
                                      flux_nonconservative_powell),
                        volume_flux=(flux_central, flux_nonconservative_powell),
                        coordinates_min=(0.0, 0.0, 0.0),
                        coordinates_max=(1.0, 1.0, 1.0),
                        initial_refinement_level=3,
                        cfl=1.1,
                        tspan=(0.0, 0.06))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh3D MHD: elixir_mhd_convergence.jl" setup=[Setup, TreeMesh3DMHD] tags=[:tree_part5] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_convergence.jl"),
                        l2=[
                            0.009193403522877426,
                            0.013723993903671483,
                            0.013723993903671291,
                            0.00748865999127907,
                            0.02205355095416697,
                            0.009989774083000539,
                            0.009989774083000584,
                            0.004353727273126007,
                            0.0013769046942994955
                        ],
                        linf=[
                            0.027349064091453767,
                            0.04489621477501449,
                            0.04489621477501515,
                            0.02699974461840463,
                            0.15656498361977533,
                            0.028682970290997645,
                            0.028682970290998533,
                            0.0124215159258882,
                            0.007286608218242374
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh3D MHD: elixir_mhd_ec_shockcapturing.jl" setup=[Setup, TreeMesh3DMHD] tags=[:tree_part5] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_ec_shockcapturing.jl"),
                        l2=[
                            0.0186712969755079,
                            0.01620736832264799,
                            0.01620736832264803,
                            0.016207474382769683,
                            0.07306422729650594,
                            0.007355137041002365,
                            0.0073551370410023425,
                            0.00735520932001833,
                            0.000506140942330923
                        ],
                        linf=[
                            0.28040713666979633,
                            0.27212885844703694,
                            0.2721288584470349,
                            0.2837380205051839,
                            0.7915852408267114,
                            0.08770240288089526,
                            0.08770240288089792,
                            0.08773409387876674,
                            0.050221095224119834
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs!, semi, sol, 1000)
end

@trixi_testset "elixir_mhd_diffusive_alfven_wave.jl" begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_diffusive_alfven_wave.jl"),
                        l2=[
                            0.009725490649056904,
                            0.0013112972306831665,
                            0.0006463808957294592,
                            0.0014706442797199322,
                            0.0004591088428369186,
                            0.001327365691990755,
                            0.0006383411500935288,
                            0.0014678657751955623,
                            0.00022640641122184633
                        ],
                        linf=[
                            0.014253830503336729,
                            0.002307922189811089,
                            0.0011474106218302242,
                            0.0026780692744902655,
                            0.0013331215219585246,
                            0.0024251308517167502,
                            0.0012040541344605638,
                            0.002703564812805887,
                            0.0007897217866712239
                        ])
    let
        t = sol.t[end]
        u_ode = sol.u[end]
        du_ode = similar(u_ode)
        @test (@allocated Trixi.rhs!(du_ode, u_ode, semi, t)) < 1000
    end
end

@trixi_testset "TreeMesh3D: elixir_mhd_diffusive_convergence.jl" begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_diffusive_convergence.jl"),
                        initial_refinement_level=2, tspan=(0.0, 0.1),
                        l2=[
                            0.0004099054450507347,
                            0.0005097935577580122,
                            0.00026428489303849823,
                            0.0006104229663348432,
                            0.0006936699278307907,
                            0.0005891834422587535,
                            0.00016324894657679612,
                            0.00061380768217785,
                            0.0002313854455020063
                        ],
                        linf=[
                            0.0009032648006239707,
                            0.002453353201023462,
                            0.0014715003858754164,
                            0.0027990878897229225,
                            0.0026739613330022394,
                            0.002741920257871122,
                            0.00045750716194969954,
                            0.0027537765715366464,
                            0.0008321478659842286
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs!, semi, sol, 1000)
    @test_allocations(Trixi.rhs_parabolic!, semi, sol, 1000)
    # Check specialised methods on ViscoResistiveMhd3D for coverage
    equations_parabolic = semi.equations_parabolic
    @test Trixi.gradient_variable_transformation(equations_parabolic) ===
          Trixi.cons2prim_temperature
    u_node = initial_condition(SVector(0.0, 0.0, 0.0), 0.0, semi.equations)
    @test Trixi.max_diffusivity(u_node, equations_parabolic) isa Real
    @test Trixi.energy_magnetic_mhd(u_node, equations_parabolic) isa Real
end
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end
