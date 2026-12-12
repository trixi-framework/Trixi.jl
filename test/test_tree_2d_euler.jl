@testsnippet TreeMesh2DEuler begin
    EXAMPLES_DIR = joinpath(examples_dir(), "tree_2d_dgsem")
end

@testitem "TreeMesh2D Euler: elixir_euler_source_terms.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_source_terms.jl"),
                        l2=[
                            9.321181253186009e-7,
                            1.4181210743438511e-6,
                            1.4181210743487851e-6,
                            4.824553091276693e-6
                        ],
                        linf=[
                            9.577246529612893e-6,
                            1.1707525976012434e-5,
                            1.1707525976456523e-5,
                            4.8869615580926506e-5
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_convergence_pure_fv.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_convergence_pure_fv.jl"),
                        l2=[
                            0.026440292358506527,
                            0.013245905852168414,
                            0.013245905852168479,
                            0.03912520302609374
                        ],
                        linf=[
                            0.042130817806361964,
                            0.022685499230187034,
                            0.022685499230187922,
                            0.06999771202145322
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_convergence_pure_fv.jl (O2, constant reconstruction)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_convergence_pure_fv.jl"),
                        volume_integral=VolumeIntegralPureLGLFiniteVolumeO2(LobattoLegendreBasis(3),
                                                                            volume_flux_fv = flux_hllc,
                                                                            reconstruction_mode = reconstruction_constant,
                                                                            slope_limiter = central_slope),
                        l2=[
                            0.026440292358506527,
                            0.013245905852168414,
                            0.013245905852168479,
                            0.03912520302609374
                        ],
                        linf=[
                            0.042130817806361964,
                            0.022685499230187034,
                            0.022685499230187922,
                            0.06999771202145322
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_convergence_pure_fvO2.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_convergence_pure_fvO2.jl"),
                        l2=[
                            0.0025035946669334152,
                            0.0016446683868937965,
                            0.001644668386893891,
                            0.005333979740615437
                        ],
                        linf=[
                            0.0057968192449908695,
                            0.004564113130849812,
                            0.00456411313084959,
                            0.01494308497387209
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_convergence_mortar_sc_subcell.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_convergence_mortar_sc_subcell.jl"),
                        l2=[
                            2.410500253406329e-6,
                            2.1540176628043107e-6,
                            2.127754098869624e-6,
                            6.113495769130457e-6
                        ],
                        linf=[
                            1.7009808555901174e-5,
                            1.6919879904930823e-5,
                            1.6530653472068835e-5,
                            5.124340147499851e-5
                        ])
    # Check the maximum deviations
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

@testitem "TreeMesh2D Euler: elixir_euler_convergence_gauss_legendre.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_convergence_gauss_legendre.jl"),
                        l2=[
                            0.0001657393364512246,
                            0.00018603701552875171,
                            0.00018603701552861147,
                            0.0006686395458793184
                        ],
                        linf=[
                            0.00044692901513743166,
                            0.0005793901371469179,
                            0.000579390137147362,
                            0.002266770997066736
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_density_wave.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_density_wave.jl"),
                        l2=[
                            0.0010600778457964775,
                            0.00010600778457634275,
                            0.00021201556915872665,
                            2.650194614399671e-5
                        ],
                        linf=[
                            0.006614198043413566,
                            0.0006614198043973507,
                            0.001322839608837334,
                            0.000165354951256802
                        ],
                        tspan=(0.0, 0.5))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_density_wave_nonconforming_idp_mortars.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_density_wave_nonconforming_idp_mortars.jl"),
                        initial_refinement_level=2,
                        l2=[
                            0.07366562498835517,
                            0.007366562498835886,
                            0.014733124997670736,
                            0.0018416406247079508
                        ],
                        linf=[
                            0.35657141001809567,
                            0.03565714100181758,
                            0.07131428200361611,
                            0.008914285250405385
                        ],
                        tspan=(0.0, 0.5))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "TreeMesh2D Euler: elixir_euler_density_wave_isentropic_flow_nonconforming_idp_mortars.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_density_wave_isentropic_flow_nonconforming_idp_mortars.jl"),
                        l2=[
                            0.0005102851255339503,
                            0.0005293363170537408,
                            0.0005271529980309422,
                            0.0007053733067861851
                        ],
                        linf=[
                            0.012866665863527443,
                            0.006861703475046867,
                            0.006804074599384868,
                            0.010804146434708062
                        ])
    # Ensure that the IDP mortars are actually exercised by this setup
    @test Trixi.nmortars(semi.cache.mortars) > 0

    # Check the maximum deviations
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
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "TreeMesh2D Euler: elixir_euler_density_wave.jl with entropy correction" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_density_wave.jl"),
                        solver=DGSEM(LobattoLegendreBasis(3),
                                     flux_lax_friedrichs,
                                     VolumeIntegralAdaptive(IndicatorEntropyCorrection(equations,
                                                                                       LobattoLegendreBasis(3);
                                                                                       scaling = 2),
                                                            VolumeIntegralWeakForm(),
                                                            VolumeIntegralPureLGLFiniteVolume(flux_lax_friedrichs))),
                        tspan=(0.0, 0.1),
                        l2=[
                            0.029511330869009502,
                            0.0029511330869010097,
                            0.0059022661738019925,
                            0.0007377832717238577
                        ],
                        linf=[
                            0.07260068733104652,
                            0.007260068733104114,
                            0.01452013746620906,
                            0.0018150171832971296
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_nonideal_density_wave.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_nonideal_density_wave.jl"),
                        tspan=(0.0, 0.5),
                        l2=[
                            0.005128264024223658,
                            0.0005102755455974174,
                            0.0010227429683760888,
                            0.2647398010816978
                        ],
                        linf=[
                            0.022550400235924695,
                            0.00214674544358473,
                            0.004371621105621781,
                            1.0212525633021983
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_nonideal_density_wave.jl (FluxHLL))" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_nonideal_density_wave.jl"),
                        tspan=(0.0, 0.5), surface_flux=flux_hll,
                        l2=[
                            0.005120682930479358,
                            0.0005107154473420592,
                            0.0010214220340067936,
                            0.2642543660997129
                        ],
                        linf=[
                            0.022535393384123026,
                            0.0021501709863882,
                            0.004367450646593718,
                            1.020387671247505
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_nonideal_density_wave.jl (with entropy correction)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_nonideal_density_wave.jl"),
                        solver=DGSEM(basis, flux_lax_friedrichs,
                                     VolumeIntegralAdaptive(IndicatorEntropyCorrection(equations,
                                                                                       basis),
                                                            VolumeIntegralWeakForm(),
                                                            VolumeIntegralPureLGLFiniteVolume(flux_lax_friedrichs))),
                        tspan=(0.0, 0.5),
                        l2=[
                            0.017952014817452303,
                            0.003600447385007734,
                            0.0036373597485249765,
                            0.9083836546745024
                        ],
                        linf=[
                            0.08048478879884935,
                            0.020807943563967146,
                            0.019544525627337717,
                            4.043549641568546
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_source_terms_nonperiodic.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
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
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_source_terms_nonperiodic.jl (Gauss-Legendre)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonperiodic.jl"),
                        solver=DGSEM(polydeg = 3, basis_type = GaussLegendreBasis,
                                     surface_flux = flux_lax_friedrichs),
                        cfl=0.8,
                        l2=[
                            8.565448573947783e-7,
                            9.279921990156959e-7,
                            9.279921990210634e-7,
                            2.6853435359565158e-6
                        ],
                        linf=[
                            3.699190303185773e-6,
                            4.467127135754367e-6,
                            4.4671271295371184e-6,
                            1.5194716922017903e-5
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_ec.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_ec.jl"),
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
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_ec.jl with flux_kennedy_gruber" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_ec.jl"),
                        l2=[
                            0.03481471610306124,
                            0.027694280613944234,
                            0.027697905866996532,
                            0.12932052501462554
                        ],
                        linf=[
                            0.31052098400669004,
                            0.3481295959664616,
                            0.34807152194137336,
                            1.1044947556170719
                        ],
                        maxiters=10,
                        surface_flux=flux_kennedy_gruber,
                        volume_flux=flux_kennedy_gruber)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_ec.jl with flux_chandrashekar" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_ec.jl"),
                        l2=[
                            0.03481122603050542,
                            0.027662840593087695,
                            0.027665658732350273,
                            0.12927455860656786
                        ],
                        linf=[
                            0.3110089578739834,
                            0.34888111987218107,
                            0.3488278669826813,
                            1.1056349046774305
                        ],
                        maxiters=10,
                        surface_flux=flux_chandrashekar,
                        volume_flux=flux_chandrashekar)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_shockcapturing.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_shockcapturing.jl"),
                        l2=[
                            0.05380629130119074,
                            0.04696798008325309,
                            0.04697067787841479,
                            0.19687382235494968
                        ],
                        linf=[
                            0.18527440131928286,
                            0.2404798030563736,
                            0.23269573860381076,
                            0.6874012187446894
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_shockcapturing_subcell.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_shockcapturing_subcell.jl"),
                        l2=[
                            0.08508152653623638,
                            0.04510301725066843,
                            0.04510304668512745,
                            0.6930705064715306
                        ],
                        linf=[
                            0.31136518019691406,
                            0.5617651935473419,
                            0.5621200790240503,
                            2.8866869108596056
                        ])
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

@testitem "TreeMesh2D Euler: elixir_euler_shockcapturing_subcell.jl (fixed time step)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    # Testing local SSP method without stepsize callback
    # Additionally, tests combination with SaveSolutionCallback using time interval
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_shockcapturing_subcell.jl"),
                        dt=2.0e-3,
                        tspan=(0.0, 0.25),
                        save_solution=SaveSolutionCallback(dt = 0.1 + 1.0e-8),
                        callbacks=CallbackSet(summary_callback, save_solution,
                                              analysis_callback, alive_callback),
                        l2=[
                            0.05624855363458103,
                            0.06931288786158463,
                            0.06931283188960778,
                            0.6200535829842072
                        ],
                        linf=[
                            0.29029967648805566,
                            0.6494728865862608,
                            0.6494729363533714,
                            3.0949621505674787
                        ])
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

@testitem "TreeMesh2D Euler: elixir_euler_blast_wave.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_blast_wave.jl"),
                        l2=[
                            0.14170569763947993,
                            0.11647068900798814,
                            0.11647072556898294,
                            0.3391989213659599
                        ],
                        linf=[
                            1.6544204510794196,
                            1.35194638484646,
                            1.3519463848472744,
                            1.831228461662809
                        ],
                        maxiters=30)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_blast_wave.jl with DissipationMatrixWintersEtal" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_blast_wave.jl"),
                        surface_flux=FluxPlusDissipation(flux_ranocha,
                                                         DissipationMatrixWintersEtal()),
                        cfl=0.5, tspan=(0.0, 0.01),
                        l2=[
                            0.0240344741630761,
                            0.026530873906038414,
                            0.026530644332116007,
                            0.08614440613707544
                        ],
                        linf=[
                            1.9656605818508415,
                            1.217300641837901,
                            1.217300641837901,
                            2.9173277369453516
                        ])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_blast_wave_pure_fv.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_blast_wave_pure_fv.jl"),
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
                        tspan=(0.0, 0.5))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_blast_wave_amr.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_blast_wave_amr.jl"),
                        l2=[
                            0.6835576416907511,
                            0.2839963955262972,
                            0.28399565983676,
                            0.7229447806293277
                        ],
                        linf=[
                            3.0969614882801393,
                            1.7967947300740248,
                            1.7967508302506658,
                            3.040149575567518
                        ],
                        tspan=(0.0, 1.0))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_blast_wave_nonconforming_sc_subcell.jl (positivity limiting)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_blast_wave_nonconforming_sc_subcell.jl"),
                        l2=[
                            0.7525728630279108,
                            0.3157589499425262,
                            0.3158059134740728,
                            0.7336982106098704
                        ],
                        linf=[
                            5.3535148772286085,
                            2.817758379567467,
                            2.8435959296416775,
                            3.0569205125579995
                        ],
                        tspan=(0.0, 1.0))
    # Check the maximum deviations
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

@testitem "TreeMesh2D Euler: elixir_euler_blast_wave_nonconforming_sc_subcell.jl (local limiting)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    rm(joinpath("out", "mortar_limiting_factor.txt"), force = true)
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_blast_wave_nonconforming_sc_subcell.jl"),
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_math,
                                                             max)],
                        l2=[
                            0.3687290117414907,
                            0.19858602883528043,
                            0.19869212029386274,
                            0.6215063184488865
                        ],
                        linf=[
                            2.0071181077528326,
                            1.6321960640148436,
                            1.616696259994378,
                            2.4620517285640036
                        ],
                        tspan=(0.0, 0.5))
    # Check the maximum deviations
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-12

    # Check the output of the `LimitingAnalysisCallback` at the mortars
    lines = readlines(joinpath("out", "mortar_limiting_factor.txt"))
    @test lines[1] == "# iter, simu_time, limiting_factor_max, limiting_factor_avg"
    @test startswith(lines[end], "101")

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "TreeMesh2D Euler: elixir_euler_blast_wave_nonconforming_sc_subcell.jl (local limiting with bar states)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_blast_wave_nonconforming_sc_subcell.jl"),
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_math,
                                                             max)],
                        bar_states=true,
                        cfl=0.9,
                        l2=[
                            0.42532868656997785,
                            0.2312353700744381,
                            0.22993110899215208,
                            0.6357593280168768
                        ],
                        linf=[
                            4.369938708383008,
                            3.0549837922734238,
                            2.743165903121198,
                            2.4783696960148154
                        ],
                        tspan=(0.0, 0.5))
    # Check the maximum deviations
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 2.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "TreeMesh2D Euler: elixir_euler_blast_wave_nonconforming_sc_subcell.jl (conservation)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_blast_wave_nonconforming_sc_subcell.jl"),
                        pure_low_order=true,
                        tspan=(0.0, 1.0))
    state_integrals = Trixi.integrate(sol.u[2], semi)
    initial_state_integrals = analysis_callback.affect!.initial_state_integrals

    @test isapprox(state_integrals[1], initial_state_integrals[1], atol = 1e-13)
    @test isapprox(state_integrals[2], initial_state_integrals[2], atol = 1e-13)
    @test isapprox(state_integrals[3], initial_state_integrals[3], atol = 1e-13)
    @test isapprox(state_integrals[4], initial_state_integrals[4], atol = 1e-13)
end

@testitem "TreeMesh2D Euler: elixir_euler_blast_wave_sc_subcell_nonperiodic.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_blast_wave_sc_subcell_nonperiodic.jl"),
                        l2=[
                            0.3334688339393479,
                            0.18358420000230455,
                            0.18358077423460734,
                            0.6144080470228603
                        ],
                        linf=[
                            1.3774520441968776,
                            1.2330010297389864,
                            1.2328020879025074,
                            2.425639185480195
                        ],
                        tspan=(0.0, 0.5),
                        initial_refinement_level=4)
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 5.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "TreeMesh2D Euler: elixir_euler_sedov_blast_wave.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov_blast_wave.jl"),
                        l2=[
                            0.4866953770742574,
                            0.1673477470091984,
                            0.16734774700934,
                            0.6184367248923149
                        ],
                        linf=[
                            2.6724832723962053,
                            1.2916089288910635,
                            1.2916089289001427,
                            6.474699399394252
                        ],
                        tspan=(0.0, 1.0))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_sedov_limiter_liu_zhang.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_sedov_limiter_liu_zhang.jl"),
                        l2=[
                            0.90804578279466,
                            0.21785647903550392,
                            0.21785665052959136,
                            0.28670869115421455
                        ],
                        linf=[
                            5.37828857574071,
                            2.044547247030974,
                            2.0445488517007133,
                            1.1947919489346195
                        ],
                        atol=5e-2, # limiters are not smooth, so we need bigger tolerances
                        rtol=1e-2)
    @test length(global_limiter!.history_davis_yin_iterations) == 1
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_sedov_blast_wave_sc_subcell.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    rm(joinpath("out", "deviations.txt"), force = true)
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_sedov_blast_wave_sc_subcell.jl"),
                        l2=[
                            0.43455255733346104,
                            0.1508133705441761,
                            0.1508133705525047,
                            0.6168106200970951
                        ],
                        linf=[
                            1.6672577599152474,
                            0.8723058806518599,
                            0.8723058805420523,
                            6.458118186298874
                        ],
                        tspan=(0.0, 1.0),
                        initial_refinement_level=4,
                        save_errors=true)
    lines = readlines(joinpath("out", "deviations.txt"))
    @test lines[1] ==
          "# iter, simu_time, rho_min, rho_max, entropy_guermond_etal_min, pressure_min"
    @test startswith(lines[end], "145")

    # Check the maximum deviations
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
end

@testitem "TreeMesh2D Euler: elixir_euler_sedov_blast_wave_sc_subcell_FVO2.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_sedov_blast_wave_sc_subcell_FVO2.jl"),
                        l2=[
                            0.448997888333951,
                            0.15665898910060827,
                            0.15665898910258064,
                            0.6188240073112485
                        ],
                        linf=[
                            1.8511661985512697,
                            0.970510541806901,
                            0.970510541534861,
                            6.471336186789349
                        ],
                        tspan=(0.0, 1.0),
                        initial_refinement_level=4)
    # Check the maximum deviations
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
end

@testitem "TreeMesh2D Euler: elixir_euler_sedov_blast_wave_amr_sc_subcell.jl (local limiting)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_sedov_blast_wave_amr_sc_subcell.jl"),
                        l2=[
                            0.32894700847542746,
                            0.1587386765493472,
                            0.15873897409598622,
                            0.6130957783056139
                        ],
                        linf=[
                            2.089834601307226,
                            1.559925466701497,
                            1.5599698902554338,
                            6.2485503215225595
                        ],
                        tspan=(0.0, 0.5),
                        initial_refinement_level=5,
                        max_level=5)
    # Check the maximum deviations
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
end

@testitem "TreeMesh2D Euler: elixir_euler_sedov_blast_wave_amr_sc_subcell.jl (local limiting with bar states)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_sedov_blast_wave_amr_sc_subcell.jl"),
                        l2=[
                            0.3709328388136685,
                            0.18003639442441055,
                            0.18003639442542038,
                            0.6270431197635442
                        ],
                        linf=[
                            3.478730556434419,
                            2.584713814709875,
                            2.5847138147543833,
                            6.242876622549063
                        ],
                        tspan=(0.0, 0.5),
                        initial_refinement_level=5,
                        max_level=5,
                        bar_states=true,
                        cfl=0.9)
    # Check the maximum deviations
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

@testitem "TreeMesh2D Euler: elixir_euler_sedov_adaptive_sc_subcell.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    rm(joinpath("out", "deviations.txt"), force = true)
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_sedov_adaptive_sc_subcell.jl"),
                        l2=[
                            0.45019283865816484,
                            0.15290736461590215,
                            0.1529073646177013,
                            0.6170027937990427
                        ],
                        linf=[
                            1.7367187664418746,
                            0.923157764016871,
                            0.9343143389321296,
                            6.461892445995487
                        ],
                        # Large absolute tolerance due to nondeterministic behavior in CI runs
                        # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/3060.
                        atol=2e-2,
                        tspan=(0.0, 1.0),
                        initial_refinement_level=4,
                        save_errors=true)
    lines = readlines(joinpath("out", "deviations.txt"))
    @test lines[1] ==
          "# iter, simu_time, rho_min, rho_max, entropy_guermond_etal_min, pressure_min"
    @test startswith(lines[end], "138")

    limiter = semi.solver.volume_integral.volume_integral_stabilized.limiter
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

@testitem "TreeMesh2D Euler: elixir_euler_sedov_blast_wave.jl (HLLE)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov_blast_wave.jl"),
                        l2=[
                            0.352405949321075,
                            0.17207721487429464,
                            0.17207721487433883,
                            0.6263024434020885
                        ],
                        linf=[
                            2.760997358628186,
                            1.8279186132509326,
                            1.8279186132502805,
                            6.251573757093399
                        ],
                        tspan=(0.0, 0.5),
                        callbacks=CallbackSet(summary_callback,
                                              analysis_callback, alive_callback,
                                              stepsize_callback),
                        surface_flux=flux_hlle),
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_medium_blast_wave_amr.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_medium_blast_wave_amr.jl"),
                        l2=[
                            0.07516809124651969,
                            0.06704693534133646,
                            0.06704688657885655,
                            0.7141874829243302
                        ],
                        linf=[
                            0.26235706632716616,
                            0.4461055713613948,
                            0.44610560001534244,
                            3.098711401193811
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_medium_blast_wave_amr.jl (nested entropy correction)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    # The entropy correction is the `volume_integral_default` of the shock-capturing
    # volume integral. Its blending factors must be sized when the cache is created
    # and after mesh adaptation.
    equations = CompressibleEulerEquations2D(1.4)
    basis = LobattoLegendreBasis(3)
    indicator_sc = IndicatorHennemannGassner(equations, basis,
                                             alpha_max = 0.5,
                                             alpha_min = 0.001,
                                             alpha_smooth = true,
                                             variable = density_pressure)
    indicator_entropy_correction = IndicatorEntropyCorrection(equations, basis)
    volume_integral_entropy_correction = VolumeIntegralAdaptive(indicator = indicator_entropy_correction,
                                                                volume_integral_default = VolumeIntegralWeakForm(),
                                                                volume_integral_stabilized = VolumeIntegralPureLGLFiniteVolume(flux_hllc))
    volume_integral_nested = VolumeIntegralShockCapturingHGType(indicator_sc;
                                                                volume_integral_default = volume_integral_entropy_correction,
                                                                volume_integral_blend_high_order = VolumeIntegralFluxDifferencing(flux_ranocha),
                                                                volume_integral_blend_low_order = VolumeIntegralPureLGLFiniteVolume(flux_hllc))
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_medium_blast_wave_amr.jl"),
                        volume_integral=volume_integral_nested,
                        tspan=(0.0, 0.2),
                        l2=[
                            0.044712512777456546,
                            0.05805030712450851,
                            0.05805011951137793,
                            0.5461690538440006
                        ],
                        linf=[
                            0.1856805468147237,
                            0.291577982874988,
                            0.29157733919297824,
                            2.3821478141058816
                        ])
    @test length(indicator_entropy_correction.cache.alpha) ==
          nelements(semi.solver, semi.cache)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_positivity.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_positivity.jl"),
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
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_blob_mortar.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_blob_mortar.jl"),
                        l2=[
                            0.22271619518391986,
                            0.6284824759323494,
                            0.24864213447943648,
                            2.9591811489995474
                        ],
                        linf=[
                            9.15245400430106,
                            24.96562810334389,
                            10.388109127032374,
                            101.20581544156934
                        ],
                        tspan=(0.0, 0.5))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_blob_amr.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_blob_amr.jl"),
                        l2=[
                            0.2086261501910662,
                            1.2118352377894666,
                            0.10255333189606497,
                            5.296238138639236
                        ],
                        linf=[
                            14.829071984498198,
                            74.12967742435727,
                            6.863554388300223,
                            303.58813147491134
                        ],
                        tspan=(0.0, 0.12))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_density_wave_adaptive_vol_int.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_density_wave_adaptive_vol_int.jl"),
                        l2=[
                            0.034677655030611376,
                            0.00346776550306035,
                            0.0069355310061214445,
                            0.0008669413757631413
                        ],
                        linf=[
                            0.13358170277079373,
                            0.013358170277035189,
                            0.026716340554125667,
                            0.0033395425693640846
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)

    # Test/cover `show`
    @test_nowarn show(stdout, indicator)
    @test_nowarn show(IOContext(IOBuffer(), :compact => true), MIME"text/plain"(),
                      indicator)
    @test_nowarn show(IOContext(IOBuffer(), :compact => false), MIME"text/plain"(),
                      indicator)

    @test_nowarn show(IOContext(IOBuffer(), :compact => true), MIME"text/plain"(),
                      volume_integral)
    @test_nowarn show(IOContext(IOBuffer(), :compact => false), MIME"text/plain"(),
                      volume_integral)
end

@testitem "TreeMesh2D Euler: elixir_euler_kelvin_helmholtz_instability_fjordholm_etal.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability_fjordholm_etal.jl"),
                        l2=[
                            0.1057230211245312,
                            0.10621112311257341,
                            0.07260957505339989,
                            0.11178239111065721
                        ],
                        linf=[
                            2.998719417992662,
                            2.1400285015556166,
                            1.1569648700415078,
                            1.8922492268110913
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_kelvin_helmholtz_instability.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability.jl"),
                        l2=[
                            0.055691508271624536,
                            0.032986009333751655,
                            0.05224390923711999,
                            0.08009536362771563
                        ],
                        linf=[
                            0.24043622527087494,
                            0.1660878796929941,
                            0.12355946691711608,
                            0.2694290787257758
                        ],
                        tspan=(0.0, 0.2))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_kelvin_helmholtz_instability.jl (with entropy correction)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability.jl"),
                        # adding `scaling = 2` increases the amount of subcell FV blended in by
                        # a factor of 2. If this is not added, the KHI simulation crashes with a
                        # positivity violation at some time t < 3.
                        solver=DGSEM(basis, flux_lax_friedrichs,
                                     VolumeIntegralAdaptive(IndicatorEntropyCorrection(equations,
                                                                                       basis;
                                                                                       scaling = 2),
                                                            VolumeIntegralWeakForm(),
                                                            VolumeIntegralPureLGLFiniteVolumeO2(basis,
                                                                                                volume_flux_fv = flux_lax_friedrichs))),
                        l2=[
                            0.5511948462411194,
                            0.20453805360357122,
                            0.22336234116471693,
                            0.17123395645103476
                        ],
                        linf=[
                            1.9695032535249968,
                            0.8157528342084577,
                            0.6872258423454486,
                            0.628912187598794
                        ])
end

@testitem "TreeMesh2D Euler: elixir_euler_kelvin_helmholtz_instability_amr.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability_amr.jl"),
                        l2=[
                            0.05569452733654995,
                            0.033107109983417926,
                            0.05223609622852158,
                            0.08007777597488817
                        ],
                        linf=[
                            0.2535807803900303,
                            0.17397028249895308,
                            0.12321616095649354,
                            0.269046666668995
                        ],
                        tspan=(0.0, 0.2))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_kelvin_helmholtz_instability_amr_sc_subcell.jl (positivity limiting)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    rm(joinpath("out", "deviations.txt"), force = true)
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability_amr_sc_subcell.jl"),
                        cfl=0.5,
                        l2=[
                            0.05570146941664593,
                            0.03298637971789495,
                            0.05223983591970746,
                            0.08010996289468988
                        ],
                        linf=[
                            0.24090243222110863,
                            0.16602758414679125,
                            0.1228832039209845,
                            0.2695272249736771
                        ],
                        tspan=(0.0, 0.2),
                        save_errors=true)
    lines = readlines(joinpath("out", "deviations.txt"))
    @test lines[1] == "# iter, simu_time, rho_min, pressure_min"
    # Run takes 99 time steps
    @test startswith(lines[end], "99")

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
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "TreeMesh2D Euler: elixir_euler_kelvin_helmholtz_instability_amr_sc_subcell.jl (local limiting)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    rm(joinpath("out", "deviations.txt"), force = true)
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability_amr_sc_subcell.jl"),
                        local_twosided_variables_cons=["rho"],
                        cfl=0.5,
                        l2=[
                            0.055697386936010465,
                            0.03287897582919145,
                            0.050680310327421714,
                            0.0790169894362873
                        ],
                        linf=[
                            0.24055818959142483,
                            0.16576373856139753,
                            0.13169588740443294,
                            0.27021561462828814
                        ],
                        tspan=(0.0, 0.2),
                        save_errors=true)
    lines = readlines(joinpath("out", "deviations.txt"))
    @test lines[1] == "# iter, simu_time, rho_min, rho_max, pressure_min"
    # Run takes 99 time steps
    @test startswith(lines[end], "99")

    # Check the maximum deviations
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
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)

    # test long printing format
    @test_nowarn display(solver.mortar)
end

@testitem "TreeMesh2D Euler: elixir_euler_kelvin_helmholtz_instability_amr_sc_subcell.jl (local limiting with bar states)" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability_amr_sc_subcell.jl"),
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        bar_states=true,
                        cfl=0.9,
                        l2=[
                            0.05786790289361693,
                            0.03577981968641942,
                            0.050465559352803356,
                            0.07955568695055258
                        ],
                        linf=[
                            0.29044271811204503,
                            0.22066243111437606,
                            0.12811406207759338,
                            0.27540517056951463
                        ],
                        tspan=(0.0, 0.2))
    # Check the maximum deviations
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
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "TreeMesh2D Euler: elixir_euler_kelvin_helmholtz_instability_adaptive_vol_int.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_kelvin_helmholtz_instability_adaptive_vol_int.jl"),
                        tspan=(0.0, 0.1),
                        l2=[
                            0.026078588204610408,
                            0.020356972101548874,
                            0.02851024015440993,
                            0.02951575049839344
                        ],
                        linf=[
                            0.120658689916814,
                            0.10672357779516586,
                            0.06256826531635475,
                            0.1199900961506577
                        ],
                        # The results depend slightly on the CPU of the CI system
                        # (roundoff differences of the inlined `flux_hllc`), which
                        # are amplified by the entropy-change indicator switching.
                        rtol=1.0e-7)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_colliding_flow.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_colliding_flow.jl"),
                        l2=[
                            0.007237139090503349,
                            0.044887582765386916,
                            1.0453570959003603e-6,
                            0.6627307840935432
                        ],
                        linf=[
                            0.19437260992446315,
                            0.5554343646648533,
                            5.943891455255412e-5,
                            15.188919846360125
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_colliding_flow_amr.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_colliding_flow_amr.jl"),
                        l2=[
                            0.006768801432802192,
                            0.032184992228603666,
                            6.923887797276484e-7,
                            0.6784222932398366
                        ],
                        linf=[
                            0.2508663007713608,
                            0.4097017076529792,
                            0.0003528986458217968,
                            22.435474993016918
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_colliding_flow_amr_entropy_bounded.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_colliding_flow_amr_entropy_bounded.jl"),
                        l2=[
                            0.04120588220419942,
                            0.09868046588789257,
                            7.446553779796626e-7,
                            5.5746513268066105
                        ],
                        linf=[
                            0.3478655090378702,
                            0.864011305195807,
                            5.419432288048388e-5,
                            47.284459667934684
                        ],
                        tspan=(0.0, 1.0),
                        dt=2.5e-2, adaptive=false)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_colliding_flow_amr_sc_subcell.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_colliding_flow_amr_sc_subcell.jl"),
                        l2=[
                            1.3886723902498725e-5,
                            0.010103977242433544,
                            5.801706421052064e-11,
                            0.04851422767431067
                        ],
                        linf=[
                            0.00012650982283887377,
                            0.05599538200671089,
                            1.4904361638233683e-9,
                            0.2526032507969762
                        ],
                        tspan=(0.0, 0.0005))
    # Check the maximum deviations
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

@testitem "TreeMesh2D Euler: elixir_euler_astro_jet_amr.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_astro_jet_amr.jl"),
                        l2=[
                            0.011338365293662804,
                            10.09743543555765,
                            0.00392429463200361,
                            4031.7811487690506
                        ],
                        linf=[
                            3.3178633141984193,
                            2993.6445033486402,
                            8.031723414357423,
                            1.1918867260293828e6
                        ],
                        tspan=(0.0, 1.0e-7))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_astro_jet_amr_scO2.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_astro_jet_amr_scO2.jl"),
                        l2=[
                            0.011443079784345214,
                            10.241451663574527,
                            0.003617158399146703,
                            4089.5052326255754
                        ],
                        linf=[
                            3.454389963699461,
                            3142.415249478047,
                            7.337729728348691,
                            1.2527931359048043e6
                        ],
                        tspan=(0.0, 1.0e-7))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_astro_jet_sc_subcell.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_astro_jet_sc_subcell.jl"),
                        # The results depend on the CPU of the CI runner: round-off
                        # differences between CPUs are amplified by the subcell limiting.
                        # The reference values are from an AMD EPYC 7763; on AMD EPYC
                        # 9V45/9V74 runners, the errors differ by up to 6e-4 (relative).
                        # See https://github.com/trixi-framework/Trixi.jl/issues/3060.
                        l2=[
                            1.4495527230353995,
                            1150.5752420649815,
                            86.76819647135194,
                            446125.65705247485
                        ],
                        linf=[
                            14.739081331335628,
                            10769.013872545522,
                            802.3244915689833,
                            4.002169597257713e6
                        ],
                        refinement_level=5)
    # Check the maximum deviations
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

@testitem "TreeMesh2D Euler: elixir_euler_vortex.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_vortex.jl"),
                        l2=[
                            0.00013492249515826863,
                            0.006615696236378061,
                            0.006782108219800376,
                            0.016393831451740604
                        ],
                        linf=[
                            0.0020782600954247776,
                            0.08150078921935999,
                            0.08663621974991986,
                            0.2829930622010579
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_vortex_mortar.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_vortex_mortar.jl"),
                        # Expected errors are exactly the same as in the parallel test!
                        l2=[
                            3.1363505551305216e-5,
                            0.0006614564510650079,
                            0.0006466955139840528,
                            0.002661217863027477
                        ],
                        linf=[
                            0.0010628052760547346,
                            0.028186424944457555,
                            0.01130123802781463,
                            0.07516351234122709
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_vortex_mortar_split.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_vortex_mortar_split.jl"),
                        l2=[
                            0.0017203323613648241,
                            0.09628962878682261,
                            0.09621241164155782,
                            0.17585995600340926
                        ],
                        linf=[
                            0.021740570456931674,
                            0.9938841665880938,
                            1.004140123355135,
                            2.224108857746245
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_vortex_shockcapturing.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_vortex_shockcapturing.jl"),
                        l2=[
                            0.0017158367642679273,
                            0.09619888722871434,
                            0.09616432767924141,
                            0.17553381166255197
                        ],
                        linf=[
                            0.021853862449723982,
                            0.9878047229255944,
                            0.9880191167111795,
                            2.2154030488035588
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_vortex_mortar_shockcapturing.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_vortex_mortar_shockcapturing.jl"),
                        l2=[
                            0.0017203324051381415,
                            0.09628962899999398,
                            0.0962124115572114,
                            0.1758599596626405
                        ],
                        linf=[
                            0.021740568112562086,
                            0.9938841624655501,
                            1.0041401179009877,
                            2.2241087041100798
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_vortex_amr.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_vortex_amr.jl"),
                        # Expected errors are exactly the same as in the parallel test!
                        l2=[
                            5.051719943432265e-5,
                            0.0022574259317084747,
                            0.0021755998463189713,
                            0.004346492398617521
                        ],
                        linf=[
                            0.0012880114865917447,
                            0.03857193149447702,
                            0.031090457959835893,
                            0.12125130332971423
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_vortex_er.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_vortex_er.jl"),
                        l2=[
                            0.02611497083247329,
                            0.1381802635983644,
                            0.11459980510262816,
                            0.43782810743830725
                        ],
                        linf=[
                            0.2918576464635866,
                            1.1190399715083816,
                            0.7978297797951908,
                            3.8946074718596115
                        ])
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)

    # test both short and long printing formats
    @test_nowarn show(relaxation_solver)
    println()
    @test_nowarn println(relaxation_solver)
    println()
    @test_nowarn display(relaxation_solver)
    # Test `:compact` printing
    show(IOContext(IOBuffer(), :compact => true), MIME"text/plain"(), relaxation_solver)
end

@testitem "TreeMesh2D Euler: elixir_euler_ec.jl with boundary_condition_slip_wall" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_ec.jl"),
                        l2=[
                            0.03341239373099515,
                            0.026673245711492915,
                            0.026678871434568822,
                            0.12397486476145089
                        ],
                        linf=[
                            0.3290981764688339,
                            0.3812055782309788,
                            0.3812041851225023,
                            1.168251216556933
                        ],
                        periodicity=false,
                        boundary_conditions=boundary_condition_slip_wall,
                        cfl=0.3, tspan=(0.0, 0.1)) # this test is sensitive to the CFL factor
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_warm_bubble.jl" setup=[Setup, TreeMesh2DEuler] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_warm_bubble.jl"),
                        l2=[
                            0.0001379946769624388,
                            0.02078779689715382,
                            0.033237241571263176,
                            31.36068872331705
                        ],
                        linf=[
                            0.0016286690573188434,
                            0.15623770697198225,
                            0.3341371832270615,
                            334.5373488726036
                        ],
                        tspan=(0.0, 10.0),
                        initial_refinement_level=4)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 100)

    # Test Spectral Analysis Post Processing
    _, energy_spectrum = @inferred compute_kinetic_energy_spectrum(sol)
    @test energy_spectrum[1:6]≈[
        151.3586176349759,
        7.114099105633191,
        1.7757841081685988,
        0.7908299040437797,
        0.44703605555828874,
        0.2886969568982364
    ] rtol=1.0e-12
end

# Coverage test for all initial conditions
@testitem "TreeMesh2D Euler: elixir_euler_vortex.jl one step with initial_condition_constant" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_vortex.jl"),
                        l2=[
                            1.1790213022362371e-16,
                            8.580657423476384e-17,
                            1.3082387431804115e-16,
                            1.6182739965672862e-15
                        ],
                        linf=[
                            3.3306690738754696e-16,
                            2.220446049250313e-16,
                            5.273559366969494e-16,
                            3.552713678800501e-15
                        ],
                        maxiters=1,
                        initial_condition=initial_condition_constant)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_sedov_blast_wave.jl one step" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov_blast_wave.jl"),
                        l2=[
                            0.0021196114178949396,
                            0.010703549234544042,
                            0.01070354923454404,
                            0.10719124037195142
                        ],
                        linf=[
                            0.11987270645890724,
                            0.7468615461136827,
                            0.7468615461136827,
                            3.910689155287799
                        ],
                        maxiters=1)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

# Constant subsonic flow test
@testitem "TreeMesh2D Euler: elixir_euler_subsonic_constant.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_subsonic_constant.jl"),
                        l2=[
                            4.599443475134324e-14,
                            9.716117587494371e-15,
                            9.719037051203499e-15,
                            8.822595924069572e-14
                        ],
                        linf=[
                            5.440092820663267e-14,
                            4.241654856777891e-14,
                            4.258491351438204e-14,
                            1.0302869668521453e-13
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "TreeMesh2D Euler: elixir_euler_riemannproblem_quadrants_amr.jl" setup=[
    Setup,
    TreeMesh2DEuler
] tags=[:tree_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_riemannproblem_quadrants_amr.jl"),
                        tspan=(0.0, 0.05),
                        l2=[
                            0.12802172216950314,
                            0.1333199240875145,
                            0.13331992408751456,
                            0.48888051192644405
                        ],
                        linf=[
                            0.853710403180942,
                            0.9151148367639803,
                            0.9151148367639808,
                            3.4300525777582864
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end
