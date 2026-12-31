using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# semidiscretization of the compressible Navier-Stokes equations with an
# artificial viscosity of Laplacian type for shock capturing

prandtl_number() = 0.72
mu() = 1.0e-4

equations = CompressibleEulerEquations2D(1.4)

# The parabolic terms are the sum of the Navier-Stokes terms and a Laplacian of the
# entropy variables, which is scaled by an artificial viscosity (its own diffusivity
# is zero). Both terms must use the same gradient variables.
equations_navier_stokes = CompressibleNavierStokesDiffusion2D(equations, mu = mu(),
                                                              Prandtl = prandtl_number(),
                                                              gradient_variables = GradientVariablesEntropy())
equations_laplace = LaplaceDiffusionEntropyVariables2D(0.0, equations)

function initial_condition_weak_blast_wave(x, t, equations::CompressibleEulerEquations2D)
    RealT = eltype(x)
    r = sqrt(x[1]^2 + x[2]^2)

    rho = r > 0.5f0 ? one(RealT) : convert(RealT, 1.1691)
    v1 = zero(RealT)
    v2 = zero(RealT)
    p = r > 0.5f0 ? one(RealT) : convert(RealT, 5)

    return prim2cons(SVector(rho, v1, v2, p), equations)
end
initial_condition = initial_condition_weak_blast_wave

surface_flux = flux_lax_friedrichs
volume_flux = flux_ranocha
polydeg = 3
basis = LobattoLegendreBasis(polydeg)
solver = DGSEM(basis, surface_flux, VolumeIntegralFluxDifferencing(volume_flux))

# The indicator must use `alpha_max = 1.0` since it scales the artificial viscosity
indicator = IndicatorHennemannGassner(equations, basis,
                                      alpha_max = 1.0,
                                      alpha_min = 0.001,
                                      alpha_smooth = false,
                                      variable = density_pressure)
viscosity = ViscosityIndicatorWithScaling(equations, indicator, viscosity_scaling = 0.5)
equations_parabolic = DiffusionModelSum(equations_navier_stokes,
                                        DiffusionModelLaplacian(equations_laplace,
                                                                viscosity))

coordinates_min = (-2.0, -2.0)
coordinates_max = (2.0, 2.0)
mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level = 5,
                periodicity = true)

semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                             initial_condition, solver;
                                             boundary_conditions = (boundary_condition_periodic,
                                                                    boundary_condition_periodic))

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 1.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(interval = 100,
                                     save_initial_solution = true,
                                     save_final_solution = true,
                                     solution_variables = cons2prim,
                                     extra_node_variables = (:diffusion_model,))

callbacks = CallbackSet(summary_callback,
                        analysis_callback, alive_callback,
                        save_solution)

###############################################################################
# run the simulation

# The time step is chosen adaptively since the `StepsizeCallback` does not take the
# artificial viscosity into account. An initial time step is passed since the
# automatic choice may evaluate the right-hand side at non-physical states.
sol = solve(ode, RDPK3SpFSAL49(); abstol = 1.0e-6, reltol = 1.0e-6, dt = 1.0e-4,
            ode_default_options()..., callback = callbacks);
