using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# semidiscretization of the compressible Navier-Stokes equations with an
# artificial viscosity for shock capturing

prandtl_number() = 0.72
mu() = 1.0e-4

equations = CompressibleEulerEquations2D(1.4)
equations_navier_stokes = CompressibleNavierStokesDiffusion2D(equations, mu = mu(),
                                                              Prandtl = prandtl_number())

function initial_condition_weak_blast_wave(x, t, equations::CompressibleEulerEquations2D)
    RealT = eltype(x)
    r = sqrt(x[1]^2 + x[2]^2)

    rho = convert(RealT, 1.1)
    v1 = zero(RealT)
    v2 = zero(RealT)
    p = r > 0.2f0 ? one(RealT) : convert(RealT, 3)

    return prim2cons(SVector(rho, v1, v2, p), equations)
end
initial_condition = initial_condition_weak_blast_wave

surface_flux = flux_hlle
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
# The artificial viscosity is only active in regions dominated by compression
viscosity = ViscosityIndicatorWithScaling(equations, indicator, viscosity_scaling = 0.5,
                                          scaling_function = scaling_ducros)
# The artificial viscosity is added to the dynamic viscosity and the thermal
# conductivity of the Navier-Stokes equations
equations_parabolic = DiffusionModelNavierStokes(equations_navier_stokes, viscosity)

coordinates_min = (-1.0, -1.0)
coordinates_max = (1.0, 1.0)
trees_per_dimension = (4, 4)
mesh = P4estMesh(trees_per_dimension,
                 polydeg = 1, initial_refinement_level = 3,
                 coordinates_min = coordinates_min, coordinates_max = coordinates_max,
                 periodicity = true)

semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                             initial_condition, solver;
                                             boundary_conditions = (boundary_condition_periodic,
                                                                    boundary_condition_periodic))

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 0.5)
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
# artificial viscosity into account
sol = solve(ode, RDPK3SpFSAL49(); abstol = 1.0e-6, reltol = 1.0e-6, dt = 1.0e-4,
            ode_default_options()..., callback = callbacks);
