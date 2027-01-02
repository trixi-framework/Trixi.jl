using Trixi

###############################################################################
# semidiscretization of the compressible Euler equations

equations = CompressibleEulerEquations2D(1.4)

initial_condition = initial_condition_weak_blast_wave

# Entropy-conservative fluxes in the volume and at the surfaces result in an
# entropy-conservative semidiscretization.
# On triangles with a `Polynomial()` approximation, the flux differencing uses the entropy projection.
volume_flux = flux_ranocha
surface_flux = flux_ranocha
dg = DGMulti(polydeg = 3, element_type = Tri(), approximation_type = Polynomial(),
             surface_integral = SurfaceIntegralWeakForm(surface_flux),
             volume_integral = VolumeIntegralFluxDifferencing(volume_flux))

cells_per_dimension = (8, 8)
mesh = DGMultiMesh(dg, cells_per_dimension;
                   coordinates_min = (-2.0, -2.0), coordinates_max = (2.0, 2.0),
                   periodicity = true)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, dg;
                                    boundary_conditions = boundary_condition_periodic)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 0.4)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval = analysis_interval,
                                     analysis_integrals = (entropy,))

alive_callback = AliveCallback(analysis_interval = analysis_interval)

stepsize_callback = StepsizeCallback(cfl = 0.5)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        stepsize_callback)

###############################################################################
# run the simulation

# The entropy-conservative semidiscretization is combined with a relaxation Runge-Kutta
# method, which also conserves the entropy in time (up to the tolerances of the relaxation solver).
# The final step is not relaxed to reach the final time exactly.
ode_alg = Trixi.RelaxationCKL43(relaxation_solver = Trixi.RelaxationSolverNewton())

sol = Trixi.solve(ode, ode_alg;
                  dt = 1, # overwritten by the `stepsize_callback`
                  ode_default_options()..., callback = callbacks);
