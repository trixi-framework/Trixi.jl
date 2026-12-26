using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# semidiscretization of the linear advection equation on a spherical shell
# consisting of hexahedral elements, created by t8code

advection_velocity = (0.2, -0.7, 0.5)
equations = LinearScalarAdvectionEquation3D(advection_velocity)

initial_condition = initial_condition_convergence_test

dg = DGMulti(polydeg = 3, element_type = Hex(), approximation_type = SBP(),
             surface_integral = SurfaceIntegralWeakForm(flux_lax_friedrichs),
             volume_integral = VolumeIntegralFluxDifferencing(flux_central))

inner_radius = 0.5
thickness = 0.5
trees_per_face_dimension = 5
layers = 3

# t8code creates a spherical shell geometry, which is represented by the high-order nodes
cmesh = Trixi.t8_cmesh_new()
Trixi.t8_cmesh_new_cubed_spherical_shell(cmesh, inner_radius, thickness,
                                         trees_per_face_dimension, layers,
                                         Trixi.mpi_comm())

# Boundary faces are tagged using their centroids
inside(x) = sqrt(sum(abs2, x)) < inner_radius + 0.5 * thickness
outside(x) = !inside(x)
is_on_boundary = (; inside, outside)

mesh = DGMultiMesh(dg, cmesh; initial_refinement_level = 0, is_on_boundary)

boundary_condition = BoundaryConditionDirichlet(initial_condition)
boundary_conditions = (; inside = boundary_condition, outside = boundary_condition)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, dg,
                                    boundary_conditions = boundary_conditions)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 1.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()
analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)
alive_callback = AliveCallback(analysis_interval = analysis_interval)
save_solution = SaveSolutionCallback(interval = analysis_interval,
                                     solution_variables = cons2prim)
stepsize_callback = StepsizeCallback(cfl = 1.2)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        save_solution, stepsize_callback)

###############################################################################
# run the simulation

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1.0, # solve needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks);
