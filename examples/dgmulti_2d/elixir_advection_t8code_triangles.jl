using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# semidiscretization of the linear advection equation on a periodic triangular mesh
# created by t8code

advection_velocity = (0.2, -0.7)
equations = LinearScalarAdvectionEquation2D(advection_velocity)

initial_condition = initial_condition_convergence_test

dg = DGMulti(polydeg = 3, element_type = Tri(), approximation_type = Polynomial(),
             surface_integral = SurfaceIntegralWeakForm(flux_lax_friedrichs),
             volume_integral = VolumeIntegralWeakForm())

# Square [-1, 1]^2 subdivided into 4 x 4 squares, each of which is split into two triangles.
# The corners of the square are given in t8code's (lexicographic) vertex ordering.
corners = [-1.0, -1.0, 0.0,
    1.0, -1.0, 0.0,
    -1.0, 1.0, 0.0,
    1.0, 1.0, 0.0]
cmesh = Trixi.t8_cmesh_new()
Trixi.t8_cmesh_new_hypercube_pad(cmesh, Trixi.T8_ECLASS_TRIANGLE, Trixi.mpi_comm(),
                                 corners, 4, 4, 0, 0)

# Each refinement level splits every triangle into four triangles. Note that t8code creates
# triangles of different orientations, which are handled when constructing the `DGMultiMesh`.
initial_refinement_level = 1
mesh = DGMultiMesh(dg, cmesh; initial_refinement_level, periodicity = (true, true))

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, dg;
                                    boundary_conditions = boundary_condition_periodic)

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
stepsize_callback = StepsizeCallback(cfl = 1.0)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        save_solution, stepsize_callback)

###############################################################################
# run the simulation

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1.0, # solve needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks);
