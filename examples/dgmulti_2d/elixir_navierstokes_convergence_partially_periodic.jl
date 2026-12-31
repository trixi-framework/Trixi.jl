using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# Reuse the equations, the manufactured solution, the wall boundary conditions, and the
# callbacks of the base elixir. `sol = nothing` skips the simulation.

trixi_include(@__MODULE__, joinpath(@__DIR__, "elixir_navierstokes_convergence.jl"),
              sol = nothing)

###############################################################################
# semidiscretization of the ideal compressible Navier-Stokes equations

# Create DG solver with polynomial degree = 3 and (local) Lax-Friedrichs/Rusanov flux as surface flux
dg = DGMulti(polydeg = 3, element_type = Tri(), approximation_type = Polynomial(),
             surface_integral = SurfaceIntegralWeakForm(flux_lax_friedrichs),
             volume_integral = VolumeIntegralWeakForm())

# Tag all four sides of the domain. Since the mesh is periodic in x, the faces at the
# left and right sides are connected periodically and are not boundary faces.
left(x, tol = 50 * eps()) = abs(x[1] + 1) < tol
right(x, tol = 50 * eps()) = abs(x[1] - 1) < tol
bottom(x, tol = 50 * eps()) = abs(x[2] + 1) < tol
top(x, tol = 50 * eps()) = abs(x[2] - 1) < tol
is_on_boundary = (; left, right, bottom, top)

cells_per_dimension = (16, 16)
mesh = DGMultiMesh(dg, cells_per_dimension; periodicity = (true, false), is_on_boundary)

# `boundary_condition_periodic` can be used in the `NamedTuple`s of boundary conditions
# for the boundaries that are connected periodically by the mesh.
# define inviscid boundary conditions
boundary_conditions = (; left = boundary_condition_periodic,
                       right = boundary_condition_periodic,
                       bottom = boundary_condition_slip_wall,
                       top = boundary_condition_slip_wall)

# define parabolic boundary conditions
boundary_conditions_parabolic = (; left = boundary_condition_periodic,
                                 right = boundary_condition_periodic,
                                 bottom = boundary_condition_top_bottom,
                                 top = boundary_condition_top_bottom)

semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                             initial_condition, dg;
                                             boundary_conditions = (boundary_conditions,
                                                                    boundary_conditions_parabolic),
                                             source_terms = source_terms_navier_stokes_convergence_test)

###############################################################################
# ODE solvers, callbacks etc.

# Create ODE problem with time span `tspan`
tspan = (0.0, 0.5)
ode = semidiscretize(semi, tspan)

# The analysis callback needs to be recreated since it depends on `semi`
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)
callbacks = CallbackSet(summary_callback, alive_callback, analysis_callback, save_solution)

###############################################################################
# run the simulation

time_int_tol = 1e-8
sol = solve(ode, RDPK3SpFSAL49(thread = Trixi.Threaded());
            abstol = time_int_tol, reltol = time_int_tol,
            ode_default_options()..., callback = callbacks)
