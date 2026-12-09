using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# semidiscretization of the compressible Navier-Stokes equations

# Decaying array of vortices in a channel with free-slip walls, i.e., the parabolic `Slip`
# boundary condition, at the top and bottom.
# The velocity field
#   v1 =    A sin(2 pi x) cos(pi y) exp(-nu k^2 t),
#   v2 = -2 A cos(2 pi x) sin(pi y) exp(-nu k^2 t),
# with k^2 = (2 pi)^2 + pi^2 and the kinematic viscosity nu = mu / rho is divergence-free,
# has no normal velocity and no shear stress at the walls at y = 0 and y = 1, and is an exact
# solution of the incompressible linearized Navier-Stokes equations (Stokes equations).
# Thus, the kinetic energy decays like exp(-2 nu k^2 t).
# For small amplitudes A (i.e., small Mach numbers), the compressible solution is close to this solution.
#
# Imposing the normal velocity at a slip wall twice (by the velocity in the gradient
# computation and a vanishing normal viscous stress in the divergence of the viscous fluxes)
# yields eigenvalues of the parabolic operator with positive real parts proportional to the viscosity.
# For small viscosities, the inviscid slip wall flux of the hyperbolic part damps (shifts) these modes.
# However, the full discretization becomes unstable for viscosity-dominated cases,
# such as this setup with `mu() = 0.1`, independent of the time step.
# The stability of the parabolic operator can be checked by computing its spectrum via `jacobian_ad_forward_parabolic`.

prandtl_number() = 0.72
mu() = 1.0e-2

equations = CompressibleEulerEquations2D(1.4)
equations_parabolic = CompressibleNavierStokesDiffusion2D(equations, mu = mu(),
                                                          Prandtl = prandtl_number(),
                                                          gradient_variables = GradientVariablesPrimitive())

# Amplitude of the velocity, which corresponds to a Mach number of about 0.17
# for gamma = 1.4 and rho = 1.0, p = 1.0.
amplitude() = 0.1

function initial_condition_vortex_array(x, t, equations)
    RealT = eltype(x)
    rho = one(RealT)
    p = one(RealT)

    # Decay of the solution of the Stokes equations
    k2 = 5 * convert(RealT, pi)^2
    decay = exp(-mu() / rho * k2 * t)

    A = convert(RealT, amplitude())
    v1 = A * sinpi(2 * x[1]) * cospi(x[2]) * decay
    v2 = -2 * A * cospi(2 * x[1]) * sinpi(x[2]) * decay

    return prim2cons(SVector(rho, v1, v2, p), equations)
end
initial_condition = initial_condition_vortex_array

solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)

coordinates_min = (0.0, 0.0)
coordinates_max = (1.0, 1.0)
trees_per_dimension = (8, 8)
mesh = P4estMesh(trees_per_dimension, polydeg = 3,
                 coordinates_min = coordinates_min, coordinates_max = coordinates_max,
                 periodicity = (true, false))

boundary_conditions = (; y_neg = boundary_condition_slip_wall,
                       y_pos = boundary_condition_slip_wall)

# Free-slip walls without heat flux
velocity_bc = Slip()
heat_bc = Adiabatic((x, t, equations_parabolic) -> zero(eltype(x)))
boundary_condition_wall = BoundaryConditionNavierStokesWall(velocity_bc, heat_bc)

boundary_conditions_parabolic = (; y_neg = boundary_condition_wall,
                                 y_pos = boundary_condition_wall)

semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                             initial_condition, solver;
                                             boundary_conditions = (boundary_conditions,
                                                                    boundary_conditions_parabolic))

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 2.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval = analysis_interval,
                                     analysis_integrals = (energy_kinetic,
                                                           energy_total))

alive_callback = AliveCallback(analysis_interval = analysis_interval)

stepsize_callback = StepsizeCallback(cfl = 0.5, cfl_parabolic = 0.25)

callbacks = CallbackSet(summary_callback,
                        analysis_callback,
                        alive_callback,
                        stepsize_callback)

###############################################################################
# run the simulation

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1, # solve needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks);
