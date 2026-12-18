using OrdinaryDiffEqLowStorageRK
using Trixi
using LinearAlgebra: norm

###############################################################################
# semidiscretization of the linear advection-diffusion equation with
# Robin-type boundary conditions to model Newton's law of cooling

# Heat transport in air parameters
k() = 0.026 # [W / (m K)]; thermal conductivity
density() = 1.2 # [kg / m^3]
cp() = 1005.0 # [J / (kg K)]; specific heat capacity
cp_vol() = density() * cp() # [J / (m^3 K)]; volumetric heat capacity
alpha() = k() / cp_vol() # [m^2 / s]; thermal diffusivity

channel_length() = 0.25 # [m]
channel_height() = 0.1 # [m]

# The velocity is chosen such that advection and diffusion are both relevant:
# The Peclet number `length * |v| / alpha` based on the length of the wall is about 58.
a() = (5.0e-3, 0.0) # [m / s]
equations = LinearScalarAdvectionEquation2D(a())
equations_parabolic = LaplaceDiffusion2D(alpha(), equations)

temp_inf() = 293.15 # [K]; ambient temperature
temp_hot() = 900.0 # [K]; temperature of the air at the inflow
h() = 5.0 # [W / (m^2 K)]; heat transfer coefficient, typical value for air

function initial_condition_ambient(x, t, equations)
    return SVector(temp_inf())
end
initial_condition = initial_condition_ambient

# Hot air entering at the left side.
# The inflow temperature is ramped up smoothly in time to avoid a discontinuity at `t = 0`.
function boundary_value_inflow(x, t, equations)
    ramp = 1 - exp(-t / 5) # time scale of 5 s
    return SVector(temp_inf() + (temp_hot() - temp_inf()) * ramp)
end

# Newton's law of cooling `-k * dT/dn = h * (T - T_inf)` with the outward unit normal
# vector `n` and the heat transfer coefficient `h`. This is a Robin-type boundary
# condition, since the normal heat flux depends on the temperature at the wall.
#
# The parabolic flux of `LaplaceDiffusion2D` is `alpha * grad(T)` with
# `alpha = k / (rho * c_p)`, i.e., the heat flux divided by `rho * c_p`. Thus, the
# prescribed normal flux is `alpha * dT/dn = -h * (T - T_inf) / (rho * c_p)`.
# In contrast to Dirichlet and Neumann boundary conditions, it depends on the solution
# `u_inner` at the boundary node, which is passed in the `Divergence` stage.
function boundary_condition_newton_cooling(flux_inner, u_inner,
                                           normal_direction::AbstractVector,
                                           x, t, operator_type::Trixi.Gradient,
                                           equations_parabolic::LaplaceDiffusion2D)
    # As for Neumann boundary conditions, the solution is taken from the interior
    return u_inner
end

function boundary_condition_newton_cooling(flux_inner, u_inner,
                                           normal_direction::AbstractVector,
                                           x, t, operator_type::Trixi.Divergence,
                                           equations_parabolic::LaplaceDiffusion2D)
    # `normal_direction` need not be a unit vector (it includes the surface scaling on
    # curvilinear meshes). Thus, the prescribed normal flux must be scaled by its norm.

    # Prescribe normal flux according to the (BC) flux of the Diffusion operator at divergence step:
    # alpha * dT/dn = -h * (T - T_inf) / cp_vol
    return SVector(-h() * (u_inner[1] - temp_inf()) / cp_vol() * norm(normal_direction))
end

# Inflow at the left and outflow at the right. 
# The flow is parallel to the bottom and top, so nothing has to be imposed there for the advection.
# For the diffusion, the bottom is the cooled wall.
# The top and the outflow are insulated, i.e., the normal heat flux vanishes.
# This is the natural "do nothing" condition of the diffusion
# operator (`boundary_condition_do_nothing` would not impose any condition on the parabolic terms).
boundary_condition_insulated = BoundaryConditionNeumann((x, t, equations) -> SVector(0.0))
boundary_conditions = (; x_neg = BoundaryConditionDirichlet(boundary_value_inflow),
                       x_pos = boundary_condition_do_nothing,
                       y_neg = boundary_condition_do_nothing,
                       y_pos = boundary_condition_do_nothing)

boundary_conditions_parabolic = (;
                                 x_neg = BoundaryConditionDirichlet(boundary_value_inflow),
                                 x_pos = boundary_condition_insulated,
                                 y_neg = boundary_condition_newton_cooling,
                                 y_pos = boundary_condition_insulated)

solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)

# Warped mesh of the channel
# This results in non-trivial normal vectors ar boundary nodes
function mapping(xi, eta)
    x = channel_length() / 2 * (1 + xi + 0.1 * sinpi(xi) * sinpi(eta))
    y = channel_height() / 2 * (1 + eta + 0.1 * sinpi(xi) * sinpi(eta))
    return SVector(x, y)
end

trees_per_dimension = (8, 3)
mesh = P4estMesh(trees_per_dimension,
                 polydeg = 3, initial_refinement_level = 1,
                 mapping = mapping, periodicity = (false, false))

semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                             initial_condition, solver;
                                             boundary_conditions = (boundary_conditions,
                                                                    boundary_conditions_parabolic))

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 120.0) # s
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback)

###############################################################################
# run the simulation

time_int_tol = 1.0e-6
sol = solve(ode, RDPK3SpFSAL49(thread = Trixi.Threaded());
            abstol = time_int_tol, reltol = time_int_tol,
            ode_default_options()..., callback = callbacks)
