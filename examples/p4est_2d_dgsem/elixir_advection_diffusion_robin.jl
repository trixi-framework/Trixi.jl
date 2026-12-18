using OrdinaryDiffEqLowStorageRK
using Trixi
using LinearAlgebra: norm

###############################################################################
# semidiscretization of the linear advection-diffusion equation with Robin-type
# boundary conditions for the parabolic terms

# Heat transport in air at about 20 °C (SI units, temperatures in Kelvin):
# The temperature `T` is advected with a constant velocity and diffuses with the thermal diffusivity
# `k / (rho * c_p)`.
thermal_conductivity() = 0.026 # W / (m K)
density() = 1.2 # kg / m^3
heat_capacity() = 1005.0 # specific heat capacity c_p in J / (kg K)
volumetric_heat_capacity() = density() * heat_capacity() # J / (m^3 K)
thermal_diffusivity() = thermal_conductivity() / volumetric_heat_capacity() # m^2 / s

advection_velocity() = (1.0, 0.5) # m / s
equations = LinearScalarAdvectionEquation2D(advection_velocity())
equations_parabolic = LaplaceDiffusion2D(thermal_diffusivity(), equations)

# The domain is the square [-L, L]^2 with half width `L`
half_width() = 1.0 # m
reference_temperature() = 293.15 # K
temperature_amplitude() = 10.0 # K

# A decaying sine mode on top of the reference temperature, which is translated by the
# advection velocity.
# This is an analytical solution of the linear advection-diffusion equation.
function initial_condition_decaying_sine(x, t, equations)
    a1, a2 = advection_velocity()
    L = half_width()
    x_trans = (x[1] - a1 * t) / L
    y_trans = (x[2] - a2 * t) / L
    damping = exp(-2 * thermal_diffusivity() * (pi / L)^2 * t)
    return SVector(reference_temperature() +
                   temperature_amplitude() * damping * sinpi(x_trans) * sinpi(y_trans))
end
initial_condition = initial_condition_decaying_sine

# Gradient of the exact solution, used for the boundary data below
function gradient_decaying_sine(x, t)
    a1, a2 = advection_velocity()
    L = half_width()
    x_trans = (x[1] - a1 * t) / L
    y_trans = (x[2] - a2 * t) / L
    damping = exp(-2 * thermal_diffusivity() * (pi / L)^2 * t)
    factor = temperature_amplitude() * damping * pi / L
    return SVector(factor * cospi(x_trans) * sinpi(y_trans),
                   factor * sinpi(x_trans) * cospi(y_trans))
end

# Robin boundary condition `k * dT/dn + h * T = g` with the outward unit normal vector `n`
# and the heat transfer coefficient `h`. 
# With `g = h * T_ambient`, this is Newton's law of cooling
# `-k * dT/dn = h * (T - T_ambient)`.
# Here, the data `g` is computed from the exact solution such that the errors can be
# measured.
#
# The parabolic flux of `LaplaceDiffusion2D` is `thermal_diffusivity * grad(T)`, i.e.,
# the heat flux divided by `rho * c_p`. Thus, the prescribed normal flux is
# `thermal_diffusivity * dT/dn = (g - h * T) / (rho * c_p)`.
# In contrast to Dirichlet and Neumann boundary conditions, it depends on the solution
# `u_inner` at the boundary node, which is passed in the `Divergence` stage.
heat_transfer_coefficient() = 5.0 # W / (m^2 K)

function boundary_condition_robin(flux_inner, u_inner, normal_direction::AbstractVector,
                                  x, t, operator_type::Trixi.Gradient,
                                  equations_parabolic::LaplaceDiffusion2D)
    # As for Neumann boundary conditions, the solution is taken from the interior
    return u_inner
end

function boundary_condition_robin(flux_inner, u_inner, normal_direction::AbstractVector,
                                  x, t, operator_type::Trixi.Divergence,
                                  equations_parabolic::LaplaceDiffusion2D)
    # `normal_direction` need not be a unit vector (it includes the surface scaling on curvilinear meshes).
    # Thus, the prescribed normal flux must be scaled by its norm.
    norm_ = norm(normal_direction)
    normal = normal_direction / norm_
    h = heat_transfer_coefficient()

    # Robin data `g = k * dT/dn + h * T` of the exact solution
    gradient = gradient_decaying_sine(x, t)
    T_exact = initial_condition_decaying_sine(x, t, equations_parabolic)
    g = thermal_conductivity() * (gradient[1] * normal[1] + gradient[2] * normal[2]) +
        h * T_exact[1]

    # Prescribed normal flux `thermal_diffusivity * dT/dn = (g - h * T) / (rho * c_p)`
    return SVector((g - h * u_inner[1]) / volumetric_heat_capacity() * norm_)
end

boundary_conditions = (; x_neg = BoundaryConditionDirichlet(initial_condition),
                       x_pos = BoundaryConditionDirichlet(initial_condition),
                       y_neg = BoundaryConditionDirichlet(initial_condition),
                       y_pos = BoundaryConditionDirichlet(initial_condition))

boundary_conditions_parabolic = (; x_neg = boundary_condition_robin,
                                 x_pos = boundary_condition_robin,
                                 y_neg = boundary_condition_robin,
                                 y_pos = boundary_condition_robin)

solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)

# Warped mesh: The normal directions at the boundary are not unit vectors.
function mapping(xi, eta)
    L = half_width()
    x = L * (xi + 0.1 * sinpi(xi) * sinpi(eta))
    y = L * (eta + 0.1 * sinpi(xi) * sinpi(eta))
    return SVector(x, y)
end

trees_per_dimension = (4, 4)
mesh = P4estMesh(trees_per_dimension,
                 polydeg = 3, initial_refinement_level = 1,
                 mapping = mapping, periodicity = (false, false))

semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                             initial_condition, solver;
                                             boundary_conditions = (boundary_conditions,
                                                                    boundary_conditions_parabolic))

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 0.5) # s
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
