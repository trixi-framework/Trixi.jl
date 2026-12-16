using OrdinaryDiffEqSSPRK
using Trixi

###############################################################################
# Geometry & boundary conditions

# Hypersonic flow of air past a sphere at Mach 6 and 40 km altitude. 
# This is the 3D counterpart of `p4est_2d_dgsem/elixir_euler_therm_perf_cylinder_bowshock_mach6.jl`.
# Behind the bow shock, the temperature rises to about 2000 K, so the temperature
# dependence of the heat capacities of air (and thus of `gamma`) becomes important.
# Note the "3d (pressure) relief", i.e., the fact that the flow can
# expand in the two lateral directions perpendicular to the stagnation line,
# which reduces the pressure (and temperature) behind the shock compared to the 2D cylinder simulation.
#
# The mesh is a single block covering the front part of the sphere, i.e., a cone of
# 60-68 degrees around the stagnation line. The first coordinate runs radially from
# the sphere (`x_neg`) to an outer surface (`x_pos`) that encloses the bow shock,
# estimated with the correlation of
# - F. S. Billig (1967)
#   Shock-wave shapes around spherical- and cylindrical-nosed bodies.
#   Journal of Spacecraft and Rockets, 4(6), 822-823.
#   [DOI: 10.2514/3.28969](https://doi.org/10.2514/3.28969)
#
# The remaining coordinates span the angles around the stagnation line.
# The flow enters through the outer surface and leaves the domain supersonically
# through the four lateral boundaries.
function mapping_sphere_shock_fitted(xi, eta, zeta, sphere_radius;
                                     angle_max = deg2rad(60))
    # Direction from the sphere center; the stagnation line is the negative x-axis.
    # The sign of the y-component makes the mapping right-handed.
    direction = SVector(-1, -tan(angle_max * eta), tan(angle_max * zeta))
    direction = direction / sqrt(sum(abs2, direction))

    # Angle to the stagnation line and outer radius enclosing the bow shock
    theta = acos(-direction[1])
    radius_outer = sphere_radius * (1.3f0 + 0.5f0 * theta^2)

    xi_01 = (xi + 1) / 2 # transform `xi` in [-1, 1] to [0, 1]
    radius = sphere_radius + xi_01 * (radius_outer - sphere_radius)

    return radius * direction
end

@inline function initial_condition_mach6_flow(x, t,
                                              equations::NonIdealCompressibleEulerEquations3D)
    RealT = eltype(x)
    eos = equations.equation_of_state

    # Freestream conditions at 40 km altitude
    rho = 0.00385101 # [kg/m^3]
    V = inv(rho) # [m^3/kg]

    p = 277.522 # [Pa]

    # invert for temperature given p, V
    T = temperature_given_Vp(V, p, eos; initial_T = 251.05, # [K]
                             tol = 100 * eps(RealT), maxiter = 100)

    a = Trixi.speed_of_sound(V, T, eos)
    M = 6.0 # [1]
    v1 = M * a # [m/s]

    return thermo2cons(SVector(V, v1, 0, 0, T), equations)
end

@inline function boundary_condition_supersonic_inflow(u_inner,
                                                      normal_direction::AbstractVector,
                                                      x, t,
                                                      surface_flux_function,
                                                      equations)
    u_boundary = initial_condition_mach6_flow(x, t, equations)
    return flux(u_boundary, normal_direction, equations)
end

boundary_conditions = (; x_neg = boundary_condition_slip_wall, # sphere
                       x_pos = boundary_condition_supersonic_inflow,
                       # supersonic outflow
                       y_neg = boundary_condition_do_nothing,
                       y_pos = boundary_condition_do_nothing,
                       z_neg = boundary_condition_do_nothing,
                       z_pos = boundary_condition_do_nothing)

###############################################################################
# Equations, mesh and solver

# The default values correspond to air with temperature bounds/intervals [200.0, 1000.0, 6000.0], see
# https://ntrs.nasa.gov/api/citations/20020085330/downloads/20020085330.pdf
eos = ThermallyPerfectGas9PolyFit()

equations = NonIdealCompressibleEulerEquations3D(eos)

polydeg = 3
basis = LobattoLegendreBasis(polydeg)

surface_flux = flux_hll
volume_flux = flux_terashima_etal

shock_indicator = IndicatorHennemannGassner(equations, basis,
                                            alpha_max = 1.0,
                                            alpha_min = 0.001,
                                            alpha_smooth = true,
                                            variable = density_pressure)
volume_integral = VolumeIntegralShockCapturingHG(shock_indicator;
                                                 volume_flux_dg = volume_flux,
                                                 volume_flux_fv = surface_flux)

solver = DGSEM(polydeg = polydeg, surface_flux = surface_flux,
               volume_integral = volume_integral)

sphere_radius = 0.5 # [m]
trees_per_dimension = (6, 8, 8)
mesh = P4estMesh(trees_per_dimension, polydeg = polydeg,
                 mapping = (xi, eta, zeta) -> mapping_sphere_shock_fitted(xi, eta, zeta,
                                                                          sphere_radius),
                 periodicity = false)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_mach6_flow, solver;
                                    boundary_conditions = boundary_conditions)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 1e-2) # [s]
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_callback = AnalysisCallback(semi, interval = 1000)
alive_callback = AliveCallback(alive_interval = 100)

# Add `:gamma` to `extra_node_variables` tuple ...
extra_node_variables = (:gamma,)

# ... and specify the function `get_node_variable` for this symbol,
# with first argument matching the symbol (turned into a type via `Val`) for dispatching.
function Trixi.get_node_variable(::Val{:gamma}, u, mesh, equations, dg, cache)
    n_nodes = nnodes(dg)
    n_elements = nelements(dg, cache)
    # By definition, the variable must be provided at every node of every element!
    # Otherwise, the `SaveSolutionCallback` will crash.
    gamma_array = zeros(eltype(cache.elements), n_nodes, n_nodes, n_nodes, n_elements)

    eos = equations.equation_of_state

    Trixi.@threaded for element in eachelement(dg, cache)
        for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u, equations, dg, i, j, k, element)
            T = last(cons2thermo(u_node, equations))
            gamma_array[i, j, k, element] = Trixi.gamma(T, eos)
        end
    end

    return gamma_array
end

save_solution = SaveSolutionCallback(interval = 1000,
                                     solution_variables = cons2thermo,
                                     extra_node_variables = extra_node_variables)

callbacks = CallbackSet(summary_callback,
                        analysis_callback, alive_callback,
                        save_solution)

# At Mach 6, the internal energy is only a small fraction of the total energy.
# Thus, small undershoots of the total energy at the shock can lead to inadmissible temperatures.
# We prevent this by limiting the internal energy relative to its value at the lower
# temperature bound of the polynomial fit (200 K).
# Note that for a thermally perfect gas, the internal energy is a strictly increasing (concave) function of temperature.
# Thus, limiting the internal energy relative to its value at 200 K is equivalent to limiting the temperature to be above 200 K.
@inline function rho_e_internal_above_T_min(u, equations)
    eos = equations.equation_of_state
    # temperature bounds of the polynomial fit (200 K, 1000 K, 6000 K)
    T_min = first(eos.temperature_bounds)
    e_internal_min = Trixi.energy_internal_specific(1/u[1], T_min, eos)
    return Trixi.energy_internal(u, equations) - u[1] * e_internal_min
end
stage_limiter! = PositivityPreservingLimiterZhangShu(thresholds = (1.0e-6, 1.0e-3),
                                                     variables = (Trixi.density,
                                                                  rho_e_internal_above_T_min))

###############################################################################
# run the simulation

sol = solve(ode, SSPRK43(stage_limiter! = stage_limiter!, thread = Trixi.Threaded());
            dt = 1e-7, abstol = 1e-4, reltol = 1e-4,
            ode_default_options()..., callback = callbacks);
