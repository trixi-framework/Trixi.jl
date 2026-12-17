using OrdinaryDiffEqSSPRK
using Trixi
using LinearAlgebra: norm

###############################################################################
# Geometry & boundary conditions

# Radius `R` of the sphere [m], used by the shock-shape correlation and the mesh mapping below
sphere_radius() = 0.5

# Hypersonic flow of air past a sphere at Mach 6 and 40 km altitude. 
# This is the 3D counterpart of `p4est_2d_dgsem/elixir_euler_therm_perf_cylinder_bowshock_mach6.jl`.
# Behind the bow shock, the temperature rises to about 2000 K, so the temperature
# dependence of the heat capacities of air (and thus of `gamma`) becomes important.
# Note the "3d (pressure) relief", i.e., the fact that the flow can
# expand in the two lateral directions perpendicular to the stagnation line,
# which reduces the pressure (and temperature) behind the shock compared to the 2D cylinder simulation.
#
# The mesh is a single block covering the front part of the sphere,
# i.e., a cone of about 60 degrees around the stagnation line.
#
# The shape of the shock is estimated with the correlations discussed in
# - F. S. Billig (1967)
#   Shock-wave shapes around spherical- and cylindrical-nosed bodies.
#   Journal of Spacecraft and Rockets, 4(6), 822-823.
#   [DOI: 10.2514/3.28969](https://doi.org/10.2514/3.28969)
# For a sphere of radius `R` and freestream Mach number `M`, eq. (2) gives the
# shock standoff distance `Delta` on the stagnation line
#   Delta / R = 0.143 * exp(3.24 / M^2)
# and the radius of curvature `R_c` of the shock at its vertex, eq. (4), as
#   R_c / R   = 1.143 * exp(0.54 / (M - 1)^1.2),
# and the shock shape as the hyperbola (see eq. (1))
#   x = R + Delta - R_c * cot(beta)^2 * (sqrt(1 + y^2 * tan(beta)^2 / R_c^2) - 1),
# which approaches the Mach angle `beta = asin(1 / M)` far from the sphere.
# Here, `x` is the distance upstream of the sphere center along the stagnation line,
# and `y` is the distance to the stagnation line.
#
# The remaining two coordinates span the angles around the stagnation line.
# The flow enters through the outer surface and leaves the domain supersonically
# through the four lateral boundaries.
#
# Distance of the bow shock from the sphere center in the direction with angle `theta`
# to the stagnation line, according to the correlation of Billig.
# A ray `x = r * cos(theta)`, `y = r * sin(theta)` intersects the hyperbola where
#   (A - r * cos(theta))^2 = B^2 + (r * sin(theta))^2 * cot(beta)^2
# with `B = R_c * cot(beta)^2` and `A = R + Delta + B`. This yields the quadratic equation
#   (cos(theta)^2 - sin(theta)^2 * cot(beta)^2) * r^2 - 2 * A * cos(theta) * r + A^2 - B^2 = 0,
# whose relevant (smaller) root is written such that it is also well-defined if the
# coefficient of `r^2` vanishes. For `theta = 0`, it yields `r = R + Delta`.
function radius_shock_billig(theta, mach)
    standoff = sphere_radius() * 0.143f0 * exp(3.24f0 / mach^2) # `Delta`
    radius_curvature = sphere_radius() * 1.143f0 * exp(0.54f0 / (mach - 1)^1.2f0) # `R_c`
    cot_beta_squared = mach^2 - 1 # `cot(beta)^2` for the Mach angle `beta = asin(1 / mach)`

    B = radius_curvature * cot_beta_squared
    A = sphere_radius() + standoff + B
    c, s = cos(theta), sin(theta)
    return (A^2 - B^2) / (A * c + sqrt(c^2 * B^2 + s^2 * cot_beta_squared * (A^2 - B^2)))
end

# The sphere center is at the origin, and the freestream flows in +x direction, i.e.,
# the domain lies upstream of the sphere at x < 0. The mapping from the reference
# coordinates `(xi, eta, zeta)` in [-1, 1]^3 to the physical coordinates consists of
# the three steps described in the function below.
# In the radial direction, the cells are clustered around the estimated shock position,
# such that only a few cells lie in the freestream upstream of the shock.
function mapping_sphere_front(xi, eta, zeta;
                              mach = 6, angle_max = deg2rad(60),
                              fraction_shock_layer = 3 / 4, stretching = 1.2)
    # 1. Angular coordinates `(eta, zeta)` -> unit vector `direction` pointing from the
    #    sphere center into the flow. The stagnation line is the negative x-axis.
    #    We use an equiangular gnomonic projection as for cubed-sphere meshes: `eta` and
    #    `zeta` rotate the direction away from the stagnation line by up to `angle_max`
    #    in the x-y and x-z planes, respectively. The lateral boundaries `eta = +-1` and
    #    `zeta = +-1` are thus planes through the sphere center, and the opening angle
    #    of the domain is `angle_max` at their centers and
    #    `atan(sqrt(2) * tan(angle_max))`, i.e., about 68 degrees, at the corners.
    #    The sign of the y-component makes the mapping right-handed, i.e., it ensures
    #    a positive Jacobian.
    direction = SVector(-1, -tan(angle_max * eta), tan(angle_max * zeta))
    direction = direction / norm(direction)

    # 2. Angle `theta` between `direction` and the stagnation line, and estimated shock
    #    radius in this direction for the freestream Mach number `mach` from the
    #    correlation of Billig (1967), see `radius_shock_billig` above. For `mach = 6`,
    #    it ranges from `1.156 * sphere_radius()` on the stagnation line to about
    #    `1.37 * sphere_radius()` at the corners of the domain.
    theta = acos(-direction[1])
    radius_shock = radius_shock_billig(theta, mach)

    # 3. Radial coordinate `xi` -> distance from the sphere center. The fraction
    #    `fraction_shock_layer` of the cells in radial direction lies in the shock layer
    #    between the sphere (`xi = -1`) and the estimated shock, the remaining cells lie
    #    upstream of the shock. On both sides, an exponential stretching with the same
    #    strength `stretching` (uniform spacing in the limit `stretching -> 0`) makes the
    #    cells shrink towards the shock, i.e., the growth factor of neighboring cells is
    #    `exp(stretching / n)` for `n` cells on the respective side.
    #    The sizes of the cells match at the shock if the outer surface (`xi = 1`) is
    #    located at `standoff / fraction_shock_layer` from the sphere, where `standoff`
    #    is the local distance between the sphere and the estimated shock. With the
    #    default `fraction_shock_layer = 3 / 4`, the outer surface thus encloses the
    #    estimated shock with a margin of a third of the local standoff distance.
    #    With 12 cells in radial direction, 3 of them lie upstream of the shock, and the
    #    cells at the shock are about 1.8 times smaller than for uniform spacing in
    #    the shock layer.
    #    Since the shock position varies smoothly with `theta`, so does the clustering.
    standoff = radius_shock - sphere_radius()
    xi_01 = (xi + 1) / 2 # transform `xi` in [-1, 1] to [0, 1]
    # On both sides of the shock, `xi_from_shock` in [0, 1] is the distance from the
    # estimated shock in the reference coordinate, normalized such that it is 0 at the
    # shock and 1 at the sphere and the outer surface, respectively.
    if xi_01 <= fraction_shock_layer
        # Shock layer: from the sphere to the shock
        xi_from_shock = (fraction_shock_layer - xi_01) / fraction_shock_layer
        distance = standoff *
                   (1 - expm1(stretching * xi_from_shock) / expm1(stretching))
    else
        # Upstream of the shock: from the shock to the outer surface
        xi_from_shock = (xi_01 - fraction_shock_layer) / (1 - fraction_shock_layer)
        margin = standoff * (1 - fraction_shock_layer) / fraction_shock_layer
        distance = standoff +
                   margin * expm1(stretching * xi_from_shock) / expm1(stretching)
    end
    radius = sphere_radius() + distance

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

# More cells in the radial direction (from the sphere to the outer surface) than in
# the angular directions to resolve the bow shock and the shock layer
trees_per_dimension = (12, 8, 8)
mesh = P4estMesh(trees_per_dimension, polydeg = polydeg,
                 mapping = mapping_sphere_front,
                 periodicity = false)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_mach6_flow, solver;
                                    boundary_conditions = boundary_conditions)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 1e-3) # [s]
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_callback = AnalysisCallback(semi, interval = 1000)
alive_callback = AliveCallback(alive_interval = 100)

# Add `:gamma` and `:mach` to `extra_node_variables` tuple ...
extra_node_variables = (:gamma, :mach)

# ... and specify the function `get_node_variable` for these symbols,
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

# Local Mach number, i.e., the magnitude of the velocity divided by the local speed of sound
function Trixi.get_node_variable(::Val{:mach}, u, mesh, equations, dg, cache)
    n_nodes = nnodes(dg)
    n_elements = nelements(dg, cache)
    mach_array = zeros(eltype(cache.elements), n_nodes, n_nodes, n_nodes, n_elements)

    eos = equations.equation_of_state

    Trixi.@threaded for element in eachelement(dg, cache)
        for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u, equations, dg, i, j, k, element)
            V, v1, v2, v3, T = cons2thermo(u_node, equations)
            c = Trixi.speed_of_sound(V, T, eos)
            mach_array[i, j, k, element] = sqrt(v1^2 + v2^2 + v3^2) / c
        end
    end

    return mach_array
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
    e_internal_min = Trixi.energy_internal_specific(1 / u[1], T_min, eos)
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
