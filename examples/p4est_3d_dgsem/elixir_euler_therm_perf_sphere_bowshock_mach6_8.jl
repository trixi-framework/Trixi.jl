using OrdinaryDiffEqSSPRK
using Trixi
using LinearAlgebra: norm

###############################################################################
# Geometry & boundary conditions

# Radius `R` of the sphere [m], used by the shock-shape correlation and the mesh mapping below
sphere_radius() = 1.0

# Hypersonic flow of air past a sphere at Mach 6.8 and 40 km altitude.
# This is the 3D counterpart of `p4est_2d_dgsem/elixir_euler_therm_perf_cylinder_bowshock_mach6_8.jl`.
# Behind the bow shock, the temperature rises to about 2000 K, so the temperature
# dependence of the heat capacities of air (and thus of `gamma`) becomes important.
# Note the "3d (pressure) relief", i.e., the fact that the flow can
# expand in the two lateral directions perpendicular to the stagnation line,
# which reduces the pressure (and temperature) behind the shock compared to the 2D cylinder simulation.
#
# The mesh is a single block covering the front part of the sphere. Its four lateral
# boundaries are planes through the sphere center, so the domain is a cone with a square
# cross section around the stagnation line: its half-angle, i.e., the angle between the
# stagnation line and the lateral boundaries, is 60 degrees at the centers of the
# lateral boundaries (`angle_max` in `mapping_sphere_front` below).
# In the diagonal directions, i.e., at the corners of the square cross section,
# the half-angle is larger, about 68 degrees.
#
# The shape of the shock is estimated with the correlations discussed in
# - F. S. Billig (1967)
#   Shock-wave shapes around spherical- and cylindrical-nosed bodies.
#   Journal of Spacecraft and Rockets, 4(6), 822-823.
#   [DOI: 10.2514/3.28969](https://doi.org/10.2514/3.28969)
#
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
# through the four lateral boundaries (can be checked via the saved Mach number in the saved solution).
#
# To determine `r` for a given angle/direction, we insert the coordinates of the ray
#   x = r * cos(theta),   y = r * sin(theta)
# into the shock shape (1), which gives
#   r * cos(theta) = R + Delta - R_c * cot(beta)^2
#                    * (sqrt(1 + r^2 * sin(theta)^2 * tan(beta)^2 / R_c^2) - 1).
# With the abbreviations `cos_theta = cos(theta)`, `sin_theta = sin(theta)`,
# `semi_axis = R_c * cot(beta)^2`, and `x_center = R + Delta + semi_axis`,
# we isolate the square root on the right-hand side:
#   x_center - r * cos_theta
#     = semi_axis * sqrt(1 + r^2 * sin_theta^2 * tan(beta)^2 / R_c^2).
# Squaring both sides and using
# `semi_axis^2 * tan(beta)^2 / R_c^2 = cot(beta)^4 * tan(beta)^2 = cot(beta)^2` yields
#   (x_center - r * cos_theta)^2 = semi_axis^2 + r^2 * sin_theta^2 * cot(beta)^2,
# i.e., the full hyperbola with both branches.
# Its center lies at `x = x_center` on the stagnation line,
# and `semi_axis` is its semi-axis, so that its vertex is at `x = x_center - semi_axis = R + Delta`.
# Squaring adds the second solution (more on that below).
#
# Expanding and sorting by powers of `r` gives the quadratic equation
#   a * r^2 - 2 * x_center * cos_theta * r + c = 0
# with the coefficients
#   a = cos_theta^2 - sin_theta^2 * cot(beta)^2,   c = x_center^2 - semi_axis^2.
# For `a != 0`, i.e., `theta` different from the Mach angle `beta`, we divide by `a`
# to obtain the normal form `r^2 + p * r + q = 0` with
#   p = -2 * x_center * cos_theta / a,   q = c / a.
# The p-q formula then gives the two roots
#   r_(1,2) = -p / 2 +- sqrt((p / 2)^2 - q) = x_center * cos_theta / a +- sqrt(D) / |a|,
# where
#   D = a^2 * ((p / 2)^2 - q) = x_center^2 * cos_theta^2 - a * c
#     = cos_theta^2 * semi_axis^2 + sin_theta^2 * cot(beta)^2 * c > 0,
# since `c = (R + Delta) * (R + Delta + 2 * semi_axis) > 0`.
# Which of the two roots is the shock depends on the sign of `a`:
# - For `a > 0`, i.e., `theta < beta` (ray within the Mach cone), both roots are positive.
#   The shock is the smaller root `r_shock = -p / 2 - sqrt((p / 2)^2 - q)`,
#   while the larger one lies on the far branch. For `theta = 0`, we get
#   `r_shock = x_center - semi_axis = R + Delta` and `x_center + semi_axis`.
# - For `a < 0`, i.e., `theta > beta` (ray outside the Mach cone),
#   we have `q < 0`, so the roots have opposite signs.
#   The shock is the positive root `r_shock = -p / 2 + sqrt((p / 2)^2 - q)`,
#   while the negative one points away from the flow.
# In both cases, the other root is `r_other = (x_center * cos_theta + sqrt(D)) / a`.
# Since the product of the two roots is `q` (Vieta), the shock radius can be written for
# both signs of `a` as
#   r_shock = q / r_other = (c / a) / ((x_center * cos_theta + sqrt(D)) / a)
#           = c / (x_center * cos_theta + sqrt(D)).
# In this form, `a` cancels.
# It is thus also valid for `theta = beta`, where the equation is linear (`a = 0`) and its
# solution `r = c / (2 * x_center * cos_theta)` is recovered since then
# `sqrt(D) = x_center * cos_theta`.
# Moreover, it avoids the division by the small `a` close to the Mach angle and the
# cancellation in `x_center * cos_theta - sqrt(D)`, which the p-q formula suffers from.
function radius_shock_billig(theta, mach)
    R = sphere_radius()
    standoff = R * 0.143f0 * exp(3.24f0 / mach^2) # `Delta`, eq. (2)
    radius_curvature = R * 1.143f0 * exp(0.54f0 / (mach - 1)^1.2f0) # `R_c`, eq. (4)
    cot_beta_squared = mach^2 - 1 # `cot(beta)^2` for the Mach angle `beta = asin(1 / mach)`

    # Abbreviations from the derivation above
    semi_axis = radius_curvature * cot_beta_squared
    x_center = R + standoff + semi_axis
    cos_theta, sin_theta = cos(theta), sin(theta)

    # Constant coefficient of the quadratic equation. The leading coefficient `a` vanishes
    # at the Mach angle, so we never divide by it, i.e., we do not form `p` and `q`
    # explicitly, but only use `c = a * q`.
    c = x_center^2 - semi_axis^2

    # Discriminant `D = a^2 * ((p / 2)^2 - q)` in the form without cancellation
    D = cos_theta^2 * semi_axis^2 + sin_theta^2 * cot_beta_squared * c

    # Shock radius `r_shock = q / r_other` with the other root `r_other`, see above.
    # The factors `1 / a` in numerator and denominator cancel.
    return c / (x_center * cos_theta + sqrt(D))
end

# The sphere center is at the origin, and the freestream flows in +x direction, i.e.,
# the domain lies upstream of the sphere at x < 0. The mapping from the reference
# coordinates `(xi, eta, zeta)` in [-1, 1]^3 to the physical coordinates consists of
# the three steps described in the function below.
# In the radial direction, the cells are clustered around the estimated shock position,
# such that only a few cells lie in the freestream upstream of the shock.
function mapping_sphere_front(xi, eta, zeta;
                              mach = 6.8, angle_max = deg2rad(60),
                              fraction_shock_layer = 3 / 4, stretching = 1.5)
    # 1. Angular coordinates `(eta, zeta)` -> unit vector `direction` pointing from the
    #    sphere center into the flow. The stagnation line is the negative x-axis.
    #    We use an equiangular gnomonic projection as for cubed-sphere meshes: `eta` and
    #    `zeta` rotate the direction away from the stagnation line by up to `angle_max`
    #    in the x-y and x-z planes, respectively. The lateral boundaries `eta = +-1` and
    #    `zeta = +-1` are thus planes through the sphere center. The half-angle of the
    #    domain, i.e., the angle between the stagnation line and the lateral boundaries,
    #    is `angle_max` at the centers of the lateral boundaries (60 degrees by default)
    #    and `atan(sqrt(2) * tan(angle_max))` in the diagonal directions
    #    `|eta| = |zeta| = 1`, i.e., at the corners of the square cross section
    #    (about 68 degrees by default).
    #    The sign of the y-component makes the mapping right-handed, i.e., it ensures
    #    a positive Jacobian.
    direction = SVector(-1, -tan(angle_max * eta), tan(angle_max * zeta))
    direction = direction / norm(direction)

    # 2. Angle `theta` between `direction` and the stagnation line, and estimated shock
    #    radius in this direction for the freestream Mach number `mach` from the
    #    correlation of Billig, see `radius_shock_billig` above.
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
    #    is the local distance between the sphere and the estimated shock.
    #    Since the shock position varies smoothly with `theta`, so does the clustering.
    standoff = radius_shock - sphere_radius()

    xi_01 = (xi + 1) / 2
    # On both sides of the shock, `xi_from_shock` in [0, 1] is the distance from the
    # estimated shock in the reference coordinate, rescaled such that it is 0 at the
    # shock and 1 at the sphere or the outer surface, respectively.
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

@inline function initial_condition_mach6_8(x, t,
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
    M = 6.8 # [1]
    v1 = M * a # [m/s]

    return thermo2cons(SVector(V, v1, 0, 0, T), equations)
end

@inline function boundary_condition_supersonic_inflow(u_inner,
                                                      normal_direction::AbstractVector,
                                                      x, t,
                                                      surface_flux_function,
                                                      equations)
    u_boundary = initial_condition_mach6_8(x, t, equations)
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

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_mach6_8, solver;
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

# At Mach 6.8, the internal energy is only a small fraction of the total energy.
# Thus, small undershoots of the total energy at the shock can lead to inadmissible temperatures
# for the non-ideal equation of state, which is only valid for temperatures above 200 K.
# We prevent this by limiting the internal energy relative to its value at the lower
# temperature bound of the polynomial fit (200 K).
# Since the internal energy of a thermally perfect gas depends only on the temperature and
# increases strictly with it, `rho * e_internal >= rho * e_internal(T_min)` is equivalent to
# `T >= T_min`.
# We do not limit the temperature T directly since the Zhang-Shu limiter
# requires the limited quantity to be a concave function of the conserved variables
# `u = (rho, rho * v1, rho * v2, rho * v3, rho * e_total)`:
# - The internal energy `rho * e_internal = rho * e_total - |rho * v|^2 / (2 * rho)` is
#   concave in `u` (for `rho > 0`), since the kinetic energy `|rho * v|^2 / (2 * rho)` is
#   jointly convex in `rho` and `rho * v`, and `rho * e_total` enters linearly.
# - `rho * e_internal(T_min)` is linear in `rho`, so the limited quantity below is concave.
# - In contrast, the temperature is not a concave function of `u`.
#   Moreover, computing it requires a Newton iteration,
#   which may fail for the inadmissible states the limiter is supposed to correct.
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
