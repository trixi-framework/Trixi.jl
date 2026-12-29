#src # Adding source terms
using Test: @test

# Balance laws extend conservation laws by a right-hand side, the *source terms*,
# ```math
# \partial_t u(t,x) + \partial_x f(u(t,x)) = s(u(t,x), x, t),
# ```
# which model, e.g., reactions, damping, or gravity. This tutorial shows how to add
# source terms to a simulation, using gravity in the compressible Euler equations
# as example.

# ## The interface of source terms

# Source terms are passed to a semidiscretization such as [`SemidiscretizationHyperbolic`](@ref)
# via the keyword argument `source_terms` (default: `nothing`) as a function
# `source_terms(u, x, t, equations)`. Here, `u` contains the conserved variables and `x` the
# coordinates of a single node. The function must return an `SVector` with
# `nvariables(equations)` entries, even for scalar equations. Trixi.jl evaluates it at every
# node and adds the result to the right-hand side.

# ## Gravity in the compressible Euler equations

# We consider a column of air of height $1\,\mathrm{km}$ in SI units, where the coordinate
# $x$ is the height. Gravity with acceleration $g = 9.81\,\mathrm{m/s^2}$ acts in negative
# $x$-direction and adds the source terms $(0, -\rho g, -\rho v g)$ to the equations for
# the conserved variables $(\rho, \rho v, \rho e)$.

using OrdinaryDiffEqLowStorageRK
using Trixi

equations = CompressibleEulerEquations1D(1.4)

gravitational_acceleration() = 9.81 # m/s^2

function source_terms_gravity(u, x, t, equations::CompressibleEulerEquations1D)
    rho, rho_v1, _ = u
    g = gravitational_acceleration()
    return SVector(zero(rho), -rho * g, -rho_v1 * g)
end

# We define physical parameters as functions instead of non-constant globals, which cause
# type instabilities, or `const`s, which cannot be redefined when the file is included again.

# As initial condition, we use an isothermal atmosphere at rest with temperature
# $T = 288\,\mathrm{K}$ and specific gas constant $R = 287\,\mathrm{J/(kg\,K)}$. It is in
# hydrostatic equilibrium, i.e., the pressure gradient balances gravity, so the exact
# solution does not change in time.

gas_constant() = 287.0 # J/(kg K)
temperature() = 288.0 # K

function initial_condition_isothermal_atmosphere(x, t,
                                                 equations::CompressibleEulerEquations1D)
    rho0 = 1.225 # kg/m^3, density at x = 0
    rho = rho0 *
          exp(-gravitational_acceleration() * x[1] / (gas_constant() * temperature()))
    p = rho * gas_constant() * temperature()
    return prim2cons(SVector(rho, 0.0, p), equations)
end

# The rest of the setup is standard; only the keyword argument `source_terms` is new.
# At the bottom and top, we impose the exact solution with Dirichlet boundary conditions.

# dimensions in meter
mesh = TreeMesh(0.0, 1000.0, initial_refinement_level = 4, periodicity = false)
solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)

boundary_conditions = BoundaryConditionDirichlet(initial_condition_isothermal_atmosphere)

semi = SemidiscretizationHyperbolic(mesh, equations,
                                    initial_condition_isothermal_atmosphere, solver;
                                    source_terms = source_terms_gravity,
                                    boundary_conditions)

tspan = (0.0, 10.0) # s
ode = semidiscretize(semi, tspan)

analysis_callback = AnalysisCallback(semi, interval = 100)
stepsize_callback = StepsizeCallback(cfl = 0.8)
callbacks = CallbackSet(analysis_callback, stepsize_callback)

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1.0, # overwritten by the `stepsize_callback`
            ode_default_options()..., callback = callbacks);

# The atmosphere does not stay exactly at rest, since the discrete pressure gradient and
# the discrete source terms do not balance exactly. The spurious velocity (in m/s) is small
# for this setup, but it is not zero.

pd = PlotData1D(sol; solution_variables = cons2prim)
max_velocity = maximum(abs, pd.data[:, 2])
@test max_velocity < 1.0e-6

# Thus, this discretization is *not well-balanced*: adding the source terms alone does not
# preserve the hydrostatic equilibrium up to machine precision. For atmospheric applications
# requiring well-balanced schemes, see [TrixiAtmo.jl](https://github.com/trixi-framework/TrixiAtmo.jl).

# Without the source terms, nothing balances the pressure gradient and the air
# starts to move with velocities of several m/s.

semi_no_gravity = SemidiscretizationHyperbolic(mesh, equations,
                                               initial_condition_isothermal_atmosphere,
                                               solver; boundary_conditions)
ode_no_gravity = semidiscretize(semi_no_gravity, tspan)
sol_no_gravity = solve(ode_no_gravity, CarpenterKennedy2N54(williamson_condition = false);
                       dt = 1.0, ode_default_options()...,
                       callback = StepsizeCallback(cfl = 0.8));

pd_no_gravity = PlotData1D(sol_no_gravity; solution_variables = cons2prim)
max_velocity_no_gravity = maximum(abs, pd_no_gravity.data[:, 2])
@test max_velocity_no_gravity > 1

# ## Further reading

# - Pre-defined source terms such as [`source_terms_convergence_test`](@ref) are listed in
#   the [API reference](@ref "Trixi.jl API"). Together with
#   [`initial_condition_convergence_test`](@ref), they define manufactured solutions used
#   to verify the order of accuracy with [`convergence_test`](@ref), e.g., in
#   [`elixir_euler_source_terms.jl`](https://github.com/trixi-framework/Trixi.jl/blob/main/examples/tree_1d_dgsem/elixir_euler_source_terms.jl).
# - Gravity in 2D, implemented as a callable struct: [`elixir_euler_warm_bubble.jl`](https://github.com/trixi-framework/Trixi.jl/blob/main/examples/structured_2d_dgsem/elixir_euler_warm_bubble.jl).
# - Gradient-dependent source terms: [parabolic source terms](@ref parabolic_source_terms).
# - Coupling additional equations: [custom semidiscretizations](@ref custom_semidiscretization).

# ## Package versions

# These results were obtained using the following versions.

using InteractiveUtils
versioninfo()

using Pkg
Pkg.status(["Trixi", "OrdinaryDiffEqLowStorageRK"],
           mode = PKGMODE_MANIFEST)
