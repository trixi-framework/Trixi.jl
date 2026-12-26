#src # Adding source terms
using Test: @test #src

# Balance laws extend conservation laws by a right-hand side, the *source terms*,
# ```math
# \partial_t u(t,x) + \partial_x f(u(t,x)) = s(u(t,x), x, t),
# ```
# which model, e.g., reactions, damping, or gravity. This tutorial shows how to add
# source terms to a simulation and how to use them to verify the order of accuracy of
# a scheme with the method of manufactured solutions.

# ## The interface of source terms

# Source terms are passed to a semidiscretization such as [`SemidiscretizationHyperbolic`](@ref)
# via the keyword argument `source_terms` (default: `nothing`) as a function
# `source_terms(u, x, t, equations)`. Here, `u` contains the conserved variables and `x` the
# coordinates of a single node. The function must return an `SVector` with
# `nvariables(equations)` entries, even for scalar equations. Trixi.jl evaluates it at every
# node and adds the result to the right-hand side.

# ## A physical source term: damped linear advection

# We consider linear advection with damping in the periodic domain $[-1, 1]$,
# ```math
# \partial_t u(t,x) + a \partial_x u(t,x) = -k u(t,x),
# ```
# with $a = 1$ and $k = 0.5$. For $u(0,x) = \sin(\pi x)$, the exact solution is
# $u(t,x) = \exp(-k t) \sin(\pi (x - a t))$.

using OrdinaryDiffEqLowStorageRK
using Trixi

advection_velocity = 1.0
equations = LinearScalarAdvectionEquation1D(advection_velocity)

# The [`AnalysisCallback`](@ref) uses the initial condition as reference solution,
# so we implement the exact solution for all times $t$.

const damping_coefficient = 0.5

function initial_condition_damped_wave(x, t, equations::LinearScalarAdvectionEquation1D)
    a = equations.advection_velocity[1]
    return SVector(exp(-damping_coefficient * t) * sinpi(x[1] - a * t))
end

# We make `damping_coefficient` a constant, since non-constant globals cause type
# instabilities; a [closure](https://docs.julialang.org/en/v1/manual/functions/#Anonymous-Functions)
# works as well.

function source_terms_damping(u, x, t, equations::LinearScalarAdvectionEquation1D)
    return SVector(-damping_coefficient * u[1])
end

# The rest of the setup is standard; only the keyword argument `source_terms` is new.

mesh = TreeMesh(-1.0, 1.0, initial_refinement_level = 4, periodicity = true)
solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_damped_wave,
                                    solver;
                                    source_terms = source_terms_damping,
                                    boundary_conditions = boundary_condition_periodic)

tspan = (0.0, 2.0)
ode = semidiscretize(semi, tspan)

analysis_callback = AnalysisCallback(semi, interval = 100)
stepsize_callback = StepsizeCallback(cfl = 0.8)
callbacks = CallbackSet(analysis_callback, stepsize_callback)

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1.0, # overwritten by the `stepsize_callback`
            ode_default_options()..., callback = callbacks);

# The error is small, and the maximum has decayed to about $\exp(-k t) \approx 0.37$.

error_damped = analysis_callback(sol).l2 |> first
@test error_damped < 1.0e-4 #src
#-
maximum(sol.u[end])
@test isapprox(maximum(sol.u[end]), exp(-0.5 * 2.0), rtol = 1.0e-2) #src

# ## Source terms for systems of equations

# For systems, the `SVector` has one entry per conserved variable. Constant gravity $g$
# in negative $x$-direction adds $(0, -\rho g, -\rho v g)$ to the 1D compressible Euler
# equations.

const gravitational_acceleration = 1.0

function source_terms_gravity(u, x, t, equations::CompressibleEulerEquations1D)
    rho, rho_v1, _ = u
    g = gravitational_acceleration
    return SVector(zero(rho), -rho * g, -rho_v1 * g)
end

equations_euler = CompressibleEulerEquations1D(1.4)
u = prim2cons(SVector(2.0, 0.5, 1.0), equations_euler)
source_terms_gravity(u, SVector(0.0), 0.0, equations_euler)
s_gravity = source_terms_gravity(u, SVector(0.0), 0.0, equations_euler) #src
@test isapprox(s_gravity, SVector(0.0, -2.0, -1.0)) #src

# Pre-defined source terms such as [`source_terms_convergence_test`](@ref) are listed in
# the [API reference](@ref "Trixi.jl API").

# ## The method of manufactured solutions

# To verify a scheme, we choose a smooth function $u_*$ and define the source term as the
# residual $s = \partial_t u_* + \partial_x f(u_*)$, so that $u_*$ is an exact solution.
# Note that $s$ depends only on `x` and `t`, not on the numerical solution `u`.
# For Burgers' equation with $u_*(t,x) = 2 + \sin(2 \pi (x - t))$, this gives
# ```math
# s(x, t) = 2 \pi \cos(2 \pi (x - t)) \bigl(1 + \sin(2 \pi (x - t))\bigr).
# ```

equations_burgers = InviscidBurgersEquation1D()

function initial_condition_manufactured(x, t, equations::InviscidBurgersEquation1D)
    return SVector(2 + sinpi(2 * (x[1] - t)))
end

function source_terms_manufactured(u, x, t, equations::InviscidBurgersEquation1D)
    s = 2 * pi * cospi(2 * (x[1] - t)) * (1 + sinpi(2 * (x[1] - t)))
    return SVector(s)
end

# For polynomials of degree $N$, the error should decrease with order $N + 1$.
# We compute the errors on a sequence of refined meshes.

function compute_error_manufactured(initial_refinement_level; polydeg = 3)
    mesh = TreeMesh(0.0, 1.0; initial_refinement_level, periodicity = true)
    solver = DGSEM(; polydeg, surface_flux = flux_lax_friedrichs)
    semi = SemidiscretizationHyperbolic(mesh, equations_burgers,
                                        initial_condition_manufactured, solver;
                                        source_terms = source_terms_manufactured,
                                        boundary_conditions = boundary_condition_periodic)
    ode = semidiscretize(semi, (0.0, 0.5))

    analysis_callback = AnalysisCallback(semi, interval = 1000)
    stepsize_callback = StepsizeCallback(cfl = 0.8)
    callbacks = CallbackSet(analysis_callback, stepsize_callback)

    sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false); dt = 1.0,
                ode_default_options()..., callback = callbacks)
    return first(analysis_callback(sol).l2)
end

errors = [compute_error_manufactured(level) for level in 2:5]

# Each refinement halves the mesh size, so the experimental order of convergence (EOC)
# is the base-2 logarithm of consecutive error ratios. It approaches $N + 1 = 4$.
# If the source term were wrong, the errors would stagnate instead.

eocs = log2.(errors[1:(end - 1)] ./ errors[2:end])
@test all(eocs .> 3.5) #src

# [`convergence_test`](@ref) automates such studies for elixirs, e.g.,
# `convergence_test(joinpath(examples_dir(), "tree_1d_dgsem", "elixir_euler_source_terms.jl"), 3)`.
# Many elixirs with `source_terms` or `convergence` in their names use this approach.
# For non-periodic domains, impose the manufactured solution with
# [`BoundaryConditionDirichlet`](@ref).

# ## Further reading

# - Gradient-dependent source terms: [parabolic source terms](@ref parabolic_source_terms).
# - Coupling additional equations: [custom semidiscretizations](@ref custom_semidiscretization).

# ## Package versions

# These results were obtained using the following versions.

using InteractiveUtils
versioninfo()

using Pkg
Pkg.status(["Trixi", "OrdinaryDiffEqLowStorageRK"],
           mode = PKGMODE_MANIFEST)
