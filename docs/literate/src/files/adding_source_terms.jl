#src # Adding source terms
using Test: @test #src

# Many problems of interest are not pure conservation laws but balance laws of the form
# ```math
# \partial_t u(t,x) + \partial_x f(u(t,x)) = s(u(t,x), x, t),
# ```
# where the right-hand side $s$ models, e.g., reactions, damping, gravity, or other
# external forces. In Trixi.jl, such right-hand sides are called *source terms*.
# This tutorial explains how to add source terms to a simulation, how to write
# your own source term function, and how source terms are used to verify the
# order of accuracy of a scheme with the method of manufactured solutions.

# ## The interface of source terms

# Source terms are passed to a semidiscretization such as [`SemidiscretizationHyperbolic`](@ref)
# via the keyword argument `source_terms`. The default value `nothing` means that no
# source terms are used. Otherwise, `source_terms` must be a function with the signature
# ```julia
# source_terms(u, x, t, equations)
# ```
# where
# - `u` contains the conserved variables at a single node (an `SVector` of length
#   `nvariables(equations)`),
# - `x` contains the coordinates of this node (an `SVector` of length
#   `ndims(equations)`),
# - `t` is the current time, and
# - `equations` are the equations passed to the semidiscretization.
#
# The function must return the value of the source term at this node as an `SVector`
# with `nvariables(equations)` entries, one for each conserved variable - even for
# scalar equations. Trixi.jl evaluates this function at every node of the mesh and adds
# the result to the right-hand side of the semidiscretization, i.e., the source terms
# are discretized pointwise (collocation).

# ## A physical source term: damped linear advection

# As a first example, we consider the linear advection equation with a damping term
# ```math
# \partial_t u(t,x) + a \partial_x u(t,x) = -k u(t,x)
# ```
# with advection velocity $a = 1$ and damping coefficient $k = 0.5$ in the periodic
# domain $[-1, 1]$. For the initial condition $u(0,x) = \sin(\pi x)$, the exact solution
# is $u(t,x) = \exp(-k t) \sin(\pi (x - a t))$, i.e., the initial profile is transported
# and damped exponentially in time.

using OrdinaryDiffEqLowStorageRK
using Trixi

advection_velocity = 1.0
equations = LinearScalarAdvectionEquation1D(advection_velocity)

# Trixi.jl uses the initial condition also as reference solution to compute errors
# in the [`AnalysisCallback`](@ref). Thus, we implement the exact solution for all
# times $t$.

const damping_coefficient = 0.5

function initial_condition_damped_wave(x, t, equations::LinearScalarAdvectionEquation1D)
    a = equations.advection_velocity[1]
    return SVector(exp(-damping_coefficient * t) * sinpi(x[1] - a * t))
end

# The source term only depends on the solution `u` itself. Note that we wrap the
# result in an `SVector`. We use a constant global `damping_coefficient` since
# non-constant global variables cause type instabilities and can slow down
# the simulation significantly. Alternatively, parameters can be captured in a
# [closure](https://docs.julialang.org/en/v1/manual/functions/#Anonymous-Functions).

function source_terms_damping(u, x, t, equations::LinearScalarAdvectionEquation1D)
    return SVector(-damping_coefficient * u[1])
end

# Next, we set up the mesh, the solver, and the semidiscretization as usual and pass
# the source terms via the keyword argument `source_terms`.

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

# The error with respect to the exact solution is small, i.e., the source term
# is taken into account correctly.

error_damped = analysis_callback(sol).l2 |> first
@test error_damped < 1.0e-4 #src

# The maximum of the numerical solution has decayed to approximately
# $\exp(-k t) \approx 0.37$ at the final time $t = 2$.

maximum(sol.u[end])
@test isapprox(maximum(sol.u[end]), exp(-0.5 * 2.0), rtol = 1.0e-2) #src

# ## Source terms for systems of equations

# For systems of equations, the returned `SVector` contains one entry per conserved
# variable. For example, a constant gravitational acceleration $g$ acting in negative
# $x$-direction adds the source terms $(0, -\rho g, -\rho v g)$ to the right-hand side
# of the 1D compressible Euler equations with conserved variables
# $(\rho, \rho v, \rho e)$.

const gravitational_acceleration = 1.0

function source_terms_gravity(u, x, t, equations::CompressibleEulerEquations1D)
    rho, rho_v1, _ = u
    g = gravitational_acceleration
    return SVector(zero(rho), -rho * g, -rho_v1 * g)
end

# We can evaluate this function at a single state to check that it returns
# one value per conserved variable.

equations_euler = CompressibleEulerEquations1D(1.4)
u = prim2cons(SVector(2.0, 0.5, 1.0), equations_euler) # density, velocity, pressure
source_terms_gravity(u, SVector(0.0), 0.0, equations_euler)
s_gravity = source_terms_gravity(u, SVector(0.0), 0.0, equations_euler) #src
@test isapprox(s_gravity, SVector(0.0, -2.0, -1.0)) #src

# This function can be passed as `source_terms` to a semidiscretization of the
# compressible Euler equations in the same way as above. Trixi.jl already contains
# some pre-defined source terms; their names start with `source_terms_`, e.g.,
# [`source_terms_convergence_test`](@ref) or [`source_terms_harmonic`](@ref).
# You can find all of them in the [API reference](@ref "Trixi.jl API").

# ## The method of manufactured solutions

# Source terms are also an important tool to verify the implementation of a numerical
# method, since they allow us to create problems with a known smooth solution for
# (almost) any set of equations. This approach is called the
# *method of manufactured solutions (MMS)*: we choose a smooth function $u_*(t, x)$,
# insert it into the PDE, and define the source term as the residual
# ```math
# s(x, t) = \partial_t u_*(t,x) + \partial_x f(u_*(t,x)).
# ```
# By construction, $u_*$ is a solution of the balance law with this source term.
# Note that the source term is computed from the manufactured solution $u_*$, i.e., it
# depends only on `x` and `t` but not on the numerical solution `u`.

# As an example, we consider the inviscid Burgers' equation with flux $f(u) = u^2 / 2$
# and the manufactured solution
# ```math
# u_*(t,x) = 2 + \sin(2 \pi (x - t)).
# ```
# Inserting $u_*$ into the PDE yields the source term
# ```math
# s(x, t) = \partial_t u_* + u_* \partial_x u_* = 2 \pi \cos(2 \pi (x - t)) \bigl(1 + \sin(2 \pi (x - t))\bigr).
# ```

equations_burgers = InviscidBurgersEquation1D()

function initial_condition_manufactured(x, t, equations::InviscidBurgersEquation1D)
    return SVector(2 + sinpi(2 * (x[1] - t)))
end

function source_terms_manufactured(u, x, t, equations::InviscidBurgersEquation1D)
    s = 2 * pi * cospi(2 * (x[1] - t)) * (1 + sinpi(2 * (x[1] - t)))
    return SVector(s)
end

# Since the manufactured solution is smooth, the error should decrease with the
# experimental order of convergence (EOC) $N + 1$ for polynomials of degree $N$
# when refining the mesh. We check this by running the simulation on a sequence
# of meshes. Each refinement halves the mesh size, so the EOC is the base-2
# logarithm of the ratio of the errors on two consecutive meshes.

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

    sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
                dt = 1.0, # overwritten by the `stepsize_callback`
                ode_default_options()..., callback = callbacks)
    return first(analysis_callback(sol).l2)
end

errors = [compute_error_manufactured(level) for level in 2:5]

#-
eocs = log2.(errors[1:(end - 1)] ./ errors[2:end])
@test all(eocs .> 3.5) #src

# The EOCs approach the expected value $N + 1 = 4$. If the source term contained an
# error, the numerical solution would converge to a different function and the errors
# would stagnate instead.

# Trixi.jl provides the function [`convergence_test`](@ref) to automate such
# convergence studies for elixirs. For example, the elixir
# [`elixir_euler_source_terms.jl`](https://github.com/trixi-framework/Trixi.jl/blob/main/examples/tree_1d_dgsem/elixir_euler_source_terms.jl)
# uses the pre-defined manufactured solution [`initial_condition_convergence_test`](@ref)
# together with [`source_terms_convergence_test`](@ref) for the compressible Euler equations.
# A convergence study with three refinement levels can be run via
# ```julia
# convergence_test(joinpath(examples_dir(), "tree_1d_dgsem", "elixir_euler_source_terms.jl"), 3)
# ```
# which prints the errors and EOCs of all conserved variables. Many of the elixirs in the
# [`examples/`](https://github.com/trixi-framework/Trixi.jl/blob/main/examples/) folder
# whose names contain `source_terms` or `convergence` follow this approach.
#
# If the domain is not periodic, the manufactured solution can also be used to impose
# boundary conditions, e.g., via [`BoundaryConditionDirichlet`](@ref) with
# `initial_condition_manufactured` as boundary value function.

# ## Further reading

# - Source terms that depend on gradients of the solution are described in the tutorial
#   on [parabolic source terms](@ref parabolic_source_terms).
# - Source terms can also be used to couple additional equations, as shown in the tutorial
#   on [custom semidiscretizations](@ref custom_semidiscretization).

# ## Package versions

# These results were obtained using the following versions.

using InteractiveUtils
versioninfo()

using Pkg
Pkg.status(["Trixi", "OrdinaryDiffEqLowStorageRK"],
           mode = PKGMODE_MANIFEST)
