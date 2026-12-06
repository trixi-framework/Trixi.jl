# Manufactured solution of the nonconservative linear advection equation with a spatially
# varying velocity stored as auxiliary variables on a curved mesh with the continuous
# Galerkin spectral element method (CGSEM), source terms, and weakly imposed Dirichlet
# boundary conditions, cf.
# examples/p4est_2d_dgsem/elixir_advectionnonconservative_source_terms_nonconforming.jl

using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# semidiscretization of the nonconservative linear advection equation
#   ∂ₜ u + a·∇ u = 0
# with a spatially varying velocity `a`

equations = NonconservativeLinearScalarAdvectionEquation2D()

# Advection velocity with non-vanishing divergence, prescribed at every node of the mesh.
# The auxiliary variables of `NonconservativeLinearScalarAdvectionEquation2D` are the
# components `(a1, a2)` of the advection velocity.
function velocity_variable(x)
    a1 = 1 + 0.5f0 * sinpi(x[2])
    a2 = 0.5f0 + 0.25f0 * cospi(x[2])
    return SVector(a1, a2)
end

function aux_field(x, equations::NonconservativeLinearScalarAdvectionEquation2D)
    return velocity_variable(x)
end

function initial_condition_manufactured(x, t,
                                        equations::NonconservativeLinearScalarAdvectionEquation2D)
    return SVector(1 + 0.5f0 * sinpi(x[1] + x[2] - t))
end

# Source terms for the manufactured solution
#   ∂ₜu + a⋅∇u = s.
# The advection velocity `a` is taken from the auxiliary variables.
@inline function source_terms_manufactured(u, aux, x, t,
                                           equations::NonconservativeLinearScalarAdvectionEquation2D)
    RealT = eltype(x)
    a1, a2 = aux
    # Derivative of the manufactured solution with respect to each spatial coordinate
    du_dx = 0.5f0 * convert(RealT, pi) * cospi(x[1] + x[2] - t)
    du_dt = -du_dx

    return SVector(du_dt + (a1 + a2) * du_dx)
end

initial_condition = initial_condition_manufactured
boundary_conditions = BoundaryConditionDirichlet(initial_condition)

# The physical flux vanishes, so the advection term is discretized only with the
# nonconservative flux. The surface flux enters only through the weakly imposed boundary
# conditions.
surface_flux = (flux_lax_friedrichs, flux_nonconservative_central)
volume_flux = (flux_central, flux_nonconservative_central)
solver = CGSEM(polydeg = 3, surface_flux = surface_flux,
               volume_integral = VolumeIntegralFluxDifferencing(volume_flux))

# Curved mapping of [-1, 1]^2 onto itself with a warped interior
function mapping(xi, eta)
    x = xi + 0.1 * sin(pi * xi) * sin(pi * eta)
    y = eta + 0.1 * sin(pi * xi) * sin(pi * eta)
    return SVector(x, y)
end

# Create a conforming, curved P4estMesh with 2 x 2 trees and 8 x 8 elements
trees_per_dimension = (2, 2)
mesh = P4estMesh(trees_per_dimension, polydeg = 3, mapping = mapping,
                 initial_refinement_level = 2, periodicity = false)

# The `aux_field` is required since `equations` has auxiliary variables. They are
# evaluated once at all nodes.
semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    source_terms = source_terms_manufactured,
                                    boundary_conditions, aux_field)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 0.5)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(interval = 100,
                                     save_initial_solution = true,
                                     save_final_solution = true)

stepsize_callback = StepsizeCallback(cfl = 1.0)

callbacks = CallbackSet(summary_callback,
                        analysis_callback, alive_callback,
                        save_solution,
                        stepsize_callback)

###############################################################################
# run the simulation

sol = solve(ode,
            CarpenterKennedy2N54(williamson_condition = false, thread = Trixi.Threaded());
            dt = 1, # solve needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks);
