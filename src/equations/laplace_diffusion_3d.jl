@doc raw"""
    LaplaceDiffusion3D(diffusivity, equations)

`LaplaceDiffusion3D` represents a scalar diffusion term ``\nabla \cdot (\kappa\nabla u))``
with diffusivity ``\kappa`` applied to each solution component defined by `equations`.
"""
struct LaplaceDiffusion3D{E, N, T} <: AbstractLaplaceDiffusion{3, N}
    diffusivity::T
    equations_hyperbolic::E
end

function LaplaceDiffusion3D(diffusivity, equations_hyperbolic)
    return LaplaceDiffusion3D{typeof(equations_hyperbolic),
                              nvariables(equations_hyperbolic),
                              typeof(diffusivity)}(diffusivity, equations_hyperbolic)
end

# Together with our specialization of `Adapt.adapt_structure`,
# this allows to move semidiscretizations and their components including
# the equations to GPUs and adapt the floating point type, e.g.,
# to `Float32` to improve performance on GPUs.
function Base.similar(equations::LaplaceDiffusion3D, ::Type{NewRealT}) where {NewRealT}
    diffusivity = equations.diffusivity isa AbstractFloat ?
                  convert(NewRealT, equations.diffusivity) : equations.diffusivity
    return LaplaceDiffusion3D(diffusivity,
                              similar(equations.equations_hyperbolic, NewRealT))
end

function varnames(variable_mapping, equations_parabolic::LaplaceDiffusion3D)
    return varnames(variable_mapping, equations_parabolic.equations_hyperbolic)
end

function auxvarnames(equations_parabolic::LaplaceDiffusion3D)
    return auxvarnames(equations_parabolic.equations_hyperbolic)
end

# The diffusion receives the auxiliary variables of the hyperbolic equations but does not
# depend on them
@inline function nauxvariables(equations_parabolic::LaplaceDiffusion3D)
    return nauxvariables(equations_parabolic.equations_hyperbolic)
end

# no orientation specified since the flux is vector-valued
@inline function flux(u, gradients, orientation::Integer, diffusivity,
                      equations_parabolic::LaplaceDiffusion3D)
    dudx, dudy, dudz = gradients
    if orientation == 1
        return SVector(diffusivity * dudx)
    elseif orientation == 2
        return SVector(diffusivity * dudy)
    else  # if orientation == 3
        return SVector(diffusivity * dudz)
    end
end

# Version for equations with auxiliary variables. The `gradients` are restricted to
# tuples to distinguish this method from the one taking the diffusivity as an argument,
# which has the same number of arguments.
@inline function flux(u, aux, gradients::Tuple, orientation::Integer,
                      equations_parabolic::LaplaceDiffusion3D)
    return flux(u, gradients, orientation, equations_parabolic)
end

# TODO: parabolic; should this remain in the equations file, be moved to solvers, or live in the elixir?
# The penalization depends on the solver, but also depends explicitly on physical parameters,
# and would probably need to be specialized for every different equation.
function penalty(u_outer, u_inner, inv_h, equations_parabolic::LaplaceDiffusion3D,
                 dg::ParabolicFormulationLocalDG)
    return dg.penalty_parameter * (u_outer - u_inner) * equations_parabolic.diffusivity
end

# General Dirichlet and Neumann boundary condition functions are defined in `src/equations/laplace_diffusion_1d.jl`.
