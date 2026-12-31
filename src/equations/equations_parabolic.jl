"""
    gradient_variable_transformation(equations::AbstractEquationsParabolic)

Return the mapping from conservative variables to the variables in which parabolic
gradients are computed. Defaults to [`cons2cons`](@ref), may be specialized to [`cons2prim`](@ref)
or [`cons2entropy`](@ref) depending on the equation and type of `gradient_variables`.
"""
gradient_variable_transformation(::AbstractEquationsParabolic) = cons2cons

# By default, the gradients are taken with respect to the conservative variables.
# this is reflected by the type parameter `GradientVariablesConservative` in the abstract
# type `AbstractEquationsParabolic{NDIMS, NVARS, GradientVariablesConservative}`.
struct GradientVariablesConservative end

"""
    diffusivities(u, equations_parabolic::AbstractEquationsParabolic)

Return the diffusion coefficients used by the parabolic flux of `equations_parabolic`
at a node, e.g., a scalar diffusivity for [`LaplaceDiffusion2D`](@ref) or an `SVector`
of the dynamic viscosity and the thermal conductivity for
[`CompressibleNavierStokesDiffusion2D`](@ref). Here, `u` are the variables specified
by [`gradient_variable_transformation`](@ref).

The parabolic flux can be evaluated with other coefficients by calling
`flux(u, gradients, orientation, diffusivities, equations_parabolic)`. The method
`flux(u, gradients, orientation, equations_parabolic)` is equivalent to passing
`diffusivities(u, equations_parabolic)`.

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
function diffusivities end

include("laplace_diffusion.jl")

include("laplace_diffusion_entropy_variables.jl")

include("linear_diffusion_equation.jl")

include("compressible_navier_stokes.jl")

include("visco_resistive_mhd_2d.jl")

include("diffusion_models.jl")
