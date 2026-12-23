# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    DiffusionModelLaplacian(equations_parabolic, viscosity)

Diffusion model adding the artificial viscosity ``\nu`` computed by `viscosity` (e.g.,
[`ViscosityIndicatorWithScaling`](@ref)) to the diffusivity ``\kappa`` of Laplacian diffusion terms
`equations_parabolic` such as [`LaplaceDiffusion2D`](@ref) or
[`LaplaceDiffusionEntropyVariables2D`](@ref), e.g.,
```math
\nabla \cdot ((\kappa + \nu) \nabla u).
```
The diffusivity ``\kappa`` of `equations_parabolic` may be zero.

Since the same viscosity is applied to all variables, the artificial viscosity also
adds a diffusive mass flux, which is in general not zero at wall boundaries.

See [`AbstractDiffusionModel`](@ref) for the restrictions of the current implementation.

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
struct DiffusionModelLaplacian{NDIMS, NVARS,
                               EquationsParabolic <:
                               AbstractLaplaceDiffusion{NDIMS, NVARS},
                               Viscosity} <:
       AbstractDiffusionModel{NDIMS, NVARS, GradientVariablesConservative}
    equations_parabolic::EquationsParabolic
    viscosity::Viscosity

    function DiffusionModelLaplacian(equations_parabolic::AbstractLaplaceDiffusion{NDIMS,
                                                                                   NVARS},
                                     viscosity) where {NDIMS, NVARS}
        if nauxvariables(equations_parabolic) > 0
            throw(ArgumentError("`DiffusionModelLaplacian` does not support auxiliary " *
                                "variables."))
        end
        return new{NDIMS, NVARS, typeof(equations_parabolic),
                   typeof(viscosity)}(equations_parabolic, viscosity)
    end
end

# The model variable is the artificial viscosity
@inline nmodelvars(::DiffusionModelLaplacian) = 1

@inline function diffusivities(u, model_vars, equations::DiffusionModelLaplacian)
    viscosity = model_vars[1]
    return viscosity + diffusivities(u, base_equations(equations))
end

# The model variable is the artificial viscosity
function calc_model_vars!(model_vars, u, u_transformed, gradients, t,
                          model::DiffusionModelLaplacian, mesh, dg, cache)
    calc_viscosity!(model_vars, u, u_transformed, gradients, t, model.viscosity,
                    mesh, base_equations(model), dg, cache)
    return nothing
end
end # @muladd
