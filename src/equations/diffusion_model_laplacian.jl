# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    DiffusionModelLaplacian(equations_parabolic, viscosity)

Diffusion model adding the artificial viscosity ``\nu`` computed by `viscosity` (e.g.,
[`ViscosityIndicator`](@ref)) to the diffusivity ``\kappa`` of Laplacian diffusion terms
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
struct DiffusionModelLaplacian{NDIMS, NVARS, GradientVariables,
                               EquationsParabolic <:
                               AbstractEquationsParabolic{NDIMS, NVARS,
                                                          GradientVariables},
                               Viscosity} <:
       AbstractDiffusionModel{NDIMS, NVARS, GradientVariables}
    equations_parabolic::EquationsParabolic
    viscosity::Viscosity

    function DiffusionModelLaplacian(equations_parabolic::AbstractEquationsParabolic{NDIMS,
                                                                                     NVARS,
                                                                                     GradientVariables},
                                     viscosity) where {NDIMS, NVARS, GradientVariables}
        # A sum of diffusion models has several parabolic fluxes, which cannot be
        # expressed by modifying the diffusion coefficients of one of them
        if equations_parabolic isa DiffusionModelSum
            throw(ArgumentError("`DiffusionModelLaplacian` cannot wrap a `DiffusionModelSum`. " *
                                "Wrap a member of the `DiffusionModelSum` instead."))
        end
        # The diffusion coefficients of the innermost equations are modified
        BaseEquationsType = AbstractLaplaceDiffusion
        equations_base = base_equations(equations_parabolic)
        if !(equations_base isa BaseEquationsType)
            throw(ArgumentError("`DiffusionModelLaplacian` cannot modify the diffusion " *
                                "coefficients of `$(nameof(typeof(equations_base)))`."))
        end
        if nauxvariables(equations_base) > 0
            throw(ArgumentError("`DiffusionModelLaplacian` does not support auxiliary " *
                                "variables."))
        end
        return new{NDIMS, NVARS, GradientVariables, typeof(equations_parabolic),
                   typeof(viscosity)}(equations_parabolic, viscosity)
    end
end

# The model variable is the artificial viscosity
@inline nmodelvars(::DiffusionModelLaplacian) = 1

@inline function diffusivities(u, model_vars::Tuple,
                               equations::DiffusionModelLaplacian)
    viscosity = first(model_vars)[1]
    return viscosity +
           diffusivities(u, Base.tail(model_vars), inner_equations(equations))
end
end # @muladd
