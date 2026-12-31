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

@inline function flux(u, gradients, model_vars, orientation::Integer,
                      equations::DiffusionModelLaplacian)
    equations_parabolic = base_equations(equations)
    viscosity = model_vars[1]
    return flux(u, gradients, orientation,
                viscosity + diffusivities(u, equations_parabolic), equations_parabolic)
end

# Compute the artificial viscosity of `model.viscosity` at all nodes, see
# `ViscosityIndicatorWithScaling`. Here, `u` are the conservative variables,
# `u_transformed` are the gradient variables of the wrapped equations, and `gradients`
# are their gradients.
function calc_model_vars!(model_vars, u, u_transformed, gradients, t,
                          model::DiffusionModelLaplacian,
                          mesh, dg, cache)
    @unpack equations, indicator, viscosity_scaling, scaling_function = model.viscosity
    equations_parabolic = base_equations(model)

    alpha = indicator(u, mesh, equations, dg, cache)

    @threaded for element in eachelement(dg, cache)
        max_speed = zero(eltype(u))
        for node in eachnodeindex(mesh, dg)
            u_node = get_node_vars(u, equations, dg, Tuple(node)..., element)
            max_speed = max(max_speed, maximum(max_abs_speeds(u_node, equations)))
        end

        h = element_length(element, mesh, dg, cache)
        viscosity_element = alpha[element] * viscosity_scaling * max_speed * h /
                            polydeg(dg)
        for node in eachnodeindex(mesh, dg)
            u_transformed_node = get_node_vars(u_transformed, equations_parabolic, dg,
                                               Tuple(node)..., element)
            gradients_node = map(gradients) do gradients_direction
                return get_node_vars(gradients_direction, equations_parabolic, dg,
                                     Tuple(node)..., element)
            end
            viscosity = viscosity_element *
                        scaling_function(u_transformed_node, gradients_node,
                                         equations_parabolic)
            model_vars[1, node, element] = viscosity
        end
    end

    return nothing
end
end # @muladd
