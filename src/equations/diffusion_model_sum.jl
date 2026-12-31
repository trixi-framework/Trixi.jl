# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    DiffusionModelSum(equations_parabolic...)

Sum of the parabolic terms of several parabolic equations, each of which can be wrapped
by a diffusion model (see [`AbstractDiffusionModel`](@ref)), e.g., the compressible
Navier-Stokes equations and an artificial viscosity of Laplacian type,
```julia
equations_navier_stokes = CompressibleNavierStokesDiffusion2D(equations; mu, Prandtl,
                                                              gradient_variables = GradientVariablesEntropy())
equations_laplace = LaplaceDiffusionEntropyVariables2D(0.0, equations)
equations_parabolic = DiffusionModelSum(equations_navier_stokes,
                                        DiffusionModelLaplacian(equations_laplace,
                                                                viscosity))
```
The parabolic fluxes of all members are added. In contrast to a single diffusion model,
which modifies the diffusion coefficients of one parabolic flux, the members can
have parabolic fluxes of different forms.

The gradients are computed only once. Thus, all members must use the same gradient
variables, see [`gradient_variable_transformation`](@ref). Everything but the parabolic
fluxes (e.g., the names of the variables, the boundary conditions, which are applied to
the sum of the fluxes, and the time step restriction of the [`StepsizeCallback`](@ref))
is determined by the first member.

See [`AbstractDiffusionModel`](@ref) for the restrictions of the current implementation.

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
struct DiffusionModelSum{NDIMS, NVARS, GradientVariables,
                         Models <:
                         Tuple{AbstractEquationsParabolic{NDIMS, NVARS,
                                                          GradientVariables},
                               Vararg{AbstractEquationsParabolic{NDIMS, NVARS}}}} <:
       AbstractDiffusionModel{NDIMS, NVARS, GradientVariables}
    models::Models

    function DiffusionModelSum(models::Vararg{AbstractEquationsParabolic})
        model_first = first(models)
        transformation = gradient_variable_transformation(model_first)
        for model in models
            if model isa DiffusionModelSum
                throw(ArgumentError("A `DiffusionModelSum` cannot be a member of a " *
                                    "`DiffusionModelSum`."))
            end
            if ndims(model) != ndims(model_first) ||
               nvariables(model) != nvariables(model_first)
                throw(ArgumentError("All members of a `DiffusionModelSum` must have " *
                                    "the same number of dimensions and variables."))
            end
            # The gradients are computed once for all members
            if gradient_variable_transformation(model) !== transformation
                throw(ArgumentError("All members of a `DiffusionModelSum` must use the " *
                                    "same gradient variables, but " *
                                    "`$(nameof(typeof(base_equations(model))))` uses " *
                                    "`$(gradient_variable_transformation(model))` " *
                                    "instead of `$transformation`."))
            end
            if nauxvariables(model) > 0
                throw(ArgumentError("`DiffusionModelSum` does not support auxiliary " *
                                    "variables."))
            end
        end
        return new{ndims(model_first), nvariables(model_first),
                   gradient_variables_type(model_first), typeof(models)}(models)
    end
end

@inline function gradient_variables_type(::AbstractEquationsParabolic{NDIMS, NVARS,
                                                                      GradientVariables}) where {
                                                                                                 NDIMS,
                                                                                                 NVARS,
                                                                                                 GradientVariables
                                                                                                 }
    return GradientVariables
end

# The first member determines everything but the parabolic fluxes
@inline base_equations(equations::DiffusionModelSum) = base_equations(first(equations.models))

# Parabolic flux of a member of a `DiffusionModelSum`, i.e., its own contribution to the
# sum of the parabolic fluxes. Here, `model_vars` are the model variables of this
# member at a node, which are `nothing` for parabolic equations that are not a
# diffusion model.
@inline function flux_diffusion_model(u, gradients, ::Nothing, orientation::Integer,
                                      equations::AbstractEquationsParabolic)
    return flux(u, gradients, orientation, equations)
end

@inline function flux_diffusion_model(u, gradients, model_vars::SVector,
                                      orientation::Integer,
                                      equations::AbstractDiffusionModel)
    return flux(u, gradients, model_vars, orientation, equations)
end

# Here, `model_vars` is a tuple containing the model variables of each member.
@inline function flux(u, gradients, model_vars::Tuple, orientation::Integer,
                      equations_parabolic::DiffusionModelSum)
    return flux_diffusion_models(u, gradients, model_vars, orientation,
                                 equations_parabolic.models)
end

@inline function flux_diffusion_models(u, gradients, model_vars::Tuple{Any},
                                       orientation, models::Tuple{Any})
    return flux_diffusion_model(u, gradients, first(model_vars), orientation,
                                first(models))
end

@inline function flux_diffusion_models(u, gradients, model_vars::Tuple, orientation,
                                       models::Tuple)
    return flux_diffusion_model(u, gradients, first(model_vars), orientation,
                                first(models)) +
           flux_diffusion_models(u, gradients, Base.tail(model_vars), orientation,
                                 Base.tail(models))
end
end # @muladd
