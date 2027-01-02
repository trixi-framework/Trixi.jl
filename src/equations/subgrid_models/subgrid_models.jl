# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

"""
    AbstractSubgridModel

Abstract supertype of eddy viscosity models for large eddy simulations (LES), which are
passed as the keyword argument `subgrid_model` of parabolic equations such as
[`CompressibleNavierStokesDiffusion3D`](@ref), see also [`CompressibleLES3D`](@ref).

A subgrid-scale model `subgrid_model` must have a field `Prandtl_turbulent` and implement
- `calc_subgrid_model_coefficients(u_transformed, gradients, element, subgrid_model, mesh,
  equations, dg, cache)`, which returns the `coefficients` of `element`, e.g., depending
  on the size of the element,
- `eddy_viscosity(u, gradients, coefficients, subgrid_model, equations)`, which returns
  the eddy viscosity `mu_t` for the transformed variables `u` and the `gradients` at a
  node with the `coefficients` of its element.

The models access the density and the velocity gradients only via
- `convert_transformed_to_density(u, equations)` for the transformed variables `u` (see
  `gradient_variable_transformation`) and
- `convert_derivative_to_velocity_gradients(u, gradients, equations)`, which returns the
  gradients `(dv/dx, dv/dy, dv/dz)` of the velocity `v`.
The parabolic fluxes are computed with the eddy viscosity of the subgrid-scale model by a
kernel that is the same for all subgrid-scale models. It uses
- `diffusivities(u, mu_t, equations)`, which returns an `SVector` of the diffusivities
  including the eddy viscosity `mu_t`, e.g., the viscosity and the thermal conductivity,
- `flux(u, gradients, orientation, diffusivities, equations)`, which returns the parabolic
  flux with these `diffusivities`.
Thus, the models can be used with all equations implementing this interface.
"""
abstract type AbstractSubgridModel end

# Subgrid-scale model of parabolic equations, `nothing` if there is none
subgrid_model(equations_parabolic) = nothing

# Subgrid-scale models are only taken into account by the parabolic flux kernels
# specialized for them. Throw an error for all other discretizations, which would
# ignore the eddy viscosity otherwise.
check_subgrid_model(::Nothing, mesh, dg) = nothing
function check_subgrid_model(subgrid_model::AbstractSubgridModel, mesh, dg)
    throw(ArgumentError("subgrid-scale models such as `$(nameof(typeof(subgrid_model)))` are only implemented for `P4estMesh`es in 3D with the `DGSEM` solver"))
end
end # @muladd

include("smagorinsky.jl")
