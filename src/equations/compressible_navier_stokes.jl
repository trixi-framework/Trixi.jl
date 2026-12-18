
# Compressible Navier-Stokes equations
abstract type AbstractCompressibleNavierStokesDiffusion{NDIMS, NVARS, GradientVariables} <:
              AbstractEquationsParabolic{NDIMS, NVARS, GradientVariables} end

# This enables "forwarded" accesses to e.g.`equations_parabolic.gamma` of the "underlying" `equations_hyperbolic`
# while keeping direct access to parabolic-specific fields like `mu` or `kappa`.
@inline function Base.getproperty(equations_parabolic::AbstractCompressibleNavierStokesDiffusion,
                                  field::Symbol)
    if field === :gamma || field === :inv_gamma_minus_one
        return getproperty(getfield(equations_parabolic, :equations_hyperbolic), field)
    else
        return getfield(equations_parabolic, field)
    end
end

# Provide property names for e.g. tab-completion by combining
# the names from the underlying hyperbolic equations with the fields of this parabolic part.
@inline function Base.propertynames(equations_parabolic::AbstractCompressibleNavierStokesDiffusion,
                                    private::Bool = false)
    names_hyp = (:gamma, :inv_gamma_minus_one)
    names_para = fieldnames(typeof(equations_parabolic))
    names_hyp_para = (names_hyp..., names_para...)

    return names_hyp_para
end

# TODO: can we generalize this to V(R)-MHD?
"""
    struct BoundaryConditionNavierStokesWall

Creates a wall-type boundary conditions for the compressible Navier-Stokes equations, see
[`CompressibleNavierStokesDiffusion1D`](@ref), [`CompressibleNavierStokesDiffusion2D`](@ref), and
[`CompressibleNavierStokesDiffusion3D`](@ref).
The fields `boundary_condition_velocity` and `boundary_condition_heat_flux` are intended
to be boundary condition types such as the [`NoSlip`](@ref) velocity boundary condition and the
[`Adiabatic`](@ref) or [`Isothermal`](@ref) heat boundary condition.
"""
struct BoundaryConditionNavierStokesWall{V, H}
    boundary_condition_velocity::V
    boundary_condition_heat_flux::H
end

# Adapt the components, e.g., the real type of the parameters of `RadiativeAdiabatic`,
# when moving a semidiscretization to GPUs or changing its real type via `trixi_adapt`
@eval Adapt.@adapt_structure(BoundaryConditionNavierStokesWall)

"""
    struct NoSlip

Use to create a no-slip boundary condition with [`BoundaryConditionNavierStokesWall`](@ref).
The field `boundary_value_function` should be a function with signature
`boundary_value_function(x, t, equations)` and return a `SVector{NDIMS}`
whose entries are the velocity vector at a point `x` and time `t`.
"""
struct NoSlip{F}
    boundary_value_function::F # value of the velocity vector on the boundary
end

"""
    struct Slip

Velocity boundary condition for a free-slip wall or a symmetry plane, to be used with
[`BoundaryConditionNavierStokesWall`](@ref) and the [`Adiabatic`](@ref) heat boundary
condition. In contrast to the [`NoSlip`](@ref) boundary condition, `Slip` does not require
a function to be supplied.

The fluid may slip along the wall, but must not flow through it. Thus, the wall exerts
no shear stress on the fluid:
- In the computation of the gradients, the velocity at the wall is the interior velocity
  without its normal component, i.e.,
  the tangential velocity is preserved and the normal velocity is set to zero.
- In the divergence of the parabolic fluxes, the tangential viscous stresses at the wall vanish,
  while the normal viscous stress is taken from the interior.
  Thus, the normal energy flux is the normal heat flux prescribed by [`Adiabatic`](@ref).

For the hyperbolic part, use the corresponding inviscid boundary condition
[`boundary_condition_slip_wall`](@ref), which permits only tangential velocities.
Together with an [`Adiabatic`](@ref) wall with zero heat flux, the boundary acts as a
symmetry plane of the flow. It can also be used as a reflective wall, i.e., a wall at which
the boundary layer is neglected.

Note that in 1D this degenerates to the [`NoSlip`](@ref) boundary condition with zero
velocity, which must be used instead.

!!! note
    Currently, this (velocity) boundary condition is only implemented for
    the [`P4estMesh`](@ref) and the [`DGMultiMesh`](@ref).
"""
struct Slip end

"""
    struct Isothermal

Used to create a no-slip boundary condition with [`BoundaryConditionNavierStokesWall`](@ref).
The field `boundary_value_function` should be a function with signature
`boundary_value_function(x, t, equations)` and return a scalar value for the
temperature at point `x` and time `t`.
The temperature must be consistent with the definition ``T = p / (R \\rho)``
using the specific gas constant ``R`` of the `equations`, e.g., by computing it
via [`temperature`](@ref).
"""
struct Isothermal{F}
    boundary_value_function::F # value of the temperature on the boundary
end

"""
    struct Adiabatic

Used to create a no-slip boundary condition with [`BoundaryConditionNavierStokesWall`](@ref).
The field `boundary_value_normal_flux_function` should be a function with signature
`boundary_value_normal_flux_function(x, t, equations)` and return a scalar value for the
normal heat flux ``\\kappa \\partial T / \\partial n`` at point `x` and time `t`,
where ``n`` is the outward unit normal vector. Thus, positive values heat the fluid.
"""
struct Adiabatic{F}
    boundary_value_normal_flux_function::F # normal heat flux kappa * dT/dn
end

@doc raw"""
    RadiativeAdiabatic(; emissivity = 1, T_far_field = 0,
                       stefan_boltzmann = 5.670374419e-8)

Radiative-adiabatic ("radiation-adiabatic") thermal boundary condition for use with
[`BoundaryConditionNavierStokesWall`](@ref) and the [`NoSlip`](@ref) velocity boundary
condition. It models a wall which radiates away all the heat conducted from the fluid
into the wall, i.e., no heat is conducted into the interior of the wall.
This is the main mechanism of heat removal from the surfaces of objects in hypersonic
flows, e.g., reentry vehicles.
The wall is in radiative equilibrium if the conductive heat flux ``q_w`` from the fluid
into the wall equals the heat flux radiated away by the wall, i.e.,
```math
q_w = -\kappa \frac{\partial T}{\partial n}\bigg|_w = \epsilon \sigma (T_w^4 - T_\infty^4),
```
where ``\kappa`` is the thermal conductivity of the fluid, ``n`` is the outward unit normal
of the fluid domain, ``T_w`` is the wall temperature, ``\epsilon`` is the emissivity of the
gray body wall, ``\sigma`` is the Stefan-Boltzmann constant, and ``T_\infty`` is the
far-field temperature of the surroundings to which the wall radiates.
In steady state, the wall temperature is the radiation-adiabatic temperature.

The boundary condition is imposed weakly as a (nonlinear) heat flux boundary condition:
As for [`Adiabatic`](@ref), the temperature at the wall is taken from the interior
for the computation of the gradients. In the divergence of the parabolic fluxes,
the normal heat flux ``\kappa \partial T / \partial n = -\epsilon \sigma (T_w^4 - T_\infty^4)``
is prescribed, where the wall temperature ``T_w`` is the temperature of the fluid at the
boundary node. Thus, temperature jumps at the wall as for rarefied gases are not considered.
The radiation is assumed to leave the domain, which is only correct for convex surfaces,
i.e., surfaces that do not see themselves (no view factors).

The parameters `emissivity`, `T_far_field`, and `stefan_boltzmann` must be given in units
consistent with the temperature ``T = p / (R \rho)`` of the equations. For the default
value of the Stefan-Boltzmann constant in SI units (W m⁻² K⁻⁴), the temperature must be
in Kelvin, i.e., the specific gas constant `R` of the equations must be given in J kg⁻¹ K⁻¹.

The real type of the parameters is obtained by promoting the types of all arguments,
including the default value of `stefan_boltzmann`.
Thus, `Float32` parameters require passing `stefan_boltzmann` as `Float32` as well, e.g.,
`RadiativeAdiabatic(emissivity = 0.8f0, T_far_field = 300.0f0, stefan_boltzmann = 5.670374419f-8)`.
It is converted by [`trixi_adapt`](@ref) together with the semidiscretization.

!!! note
    The wall temperature is required in the divergence of the parabolic fluxes. Currently,
    this boundary condition is only implemented for [`CompressibleNavierStokesDiffusion2D`](@ref)
    and [`CompressibleNavierStokesDiffusion3D`](@ref) on [`P4estMesh`](@ref)es and on [`DGMultiMesh`](@ref)es.
    It is not supported on the [`TreeMesh`](@ref), where the parabolic boundary conditions receive the
    normal vector in positive coordinate direction instead of the outward normal vector.

## References
See Chapter 3 and in particular equations (3.12) to (3.14) in

- Hirschel (2015).
  Basics of Aerothermodynamics, 2nd Edition.
  [DOI: 10.1007/978-3-319-14373-6](https://doi.org/10.1007/978-3-319-14373-6)
"""
struct RadiativeAdiabatic{RealT <: Real}
    eps_times_sigma::RealT # emissivity times the Stefan-Boltzmann constant
    T_far_field4::RealT # fourth power of the far-field temperature
end

function RadiativeAdiabatic(; emissivity = 1, T_far_field = 0,
                            stefan_boltzmann = 5.670374419e-8)
    RealT = float(promote_type(typeof(emissivity), typeof(T_far_field),
                               typeof(stefan_boltzmann)))
    eps_times_sigma = convert(RealT, emissivity) * convert(RealT, stefan_boltzmann)
    T_far_field4 = convert(RealT, T_far_field)^4

    return RadiativeAdiabatic{RealT}(eps_times_sigma, T_far_field4)
end

function Adapt.adapt_structure(::TrixiAdaptor{<:Any, NewRealT},
                               heat_bc::RadiativeAdiabatic) where {NewRealT}
    return RadiativeAdiabatic{NewRealT}(heat_bc.eps_times_sigma, heat_bc.T_far_field4)
end

# Normal heat flux `kappa * dT/dn` for the outward unit normal `n` of the fluid domain.
# The heat flux radiated away by the wall leaves the fluid (this is the adiabatic assumption)
# and thus a negative sign is required to get the correct sign of the heat flux into the wall.
@inline function normal_heat_flux_radiative(T_wall, heat_bc::RadiativeAdiabatic)
    (; eps_times_sigma, T_far_field4) = heat_bc
    return -eps_times_sigma * (T_wall^4 - T_far_field4)
end

# Prescribed normal heat flux of `Adiabatic` and `RadiativeAdiabatic` walls in the
# `Divergence` stage. `flux_inner` is the parabolic flux dotted with `normal`, which need
# not be a unit vector (it includes the surface scaling on curvilinear meshes). Thus, the
# prescribed normal heat flux must be scaled by `norm(normal)` as well.
@inline function normal_heat_flux_wall(u_inner, normal, x, t, heat_bc::Adiabatic,
                                       equations::AbstractCompressibleNavierStokesDiffusion)
    return heat_bc.boundary_value_normal_flux_function(x, t, equations) * norm(normal)
end

# The radiative heat flux is prescribed as a (nonlinear) heat flux boundary condition.
# This requires the transformed variables `u_inner` at the boundary node in the
# `Divergence` stage. The wall temperature is the temperature of the fluid at the
# boundary node, which is computed by `convert_transformed_to_velocity_temperature` for
# all gradient variables.
#
# Note that the other way, i.e., computing the wall temperature in the `Gradient` stage from the
# conductive heat flux of the previous stage and imposing it like an `Isothermal` wall is unstable.
@inline function normal_heat_flux_wall(u_inner, normal, x, t,
                                       heat_bc::RadiativeAdiabatic,
                                       equations::AbstractCompressibleNavierStokesDiffusion)
    T_wall = last(convert_transformed_to_velocity_temperature(u_inner, equations))
    return normal_heat_flux_radiative(T_wall, heat_bc) * norm(normal)
end

"""
`GradientVariablesPrimitive` is a gradient variable type parameter for the [`CompressibleNavierStokesDiffusion1D`](@ref),
[`CompressibleNavierStokesDiffusion2D`](@ref), and [`CompressibleNavierStokesDiffusion3D`](@ref).
The other available gradient variable type parameter is [`GradientVariablesEntropy`](@ref).
By default, the gradient variables are set to be `GradientVariablesPrimitive`.
"""
struct GradientVariablesPrimitive end

"""
`GradientVariablesEntropy` is a gradient variable type parameter for the [`CompressibleNavierStokesDiffusion1D`](@ref),
[`CompressibleNavierStokesDiffusion2D`](@ref), and [`CompressibleNavierStokesDiffusion3D`](@ref).
The other available gradient variable type parameter is [`GradientVariablesPrimitive`](@ref).

Specifying `GradientVariablesEntropy` uses the entropy variable formulation from
- Hughes, Mallet, Franca (1986)
  A new finite element formulation for computational fluid dynamics: I. Symmetric forms of the
  compressible Euler and Navier-Stokes equations and the second law of thermodynamics.
  [https://doi.org/10.1016/0045-7825(86)90127-1](https://doi.org/10.1016/0045-7825(86)90127-1)

Under `GradientVariablesEntropy`, the Navier-Stokes discretization is provably entropy stable.
"""
struct GradientVariablesEntropy end

"""
    dynamic_viscosity(u, equations)

Wrapper for the dynamic viscosity that calls
`dynamic_viscosity(u, equations.mu, equations)`, which dispatches on the type of
`equations.mu`.
For constant `equations.mu`, i.e., `equations.mu` is of `Real`-type it is returned directly.
In all other cases, `equations.mu` is assumed to be a function with arguments
`u` and `equations` and is called with these arguments.
Note that `u` is assumed to be the "transformed" variables according to [`gradient_variable_transformation`](@ref).
"""
dynamic_viscosity(u, equations) = dynamic_viscosity(u, equations.mu, equations)
dynamic_viscosity(u, mu::Real, equations) = mu
dynamic_viscosity(u, mu::T, equations) where {T} = mu(u, equations)

# Some parts of the code such as the time step computation (`max_diffusivity`)
# only have access to the conservative variables. Since a state-dependent
# viscosity `mu(u, equations)` expects the transformed variables, we need to
# apply the `gradient_variable_transformation` first. This is skipped for a
# constant viscosity to avoid the cost of the transformation.
@inline function dynamic_viscosity_conservative(u, equations)
    return dynamic_viscosity_conservative(u, equations.mu, equations)
end
@inline dynamic_viscosity_conservative(u, mu::Real, equations) = mu
@inline function dynamic_viscosity_conservative(u, mu, equations)
    u_transformed = gradient_variable_transformation(equations)(u, equations)
    return dynamic_viscosity(u_transformed, mu, equations)
end

"""
    have_constant_diffusivity(::AbstractCompressibleNavierStokesDiffusion)

# Returns
- `False()`

Used in parabolic CFL condition computation (see [`StepsizeCallback`](@ref)) to indicate that the
diffusivity is not constant in space and that [`max_diffusivity`](@ref) needs to be computed
at every node in every element.

Also employed in [`linear_structure`](@ref) and [`linear_structure_parabolic`](@ref) to check
if the diffusion term is linear in the variables/constant.
"""
@inline have_constant_diffusivity(::AbstractCompressibleNavierStokesDiffusion) = False()

include("compressible_navier_stokes_1d.jl")
include("compressible_navier_stokes_2d.jl")
include("compressible_navier_stokes_3d.jl")
