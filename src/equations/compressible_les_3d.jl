# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    CompressibleLES3D(equations; subgrid_model = Smagorinsky(), kwargs...)

Parabolic terms of the filtered compressible Navier-Stokes equations for large eddy
simulations (LES) together with the advective terms of the
[`CompressibleEulerEquations3D`](@ref) `equations`, i.e.,
```math
\frac{\partial}{\partial t}
\begin{pmatrix}
\rho \\ \rho \mathbf{v} \\ \rho e_{\text{total}}
\end{pmatrix}
+
\nabla \cdot
\begin{pmatrix}
 \rho \mathbf{v} \\ \rho \mathbf{v}\mathbf{v}^T + p \underline{I} \\ (\rho e_{\text{total}} + p) \mathbf{v}
\end{pmatrix}
=
\nabla \cdot
\begin{pmatrix}
0 \\ \underline{\tau} \\ \underline{\tau}\mathbf{v} + (\kappa + \kappa_t) \nabla T
\end{pmatrix}
```
with the viscous stress tensor
```math
\underline{\tau} = (\mu + \mu_t) \left(\nabla\mathbf{v} + \left(\nabla\mathbf{v}\right)^T
                   - \frac{2}{3} \left(\nabla\cdot\mathbf{v}\right)\underline{I}\right).
```
The eddy viscosity ``\mu_t`` is given by the subgrid-scale model `subgrid_model`, e.g.,
[`Smagorinsky`](@ref), and the eddy conductivity is ``\kappa_t = c_p \mu_t / \mathrm{Pr}_t``
with the turbulent Prandtl number ``\mathrm{Pr}_t`` of the `subgrid_model` and the specific
heat capacity at constant pressure ``c_p = \gamma R / (\gamma - 1)``.

This is the [`CompressibleNavierStokesDiffusion3D`](@ref) with the subgrid-scale model
`subgrid_model`, i.e., `CompressibleLES3D(equations; subgrid_model, kwargs...)` is
equivalent to `CompressibleNavierStokesDiffusion3D(equations; subgrid_model, kwargs...)`
and all other keyword arguments `kwargs` (e.g., `mu`, `Prandtl`, and `gradient_variables`)
are passed to it. Thus, the dynamic viscosity ``\mu`` and the thermal conductivity
``\kappa`` are computed as for the [`CompressibleNavierStokesDiffusion3D`](@ref).
`CompressibleLES3D` is also the type of these equations with a subgrid-scale model.

!!! note "Limitations"
    Subgrid-scale models are only implemented for [`P4estMesh`](@ref)es in 3D on the CPU.
    The parabolic time step estimate ([`max_diffusivity`](@ref)) only accounts for the
    molecular diffusivities, i.e., not for the eddy viscosity and conductivity.
"""
const CompressibleLES3D = CompressibleNavierStokesDiffusion3D{<:Any, <:Real, <:Any,
                                                              <:Any,
                                                              <:AbstractSubgridModel}

function CompressibleLES3D(equations; subgrid_model = Smagorinsky(), kwargs...)
    return CompressibleNavierStokesDiffusion3D(equations; subgrid_model, kwargs...)
end

subgrid_model(equations::CompressibleNavierStokesDiffusion3D) = equations.subgrid_model

# Interface of subgrid-scale models, see `AbstractSubgridModel`. The density is computed
# by `convert_transformed_to_density` defined in `compressible_navier_stokes_3d.jl`.
@inline function convert_derivative_to_velocity_gradients(u, gradients,
                                                          equations::CompressibleNavierStokesDiffusion3D)
    _, dv1dx, dv2dx, dv3dx, _ = convert_derivative_to_primitive(u, gradients[1],
                                                                equations)
    _, dv1dy, dv2dy, dv3dy, _ = convert_derivative_to_primitive(u, gradients[2],
                                                                equations)
    _, dv1dz, dv2dz, dv3dz, _ = convert_derivative_to_primitive(u, gradients[3],
                                                                equations)
    dv_dx = SVector(dv1dx, dv2dx, dv3dx)
    dv_dy = SVector(dv1dy, dv2dy, dv3dy)
    dv_dz = SVector(dv1dz, dv2dz, dv3dz)
    return dv_dx, dv_dy, dv_dz
end

# Viscosity `mu + mu_t` and thermal conductivity `kappa + kappa_t` with the eddy viscosity
# `mu_t` and the eddy conductivity `kappa_t = c_p mu_t / Prandtl_turbulent`. They are
# used to compute the parabolic flux by
# `flux(u, gradients, orientation, diffusivities, equations)`.
@inline function diffusivities(u, mu_t, equations::CompressibleNavierStokesDiffusion3D)
    @unpack gamma, inv_gamma_minus_one, R, kappa_over_mu = equations
    mu = dynamic_viscosity(u, equations)
    kappa = kappa_over_mu * mu

    c_p = gamma * inv_gamma_minus_one * R
    kappa_t = c_p * mu_t / subgrid_model(equations).Prandtl_turbulent

    return SVector(mu + mu_t, kappa + kappa_t)
end
end # @muladd
