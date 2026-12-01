# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    CompressibleLES3D(equations; mu, Prandtl, R = 1, subgrid_model = Smagorinsky())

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
                   - \frac{2}{3} \left(\nabla\cdot\mathbf{v}\right)\underline{I}\right)
```
and the temperature ``T = p / (R \rho)``. The eddy viscosity ``\mu_t`` is given by the
subgrid-scale model `subgrid_model`, e.g., [`Smagorinsky`](@ref), and the eddy conductivity
is ``\kappa_t = c_p \mu_t / \mathrm{Pr}_t`` with the turbulent Prandtl number
``\mathrm{Pr}_t`` of the `subgrid_model`. As for the
[`CompressibleNavierStokesDiffusion3D`](@ref), the thermal conductivity is
``\kappa = c_p \mu / \mathrm{Pr}`` with the Prandtl number `Prandtl` and the specific
heat capacity ``c_p = \gamma R / (\gamma - 1)``, and the dynamic viscosity `mu` may be a
constant or a function `mu(u, equations)` of the primitive variables
`u = (rho, v1, v2, v3, T)`, whose gradients are used.
"""
struct CompressibleLES3D{RealT <: Real, Mu, E <: AbstractCompressibleEulerEquations{3},
                         SubgridModel <: AbstractSubgridModel} <:
       AbstractLESDiffusion{3, 5, GradientVariablesPrimitive}
    R::RealT                # specific gas constant
    mu::Mu                  # dynamic viscosity
    Pr::RealT               # Prandtl number
    kappa_over_mu::RealT    # c_p / Pr
    max_visc_cond::RealT    # max(4/3, gamma/Pr) used for `max_diffusivity`
    equations_hyperbolic::E # `CompressibleEulerEquations3D`
    subgrid_model::SubgridModel
end

function CompressibleLES3D(equations::CompressibleEulerEquations3D; mu, Prandtl, R = 1,
                           subgrid_model = Smagorinsky())
    @unpack gamma, inv_gamma_minus_one = equations

    Pr = promote_type(typeof(gamma), typeof(Prandtl), typeof(R))(Prandtl)
    R = convert(typeof(Pr), R)
    # Under the assumption of constant Prandtl number the thermal conductivity
    # constant is kappa = gamma μ * R / ((gamma-1) Prandtl), see
    # `CompressibleNavierStokesDiffusion3D`
    kappa_over_mu = gamma * inv_gamma_minus_one * R / Pr

    gamma_over_Pr = gamma / Pr
    max_visc_cond = max(4 / 3, gamma_over_Pr)

    return CompressibleLES3D{typeof(Pr), typeof(mu), typeof(equations),
                             typeof(subgrid_model)}(R, mu, Pr, kappa_over_mu,
                                                    max_visc_cond, equations,
                                                    subgrid_model)
end

# Forward the accesses of `gamma` and `inv_gamma_minus_one` to the hyperbolic equations
@inline function Base.getproperty(equations::CompressibleLES3D, field::Symbol)
    if field === :gamma || field === :inv_gamma_minus_one
        return getproperty(getfield(equations, :equations_hyperbolic), field)
    else
        return getfield(equations, field)
    end
end

@inline function Base.propertynames(equations::CompressibleLES3D, private::Bool = false)
    return (:gamma, :inv_gamma_minus_one, fieldnames(typeof(equations))...)
end

# The conversions of the hyperbolic equations are available, e.g., for boundary conditions
@inline function cons2prim(u, equations::CompressibleLES3D)
    return cons2prim(u, equations.equations_hyperbolic)
end
@inline function prim2cons(u, equations::CompressibleLES3D)
    return prim2cons(u, equations.equations_hyperbolic)
end

function varnames(variable_mapping, equations::CompressibleLES3D)
    return varnames(variable_mapping, equations.equations_hyperbolic)
end

gradient_variable_transformation(::CompressibleLES3D) = cons2prim_temperature

# Largest eigenvalue of the molecular diffusivity matrix, see
# `CompressibleNavierStokesDiffusion3D`
@inline function max_diffusivity(u, equations::CompressibleLES3D)
    return dynamic_viscosity_conservative(u, equations) / u[1] * equations.max_visc_cond
end

# Interface of `AbstractLESDiffusion` for the primitive variables `(rho, v1, v2, v3, T)`
# and their gradients
@inline convert_transformed_to_density(u, equations::CompressibleLES3D) = u[1]

@inline function convert_transformed_to_velocity(u, equations::CompressibleLES3D)
    return SVector(u[2], u[3], u[4])
end

@inline function convert_derivative_to_velocity_gradients(u, gradients,
                                                          equations::CompressibleLES3D)
    _, dv1dx, dv2dx, dv3dx, _ = gradients[1]
    _, dv1dy, dv2dy, dv3dy, _ = gradients[2]
    _, dv1dz, dv2dz, dv3dz, _ = gradients[3]
    dv_dx = SVector(dv1dx, dv2dx, dv3dx)
    dv_dy = SVector(dv1dy, dv2dy, dv3dy)
    dv_dz = SVector(dv1dz, dv2dz, dv3dz)
    return dv_dx, dv_dy, dv_dz
end

@inline convert_derivative_to_primitive(u, gradient, ::CompressibleLES3D) = gradient

# Viscosity `mu + mu_t` and thermal conductivity `kappa + kappa_t` with the eddy
# conductivity `kappa_t = c_p mu_t / Prandtl_turbulent`, where `kappa_over_mu * Pr = c_p`
@inline function diffusivities(u, mu_t, equations::CompressibleLES3D)
    (; Pr, kappa_over_mu) = equations
    mu = dynamic_viscosity(u, equations)
    kappa = kappa_over_mu * (mu + Pr / equations.subgrid_model.Prandtl_turbulent * mu_t)
    return SVector(mu + mu_t, kappa)
end

# Parabolic flux of the compressible Navier-Stokes equations with the viscosity and the
# thermal conductivity including the eddy viscosity,
# see `CompressibleNavierStokesDiffusion3D`
@inline function flux(u, gradients, orientation::Integer, diffusivities,
                      equations::CompressibleLES3D)
    mu, kappa = diffusivities
    v1, v2, v3 = convert_transformed_to_velocity(u, equations)
    return _flux_navierstokes(v1, v2, v3, gradients, orientation, mu, kappa)
end
end # @muladd
