# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    CompressibleNavierStokesDiffusion3D(equations; mu, Prandtl, R=1,
                                        gradient_variables=GradientVariablesPrimitive(),
                                        subgrid_model=nothing)

Contains the diffusion (i.e. parabolic) terms applied
to mass, momenta, and total energy together with the advective terms from
the [`CompressibleEulerEquations3D`](@ref).

- `equations`: instance of the [`CompressibleEulerEquations3D`](@ref)
- `mu`: dynamic viscosity,
- `Prandtl`: Prandtl number,
- `R`: specific gas constant (defaults to 1),
- `gradient_variables`: which variables the gradients are taken with respect to.
                        Defaults to [`GradientVariablesPrimitive()`](@ref).
                        For an entropy stable formulation, use [`GradientVariablesEntropy()`](@ref).
- `subgrid_model`: subgrid-scale model for large eddy simulations such as
                   [`Smagorinsky`](@ref) (defaults to `nothing`, i.e., no model),
                   see also [`CompressibleLES3D`](@ref).

Fluid properties such as the specific gas constant ``R`` and the dynamic viscosity
``\mu`` can be provided in any consistent unit system, e.g.,
[``R``] = J kg⁻¹ K⁻¹ and [``\mu``] = kg m⁻¹ s⁻¹.
The viscosity ``\mu`` may be a constant or a function of the current state, e.g.,
depending on temperature (Sutherland's law): ``\mu = \mu(T)``.
In the latter case, the function `mu` needs to have the signature `mu(u, equations)`.
Note that `u` is assumed to be the "transformed" variables according to [`gradient_variable_transformation`](@ref).

The particular form of the compressible Navier-Stokes implemented is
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
0 \\ \underline{\tau} \\ \underline{\tau}\mathbf{v} - \mathbf{q}
\end{pmatrix}
```
where the system is closed with the ideal gas assumption giving
```math
p = (\gamma - 1) \left( \rho e_{\text{total}} - \frac{1}{2} \rho (v_1^2+v_2^2+v_3^2) \right)
```
as the pressure. The value of the adiabatic constant `gamma` is taken from the [`CompressibleEulerEquations3D`](@ref).
The terms on the right hand side of the system above
are built from the viscous stress tensor
```math
\underline{\tau} = \mu \left(\nabla\mathbf{v} + \left(\nabla\mathbf{v}\right)^T\right) - \frac{2}{3} \mu \left(\nabla\cdot\mathbf{v}\right)\underline{I}
```
where ``\underline{I}`` is the ``3\times 3`` identity matrix and the heat flux is
```math
\mathbf{q} = -\kappa\nabla\left(T\right),\quad T = \frac{p}{R\rho}
```
where ``T`` is the temperature and ``\kappa`` is the thermal conductivity for Fourier's law.
Under the assumption that the gas has a constant Prandtl number,
the thermal conductivity is
```math
\kappa = \frac{\gamma \mu R}{(\gamma - 1)\textrm{Pr}}.
```
From this combination of temperature ``T`` and thermal conductivity ``\kappa`` we see
that the gas constant `R` cancels and the heat flux becomes
```math
\mathbf{q} = -\kappa\nabla\left(T\right) = -\frac{\gamma \mu}{(\gamma - 1)\textrm{Pr}}\nabla\left(\frac{p}{\rho}\right).
```
However, the [`flux`](@ref) function uses the first of these expressions,
i.e., both the thermal conductivity ``\kappa`` and the temperature ``T`` include ``R``.

In three spatial dimensions we require gradients for four quantities, e.g.,
primitive quantities
```math
\nabla v_1,\, \nabla v_2,\, \nabla v_3,\, \nabla T
```
or the entropy variables
```math
\nabla w_2,\, \nabla w_3,\, \nabla w_4\, \nabla w_5
```
where
```math
w_2 = \frac{\rho v_1}{p},\, w_3 = \frac{\rho v_2}{p},\, w_4 = \frac{\rho v_3}{p},\, w_5 = -\frac{\rho}{p}
```
"""
struct CompressibleNavierStokesDiffusion3D{GradientVariables, RealT <: Real, Mu,
                                           E <: AbstractCompressibleEulerEquations{3},
                                           SubgridModel} <:
       AbstractCompressibleNavierStokesDiffusion{3, 5, GradientVariables}
    # TODO: parabolic
    # Add NGRADS as a type parameter here and in AbstractEquationsParabolic, add `ngradients(...)` accessor function

    R::RealT                # specific gas constant
    mu::Mu                  # viscosity
    Pr::RealT               # Prandtl number
    kappa_over_mu::RealT    # modified thermal conductivity for Fourier's law
    max_visc_cond::RealT    # max(4/3, gamma/Pr) used for parabolic cfl => `max_diffusivity`

    equations_hyperbolic::E # `CompressibleEulerEquations3D`
    gradient_variables::GradientVariables # `GradientVariablesPrimitive` or `GradientVariablesEntropy`
    subgrid_model::SubgridModel # subgrid-scale model for LES or `nothing`
end

# default to primitive gradient variables
function CompressibleNavierStokesDiffusion3D(equations::CompressibleEulerEquations3D;
                                             mu, Prandtl, R = 1,
                                             gradient_variables = GradientVariablesPrimitive(),
                                             subgrid_model = nothing)
    @unpack gamma, inv_gamma_minus_one = equations

    Pr = promote_type(typeof(gamma), typeof(Prandtl), typeof(R))(Prandtl)
    R = convert(typeof(Pr), R)
    # Under the assumption of constant Prandtl number the thermal conductivity
    # constant is kappa = gamma μ * R / ((gamma-1) Prandtl).
    # Important note! Factor of μ is accounted for later in `flux`.
    # This avoids recomputation of kappa for non-constant μ.
    kappa_over_mu = gamma * inv_gamma_minus_one * R / Pr

    # See eq (3.25) from https://elib.dlr.de/50794/1/rdwight-PhDThesis-ImplicitAndAdjoint.pdf
    # and the relation (gamma - 1) * kappa = gamma * mu * R / Pr
    # which follows from Pr = c_p * mu / kappa and c_p = gamma * R / (gamma - 1)
    gamma_over_Pr = gamma / Pr
    max_visc_cond = max(convert(typeof(gamma_over_Pr), 4) / 3, gamma_over_Pr)

    return CompressibleNavierStokesDiffusion3D{typeof(gradient_variables),
                                               typeof(Pr), typeof(mu),
                                               typeof(equations),
                                               typeof(subgrid_model)}(R, mu, Pr,
                                                                      kappa_over_mu,
                                                                      max_visc_cond,
                                                                      equations,
                                                                      gradient_variables,
                                                                      subgrid_model)
end

# Together with our specialization of `Adapt.adapt_structure`,
# this allows to move semidiscretizations and their components including
# the equations to GPUs and adapt the floating point type, e.g.,
# to `Float32` to improve performance on GPUs.
function Base.similar(equations::CompressibleNavierStokesDiffusion3D,
                      ::Type{NewRealT}) where {NewRealT}
    mu = equations.mu isa Real ? convert(NewRealT, equations.mu) : equations.mu
    return CompressibleNavierStokesDiffusion3D(similar(equations.equations_hyperbolic,
                                                       NewRealT);
                                               mu = mu,
                                               Prandtl = convert(NewRealT,
                                                                 equations.Pr),
                                               R = convert(NewRealT, equations.R),
                                               gradient_variables = equations.gradient_variables,
                                               subgrid_model = equations.subgrid_model)
end

# TODO: parabolic
# This is the flexibility a user should have to select the different gradient variable types
# varnames(::typeof(cons2prim_temperature), ::CompressibleNavierStokesDiffusion3D) = ("v1", "v2", "v3", "T")
# varnames(::typeof(cons2entropy),          ::CompressibleNavierStokesDiffusion3D) = ("w2", "w3", "w4", "w5")

function varnames(variable_mapping,
                  equations_parabolic::CompressibleNavierStokesDiffusion3D)
    return varnames(variable_mapping, equations_parabolic.equations_hyperbolic)
end

# we specialize this function to compute gradients of primitive variables instead of
# conservative variables.
"""
    gradient_variable_transformation(equations::CompressibleNavierStokesDiffusion3D{GradientVariablesPrimitive})

Returns [`cons2prim_temperature`](@ref).
"""
function gradient_variable_transformation(::CompressibleNavierStokesDiffusion3D{GradientVariablesPrimitive})
    return cons2prim_temperature
end

"""
    gradient_variable_transformation(equations::CompressibleNavierStokesDiffusion3D{GradientVariablesEntropy})

Returns [`cons2entropy`](@ref).
"""
function gradient_variable_transformation(::CompressibleNavierStokesDiffusion3D{GradientVariablesEntropy})
    return cons2entropy
end

# Explicit formulas for the diffusive Navier-Stokes fluxes are available, e.g., in Section 2
# of the paper by Rueda-Ramírez, Hennemann, Hindenlang, Winters, and Gassner
# "An Entropy Stable Nodal Discontinuous Galerkin Method for the resistive
#  MHD Equations. Part II: Subcell Finite Volume Shock Capturing"
# where one sets the magnetic field components equal to 0.
@inline function flux(u, gradients, orientation::Integer,
                      equations::CompressibleNavierStokesDiffusion3D)
    # In the simplest cases, the user passed in `mu` or `mu()`
    # (which returns just a constant) but
    # more complex functions like Sutherland's law are possible.
    # `dynamic_viscosity` is a helper function that handles both cases
    # by dispatching on the type of `equations.mu`.
    mu = dynamic_viscosity(u, equations)

    # Thermal conductivity kappa = gamma μ R / ((gamma-1) Pr)
    # Note, the gas constant R cancels mathematically in this formulation. However,
    # it is included in both `kappa_over_mu` and the temperature gradient since the
    # gradient variables and boundary conditions use the temperature T = p / (R rho).
    kappa = equations.kappa_over_mu * mu

    return flux(u, gradients, orientation, SVector(mu, kappa), equations)
end

# Parabolic flux for the given `diffusivities`, i.e., the viscosity and the thermal
# conductivity, which may include the eddy viscosity and conductivity of a subgrid-scale
# model, see `diffusivities` in `compressible_les_3d.jl`
@inline function flux(u, gradients, orientation::Integer, diffusivities,
                      equations::CompressibleNavierStokesDiffusion3D)
    mu, kappa = diffusivities
    # Here, `u` is assumed to be the "transformed" variables specified by `gradient_variable_transformation`.
    v1, v2, v3, _ = convert_transformed_to_velocity_temperature(u, equations)
    # Here `gradients` is assumed to contain the gradients of the primitive variables (rho, v1, v2, v3, T)
    # either computed directly or reverse engineered from the gradient of the entropy variables
    # by way of the `convert_gradient_variables` function.
    _, dv1dx, dv2dx, dv3dx, dTdx = convert_derivative_to_primitive(u, gradients[1],
                                                                   equations)
    _, dv1dy, dv2dy, dv3dy, dTdy = convert_derivative_to_primitive(u, gradients[2],
                                                                   equations)
    _, dv1dz, dv2dz, dv3dz, dTdz = convert_derivative_to_primitive(u, gradients[3],
                                                                   equations)

    # Components of viscous stress tensor of a Newtonian fluid with zero bulk viscosity
    # (Stokes' hypothesis), see, e.g.,
    # https://en.wikipedia.org/wiki/Newtonian_fluid#General_compressible_case
    # tau = mu * (grad(v) + grad(v)^T - 2/3 div(v) I)

    # Diagonal parts
    # (4 * (v1)_x / 3 - 2 * ((v2)_y + (v3)_z)) / 3)
    tau_11 = (4 * dv1dx - 2 * (dv2dy + dv3dz)) / 3
    # (4 * (v2)_y / 3 - 2 * ((v1)_x + (v3)_z) / 3)
    tau_22 = (4 * dv2dy - 2 * (dv1dx + dv3dz)) / 3
    # (4 * (v3)_z / 3 - 2 * ((v1)_x + (v2)_y) / 3)
    tau_33 = (4 * dv3dz - 2 * (dv1dx + dv2dy)) / 3

    # Off diagonal parts, exploit that stress tensor is symmetric
    # ((v1)_y + (v2)_x)
    tau_12 = dv1dy + dv2dx # = tau_21
    # ((v1)_z + (v3)_x)
    tau_13 = dv1dz + dv3dx # = tau_31
    # ((v2)_z + (v3)_y)
    tau_23 = dv2dz + dv3dy # = tau_32

    # Fourier's law q = -kappa * grad(T)
    q1 = kappa * dTdx
    q2 = kappa * dTdy
    q3 = kappa * dTdz

    if orientation == 1
        # parabolic flux components in the x-direction
        f1 = 0
        f2 = tau_11 * mu
        f3 = tau_12 * mu
        f4 = tau_13 * mu
        f5 = (v1 * tau_11 + v2 * tau_12 + v3 * tau_13) * mu + q1

        return SVector(f1, f2, f3, f4, f5)
    elseif orientation == 2
        # parabolic flux components in the y-direction
        # Note, symmetry is exploited for tau_12 = tau_21
        g1 = 0
        g2 = tau_12 * mu # tau_21 * mu
        g3 = tau_22 * mu
        g4 = tau_23 * mu
        g5 = (v1 * tau_12 + v2 * tau_22 + v3 * tau_23) * mu + q2

        return SVector(g1, g2, g3, g4, g5)
    else # if orientation == 3
        # parabolic flux components in the z-direction
        # Note, symmetry is exploited for tau_13 = tau_31, tau_23 = tau_32
        h1 = 0
        h2 = tau_13 * mu # tau_31 * mu
        h3 = tau_23 * mu # tau_32 * mu
        h4 = tau_33 * mu
        h5 = (v1 * tau_13 + v2 * tau_23 + v3 * tau_33) * mu + q3

        return SVector(h1, h2, h3, h4, h5)
    end
end

@doc raw"""
    max_diffusivity(u, equations_parabolic::CompressibleNavierStokesDiffusion3D)

# Returns
- `mu / u[1] * equations_parabolic.max_visc_cond` for the conservative variables `u`,
where `mu` is the [`dynamic_viscosity`](@ref) evaluated for the transformed variables
(see [`gradient_variable_transformation`](@ref)),
and `max_visc_cond = max(4/3, gamma_over_Pr)` is computed in the constructor.

For the diffusive estimate we use the eigenvalues of the diffusivity matrix,
as suggested in Section 3.5 of
- Krais et al. (2021)
  FLEXI: A high order discontinuous Galerkin framework for hyperbolic–parabolic conservation laws
  [arXiv: 1910.02858](https://arxiv.org/abs/1910.02858)
  [DOI: 10.1016/j.camwa.2020.05.004](https://doi.org/10.1016/j.camwa.2020.05.004)

For details on the derivation of eigenvalues of the diffusivity matrix
for the compressible Navier-Stokes equations see for instance
- Richard P. Dwight (2006)
  Efficiency improvements of RANS-based analysis and optimization using implicit and adjoint methods on unstructured grids
  PhD Thesis, University of Manchester
  https://elib.dlr.de/50794/1/rdwight-PhDThesis-ImplicitAndAdjoint.pdf
  See especially equations (2.79), (3.24), and (3.25) from Chapter 3.2.3

The eigenvalues of the diffusivity matrix in 3D are
``-\frac{\mu}{\rho} \{0, 4/3, 1, 1, \gamma/Pr\}``
and thus the largest absolute eigenvalue is
``\frac{\mu}{\rho} \max(4/3, \gamma/Pr)``.
"""
@inline function max_diffusivity(u,
                                 equations_parabolic::CompressibleNavierStokesDiffusion3D)
    # See for instance also the computation in FLUXO:
    # https://github.com/project-fluxo/fluxo/blob/c7e0cc9b7fd4569dcab67bbb6e5a25c0a84859f1/src/equation/navierstokes/calctimestep.f90#L122-L128
    #
    # Accordingly, the spectral radius/largest absolute eigenvalue can be computed as:
    return dynamic_viscosity_conservative(u, equations_parabolic) / u[1] *
           equations_parabolic.max_visc_cond
end

"""
    cons2prim_temperature(u, equations::CompressibleNavierStokesDiffusion3D)

Convert conservative variables `u` to primitive variables `(rho, v1, v2, v3, T)`.
In contrast to [`cons2prim`](@ref), this function returns temperature as the last variable instead of pressure.

!!! warning "Experimental code"
    This function is experimental and may change in any future release.
"""
@inline function cons2prim_temperature(u,
                                       equations::CompressibleNavierStokesDiffusion3D)
    rho, rho_v1, rho_v2, rho_v3, _ = u

    v1 = rho_v1 / rho
    v2 = rho_v2 / rho
    v3 = rho_v3 / rho
    T = temperature(u, equations)

    return SVector(rho, v1, v2, v3, T)
end

# Convert conservative variables to entropy
# TODO: parabolic. We can improve efficiency by not computing w_1, which involves logarithms
# This can be done by specializing `cons2entropy` and `entropy2cons` to `CompressibleNavierStokesDiffusion2D`,
# but this may be confusing to new users.
"""
    cons2entropy(u, equations::CompressibleNavierStokesDiffusion3D)

Forwards to [`cons2entropy(u, equations::CompressibleEulerEquations3D)`](@ref), i.e.,
the variable transformation is the same for the hyperbolic and parabolic terms.
"""
function cons2entropy(u, equations::CompressibleNavierStokesDiffusion3D)
    return cons2entropy(u, equations.equations_hyperbolic)
end
function entropy2cons(w, equations::CompressibleNavierStokesDiffusion3D)
    return entropy2cons(w, equations.equations_hyperbolic)
end

"""
    entropy2velocity_temperature(w, equations::AbstractCompressibleNavierStokesDiffusion{3, 5})

This directly converts entropy variables `w` to velocity and temperature, which are computed
from the entropy variables via
``T = -1/(w_5 R)``, ``v_1 = -w_2/w_5``, ``v_2 = -w_3/w_5``, and ``v_3 = -w_4/w_5``, where ``w_5 = -\\rho/p`` following

- Hughes, Franca, Mallet (1986)
  A new finite element formulation for CFD
  [DOI: 10.1016/0045-7825(86)90127-1](https://doi.org/10.1016/0045-7825(86)90127-1)

"""
@inline function entropy2velocity_temperature(w,
                                              equations::AbstractCompressibleNavierStokesDiffusion{3,
                                                                                                   5})
    inv_w5 = inv(w[5])
    # temperature T = p/(R * rho) = -1/(R * w5) for w5 = -rho/p
    T = -inv_w5 / equations.R
    v1 = -w[2] * inv_w5
    v2 = -w[3] * inv_w5
    v3 = -w[4] * inv_w5
    return SVector(v1, v2, v3, T)
end

"""
    convert_transformed_to_velocity_temperature(u_transformed, equations::CompressibleNavierStokesDiffusion3D)

Convert transformed gradient variables from [`gradient_variable_transformation`](@ref) to `(v_1, v_2, v_3, T)`. For
[`CompressibleNavierStokesDiffusion3D`](@ref), gradients are always converted to gradients of primitive variables,
so the parabolic fluxes only require velocity and temperature to evaluate.
"""
@inline function convert_transformed_to_velocity_temperature(u_transformed,
                                                             equations::CompressibleNavierStokesDiffusion3D{GradientVariablesPrimitive})
    _, v1, v2, v3, T = u_transformed
    return SVector(v1, v2, v3, T)
end

@inline function convert_transformed_to_velocity_temperature(u_transformed,
                                                             equations::CompressibleNavierStokesDiffusion3D{GradientVariablesEntropy})
    return entropy2velocity_temperature(u_transformed, equations)
end

# Density from the transformed variables, e.g., for subgrid-scale models
# such as `Smagorinsky`
@inline function convert_transformed_to_density(u_transformed,
                                                equations::CompressibleNavierStokesDiffusion3D{GradientVariablesPrimitive})
    return u_transformed[1]
end

@inline function convert_transformed_to_density(w,
                                                equations::CompressibleNavierStokesDiffusion3D{GradientVariablesEntropy})
    return entropy2cons(w, equations)[1]
end

# Takes the solution values `u` and gradient of the entropy variables (w_2, w_3, w_4, w_5) and
# reverse engineers the gradients to be terms of the primitive variables (v1, v2, v3, T).
# Helpful because then the diffusive fluxes have the same form as on paper.
# Note, the first component of `gradient_entropy_vars` contains gradient(rho) which is unused.
# TODO: parabolic; entropy stable parabolic terms
@inline function convert_derivative_to_primitive(u, gradient,
                                                 ::CompressibleNavierStokesDiffusion3D{GradientVariablesPrimitive})
    return gradient
end

# the first argument is always the "transformed" variables.
@inline function convert_derivative_to_primitive(w, gradient_entropy_vars,
                                                 equations::CompressibleNavierStokesDiffusion3D{GradientVariablesEntropy})
    v1, v2, v3, T = entropy2velocity_temperature(w, equations)
    RT = equations.R * T

    # Derivatives derived from w use factors of -1/w5 = p/rho = R * T, so we need to include R here
    return SVector(gradient_entropy_vars[1],
                   RT * (gradient_entropy_vars[2] + v1 * gradient_entropy_vars[5]), # dv1dx = R * T * (grad(w2) + v1 * grad(w5))
                   RT * (gradient_entropy_vars[3] + v2 * gradient_entropy_vars[5]), # dv2dx = R * T * (grad(w3) + v2 * grad(w5))
                   RT * (gradient_entropy_vars[4] + v3 * gradient_entropy_vars[5]), # dv3dx = R * T * (grad(w4) + v3 * grad(w5))
                   RT * T * gradient_entropy_vars[5]) # dTdx = R * T * T * grad(w5)
end

"""
    cons2prim(u, equations::CompressibleNavierStokesDiffusion3D)

Forwards to [`cons2prim(u, equations::CompressibleEulerEquations3D)`](@ref)
to convert conservative variables to primitive variables.
"""
@inline function cons2prim(u, equations::CompressibleNavierStokesDiffusion3D)
    return cons2prim(u, equations.equations_hyperbolic)
end
"""
    prim2cons(u, equations::CompressibleNavierStokesDiffusion3D)

Forwards to [`prim2cons(u, equations::CompressibleEulerEquations3D)`](@ref)
to convert primitive variables to conservative variables.
"""
@inline function prim2cons(u, equations::CompressibleNavierStokesDiffusion3D)
    return prim2cons(u, equations.equations_hyperbolic)
end

"""
    temperature(u, equations::CompressibleNavierStokesDiffusion3D)

Compute the temperature from the conservative variables `u`.
```math
T = \\frac{p}{R \\rho}
```
"""
@inline function temperature(u, equations::CompressibleNavierStokesDiffusion3D)
    rho, rho_v1, rho_v2, rho_v3, rho_e_total = u
    @unpack gamma, R = equations

    p = (gamma - 1) *
        (rho_e_total - 0.5f0 * (rho_v1^2 + rho_v2^2 + rho_v3^2) / rho)
    T = p / (rho * R)
    return T
end

@inline function velocity(u, equations::CompressibleNavierStokesDiffusion3D)
    rho = u[1]
    v1 = u[2] / rho
    v2 = u[3] / rho
    v3 = u[4] / rho
    return SVector(v1, v2, v3)
end

@doc raw"""
    enstrophy(u, gradients, equations::CompressibleNavierStokesDiffusion3D)

Computes the (node-wise) enstrophy, defined as
```math
    \mathcal{E} = \frac{1}{2} \rho \boldsymbol{\omega} \cdot \boldsymbol{\omega}
```
where ``\boldsymbol{\omega} = \nabla \times \boldsymbol{v}`` is the [`vorticity`](@ref).
In 3D, ``\boldsymbol{\omega}`` is a full three-component vector.
"""
@inline function enstrophy(u, gradients, equations::CompressibleNavierStokesDiffusion3D)
    # Enstrophy is 0.5 rho ω⋅ω where ω = ∇ × v

    omega = vorticity(u, gradients, equations)
    return 0.5f0 * u[1] * (omega[1]^2 + omega[2]^2 + omega[3]^2)
end

@doc raw"""
    vorticity(u, gradients, equations::CompressibleNavierStokesDiffusion3D)

Computes the (node-wise) vorticity, defined in 3D as
```math
    \boldsymbol{\omega} = \nabla \times \boldsymbol{v} =
    \begin{pmatrix}
        \frac{\partial v_3}{\partial y} - \frac{\partial v_2}{\partial z} \\
        \frac{\partial v_1}{\partial z} - \frac{\partial v_3}{\partial x} \\
        \frac{\partial v_2}{\partial x} - \frac{\partial v_1}{\partial y}
    \end{pmatrix}
```
"""
@inline function vorticity(u, gradients, equations::CompressibleNavierStokesDiffusion3D)
    # Ensure that we have velocity `gradients` by way of the `convert_gradient_variables` function.
    _, _, dv2dx, dv3dx, _ = convert_derivative_to_primitive(u, gradients[1], equations)
    _, dv1dy, _, dv3dy, _ = convert_derivative_to_primitive(u, gradients[2], equations)
    _, dv1dz, dv2dz, _, _ = convert_derivative_to_primitive(u, gradients[3], equations)

    return SVector(dv3dy - dv2dz, dv1dz - dv3dx, dv2dx - dv1dy)
end

@inline function vorticity(u, gradients,
                           equations::CompressibleNavierStokesDiffusion3D{GradientVariablesEntropy})
    # Need to convert to entropy variables first for `convert_derivative_to_primitive` to work correctly.
    w = cons2entropy(u, equations)

    # Ensure that we have velocity `gradients` by way of the `convert_gradient_variables` function.
    _, _, dv2dx, dv3dx, _ = convert_derivative_to_primitive(w, gradients[1], equations)
    _, dv1dy, _, dv3dy, _ = convert_derivative_to_primitive(w, gradients[2], equations)
    _, dv1dz, dv2dz, _, _ = convert_derivative_to_primitive(w, gradients[3], equations)

    return SVector(dv3dy - dv2dz, dv1dz - dv3dx, dv2dx - dv1dy)
end

@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Adiabatic})(flux_inner,
                                                                                      u_inner,
                                                                                      normal::AbstractVector,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Gradient,
                                                                                      equations::CompressibleNavierStokesDiffusion3D{GradientVariablesPrimitive})
    v1, v2, v3 = boundary_condition.boundary_condition_velocity.boundary_value_function(x,
                                                                                        t,
                                                                                        equations)
    return SVector(u_inner[1], v1, v2, v3, u_inner[5])
end

# The BC imposition is the same for both `GradientVariablesPrimitive` and `GradientVariablesEntropy`.
@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Adiabatic})(flux_inner,
                                                                                      u_inner,
                                                                                      normal::AbstractVector,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Divergence,
                                                                                      equations::CompressibleNavierStokesDiffusion3D)
    # `flux_inner` is the parabolic flux dotted with `normal`, which need not be a
    # unit vector (it includes the surface scaling on curvilinear meshes).
    # Thus, the prescribed normal heat flux must be scaled by `norm(normal)` as well.
    (; boundary_value_normal_flux_function) = boundary_condition.boundary_condition_heat_flux
    normal_heat_flux = boundary_value_normal_flux_function(x, t, equations) *
                       norm(normal)
    v1, v2, v3 = boundary_condition.boundary_condition_velocity.boundary_value_function(x,
                                                                                        t,
                                                                                        equations)
    _, tau_1n, tau_2n, tau_3n, _ = flux_inner # extract fluxes for 2nd, 3rd, and 4th equations
    normal_energy_flux = v1 * tau_1n + v2 * tau_2n + v3 * tau_3n + normal_heat_flux
    return SVector(flux_inner[1], flux_inner[2], flux_inner[3], flux_inner[4],
                   normal_energy_flux)
end

@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Isothermal})(flux_inner,
                                                                                       u_inner,
                                                                                       normal::AbstractVector,
                                                                                       x,
                                                                                       t,
                                                                                       operator_type::Gradient,
                                                                                       equations::CompressibleNavierStokesDiffusion3D{GradientVariablesPrimitive})
    v1, v2, v3 = boundary_condition.boundary_condition_velocity.boundary_value_function(x,
                                                                                        t,
                                                                                        equations)
    T = boundary_condition.boundary_condition_heat_flux.boundary_value_function(x, t,
                                                                                equations)
    return SVector(u_inner[1], v1, v2, v3, T)
end

# The BC imposition is the same for both `GradientVariablesPrimitive` and `GradientVariablesEntropy`.
@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Isothermal})(flux_inner,
                                                                                       u_inner,
                                                                                       normal::AbstractVector,
                                                                                       x,
                                                                                       t,
                                                                                       operator_type::Divergence,
                                                                                       equations::CompressibleNavierStokesDiffusion3D)
    return flux_inner
end

# specialized BC impositions for GradientVariablesEntropy (Gradient operator only).

# This should return a SVector containing the boundary values of entropy variables.
# Here, `w_inner` are the transformed variables (e.g., entropy variables).
#
# Taken from "Entropy stable modal discontinuous Galerkin schemes and wall boundary conditions
#             for the compressible Navier-Stokes equations" by Chan, Lin, Warburton 2022.
# DOI: 10.1016/j.jcp.2021.110723
@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Adiabatic})(flux_inner,
                                                                                      w_inner,
                                                                                      normal::AbstractVector,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Gradient,
                                                                                      equations::CompressibleNavierStokesDiffusion3D{GradientVariablesEntropy})
    v1, v2, v3 = boundary_condition.boundary_condition_velocity.boundary_value_function(x,
                                                                                        t,
                                                                                        equations)
    negative_rho_inv_p = w_inner[5] # w_5 = -rho / p
    return SVector(w_inner[1], -v1 * negative_rho_inv_p, -v2 * negative_rho_inv_p,
                   -v3 * negative_rho_inv_p, negative_rho_inv_p)
end

@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Isothermal})(flux_inner,
                                                                                       w_inner,
                                                                                       normal::AbstractVector,
                                                                                       x,
                                                                                       t,
                                                                                       operator_type::Gradient,
                                                                                       equations::CompressibleNavierStokesDiffusion3D{GradientVariablesEntropy})
    v1, v2, v3 = boundary_condition.boundary_condition_velocity.boundary_value_function(x,
                                                                                        t,
                                                                                        equations)
    T = boundary_condition.boundary_condition_heat_flux.boundary_value_function(x, t,
                                                                                equations)

    # w5 = -rho/p = -1/(R * T)
    w5 = -1 / (equations.R * T)
    return SVector(w_inner[1], -v1 * w5, -v2 * w5, -v3 * w5, w5)
end

# Velocity at a `Slip` wall in the `Gradient` stage:
# The interior velocity without its component in the direction of `normal_direction`.
# Parabolic boundary conditions return
#   a) numerical trace (`Gradient` stage) or
#   b) numerical flux (`Divergence` stage),
# not an exterior state.
@inline function velocity_tangential(normal_direction::AbstractVector, v1, v2, v3)
    normal = normal_direction / norm(normal_direction)
    v_normal = v1 * normal[1] + v2 * normal[2] + v3 * normal[3]

    return v1 - v_normal * normal[1], v2 - v_normal * normal[2],
           v3 - v_normal * normal[3]
end

# Component of the parabolic momentum flux `flux_inner[2:4]`
# (i.e., of the viscous traction dotted with `normal_direction`) normal to the wall.
@inline function traction_normal(flux_inner, normal_direction::AbstractVector,
                                 equations::CompressibleNavierStokesDiffusion3D)
    normal = normal_direction / norm(normal_direction)
    tau_n = flux_inner[2] * normal[1] + flux_inner[3] * normal[2] +
            flux_inner[4] * normal[3]

    return tau_n * normal[1], tau_n * normal[2], tau_n * normal[3]
end

# Note: This should be used with `boundary_condition_slip_wall` for the hyperbolic (Euler) part.
@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:Slip,
                                                                        <:Adiabatic})(flux_inner,
                                                                                      u_inner,
                                                                                      normal::AbstractVector,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Gradient,
                                                                                      equations::CompressibleNavierStokesDiffusion3D{GradientVariablesPrimitive})
    v1, v2, v3 = velocity_tangential(normal, u_inner[2], u_inner[3], u_inner[4])

    return SVector(u_inner[1], v1, v2, v3, u_inner[5])
end

# Note: This should be used with `boundary_condition_slip_wall` for the hyperbolic (Euler) part.
# The BC imposition is the same for both `GradientVariablesPrimitive` and `GradientVariablesEntropy`.
@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:Slip,
                                                                        <:Adiabatic})(flux_inner,
                                                                                      u_inner,
                                                                                      normal::AbstractVector,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Divergence,
                                                                                      equations::CompressibleNavierStokesDiffusion3D)
    # `flux_inner` is the parabolic flux dotted with `normal`, which need not be a
    # unit vector (it includes the surface scaling on curvilinear meshes).
    # Thus, the prescribed normal heat flux must be scaled by `norm(normal)` as well.
    (; boundary_value_normal_flux_function) = boundary_condition.boundary_condition_heat_flux
    normal_heat_flux = boundary_value_normal_flux_function(x, t, equations) *
                       norm(normal)

    # The tangential viscous stresses vanish and the normal viscous stress is taken from the
    # interior, so the normal energy flux is the normal heat flux. This is the numerical
    # flux corresponding to the exterior states of Section 4.2 of
    # "Entropy stable modal discontinuous Galerkin schemes and wall boundary conditions
    #  for the compressible Navier-Stokes equations" by Chan, Lin, Warburton 2022.
    # DOI: 10.1016/j.jcp.2021.110723
    tau_n1, tau_n2, tau_n3 = traction_normal(flux_inner, normal, equations)
    return SVector(flux_inner[1], tau_n1, tau_n2, tau_n3, normal_heat_flux)
end

# Note: This should be used with `boundary_condition_slip_wall` for the hyperbolic (Euler) part.
@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:Slip,
                                                                        <:Adiabatic})(flux_inner,
                                                                                      w_inner,
                                                                                      normal::AbstractVector,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Gradient,
                                                                                      equations::CompressibleNavierStokesDiffusion3D{GradientVariablesEntropy})
    # Replace the velocity in the interior entropy variables by its tangential part, see
    # `velocity_tangential`; the other entropy variables are taken from the interior.
    negative_rho_inv_p = w_inner[5] # w_5 = -rho / p
    v1 = -w_inner[2] / negative_rho_inv_p
    v2 = -w_inner[3] / negative_rho_inv_p
    v3 = -w_inner[4] / negative_rho_inv_p
    v1_wall, v2_wall, v3_wall = velocity_tangential(normal, v1, v2, v3)

    return SVector(w_inner[1], -v1_wall * negative_rho_inv_p,
                   -v2_wall * negative_rho_inv_p,
                   -v3_wall * negative_rho_inv_p, negative_rho_inv_p)
end

# Dirichlet Boundary Condition for e.g. P4est mesh
@inline function (boundary_condition::BoundaryConditionDirichlet)(flux_inner,
                                                                  u_inner,
                                                                  normal::AbstractVector,
                                                                  x, t,
                                                                  operator_type::Gradient,
                                                                  equations::CompressibleNavierStokesDiffusion3D{GradientVariablesPrimitive})
    # BCs are usually specified as conservative variables so we convert them to primitive variables
    #  because the gradients are assumed to be with respect to the primitive variables
    u_boundary = boundary_condition.boundary_value_function(x, t, equations)

    return cons2prim_temperature(u_boundary, equations)
end

# The BC imposition is the same for both `GradientVariablesPrimitive` and `GradientVariablesEntropy`.
@inline function (boundary_condition::BoundaryConditionDirichlet)(flux_inner,
                                                                  u_inner,
                                                                  normal::AbstractVector,
                                                                  x, t,
                                                                  operator_type::Divergence,
                                                                  equations::CompressibleNavierStokesDiffusion3D)
    # for Dirichlet boundary conditions, we do not impose any conditions on the parabolic fluxes
    return flux_inner
end
end # @muladd
