# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    CompressibleNavierStokesDiffusion1D(equations; mu, Prandtl, R=1,
                                        gradient_variables=GradientVariablesPrimitive())

Contains the diffusion (i.e. parabolic) terms applied
to mass, momenta, and total energy together with the advective terms from
the [`CompressibleEulerEquations1D`](@ref).

- `equations`: instance of the [`CompressibleEulerEquations1D`](@ref)
- `mu`: dynamic viscosity,
- `Prandtl`: Prandtl number,
- `R`: specific gas constant (defaults to 1),
- `gradient_variables`: which variables the gradients are taken with respect to.
                        Defaults to [`GradientVariablesPrimitive()`](@ref).
                        For an entropy stable formulation, use [`GradientVariablesEntropy()`](@ref).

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
\rho \\ \rho v_1 \\ \rho e_{\text{total}}
\end{pmatrix}
+
\frac{\partial}{\partial x}
\begin{pmatrix}
 \rho v_1 \\ \rho v_1^2 + p \\ (\rho e_{\text{total}} + p) v_1
\end{pmatrix}
=
\frac{\partial}{\partial x}
\begin{pmatrix}
0 \\ \tau \\ \tau v_1 - q
\end{pmatrix}
```
where the system is closed with the ideal gas assumption giving
```math
p = (\gamma - 1) \left( \rho e_{\text{total}} - \frac{1}{2} \rho v_1^2 \right)
```
as the pressure. The value of the adiabatic constant `gamma` is taken from the [`CompressibleEulerEquations1D`](@ref).
The terms on the right hand side of the system above
are built from the viscous stress
```math
\tau = \frac{4}{3} \mu \frac{\partial}{\partial x} v_1
```
where the heat flux is
```math
q = -\kappa \frac{\partial}{\partial x} \left(T\right),\quad T = \frac{p}{R\rho}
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
q = -\kappa \frac{\partial}{\partial x} \left(T\right) = -\frac{\gamma \mu}{(\gamma - 1)\textrm{Pr}} \frac{\partial}{\partial x} \left(\frac{p}{\rho}\right).
```
However, the [`flux`](@ref) function uses the first of these expressions,
i.e., both the thermal conductivity ``\kappa`` and the temperature ``T`` include ``R``.

In one spatial dimensions we require gradients for two quantities, e.g.,
primitive quantities
```math
\frac{\partial}{\partial x} v_1,\, \frac{\partial}{\partial x} T
```
or the entropy variables
```math
\frac{\partial}{\partial x} w_2,\, \frac{\partial}{\partial x} w_3
```
where
```math
w_2 = \frac{\rho v_1}{p},\, w_3 = -\frac{\rho}{p}
```
"""
struct CompressibleNavierStokesDiffusion1D{GradientVariables, RealT <: Real, Mu,
                                           E <: AbstractCompressibleEulerEquations{1}} <:
       AbstractCompressibleNavierStokesDiffusion{1, 3, GradientVariables}
    # TODO: parabolic
    # Add NGRADS as a type parameter here and in AbstractEquationsParabolic, add `ngradients(...)` accessor function

    R::RealT                # specific gas constant
    mu::Mu                  # dynamic viscosity
    Pr::RealT               # Prandtl number
    kappa_over_mu::RealT    # modified thermal conductivity for Fourier's law
    max_visc_cond::RealT    # max(4/3, gamma/Pr) used for parabolic cfl => `max_diffusivity`

    equations_hyperbolic::E # `CompressibleEulerEquations1D`
    gradient_variables::GradientVariables # `GradientVariablesPrimitive` or `GradientVariablesEntropy`
end

# default to primitive gradient variables
function CompressibleNavierStokesDiffusion1D(equations::CompressibleEulerEquations1D;
                                             mu, Prandtl, R = 1,
                                             gradient_variables = GradientVariablesPrimitive())
    @unpack gamma, inv_gamma_minus_one = equations

    Pr = promote_type(typeof(gamma), typeof(Prandtl), typeof(R))(Prandtl)
    R = convert(typeof(Pr), R)
    # Under the assumption of constant Prandtl number the thermal conductivity
    # constant is kappa = gamma μ R / ((gamma-1) Prandtl).
    # Important note! Factor of μ is accounted for later in `flux`.
    # This avoids recomputation of kappa for non-constant μ.
    kappa_over_mu = gamma * inv_gamma_minus_one * R / Pr

    # See eq (3.25) from https://elib.dlr.de/50794/1/rdwight-PhDThesis-ImplicitAndAdjoint.pdf
    # and the relation (gamma - 1) * kappa = gamma * mu * R / Pr
    # which follows from Pr = c_p * mu / kappa and c_p = gamma * R / (gamma - 1)
    gamma_over_Pr = gamma / Pr
    max_visc_cond = max(convert(typeof(gamma_over_Pr), 4) / 3, gamma_over_Pr)

    return CompressibleNavierStokesDiffusion1D{typeof(gradient_variables),
                                               typeof(Pr), typeof(mu),
                                               typeof(equations)}(R, mu, Pr,
                                                                  kappa_over_mu,
                                                                  max_visc_cond,
                                                                  equations,
                                                                  gradient_variables)
end

# Together with our specialization of `Adapt.adapt_structure`,
# this allows to move semidiscretizations and their components including
# the equations to GPUs and adapt the floating point type, e.g.,
# to `Float32` to improve performance on GPUs.
function Base.similar(equations::CompressibleNavierStokesDiffusion1D,
                      ::Type{NewRealT}) where {NewRealT}
    mu = equations.mu isa Real ? convert(NewRealT, equations.mu) : equations.mu
    return CompressibleNavierStokesDiffusion1D(similar(equations.equations_hyperbolic,
                                                       NewRealT);
                                               mu = mu,
                                               Prandtl = convert(NewRealT,
                                                                 equations.Pr),
                                               R = convert(NewRealT, equations.R),
                                               gradient_variables = equations.gradient_variables)
end

# TODO: parabolic
# This is the flexibility a user should have to select the different gradient variable types
# varnames(::typeof(cons2prim)   , ::CompressibleNavierStokesDiffusion1D) = ("v1", "T")
# varnames(::typeof(cons2entropy), ::CompressibleNavierStokesDiffusion1D) = ("w2", "w3")

function varnames(variable_mapping,
                  equations_parabolic::CompressibleNavierStokesDiffusion1D)
    return varnames(variable_mapping, equations_parabolic.equations_hyperbolic)
end

# we specialize this function to compute gradients of primitive variables instead of
# conservative variables.
"""
    gradient_variable_transformation(equations::CompressibleNavierStokesDiffusion1D{GradientVariablesPrimitive})

Returns [`cons2prim_temperature`](@ref).
"""
function gradient_variable_transformation(::CompressibleNavierStokesDiffusion1D{GradientVariablesPrimitive})
    return cons2prim_temperature
end

"""
    gradient_variable_transformation(equations::CompressibleNavierStokesDiffusion1D{GradientVariablesEntropy})

Returns [`cons2entropy`](@ref).
"""
function gradient_variable_transformation(::CompressibleNavierStokesDiffusion1D{GradientVariablesEntropy})
    return cons2entropy
end

# Explicit formulas for the diffusive Navier-Stokes fluxes are available, e.g., in Section 2
# of the paper by Rueda-Ramírez, Hennemann, Hindenlang, Winters, and Gassner
# "An Entropy Stable Nodal Discontinuous Galerkin Method for the resistive
#  MHD Equations. Part II: Subcell Finite Volume Shock Capturing"
# where one sets the magnetic field components equal to 0.
@inline function flux(u, gradients, orientation::Integer,
                      equations::CompressibleNavierStokesDiffusion1D)
    return flux(u, gradients, orientation, diffusivities(u, equations), equations)
end

# Dynamic viscosity `mu` and thermal conductivity `kappa` used in the parabolic flux.
# Here, `u` is assumed to be the "transformed" variables specified by
# `gradient_variable_transformation`.
@inline function diffusivities(u, equations::CompressibleNavierStokesDiffusion1D)
    # In the simplest cases, the user passed in `mu` or `mu()`
    # (which returns just a constant) but
    # more complex functions like Sutherland's law are possible.
    # `dynamic_viscosity` is a helper function that handles both cases
    # by dispatching on the type of `equations.mu`.
    mu = dynamic_viscosity(u, equations)
    kappa = equations.kappa_over_mu * mu
    return SVector(mu, kappa)
end

# Version of the parabolic flux taking the dynamic viscosity `mu` and the thermal
# conductivity `kappa` as an argument, see `diffusivities`.
@inline function flux(u, gradients, orientation::Integer, diffusivities_,
                      equations::CompressibleNavierStokesDiffusion1D)
    mu, kappa = diffusivities_
    # Here, `u` is assumed to be the "transformed" variables specified by `gradient_variable_transformation`.
    v1, _ = convert_transformed_to_velocity_temperature(u, equations)
    # Here `gradients` is assumed to contain the gradients of the primitive variables (rho, v1, T)
    # either computed directly or reverse engineered from the gradient of the entropy variables
    # by way of the `convert_gradient_variables` function.
    _, dv1dx, dTdx = convert_derivative_to_primitive(u, gradients[1], equations)

    # Viscous stress (tensor) of a Newtonian fluid with zero bulk viscosity
    # (Stokes' hypothesis), see, e.g.,
    # https://en.wikipedia.org/wiki/Newtonian_fluid#General_compressible_case
    # tau = mu * (grad(v) + grad(v)^T - 2/3 div(v) I)
    # Thus, in 1D we have tau_11 = mu * (2 dv1/dx - 2/3 dv1/dx) = 4/3 mu dv1/dx.
    # For more details, see e.g. equation (5-1) in
    # - Wallace D. Hayes (1960)
    #   Gasdynamic Discontinuities
    #   https://www.jstor.org/stable/j.ctt183pmwn
    tau_11 = 4 * dv1dx / 3

    # Fourier's law q = -kappa * grad(T) = -kappa * grad(p / (R rho))
    # with thermal conductivity kappa = gamma μ R / ((gamma-1) Pr), see `diffusivities`.
    # Note, the gas constant R cancels mathematically in this formulation. However,
    # it is included in both `kappa` and the temperature gradient since the
    # gradient variables and boundary conditions use the temperature T = p / (R rho).
    # The heat flux is not multiplied by `mu` below since `kappa` is passed separately.
    q1 = kappa * dTdx

    # parabolic flux components in the x-direction
    f1 = 0
    f2 = tau_11 * mu
    f3 = v1 * tau_11 * mu + q1

    return SVector(f1, f2, f3)
end

@doc raw"""
    max_diffusivity(u, equations_parabolic::CompressibleNavierStokesDiffusion1D)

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

The eigenvalues of the diffusivity matrix in 1D are
``-\frac{\mu}{\rho} \{0, 4/3, \gamma/Pr\}``
and thus the largest absolute eigenvalue is
``\frac{\mu}{\rho} \max(4/3, \gamma/Pr)``.
"""
@inline function max_diffusivity(u,
                                 equations_parabolic::CompressibleNavierStokesDiffusion1D)
    # See for instance also the computation in FLUXO:
    # https://github.com/project-fluxo/fluxo/blob/c7e0cc9b7fd4569dcab67bbb6e5a25c0a84859f1/src/equation/navierstokes/calctimestep.f90#L122-L128
    #
    # Accordingly, the spectral radius/largest absolute eigenvalue can be computed as:
    return dynamic_viscosity_conservative(u, equations_parabolic) / u[1] *
           equations_parabolic.max_visc_cond
end

"""
    cons2prim_temperature(u, equations::CompressibleNavierStokesDiffusion1D)

Convert conservative variables `u` to primitive variables `(rho, v1, T)`.
In contrast to [`cons2prim`](@ref), this function returns temperature as the last variable instead of pressure.

!!! warning "Experimental code"
    This function is experimental and may change in any future release.
"""
@inline function cons2prim_temperature(u,
                                       equations::CompressibleNavierStokesDiffusion1D)
    rho, rho_v1, _ = u

    v1 = rho_v1 / rho
    T = temperature(u, equations)

    return SVector(rho, v1, T)
end

# Convert conservative variables to entropy
# TODO: parabolic. We can improve efficiency by not computing w_1, which involves logarithms
# This can be done by specializing `cons2entropy` and `entropy2cons` to `CompressibleNavierStokesDiffusion1D`,
# but this may be confusing to new users.
"""
    cons2entropy(u, equations::CompressibleNavierStokesDiffusion1D)

Forwards to [`cons2entropy(u, equations::CompressibleEulerEquations1D)`](@ref), i.e.,
the variable transformation is the same for the hyperbolic and parabolic terms.
"""
function cons2entropy(u, equations::CompressibleNavierStokesDiffusion1D)
    return cons2entropy(u, equations.equations_hyperbolic)
end
function entropy2cons(w, equations::CompressibleNavierStokesDiffusion1D)
    return entropy2cons(w, equations.equations_hyperbolic)
end

"""
    entropy2velocity_temperature(w, equations::AbstractCompressibleNavierStokesDiffusion{1, 3})

This directly converts entropy variables `w` to velocity and temperature, which are computed
from the entropy variables via
``T = -1/(w_3 R)`` and ``v_1 = -w_2/w_3``, where ``w_3 = -\\rho/p`` following

- Hughes, Franca, Mallet (1986)
  A new finite element formulation for CFD
  [DOI: 10.1016/0045-7825(86)90127-1](https://doi.org/10.1016/0045-7825(86)90127-1)
"""
@inline function entropy2velocity_temperature(w,
                                              equations::AbstractCompressibleNavierStokesDiffusion{1,
                                                                                                   3})
    inv_w3 = inv(w[3])
    # Convert to temperature T = p/(R * rho).
    # Since w3 = -rho/p, we have p/rho = -1/w3, so T = -1/(R * w3).
    T = -inv_w3 / equations.R
    v1 = -w[2] * inv_w3
    return SVector(v1, T)
end

"""
    convert_transformed_to_velocity_temperature(u_transformed, equations::CompressibleNavierStokesDiffusion1D)

Convert transformed gradient variables from [`gradient_variable_transformation`](@ref) to `(v_1, T)`. For
[`CompressibleNavierStokesDiffusion1D`](@ref), gradients are always converted to gradients of primitive variables,
so the parabolic fluxes only require velocity and temperature to evaluate.
"""
@inline function convert_transformed_to_velocity_temperature(u_transformed,
                                                             equations::CompressibleNavierStokesDiffusion1D{GradientVariablesPrimitive})
    _, v1, T = u_transformed
    return SVector(v1, T)
end

@inline function convert_transformed_to_velocity_temperature(u_transformed,
                                                             equations::CompressibleNavierStokesDiffusion1D{GradientVariablesEntropy})
    return entropy2velocity_temperature(u_transformed, equations)
end

# Takes the solution values `u` and gradient of the entropy variables (w_2, w_3) and
# reverse engineers the gradients to be terms of the primitive variables (v1, T).
# Helpful because then the diffusive fluxes have the same form as on paper.
# Note, the first component of `gradient_entropy_vars` contains gradient(rho) which is unused.
# TODO: parabolic; entropy stable parabolic terms
@inline function convert_derivative_to_primitive(u, gradient,
                                                 ::CompressibleNavierStokesDiffusion1D{GradientVariablesPrimitive})
    return gradient
end

# the first argument is always the "transformed" variables.
@inline function convert_derivative_to_primitive(w, gradient_entropy_vars,
                                                 equations::CompressibleNavierStokesDiffusion1D{GradientVariablesEntropy})
    v1, T = entropy2velocity_temperature(w, equations)
    RT = equations.R * T

    # entropy2velocity_temperature now returns the temperature T = p/(R rho).
    # Derivatives derived from w use factors of -1/w3 = p/rho = R * T, so we need to include R here
    return SVector(gradient_entropy_vars[1],
                   RT * (gradient_entropy_vars[2] + v1 * gradient_entropy_vars[3]), # dv1dx = R * T * (grad(w2) + v1 * grad(w3))
                   RT * T * gradient_entropy_vars[3]) # dTdx = R * T * T * grad(w3)
end

"""
    cons2prim(u, equations::CompressibleNavierStokesDiffusion1D)

Forwards to [`cons2prim(u, equations::CompressibleEulerEquations1D)`](@ref)
to convert conservative variables to primitive variables.
"""
@inline function cons2prim(u, equations::CompressibleNavierStokesDiffusion1D)
    return cons2prim(u, equations.equations_hyperbolic)
end
"""
    prim2cons(u, equations::CompressibleNavierStokesDiffusion1D)

Forwards to [`prim2cons(u, equations::CompressibleEulerEquations1D)`](@ref)
to convert primitive variables to conservative variables.
"""
@inline function prim2cons(u, equations::CompressibleNavierStokesDiffusion1D)
    return prim2cons(u, equations.equations_hyperbolic)
end

"""
    temperature(u, equations::CompressibleNavierStokesDiffusion1D)

Compute the temperature from the conservative variables `u`.
```math
T = \\frac{p}{R \\rho}
```
"""
@inline function temperature(u, equations::CompressibleNavierStokesDiffusion1D)
    rho, rho_v1, rho_e_total = u
    @unpack gamma, R = equations

    p = (gamma - 1) * (rho_e_total - 0.5f0 * rho_v1^2 / rho)
    T = p / (rho * R)
    return T
end

@inline function velocity(u, equations::CompressibleNavierStokesDiffusion1D)
    rho = u[1]
    v1 = u[2] / rho
    return v1
end

@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Adiabatic})(flux_inner,
                                                                                      u_inner,
                                                                                      orientation::Integer,
                                                                                      direction,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Gradient,
                                                                                      equations::CompressibleNavierStokesDiffusion1D{GradientVariablesPrimitive})
    v1 = boundary_condition.boundary_condition_velocity.boundary_value_function(x, t,
                                                                                equations)
    return SVector(u_inner[1], v1, u_inner[3])
end

@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Adiabatic})(flux_inner,
                                                                                      u_inner,
                                                                                      orientation::Integer,
                                                                                      direction,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Divergence,
                                                                                      equations::CompressibleNavierStokesDiffusion1D{GradientVariablesPrimitive})
    normal_heat_flux = boundary_condition.boundary_condition_heat_flux.boundary_value_normal_flux_function(x,
                                                                                                           t,
                                                                                                           equations)
    v1 = boundary_condition.boundary_condition_velocity.boundary_value_function(x, t,
                                                                                equations)
    _, tau_1n, _ = flux_inner # extract fluxes for 2nd equation
    normal_energy_flux = v1 * tau_1n + normal_heat_flux
    return SVector(flux_inner[1], flux_inner[2], normal_energy_flux)
end

@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Isothermal})(flux_inner,
                                                                                       u_inner,
                                                                                       orientation::Integer,
                                                                                       direction,
                                                                                       x,
                                                                                       t,
                                                                                       operator_type::Gradient,
                                                                                       equations::CompressibleNavierStokesDiffusion1D{GradientVariablesPrimitive})
    v1 = boundary_condition.boundary_condition_velocity.boundary_value_function(x, t,
                                                                                equations)
    T = boundary_condition.boundary_condition_heat_flux.boundary_value_function(x, t,
                                                                                equations)
    return SVector(u_inner[1], v1, T)
end

@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Isothermal})(flux_inner,
                                                                                       u_inner,
                                                                                       orientation::Integer,
                                                                                       direction,
                                                                                       x,
                                                                                       t,
                                                                                       operator_type::Divergence,
                                                                                       equations::CompressibleNavierStokesDiffusion1D{GradientVariablesPrimitive})
    return flux_inner
end

# specialized BC impositions for GradientVariablesEntropy.

# This should return a SVector containing the boundary values of entropy variables.
# Here, `w_inner` are the transformed variables (e.g., entropy variables).
#
# Taken from "Entropy stable modal discontinuous Galerkin schemes and wall boundary conditions
#             for the compressible Navier-Stokes equations" by Chan, Lin, Warburton 2022.
# DOI: 10.1016/j.jcp.2021.110723
@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Adiabatic})(flux_inner,
                                                                                      w_inner,
                                                                                      orientation::Integer,
                                                                                      direction,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Gradient,
                                                                                      equations::CompressibleNavierStokesDiffusion1D{GradientVariablesEntropy})
    v1 = boundary_condition.boundary_condition_velocity.boundary_value_function(x, t,
                                                                                equations)
    negative_rho_inv_p = w_inner[3] # w_3 = -rho / p
    return SVector(w_inner[1], -v1 * negative_rho_inv_p, negative_rho_inv_p)
end

# this is actually identical to the specialization for GradientVariablesPrimitive, but included for completeness.
@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Adiabatic})(flux_inner,
                                                                                      w_inner,
                                                                                      orientation::Integer,
                                                                                      direction,
                                                                                      x,
                                                                                      t,
                                                                                      operator_type::Divergence,
                                                                                      equations::CompressibleNavierStokesDiffusion1D{GradientVariablesEntropy})
    normal_heat_flux = boundary_condition.boundary_condition_heat_flux.boundary_value_normal_flux_function(x,
                                                                                                           t,
                                                                                                           equations)
    v1 = boundary_condition.boundary_condition_velocity.boundary_value_function(x, t,
                                                                                equations)
    _, tau_1n, _ = flux_inner # extract fluxes for 2nd equation
    normal_energy_flux = v1 * tau_1n + normal_heat_flux
    return SVector(flux_inner[1], flux_inner[2], normal_energy_flux)
end

@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Isothermal})(flux_inner,
                                                                                       w_inner,
                                                                                       orientation::Integer,
                                                                                       direction,
                                                                                       x,
                                                                                       t,
                                                                                       operator_type::Gradient,
                                                                                       equations::CompressibleNavierStokesDiffusion1D{GradientVariablesEntropy})
    v1 = boundary_condition.boundary_condition_velocity.boundary_value_function(x, t,
                                                                                equations)
    T = boundary_condition.boundary_condition_heat_flux.boundary_value_function(x, t,
                                                                                equations)

    # w3 = -rho/p = -1/(R * T)
    w3 = -1 / (equations.R * T)
    return SVector(w_inner[1], -v1 * w3, w3)
end

@inline function (boundary_condition::BoundaryConditionNavierStokesWall{<:NoSlip,
                                                                        <:Isothermal})(flux_inner,
                                                                                       w_inner,
                                                                                       orientation::Integer,
                                                                                       direction,
                                                                                       x,
                                                                                       t,
                                                                                       operator_type::Divergence,
                                                                                       equations::CompressibleNavierStokesDiffusion1D{GradientVariablesEntropy})
    return SVector(flux_inner[1], flux_inner[2], flux_inner[3])
end
end # @muladd
