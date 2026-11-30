# Viscous and resistive MHD equations
abstract type AbstractViscoResistiveMhd{NDIMS, NVARS, GradientVariables} <:
              AbstractEquationsParabolic{NDIMS, NVARS, GradientVariables} end

# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    ViscoResistiveMhd3D(gamma, inv_gamma_minus_one,
                               μ, Pr, eta, kappa,
                               equations, gradient_variables)

These equations contain the viscous Navier-Stokes equations coupled to
the magnetic field together with the magnetic diffusion applied
to mass, momenta, magnetic field and total energy together with the advective terms from
the [`IdealGlmMhdEquations3D`](@ref).
Together they constitute the compressible, viscous and resistive MHD equations with energy.

- `gamma`: adiabatic constant,
- `mu`: dynamic viscosity,
- `Pr`: Prandtl number,
- `eta`: magnetic diffusion (resistivity)
- `equations`: instance of the [`IdealGlmMhdEquations3D`](@ref)
- `gradient_variables`: which variables the gradients are taken with respect to.
Defaults to `GradientVariablesPrimitive()`.

Fluid properties such as the dynamic viscosity $\mu$ and magnetic diffusion $\eta$
can be provided in any consistent unit system, e.g.,
[$\mu$] = kg m⁻¹ s⁻¹.

The equations given here are the visco-resistive part of the MHD equations
in conservation form:
```math
\overleftrightarrow{f}^\mathrm{\mu\eta} =
\begin{pmatrix}
\overrightarrow{0} \\
\underline{\tau} \\
\underline{\tau}\overrightarrow{v} - \overrightarrow{\nabla}q -
 \eta\left( (\overrightarrow{\nabla}\times\overrightarrow{B})\times\overrightarrow{B} \right) \\
\eta \left( (\overrightarrow{\nabla}\overrightarrow{B})^\mathrm{T} - \overrightarrow{\nabla}\overrightarrow{B} \right) \\
\overrightarrow{0}
\end{pmatrix},
```
where `\tau` is the viscous stress tensor and `q = \kappa \overrightarrow{\nabla} T`.
For the induction term we have the usual Laplace operator on the magnetic field
but we also include terms with `div(B)`.
Divergence cleaning is done using the `\psi` field.

For more details see e.g. arXiv:2012.12040.
"""
struct ViscoResistiveMhd3D{GradientVariables, RealT <: Real,
                           E <: AbstractIdealGlmMhdEquations{3}} <:
       AbstractViscoResistiveMhd{3, 9, GradientVariables}
    gamma::RealT               # ratio of specific heats
    inv_gamma_minus_one::RealT # = inv(gamma - 1); can be used to write slow divisions as fast multiplications
    mu::RealT                  # viscosity
    Pr::RealT                  # Prandtl number
    eta::RealT                 # magnetic diffusion
    kappa_over_mu::RealT       # modified thermal conductivity for Fourier's law
    max_visc_cond::RealT       # max(4/3, gamma/Pr) used for parabolic cfl => `max_diffusivity`
    equations_hyperbolic::E    # IdealGlmMhdEquations3D
    gradient_variables::GradientVariables # GradientVariablesPrimitive or GradientVariablesEntropy
end

# default to primitive gradient variables
function ViscoResistiveMhd3D(equations::IdealGlmMhdEquations3D;
                             mu, Prandtl, eta,
                             gradient_variables = GradientVariablesPrimitive())
    gamma = equations.gamma
    inv_gamma_minus_one = equations.inv_gamma_minus_one
    μ, Pr, eta = promote(mu, Prandtl, eta)

    # Under the assumption of constant Prandtl number the thermal conductivity
    # constant is kappa = gamma μ / ((gamma-1) Prandtl) (assuming R = 1).
    # Important note! Factor of μ is accounted for later in `flux`.
    # This avoids recomputation of kappa for non-constant μ.
    kappa_over_mu = gamma * inv_gamma_minus_one / Pr

    # See eq (3.25) from https://elib.dlr.de/50794/1/rdwight-PhDThesis-ImplicitAndAdjoint.pdf
    # and the relation (gamma - 1) * kappa = gamma * mu / Pr (assuming R = 1)
    gamma_over_Pr = gamma / Pr
    max_visc_cond = max(4 / 3, gamma_over_Pr)

    ViscoResistiveMhd3D{typeof(gradient_variables), typeof(gamma), typeof(equations)}(gamma,
                                                                                      inv_gamma_minus_one,
                                                                                      μ,
                                                                                      Pr,
                                                                                      eta,
                                                                                      kappa_over_mu,
                                                                                      max_visc_cond,
                                                                                      equations,
                                                                                      gradient_variables)
end

# We specialize this function to compute gradients of primitive variables instead of
# conservative variables.
function gradient_variable_transformation(::ViscoResistiveMhd3D{GradientVariablesPrimitive})
    return cons2prim_temperature
end

# cons2prim_temperature returns (rho, v1, v2, v3, T, B1, B2, B3, psi) where T = p/rho is temperature.
# This differs from the hyperbolic cons2prim which returns pressure as the 5th variable.
# Gradients are taken of these transformed variables, so the 5th gradient component is dT/dx,
# which is what the heat flux needs.
@inline function cons2prim_temperature(u, equations::ViscoResistiveMhd3D)
    rho, rho_v1, rho_v2, rho_v3, rho_e, B1, B2, B3, psi = u

    v1 = rho_v1 / rho
    v2 = rho_v2 / rho
    v3 = rho_v3 / rho
    p = (equations.gamma - 1) * (rho_e -
         0.5 * (rho_v1 * v1 + rho_v2 * v2 + rho_v3 * v3
                  + B1^2 + B2^2 + B3^2 + psi^2))
    T = p / rho # assumes R_specific = 1

    return SVector(rho, v1, v2, v3, T, B1, B2, B3, psi)
end

# Explicit formulas for the diffusive MHD fluxes are available, e.g., in Section 2
# of the paper by Rueda-Ramírez, Hennemann, Hindenlang, Winters, and Gassner
# "An Entropy Stable Nodal Discontinuous Galerkin Method for the resistive
#  MHD Equations. Part II: Subcell Finite Volume Shock Capturing"
function flux(u, gradients, orientation::Integer, equations::ViscoResistiveMhd3D)
    # Here, `u` is assumed to be the "transformed" variables specified by `gradient_variable_transformation`.
    rho, v1, v2, v3, T, B1, B2, B3, psi = convert_transformed_to_primitive(u, equations)
    # Here `gradients` is assumed to contain the gradients of the primitive variables (rho, v1, v2, v3, T)
    # either computed directly or reverse engineered from the gradient of the entropy variables
    # by way of the `convert_gradient_variables` function.

    @unpack eta = equations

    _, dv1dx, dv2dx, dv3dx, dTdx, dB1dx, dB2dx, dB3dx, _ = convert_derivative_to_primitive(u,
                                                                                           gradients[1],
                                                                                           equations)
    _, dv1dy, dv2dy, dv3dy, dTdy, dB1dy, dB2dy, dB3dy, _ = convert_derivative_to_primitive(u,
                                                                                           gradients[2],
                                                                                           equations)
    _, dv1dz, dv2dz, dv3dz, dTdz, dB1dz, dB2dz, dB3dz, _ = convert_derivative_to_primitive(u,
                                                                                           gradients[3],
                                                                                           equations)

    # Components of viscous stress tensor

    # Diagonal parts
    # (4/3 * (v1)_x - 2/3 * ((v2)_y + (v3)_z)
    tau_11 = 4.0 / 3.0 * dv1dx - 2.0 / 3.0 * (dv2dy + dv3dz)
    # (4/3 * (v2)_y - 2/3 * ((v1)_x + (v3)_z)
    tau_22 = 4.0 / 3.0 * dv2dy - 2.0 / 3.0 * (dv1dx + dv3dz)
    # (4/3 * (v3)_z - 2/3 * ((v1)_x + (v2)_y)
    tau_33 = 4.0 / 3.0 * dv3dz - 2.0 / 3.0 * (dv1dx + dv2dy)

    # Off diagonal parts, exploit that stress tensor is symmetric
    # ((v1)_y + (v2)_x)
    tau_12 = dv1dy + dv2dx # = tau_21
    # ((v1)_z + (v3)_x)
    tau_13 = dv1dz + dv3dx # = tau_31
    # ((v2)_z + (v3)_y)
    tau_23 = dv2dz + dv3dy # = tau_32

    # Fick's law q = -kappa * grad(T) = -kappa * grad(p / (R rho))
    # with thermal diffusivity constant kappa = gamma μ R / ((gamma-1) Pr)
    # Note, the gas constant cancels under this formulation, so it is not present
    # in the implementation
    q1 = equations.kappa_over_mu * dTdx
    q2 = equations.kappa_over_mu * dTdy
    q3 = equations.kappa_over_mu * dTdz

    # Constant dynamic viscosity is copied to a variable for readability.
    # Offers flexibility for dynamic viscosity via Sutherland's law where it depends
    # on temperature and reference values, Ts and Tref such that mu(T)
    mu = equations.mu

    if orientation == 1
        # viscous flux components in the x-direction
        f1 = zero(rho)
        f2 = tau_11 * mu
        f3 = tau_12 * mu
        f4 = tau_13 * mu
        f5 = (v1 * tau_11 + v2 * tau_12 + v3 * tau_13 + q1) * mu +
             (B2 * (dB2dx - dB1dy) + B3 * (dB3dx - dB1dz)) * eta
        f6 = zero(rho)
        f7 = eta * (dB2dx - dB1dy)
        f8 = eta * (dB3dx - dB1dz)
        f9 = zero(rho)

        return SVector(f1, f2, f3, f4, f5, f6, f7, f8, f9)
    elseif orientation == 2
        # viscous flux components in the y-direction
        # Note, symmetry is exploited for tau_12 = tau_21
        g1 = zero(rho)
        g2 = tau_12 * mu # tau_21 * mu
        g3 = tau_22 * mu
        g4 = tau_23 * mu
        g5 = (v1 * tau_12 + v2 * tau_22 + v3 * tau_23 + q2) * mu +
             (B1 * (dB1dy - dB2dx) + B3 * (dB3dy - dB2dz)) * eta
        g6 = eta * (dB1dy - dB2dx)
        g7 = zero(rho)
        g8 = eta * (dB3dy - dB2dz)
        g9 = zero(rho)

        return SVector(g1, g2, g3, g4, g5, g6, g7, g8, g9)
    else # if orientation == 3
        # viscous flux components in the z-direction
        # Note, symmetry is exploited for tau_13 = tau_31, tau_23 = tau_32
        h1 = zero(rho)
        h2 = tau_13 * mu # tau_31 * mu
        h3 = tau_23 * mu # tau_32 * mu
        h4 = tau_33 * mu
        h5 = (v1 * tau_13 + v2 * tau_23 + v3 * tau_33 + q3) * mu +
             (B1 * (dB1dz - dB3dx) + B2 * (dB2dz - dB3dy)) * eta
        h6 = eta * (dB1dz - dB3dx)
        h7 = eta * (dB2dz - dB3dy)
        h8 = zero(rho)
        h9 = zero(rho)

        return SVector(h1, h2, h3, h4, h5, h6, h7, h8, h9)
    end
end

# the `flux` function takes in transformed variables `u` which depend on the type of the gradient variables.
# For CNS, it is simplest to formulate the viscous terms in primitive variables, so we transform the transformed
# variables into primitive variables.
@inline function convert_transformed_to_primitive(u_transformed,
                                                  equations::ViscoResistiveMhd3D{GradientVariablesPrimitive})
    return u_transformed
end

# Takes the solution values `u` and gradient of the entropy variables (w_2, w_3, w_4, w_5) and
# reverse engineers the gradients to be terms of the primitive variables (v1, v2, v3, T).
# Helpful because then the diffusive fluxes have the same form as on paper.
# Note, the first component of `gradient_entropy_vars` contains gradient(rho) which is unused.
# TODO: parabolic; entropy stable viscous terms
@inline function convert_derivative_to_primitive(u, gradient,
                                                 ::ViscoResistiveMhd3D{GradientVariablesPrimitive})
    return gradient
end

@doc raw"""
    max_diffusivity(u, equations::ViscoResistiveMhd3D)

    # Returns
    - `max(equations.mu / rho * equations.max_visc_cond, equations.eta)`
    where `max_visc_cond = max(4/3, gamma_over_Pr)` is computed in the constructor.

    For the diffusive estimate we use the eigenvalues of the diffusivity matrix,
    as suggested in Section 3.5 of
    - Krais et al. (2021)
    FLEXI: A high order discontinuous Galerkin framework for hyperbolic–parabolic conservation laws
    [DOI: 10.1016/j.camwa.2020.05.004](https://doi.org/10.1016/j.camwa.2020.05.004)
"""
@inline function max_diffusivity(u, equations::ViscoResistiveMhd3D)
    rho = u[1]
    return max(equations.mu / rho * equations.max_visc_cond, equations.eta)
end

# Calculate the magnetic energy for a conservative state `cons'.
@inline function energy_magnetic_mhd(cons, ::ViscoResistiveMhd3D)
    return 0.5 * (cons[6]^2 + cons[7]^2 + cons[8]^2)
end
end # @muladd
