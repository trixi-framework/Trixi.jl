# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    DiffusionModelNavierStokes(equations_parabolic, viscosity;
                               Prandtl = base_equations(equations_parabolic).Pr)

Diffusion model adding the artificial kinematic viscosity ``\nu`` computed by
`viscosity` (e.g., [`ViscosityIndicator`](@ref)) to the diffusion coefficients of the
compressible Navier-Stokes equations `equations_parabolic` (e.g.,
[`CompressibleNavierStokesDiffusion2D`](@ref)). The dynamic viscosity ``\mu`` and the
thermal conductivity ``\kappa`` are replaced by
```math
\mu + \rho \nu, \qquad \kappa + \frac{c_p \rho \nu}{\mathrm{Pr}},
```
where ``c_p`` is the specific heat at constant pressure and ``\mathrm{Pr}`` is the
Prandtl number `Prandtl` of the artificial viscosity.

In contrast to [`DiffusionModelLaplacian`](@ref), there is no diffusive mass flux,
i.e., the density is not regularized.

See [`AbstractDiffusionModel`](@ref) for the restrictions of the current implementation.

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
struct DiffusionModelNavierStokes{NDIMS, NVARS, GradientVariables,
                                  EquationsParabolic <:
                                  AbstractEquationsParabolic{NDIMS, NVARS,
                                                             GradientVariables},
                                  Viscosity, RealT <: Real} <:
       AbstractDiffusionModel{NDIMS, NVARS, GradientVariables}
    equations_parabolic::EquationsParabolic
    viscosity::Viscosity
    Prandtl::RealT
    kappa_over_mu::RealT # c_p / Prandtl, cf. `CompressibleNavierStokesDiffusion2D`

    function DiffusionModelNavierStokes(equations_parabolic::AbstractEquationsParabolic{NDIMS,
                                                                                        NVARS,
                                                                                        GradientVariables},
                                        viscosity;
                                        Prandtl = nothing) where {NDIMS, NVARS,
                                                                  GradientVariables}
        # A sum of diffusion models has several parabolic fluxes, which cannot be
        # expressed by modifying the diffusion coefficients of one of them
        if equations_parabolic isa DiffusionModelSum
            throw(ArgumentError("`DiffusionModelNavierStokes` cannot wrap a `DiffusionModelSum`. " *
                                "Wrap a member of the `DiffusionModelSum` instead."))
        end
        # The diffusion coefficients of the innermost equations are modified
        BaseEquationsType = AbstractCompressibleNavierStokesDiffusion
        equations_base = base_equations(equations_parabolic)
        if !(equations_base isa BaseEquationsType)
            throw(ArgumentError("`DiffusionModelNavierStokes` cannot modify the diffusion " *
                                "coefficients of `$(nameof(typeof(equations_base)))`."))
        end
        if nauxvariables(equations_base) > 0
            throw(ArgumentError("`DiffusionModelNavierStokes` does not support auxiliary " *
                                "variables."))
        end
        # The thermal conductivity is computed as for the physical viscosity,
        # see the constructor of `CompressibleNavierStokesDiffusion2D`
        (; gamma, inv_gamma_minus_one, R, Pr) = equations_base
        if Prandtl === nothing
            Prandtl = Pr
        end
        kappa_over_mu = gamma * inv_gamma_minus_one * R / Prandtl
        Prandtl, kappa_over_mu = promote(Prandtl, kappa_over_mu)
        return new{NDIMS, NVARS, GradientVariables, typeof(equations_parabolic),
                   typeof(viscosity), typeof(Prandtl)}(equations_parabolic, viscosity,
                                                       Prandtl, kappa_over_mu)
    end
end

# The model variable is the artificial dynamic viscosity `rho * nu`. It is stored
# instead of the kinematic viscosity `nu` since the density is not directly available
# from the gradient variables passed to the parabolic flux.
@inline nmodelvars(::DiffusionModelNavierStokes) = 1

@inline function diffusivities(u, model_vars::Tuple,
                               equations::DiffusionModelNavierStokes)
    mu = first(model_vars)[1]
    kappa = equations.kappa_over_mu * mu
    return SVector(mu, kappa) +
           diffusivities(u, Base.tail(model_vars), inner_equations(equations))
end
end # @muladd
