# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    DiffusionModelSmagorinsky(equations_parabolic; C_s = 0.17, Prandtl_turbulent = 0.9)

Smagorinsky subgrid-scale model for large eddy simulations (LES) with the compressible
Navier-Stokes equations `equations_parabolic` (e.g.,
[`CompressibleNavierStokesDiffusion3D`](@ref)). The eddy viscosity
```math
\mu_t = \rho (C_s \Delta)^2 |S|, \quad |S| = \sqrt{2 S_{ij} S_{ij}},
```
with the strain rate tensor ``S`` and the Smagorinsky constant ``C_s`` is added to the
dynamic viscosity, and the eddy conductivity ``\kappa_t = c_p \mu_t / \mathrm{Pr}_t``
with the turbulent Prandtl number `Prandtl_turbulent` is added to the thermal
conductivity. The filter width ``\Delta = h / (N + 1)`` is computed from the length
``h`` of each element (the ``d``-th root of its volume in ``d`` dimensions) and the
polynomial degree ``N`` of the solver.

See [`AbstractDiffusionModel`](@ref) for the restrictions of the current implementation.

References:
- Joseph Smagorinsky (1963)
  General circulation experiments with the primitive equations: I. The basic experiment
  [DOI: 10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2](https://doi.org/10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2)
- Douglas K. Lilly (1967)
  The representation of small-scale turbulence in numerical simulation experiments
  Proceedings of the IBM Scientific Computing Symposium on Environmental Sciences, 195-210

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
struct DiffusionModelSmagorinsky{NDIMS, NVARS, GradientVariables,
                                 EquationsParabolic <:
                                 AbstractEquationsParabolic{NDIMS, NVARS,
                                                            GradientVariables},
                                 RealT <: Real} <:
       AbstractDiffusionModel{NDIMS, NVARS, GradientVariables}
    equations_parabolic::EquationsParabolic
    C_s::RealT
    Prandtl_turbulent::RealT
    kappa_over_mu::RealT # c_p / Prandtl_turbulent

    function DiffusionModelSmagorinsky(equations_parabolic::AbstractEquationsParabolic{NDIMS,
                                                                                       NVARS,
                                                                                       GradientVariables};
                                       C_s = 0.17,
                                       Prandtl_turbulent = 0.9) where {NDIMS, NVARS,
                                                                       GradientVariables
                                                                       }
        # A sum of diffusion models has several parabolic fluxes, which cannot be
        # expressed by modifying the diffusion coefficients of one of them
        if equations_parabolic isa DiffusionModelSum
            throw(ArgumentError("`DiffusionModelSmagorinsky` cannot wrap a `DiffusionModelSum`. " *
                                "Wrap a member of the `DiffusionModelSum` instead."))
        end
        # The diffusion coefficients of the innermost equations are modified
        BaseEquationsType = AbstractCompressibleNavierStokesDiffusion
        equations_base = base_equations(equations_parabolic)
        if !(equations_base isa BaseEquationsType)
            throw(ArgumentError("`DiffusionModelSmagorinsky` cannot modify the diffusion " *
                                "coefficients of `$(nameof(typeof(equations_base)))`."))
        end
        if nauxvariables(equations_base) > 0
            throw(ArgumentError("`DiffusionModelSmagorinsky` does not support auxiliary " *
                                "variables."))
        end
        (; gamma, inv_gamma_minus_one, R) = equations_base
        kappa_over_mu = gamma * inv_gamma_minus_one * R / Prandtl_turbulent
        C_s, Prandtl_turbulent, kappa_over_mu = promote(C_s, Prandtl_turbulent,
                                                        kappa_over_mu)
        return new{NDIMS, NVARS, GradientVariables, typeof(equations_parabolic),
                   typeof(C_s)}(equations_parabolic, C_s, Prandtl_turbulent,
                                kappa_over_mu)
    end
end

# The model variable is the eddy viscosity `mu_t`
@inline nmodelvars(::DiffusionModelSmagorinsky) = 1

@inline function diffusivities(u, model_vars::Tuple,
                               equations::DiffusionModelSmagorinsky)
    mu_t = first(model_vars)[1]
    kappa_t = equations.kappa_over_mu * mu_t
    return SVector(mu_t, kappa_t) +
           diffusivities(u, Base.tail(model_vars), inner_equations(equations))
end
end # @muladd
