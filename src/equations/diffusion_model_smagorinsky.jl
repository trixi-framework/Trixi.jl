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
                                 AbstractCompressibleNavierStokesDiffusion{NDIMS,
                                                                           NVARS,
                                                                           GradientVariables},
                                 RealT <: Real} <:
       AbstractDiffusionModel{NDIMS, NVARS, GradientVariables}
    equations_parabolic::EquationsParabolic
    C_s::RealT
    Prandtl_turbulent::RealT
    kappa_over_mu::RealT # c_p / Prandtl_turbulent

    function DiffusionModelSmagorinsky(equations_parabolic::AbstractCompressibleNavierStokesDiffusion{NDIMS,
                                                                                                      NVARS,
                                                                                                      GradientVariables};
                                       C_s = 0.17,
                                       Prandtl_turbulent = 0.9) where {NDIMS, NVARS,
                                                                       GradientVariables
                                                                       }
        (; gamma, inv_gamma_minus_one, R) = equations_parabolic
        kappa_over_mu = gamma * inv_gamma_minus_one * R / Prandtl_turbulent
        C_s, Prandtl_turbulent, kappa_over_mu = promote(C_s, Prandtl_turbulent,
                                                        kappa_over_mu)
        return new{NDIMS, NVARS, GradientVariables, typeof(equations_parabolic),
                   typeof(C_s)}(equations_parabolic, C_s, Prandtl_turbulent,
                                kappa_over_mu)
    end
end

# The model variable is the filter width `Delta`, which depends on the mesh and the
# solver. Everything else is computed pointwise in the parabolic flux.
@inline nmodelvars(::DiffusionModelSmagorinsky) = 1

function calc_model_vars!(model_vars, u, u_transformed, gradients, t,
                          model::DiffusionModelSmagorinsky, mesh, dg, cache)
    @threaded for element in eachelement(dg, cache)
        filter_width = element_length(element, mesh, dg, cache) / nnodes(dg)
        for node in eachnodeindex(mesh, dg)
            model_vars[1, node, element] = filter_width
        end
    end

    return nothing
end

# Diffusion coefficients including the eddy viscosity `mu_t = rho (C_s Delta)^2 |S|`
# and the eddy conductivity. In contrast to diffusion models with a viscosity that is
# independent of the gradients, they depend on the tuple `gradients` of the derivatives
# of the gradient variables `u` in each coordinate direction.
@inline function diffusivities(u, gradients, model_vars,
                               equations::DiffusionModelSmagorinsky)
    equations_parabolic = base_equations(equations)
    filter_width = model_vars[1]

    # Derivatives of the velocities in each coordinate direction
    velocity_gradients = map(gradients) do gradient
        return convert_derivative_to_velocity(u, gradient, equations_parabolic)
    end
    rho = convert_transformed_to_density(u, equations_parabolic)
    mu_t = rho * (equations.C_s * filter_width)^2 *
           strain_rate_magnitude(velocity_gradients...)
    kappa_t = equations.kappa_over_mu * mu_t
    return SVector(mu_t, kappa_t) + diffusivities(u, equations_parabolic)
end

@inline function flux(u, gradients, model_vars, orientation::Integer,
                      equations_parabolic::DiffusionModelSmagorinsky)
    return flux(u, gradients, orientation,
                diffusivities(u, gradients, model_vars, equations_parabolic),
                base_equations(equations_parabolic))
end

# Density computed from the gradient variables `u`
@inline function convert_transformed_to_density(u,
                                                ::AbstractCompressibleNavierStokesDiffusion{NDIMS,
                                                                                            NVARS,
                                                                                            GradientVariablesPrimitive}) where {
                                                                                                                                NDIMS,
                                                                                                                                NVARS
                                                                                                                                }
    return u[1]
end

@inline function convert_transformed_to_density(w,
                                                equations::AbstractCompressibleNavierStokesDiffusion{NDIMS,
                                                                                                     NVARS,
                                                                                                     GradientVariablesEntropy}) where {
                                                                                                                                       NDIMS,
                                                                                                                                       NVARS
                                                                                                                                       }
    return entropy2cons(w, equations)[1]
end

# Derivatives of the velocities, see also the methods in `diffusion_models.jl`
@inline function convert_derivative_to_velocity(u, gradient,
                                                equations::CompressibleNavierStokesDiffusion3D)
    _, dv1, dv2, dv3, _ = convert_derivative_to_primitive(u, gradient, equations)
    return SVector(dv1, dv2, dv3)
end

# Magnitude `sqrt(2 S_ij S_ij)` of the strain rate tensor `S` computed from the
# derivatives of the velocities in each coordinate direction
@inline function strain_rate_magnitude(dvdx, dvdy)
    S12 = 0.5f0 * (dvdy[1] + dvdx[2])
    return sqrt(2 * (dvdx[1]^2 + dvdy[2]^2 + 2 * S12^2))
end

@inline function strain_rate_magnitude(dvdx, dvdy, dvdz)
    S12 = 0.5f0 * (dvdy[1] + dvdx[2])
    S13 = 0.5f0 * (dvdz[1] + dvdx[3])
    S23 = 0.5f0 * (dvdz[2] + dvdy[3])
    return sqrt(2 * (dvdx[1]^2 + dvdy[2]^2 + dvdz[3]^2 +
                     2 * (S12^2 + S13^2 + S23^2)))
end
end # @muladd
