# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    DiffusionModelNavierStokes(equations_parabolic, viscosity;
                               Prandtl = equations_parabolic.Pr)

Diffusion model adding the artificial kinematic viscosity ``\nu`` computed by
`viscosity` (e.g., [`ViscosityIndicatorWithScaling`](@ref)) to the diffusion coefficients of the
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
                                  AbstractCompressibleNavierStokesDiffusion{NDIMS,
                                                                            NVARS,
                                                                            GradientVariables},
                                  Viscosity, RealT <: Real} <:
       AbstractDiffusionModel{NDIMS, NVARS, GradientVariables}
    equations_parabolic::EquationsParabolic
    viscosity::Viscosity
    Prandtl::RealT
    kappa_over_mu::RealT # c_p / Prandtl, cf. `CompressibleNavierStokesDiffusion2D`

    function DiffusionModelNavierStokes(equations_parabolic::AbstractCompressibleNavierStokesDiffusion{NDIMS,
                                                                                                       NVARS,
                                                                                                       GradientVariables},
                                        viscosity;
                                        Prandtl = equations_parabolic.Pr) where {NDIMS,
                                                                                 NVARS,
                                                                                 GradientVariables
                                                                                 }
        # The thermal conductivity is computed as for the physical viscosity,
        # see the constructor of `CompressibleNavierStokesDiffusion2D`
        (; gamma, inv_gamma_minus_one, R) = equations_parabolic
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

@inline function diffusivities(u, model_vars, equations::DiffusionModelNavierStokes)
    mu = model_vars[1]
    kappa = equations.kappa_over_mu * mu
    return SVector(mu, kappa) + diffusivities(u, base_equations(equations))
end

# The model variable is the artificial dynamic viscosity, i.e., the artificial
# kinematic viscosity multiplied by the density
function calc_model_vars!(model_vars, u, u_transformed, gradients, t,
                          model::DiffusionModelNavierStokes,
                          mesh::Union{TreeMesh{2}, P4estMesh{2}}, dg, cache)
    equations_parabolic = base_equations(model)
    calc_viscosity!(model_vars, u, u_transformed, gradients, t, model.viscosity,
                    mesh, equations_parabolic, dg, cache)

    equations = equations_parabolic.equations_hyperbolic
    @threaded for element in eachelement(dg, cache)
        for j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u, equations, dg, i, j, element)
            model_vars[1, i, j, element] *= density(u_node, equations)
        end
    end

    return nothing
end
end # @muladd
