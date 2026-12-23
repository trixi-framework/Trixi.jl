# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

"""
    AbstractDiffusionModel{NDIMS, NVARS, GradientVariables} <:
        AbstractEquationsParabolic{NDIMS, NVARS, GradientVariables}

Abstract supertype of diffusion models, i.e., parabolic equations wrapping other
parabolic equations and modifying their diffusion coefficients, see
[`diffusivities`](@ref). In contrast to the diffusion coefficients of the wrapped
equations, the modified coefficients may depend on the mesh and the discretization,
e.g., on the size of an element or on a shock indicator. Diffusion models are used for
artificial viscosities and turbulence models.

A diffusion model stores variables at each node (the *model variables*, e.g., an
artificial viscosity). They are computed once per evaluation of the parabolic
right-hand side from the solution and its gradients, and are passed to the parabolic
flux of the diffusion model. Diffusion models can be nested; the contributions of all
models to the diffusion coefficients are added.

Diffusion models are currently only implemented for the `DGSEM` solver on serial
`TreeMesh`es and `P4estMesh`es in 2D and 3D without adaptive mesh refinement, and require a
[`SemidiscretizationHyperbolicParabolic`](@ref). Auxiliary variables are not supported.
The time step restriction of the modified diffusion coefficients is not taken into
account by the [`StepsizeCallback`](@ref), which only uses the diffusion coefficients
of the wrapped equations.

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
abstract type AbstractDiffusionModel{NDIMS, NVARS, GradientVariables} <:
              AbstractEquationsParabolic{NDIMS, NVARS, GradientVariables} end

# The parabolic equations wrapped by a diffusion model, which can be another diffusion model
@inline inner_equations(equations::AbstractDiffusionModel) = equations.equations_parabolic

# The innermost parabolic equations, i.e., the first ones that are not a diffusion model.
# Everything but the model variables and the parabolic fluxes is computed using them,
# e.g., the variable transformation and the boundary conditions.
@inline function base_equations(equations::AbstractDiffusionModel)
    return base_equations(inner_equations(equations))
end
@inline base_equations(equations::AbstractEquationsParabolic) = equations

# Number of model variables stored at each node by a diffusion model (not including the
# diffusion models it wraps). The model variables may carry information on the mesh
# and the discretization (e.g., an artificial viscosity scaled by the size of an
# element) and are not necessarily viscosity coefficients.
function nmodelvars end

function varnames(variable_mapping, equations::AbstractDiffusionModel)
    return varnames(variable_mapping, base_equations(equations))
end

function gradient_variable_transformation(equations::AbstractDiffusionModel)
    return gradient_variable_transformation(base_equations(equations))
end

@inline function nauxvariables(equations::AbstractDiffusionModel)
    return nauxvariables(base_equations(equations))
end

# The diffusivity of a diffusion model depends on the solution, even if the diffusivity
# of the wrapped equations is constant. In particular, the parabolic terms are not linear.
@inline have_constant_diffusivity(::AbstractDiffusionModel) = False()

# TODO: The contribution of the diffusion model is not taken into account yet, i.e.,
# the parabolic CFL condition only uses the diffusivity of the wrapped equations.
@inline function max_diffusivity(u, equations::AbstractDiffusionModel)
    equations_base = base_equations(equations)
    return max_diffusivity_base(u, have_constant_diffusivity(equations_base),
                                equations_base)
end
@inline max_diffusivity_base(u, ::True, equations) = max_diffusivity(equations)
@inline max_diffusivity_base(u, ::False, equations) = max_diffusivity(u, equations)

# Parabolic flux of a diffusion model. Here, `model_vars` is a tuple containing the
# model variables of this diffusion model and all diffusion models it wraps at a node,
# starting with the outermost one. All diffusion models modify the diffusion
# coefficients of the innermost equations, so that their flux needs to be evaluated
# only once.
# Note that this method has the same number of arguments as the parabolic fluxes with
# auxiliary variables, `flux(u, aux, gradients, orientation, equations_parabolic)`,
# which are not supported by diffusion models.
@inline function flux(u, gradients, model_vars::Tuple, orientation::Integer,
                      equations_parabolic::AbstractDiffusionModel)
    return flux(u, gradients, orientation,
                diffusivities(u, model_vars, equations_parabolic),
                base_equations(equations_parabolic))
end

# The model variables are only available in supported semidiscretizations
function flux(u, gradients, orientation::Integer,
              equations_parabolic::AbstractDiffusionModel)
    throw(ArgumentError("The parabolic flux of `$(nameof(typeof(equations_parabolic)))` " *
                        "requires its model variables, which are only available for " *
                        "the DGSEM solver on serial `TreeMesh`es and `P4estMesh`es in 2D and 3D " *
                        "with a `SemidiscretizationHyperbolicParabolic`."))
end

# Diffusion coefficients of the innermost equations modified by all diffusion models.
# A diffusion model adds its own contribution, computed from its model variables
# `first(model_vars)`, to the coefficients of the equations it wraps. This recursion
# ends at the innermost equations, which have no model variables.
@inline diffusivities(u, ::Tuple{}, equations::AbstractEquationsParabolic) = diffusivities(u,
                                                                                           equations)

function check_diffusion_model(equations_parabolic, BaseEquations, name)
    # A sum of diffusion models has several parabolic fluxes, which cannot be
    # expressed by modifying the diffusion coefficients of one of them
    if equations_parabolic isa DiffusionModelSum
        throw(ArgumentError("`$name` cannot wrap a `DiffusionModelSum`. Wrap a member " *
                            "of the `DiffusionModelSum` instead."))
    end
    equations_base = base_equations(equations_parabolic)
    if !(equations_base isa BaseEquations)
        throw(ArgumentError("`$name` cannot modify the diffusion coefficients of " *
                            "`$(nameof(typeof(equations_base)))`."))
    end
    if nauxvariables(equations_base) > 0
        throw(ArgumentError("`$name` does not support auxiliary variables."))
    end
    return nothing
end

@doc raw"""
    DiffusionModelLaplacian(equations_parabolic, viscosity)

Diffusion model adding the artificial viscosity ``\nu`` computed by `viscosity` (e.g.,
[`ViscosityIndicator`](@ref)) to the diffusivity ``\kappa`` of Laplacian diffusion terms
`equations_parabolic` such as [`LaplaceDiffusion2D`](@ref) or
[`LaplaceDiffusionEntropyVariables2D`](@ref), e.g.,
```math
\nabla \cdot ((\kappa + \nu) \nabla u).
```
The diffusivity ``\kappa`` of `equations_parabolic` may be zero.

Since the same viscosity is applied to all variables, the artificial viscosity also
adds a diffusive mass flux, which is in general not zero at wall boundaries.

See [`AbstractDiffusionModel`](@ref) for the restrictions of the current implementation.

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
struct DiffusionModelLaplacian{NDIMS, NVARS, GradientVariables,
                               EquationsParabolic <:
                               AbstractEquationsParabolic{NDIMS, NVARS,
                                                          GradientVariables},
                               Viscosity} <:
       AbstractDiffusionModel{NDIMS, NVARS, GradientVariables}
    equations_parabolic::EquationsParabolic
    viscosity::Viscosity

    function DiffusionModelLaplacian(equations_parabolic::AbstractEquationsParabolic{NDIMS,
                                                                                     NVARS,
                                                                                     GradientVariables},
                                     viscosity) where {NDIMS, NVARS, GradientVariables}
        check_diffusion_model(equations_parabolic, AbstractLaplaceDiffusion,
                              "DiffusionModelLaplacian")
        return new{NDIMS, NVARS, GradientVariables, typeof(equations_parabolic),
                   typeof(viscosity)}(equations_parabolic, viscosity)
    end
end

# The model variable is the artificial viscosity
@inline nmodelvars(::DiffusionModelLaplacian) = 1

@inline function diffusivities(u, model_vars::Tuple,
                               equations::DiffusionModelLaplacian)
    viscosity = first(model_vars)[1]
    return viscosity +
           diffusivities(u, Base.tail(model_vars), inner_equations(equations))
end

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
        check_diffusion_model(equations_parabolic,
                              AbstractCompressibleNavierStokesDiffusion,
                              "DiffusionModelNavierStokes")
        # The thermal conductivity is computed as for the physical viscosity,
        # see the constructor of `CompressibleNavierStokesDiffusion2D`
        (; gamma, inv_gamma_minus_one, R, Pr) = base_equations(equations_parabolic)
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
        check_diffusion_model(equations_parabolic,
                              AbstractCompressibleNavierStokesDiffusion,
                              "DiffusionModelSmagorinsky")
        (; gamma, inv_gamma_minus_one, R) = base_equations(equations_parabolic)
        kappa_over_mu = gamma * inv_gamma_minus_one * R / Prandtl_turbulent
        C_s, Prandtl_turbulent, kappa_over_mu = promote(C_s, Prandtl_turbulent,
                                                        kappa_over_mu)
        return new{NDIMS, NVARS, GradientVariables, typeof(equations_parabolic),
                   typeof(C_s)}(equations_parabolic, C_s, Prandtl_turbulent,
                                kappa_over_mu)
    end
end

# Diffusion models adding a dynamic viscosity and the corresponding thermal conductivity
# to the diffusion coefficients of the compressible Navier-Stokes equations
const DiffusionModelViscosityNavierStokes = Union{DiffusionModelNavierStokes,
                                                  DiffusionModelSmagorinsky}

# The model variable is the added dynamic viscosity, i.e., `rho * nu` for an artificial
# kinematic viscosity `nu` or the eddy viscosity `mu_t`. The dynamic viscosity is stored
# since the density is not directly available from the gradient variables passed to the
# parabolic flux.
@inline nmodelvars(::DiffusionModelViscosityNavierStokes) = 1

@inline function diffusivities(u, model_vars::Tuple,
                               equations::DiffusionModelViscosityNavierStokes)
    mu = first(model_vars)[1]
    kappa = equations.kappa_over_mu * mu
    return SVector(mu, kappa) +
           diffusivities(u, Base.tail(model_vars), inner_equations(equations))
end

@doc raw"""
    DiffusionModelSum(equations_parabolic...)

Sum of the parabolic terms of several parabolic equations, each of which can be wrapped
by diffusion models (see [`AbstractDiffusionModel`](@ref)), e.g., the compressible
Navier-Stokes equations and an artificial viscosity of Laplacian type,
```julia
equations_navier_stokes = CompressibleNavierStokesDiffusion2D(equations; mu, Prandtl,
                                                              gradient_variables = GradientVariablesEntropy())
equations_laplace = LaplaceDiffusionEntropyVariables2D(0.0, equations)
equations_parabolic = DiffusionModelSum(equations_navier_stokes,
                                        DiffusionModelLaplacian(equations_laplace,
                                                                viscosity))
```
The parabolic fluxes of all members are added. In contrast to nested diffusion models,
which modify the diffusion coefficients of a single parabolic flux, the members can
have parabolic fluxes of different forms.

The gradients are computed only once. Thus, all members must use the same gradient
variables, see [`gradient_variable_transformation`](@ref). Everything but the parabolic
fluxes (e.g., the names of the variables, the boundary conditions, which are applied to
the sum of the fluxes, and the time step restriction of the [`StepsizeCallback`](@ref))
is determined by the first member.

See [`AbstractDiffusionModel`](@ref) for the restrictions of the current implementation.

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
struct DiffusionModelSum{NDIMS, NVARS, GradientVariables,
                         Models <:
                         Tuple{AbstractEquationsParabolic{NDIMS, NVARS,
                                                          GradientVariables},
                               Vararg{AbstractEquationsParabolic{NDIMS, NVARS}}}} <:
       AbstractDiffusionModel{NDIMS, NVARS, GradientVariables}
    models::Models

    function DiffusionModelSum(models::Vararg{AbstractEquationsParabolic})
        model_first = first(models)
        transformation = gradient_variable_transformation(model_first)
        for model in models
            if ndims(model) != ndims(model_first) ||
               nvariables(model) != nvariables(model_first)
                throw(ArgumentError("All members of a `DiffusionModelSum` must have " *
                                    "the same number of dimensions and variables."))
            end
            # The gradients are computed once for all members
            if gradient_variable_transformation(model) !== transformation
                throw(ArgumentError("All members of a `DiffusionModelSum` must use the " *
                                    "same gradient variables, but " *
                                    "`$(nameof(typeof(base_equations(model))))` uses " *
                                    "`$(gradient_variable_transformation(model))` " *
                                    "instead of `$transformation`."))
            end
            if nauxvariables(model) > 0
                throw(ArgumentError("`DiffusionModelSum` does not support auxiliary " *
                                    "variables."))
            end
        end
        return new{ndims(model_first), nvariables(model_first),
                   gradient_variables_type(model_first), typeof(models)}(models)
    end
end

@inline function gradient_variables_type(::AbstractEquationsParabolic{NDIMS, NVARS,
                                                                      GradientVariables}) where {
                                                                                                 NDIMS,
                                                                                                 NVARS,
                                                                                                 GradientVariables
                                                                                                 }
    return GradientVariables
end

# The first member determines everything but the parabolic fluxes
@inline base_equations(equations::DiffusionModelSum) = base_equations(first(equations.models))

# Parabolic flux of a member of a `DiffusionModelSum`, i.e., its own contribution to the
# sum of the parabolic fluxes. Here, `model_vars` are the model variables of this
# member, which are an empty tuple for parabolic equations that are not wrapped by
# a diffusion model.
@inline function flux_diffusion_model(u, gradients, ::Tuple{}, orientation::Integer,
                                      equations::AbstractEquationsParabolic)
    return flux(u, gradients, orientation, equations)
end

@inline function flux_diffusion_model(u, gradients, model_vars::Tuple,
                                      orientation::Integer,
                                      equations::AbstractDiffusionModel)
    return flux(u, gradients, model_vars, orientation, equations)
end

# Here, `model_vars` is a tuple containing the model variables of each member (which
# are themselves tuples, see `flux_diffusion_model`).
@inline function flux(u, gradients, model_vars::Tuple, orientation::Integer,
                      equations_parabolic::DiffusionModelSum)
    return flux_diffusion_models(u, gradients, model_vars, orientation,
                                 equations_parabolic.models)
end

@inline function flux_diffusion_models(u, gradients, model_vars::Tuple{Any},
                                       orientation, models::Tuple{Any})
    return flux_diffusion_model(u, gradients, first(model_vars), orientation,
                                first(models))
end

@inline function flux_diffusion_models(u, gradients, model_vars::Tuple, orientation,
                                       models::Tuple)
    return flux_diffusion_model(u, gradients, first(model_vars), orientation,
                                first(models)) +
           flux_diffusion_models(u, gradients, Base.tail(model_vars), orientation,
                                 Base.tail(models))
end

# Derivatives of the velocities computed from the derivatives `gradient` of the gradient
# variables `u` in one coordinate direction. This is used by `ViscosityDucros`.
@inline function convert_derivative_to_velocity(u, gradient,
                                                equations::CompressibleNavierStokesDiffusion2D)
    _, dv1, dv2, _ = convert_derivative_to_primitive(u, gradient, equations)
    return SVector(dv1, dv2)
end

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

# Gradient variables are the conservative variables
@inline function convert_derivative_to_velocity(u, gradient,
                                                equations::LaplaceDiffusion2D{<:CompressibleEulerEquations2D})
    rho, rho_v1, rho_v2, _ = u
    drho, drho_v1, drho_v2, _ = gradient
    v1 = rho_v1 / rho
    v2 = rho_v2 / rho
    return SVector((drho_v1 - v1 * drho) / rho, (drho_v2 - v2 * drho) / rho)
end

# Gradient variables are the entropy variables `w`, which satisfy
# `v1 = -w[2] / w[4]` and `v2 = -w[3] / w[4]`, see `cons2entropy`
@inline function convert_derivative_to_velocity(w, gradient,
                                                equations::LaplaceDiffusionEntropyVariables{2,
                                                                                            <:CompressibleEulerEquations2D})
    _, w2, w3, w4 = w
    _, dw2, dw3, dw4 = gradient
    v1 = -w2 / w4
    v2 = -w3 / w4
    return SVector(-(dw2 + v1 * dw4) / w4, -(dw3 + v2 * dw4) / w4)
end
end # @muladd
