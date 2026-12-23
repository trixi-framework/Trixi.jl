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

# Derivatives of the velocities computed from the derivatives `gradient` of the gradient
# variables `u` in one coordinate direction. This is used by `ViscosityDucros`
# and `DiffusionModelSmagorinsky`.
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

# Each diffusion model is implemented in its own file. The parts depending on the
# solver are implemented in `solvers/dgsem_tree/diffusion_models.jl`.
include("diffusion_model_laplacian.jl")
include("diffusion_model_navier_stokes.jl")
include("diffusion_model_smagorinsky.jl")
include("diffusion_model_sum.jl")
