# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# This file contains the parts of diffusion models (see `AbstractDiffusionModel`)
# depending on the solver: the storage of the model variables, the stage of
# `rhs_parabolic!` computing them, and the computation of artificial viscosities.

@doc raw"""
    ViscosityIndicator(equations, indicator; scaling)

Artificial kinematic viscosity
```math
\nu = \alpha \, c \, \lambda_{\max} \frac{h}{N}
```
which is constant in each element. Here, ``\alpha \in [0, 1]`` is the value of
`indicator` in the element, ``c`` is the constant `scaling`, ``\lambda_{\max}`` is the
maximum wave speed of the hyperbolic `equations` in the element, ``h`` is the length of
the element, and ``N`` is the polynomial degree. It is passed to a diffusion model such
as [`DiffusionModelLaplacian`](@ref) or [`DiffusionModelNavierStokes`](@ref).

`indicator` can be any indicator returning one value in ``[0, 1]`` per element, e.g.,
[`IndicatorHennemannGassner`](@ref). It must be constructed with `alpha_max = 1`;
otherwise, the viscosity is capped at `alpha_max` times its maximum value.

The scaling of the viscosity follows
- Persson, Peraire (2006)
  Sub-cell shock capturing for discontinuous Galerkin methods
  [DOI: 10.2514/6.2006-112](https://doi.org/10.2514/6.2006-112)

and its combination with a Ducros sensor (see [`ViscosityDucros`](@ref)) follows
- Chapelier, Marchal (2026)
  Computers & Fluids 312, 107053

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
struct ViscosityIndicator{Equations, Indicator, RealT <: Real}
    equations::Equations
    indicator::Indicator
    scaling::RealT
end

function ViscosityIndicator(equations::AbstractEquations, indicator; scaling)
    return ViscosityIndicator{typeof(equations), typeof(indicator), typeof(scaling)}(equations,
                                                                                     indicator,
                                                                                     scaling)
end

@doc raw"""
    ViscosityDucros(viscosity)

Artificial viscosity obtained by multiplying another artificial `viscosity` (e.g.,
[`ViscosityIndicator`](@ref)) at each node by the Ducros sensor
```math
\frac{(\nabla \cdot v)^2}{(\nabla \cdot v)^2 + |\nabla \times v|^2 + 10^{-10}},
```
where ``v`` is the velocity. The sensor is close to one in regions dominated by
compression such as shocks and close to zero in regions dominated by vorticity.
The velocity gradients are computed from the gradients used for the parabolic terms.
The sensor is currently only implemented in 2D.

- Ducros, Ferrand, Nicoud, Weber, Darracq, Gacherieu, Poinsot (1999)
  Large-eddy simulation of the shock/turbulence interaction
  [DOI: 10.1006/jcph.1999.6238](https://doi.org/10.1006/jcph.1999.6238)

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
struct ViscosityDucros{Viscosity}
    viscosity::Viscosity
end

# The model variables of the diffusion models are stored as a tuple `cache.model_vars`
# of arrays `model_vars[v, i, j, element]` (2D), one for each diffusion model starting with
# the outermost one. They are only created for diffusion models. Note that these are
# variables of the diffusion model, which may carry information on the mesh and the
# discretization, and not necessarily viscosity coefficients.
# The model variables are initialized with zeros and computed in `rhs_parabolic!`.
# Thus, they are zero before the first evaluation of the parabolic right-hand side
# and contain the values of the last evaluation afterward.
# TODO: The model variables are stored at each node, although some diffusion models
# only need one value per element.
function create_cache_diffusion_model(mesh, equations_parabolic, solver, cache, uEltype)
    return NamedTuple()
end

function create_cache_diffusion_model(mesh, equations_parabolic::AbstractDiffusionModel,
                                      solver, cache, uEltype)
    throw(ArgumentError("Diffusion models such as `$(nameof(typeof(equations_parabolic)))` " *
                        "are only implemented for the DGSEM solver on serial " *
                        "`TreeMesh`es and `P4estMesh`es in 2D and 3D."))
end

function create_cache_diffusion_model(mesh::Union{TreeMeshSerial{2},
                                                  P4estMeshSerial{2},
                                                  TreeMeshSerial{3},
                                                  P4estMeshSerial{3}},
                                      equations_parabolic::AbstractDiffusionModel,
                                      dg::DGSEM, cache, uEltype)
    model_vars = create_model_vars(equations_parabolic, nnodes(dg),
                                   nelements(dg, cache), uEltype)
    return (; model_vars)
end

@inline create_model_vars(equations, n_nodes, n_elements, uEltype) = ()

@inline function create_model_vars(equations::AbstractDiffusionModel,
                                   n_nodes, n_elements, uEltype)
    # 2D: [var, i, j, element]
    # 3D: [var, i, j, k, element]
    node_sizes = ntuple(_ -> n_nodes, Val(ndims(equations)))
    model_vars = zeros(uEltype, nmodelvars(equations), node_sizes..., n_elements)
    return (model_vars,
            create_model_vars(inner_equations(equations), n_nodes, n_elements,
                              uEltype)...)
end

# The model variables of a `DiffusionModelSum` are a tuple containing the model
# variables of each member, i.e., a tuple of tuples of arrays. The entry of a member
# that is not wrapped by a diffusion model is an empty tuple.
@inline function create_model_vars(equations::DiffusionModelSum,
                                   n_nodes, n_elements, uEltype)
    return map(equations.models) do model
        return create_model_vars(model, n_nodes, n_elements, uEltype)
    end
end

# Since the `cache` is a `NamedTuple`, the check is resolved at compile time.
@inline function get_model_vars(cache)
    return haskey(cache, :model_vars) ? cache.model_vars : nothing
end

# The model variables at a node are returned as a tuple (wrapping a tuple of `SVector`s,
# one for each diffusion model) that is splatted when calling the parabolic flux as
# `flux(u_node, gradients_node, model_vars_node..., orientation, equations_parabolic)`.
# The tuple is empty if the `cache` does not store any model variables, so that this
# reduces to `flux(u_node, gradients_node, orientation, equations_parabolic)`.
@inline get_model_node_vars(::Nothing, equations, ::DG, indices...) = ()

Base.@propagate_inbounds function get_model_node_vars(model_vars::Tuple, equations,
                                                      dg::DG, indices...)
    return (_get_model_node_vars(model_vars, equations, dg, indices...),)
end

@inline _get_model_node_vars(::Tuple{}, equations, ::DG, indices...) = ()

# The model variables of a `DiffusionModelSum` at a node have the same nested
# structure as the stored arrays, see `create_model_vars`.
Base.@propagate_inbounds function _get_model_node_vars(model_vars::Tuple,
                                                       equations::DiffusionModelSum,
                                                       dg::DG, indices...)
    return _get_model_node_vars_sum(model_vars, equations.models, dg, indices...)
end

@inline _get_model_node_vars_sum(::Tuple{}, ::Tuple{}, ::DG, indices...) = ()

Base.@propagate_inbounds function _get_model_node_vars_sum(model_vars::Tuple,
                                                           models::Tuple, dg::DG,
                                                           indices...)
    return (_get_model_node_vars(first(model_vars), first(models), dg, indices...),
            _get_model_node_vars_sum(Base.tail(model_vars), Base.tail(models), dg,
                                     indices...)...)
end

Base.@propagate_inbounds function _get_model_node_vars(model_vars::Tuple,
                                                       equations::AbstractDiffusionModel,
                                                       dg::DG, indices...)
    model_vars_outer = first(model_vars)
    # Explicit bounds check, which can be removed by calling this function with `@inbounds`
    @boundscheck checkbounds(model_vars_outer, Base.OneTo(nmodelvars(equations)),
                             indices...)
    # Assume inbounds access now
    model_vars_node = SVector(ntuple(@inline(v->@inbounds model_vars_outer[v,
                                                                           indices...]),
                                     Val(nmodelvars(equations))))
    return (model_vars_node,
            _get_model_node_vars(Base.tail(model_vars), inner_equations(equations), dg,
                                 indices...)...)
end

# Compute the model variables of all diffusion models. This is called once per evaluation
# of the parabolic right-hand side after computing the gradients and before computing
# the parabolic fluxes. Nothing needs to be done for other parabolic equations.
@inline function calc_model_vars!(cache, u, u_transformed, gradients, t, mesh,
                                  equations_parabolic::AbstractEquationsParabolic, dg)
    return nothing
end

function calc_model_vars!(cache, u, u_transformed, gradients, t, mesh,
                          equations_parabolic::AbstractDiffusionModel, dg)
    model_vars = get_model_vars(cache)

    @trixi_timeit timer() "diffusion model variables" begin
        calc_model_vars_recursive!(model_vars, u, u_transformed, gradients, t,
                                   equations_parabolic, mesh, dg, cache)
    end

    return nothing
end

# Compute the model variables of the outermost diffusion model and continue with the
# diffusion models it wraps
@inline function calc_model_vars_recursive!(::Tuple{}, u, u_transformed, gradients, t,
                                            equations_parabolic, mesh, dg, cache)
    return nothing
end

@inline function calc_model_vars_recursive!(model_vars::Tuple, u, u_transformed,
                                            gradients, t,
                                            equations_parabolic::AbstractDiffusionModel,
                                            mesh, dg, cache)
    model_vars_outer = first(model_vars)
    # TODO: The model variables are not resized when the mesh is adapted
    if size(model_vars_outer, ndims(model_vars_outer)) != nelements(dg, cache)
        throw(ArgumentError("Diffusion models do not support adaptive mesh refinement."))
    end

    calc_model_vars!(model_vars_outer, u, u_transformed, gradients, t,
                     equations_parabolic, mesh, dg, cache)
    calc_model_vars_recursive!(Base.tail(model_vars), u, u_transformed, gradients, t,
                               inner_equations(equations_parabolic), mesh, dg, cache)
    return nothing
end

# Compute the model variables of all members of a `DiffusionModelSum`
@inline function calc_model_vars_recursive!(model_vars::Tuple, u, u_transformed,
                                            gradients, t,
                                            equations_parabolic::DiffusionModelSum,
                                            mesh, dg, cache)
    calc_model_vars_sum!(model_vars, u, u_transformed, gradients, t,
                         equations_parabolic.models, mesh, dg, cache)
    return nothing
end

@inline function calc_model_vars_sum!(::Tuple{}, u, u_transformed, gradients, t,
                                      ::Tuple{}, mesh, dg, cache)
    return nothing
end

@inline function calc_model_vars_sum!(model_vars::Tuple, u, u_transformed, gradients, t,
                                      models::Tuple, mesh, dg, cache)
    calc_model_vars_recursive!(first(model_vars), u, u_transformed, gradients, t,
                               first(models), mesh, dg, cache)
    calc_model_vars_sum!(Base.tail(model_vars), u, u_transformed, gradients, t,
                         Base.tail(models), mesh, dg, cache)
    return nothing
end

# The model variable is the artificial viscosity
function calc_model_vars!(model_vars, u, u_transformed, gradients, t,
                          model::DiffusionModelLaplacian, mesh, dg, cache)
    calc_viscosity!(model_vars, u, u_transformed, gradients, t, model.viscosity,
                    mesh, base_equations(model), dg, cache)
    return nothing
end

# The model variable is the artificial dynamic viscosity, i.e., the artificial
# kinematic viscosity multiplied by the density
function calc_model_vars!(model_vars, u, u_transformed, gradients, t,
                          model::DiffusionModelNavierStokes, mesh, dg, cache)
    equations_parabolic = base_equations(model)
    calc_viscosity!(model_vars, u, u_transformed, gradients, t, model.viscosity,
                    mesh, equations_parabolic, dg, cache)

    equations = equations_parabolic.equations_hyperbolic
    @threaded for element in eachelement(dg, cache)
        for node in eachnodeindex(mesh, dg)
            u_node = get_node_vars(u, equations, dg, Tuple(node)..., element)
            model_vars[1, node, element] *= density(u_node, equations)
        end
    end

    return nothing
end

# The model variable is the eddy viscosity `mu_t = rho (C_s Delta)^2 |S|`
function calc_model_vars!(model_vars, u, u_transformed, gradients, t,
                          model::DiffusionModelSmagorinsky, mesh, dg, cache)
    equations_parabolic = base_equations(model)
    equations = equations_parabolic.equations_hyperbolic

    @threaded for element in eachelement(dg, cache)
        # Filter width
        delta = element_length(element, mesh, dg, cache) / nnodes(dg)
        coefficient = (model.C_s * delta)^2

        for node in eachnodeindex(mesh, dg)
            u_node = get_node_vars(u_transformed, equations_parabolic, dg,
                                   Tuple(node)..., element)
            # Derivatives of the velocities in each coordinate direction
            velocity_gradients = map(gradients) do gradients_direction
                gradients_node = get_node_vars(gradients_direction,
                                               equations_parabolic, dg,
                                               Tuple(node)..., element)
                return convert_derivative_to_velocity(u_node, gradients_node,
                                                      equations_parabolic)
            end
            rho = density(get_node_vars(u, equations, dg, Tuple(node)..., element),
                          equations)
            model_vars[1, node, element] = rho * coefficient *
                                           strain_rate_magnitude(velocity_gradients...)
        end
    end

    return nothing
end

# Indices of all nodes of an element, independent of the number of dimensions
@inline function eachnodeindex(mesh, dg)
    return CartesianIndices(ntuple(_ -> eachnode(dg), Val(ndims(mesh))))
end

# Length of an element used to scale artificial viscosities and filter widths
@inline function element_length(element, mesh::TreeMesh, dg, cache)
    # The elements are mapped from the reference element with side length 2
    return 2 / cache.elements.inverse_jacobian[element]
end

@inline function element_length(element, mesh::P4estMesh{2}, dg, cache)
    @unpack weights = dg.basis
    @unpack inverse_jacobian = cache.elements

    # Square root of the area of the element
    area = zero(eltype(inverse_jacobian))
    for j in eachnode(dg), i in eachnode(dg)
        area += weights[i] * weights[j] / inverse_jacobian[i, j, element]
    end
    return sqrt(area)
end

@inline function element_length(element, mesh::P4estMesh{3}, dg, cache)
    @unpack weights = dg.basis
    @unpack inverse_jacobian = cache.elements

    # Cube root of the volume of the element
    volume = zero(eltype(inverse_jacobian))
    for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
        volume += weights[i] * weights[j] * weights[k] /
                  inverse_jacobian[i, j, k, element]
    end
    return cbrt(volume)
end

# Compute an artificial viscosity at all nodes and store it as the first variable of
# `viscosity_values[v, i, j, element]` (2D). Here, `u` are the conservative variables,
# `u_transformed` are the gradient variables of `equations_parabolic`, and `gradients`
# are their gradients.
function calc_viscosity!(viscosity_values, u, u_transformed, gradients, t,
                         viscosity::ViscosityIndicator, mesh,
                         equations_parabolic, dg::DGSEM, cache)
    @unpack equations, indicator, scaling = viscosity

    alpha = indicator(u, mesh, equations, dg, cache)

    @threaded for element in eachelement(dg, cache)
        max_speed = zero(eltype(u))
        for node in eachnodeindex(mesh, dg)
            u_node = get_node_vars(u, equations, dg, Tuple(node)..., element)
            max_speed = max(max_speed, maximum(max_abs_speeds(u_node, equations)))
        end

        h = element_length(element, mesh, dg, cache)
        viscosity_element = alpha[element] * scaling * max_speed * h / polydeg(dg)
        for node in eachnodeindex(mesh, dg)
            viscosity_values[1, node, element] = viscosity_element
        end
    end

    return nothing
end

function calc_viscosity!(viscosity_values, u, u_transformed, gradients, t,
                         viscosity::ViscosityDucros,
                         mesh::Union{TreeMesh{2}, P4estMesh{2}},
                         equations_parabolic, dg::DGSEM, cache)
    calc_viscosity!(viscosity_values, u, u_transformed, gradients, t,
                    viscosity.viscosity, mesh, equations_parabolic, dg, cache)

    gradients_x, gradients_y = gradients
    # Regularization avoiding a division by zero in regions of constant velocity
    regularization = convert(eltype(viscosity_values), 1.0e-10)

    @threaded for element in eachelement(dg, cache)
        for j in eachnode(dg), i in eachnode(dg)
            u_node = get_node_vars(u_transformed, equations_parabolic, dg,
                                   i, j, element)
            gradients_1_node = get_node_vars(gradients_x, equations_parabolic, dg,
                                             i, j, element)
            gradients_2_node = get_node_vars(gradients_y, equations_parabolic, dg,
                                             i, j, element)
            dv1dx, dv2dx = convert_derivative_to_velocity(u_node, gradients_1_node,
                                                          equations_parabolic)
            dv1dy, dv2dy = convert_derivative_to_velocity(u_node, gradients_2_node,
                                                          equations_parabolic)

            divergence = dv1dx + dv2dy
            vorticity = dv2dx - dv1dy
            sensor = divergence^2 / (divergence^2 + vorticity^2 + regularization)
            viscosity_values[1, i, j, element] *= sensor
        end
    end

    return nothing
end

# The model variable of the outermost diffusion model (e.g., the artificial viscosity)
# can be saved by passing `extra_node_variables = (:diffusion_model,)` to the
# `SaveSolutionCallback`. For a `DiffusionModelSum`, this is the outermost diffusion
# model of the first member that is wrapped by a diffusion model.
function get_node_variable(::Val{:diffusion_model}, u, mesh, equations, dg, cache,
                           equations_parabolic::AbstractDiffusionModel,
                           cache_parabolic)
    model_vars = first_model_vars(get_model_vars(cache))
    return copy(selectdim(model_vars, 1, 1))
end

# First array in the nested tuples of model variables, `nothing` if there is none
first_model_vars(model_vars::AbstractArray) = model_vars
first_model_vars(::Tuple{}) = nothing
function first_model_vars(model_vars::Tuple)
    model_vars_first = first_model_vars(first(model_vars))
    if model_vars_first === nothing
        return first_model_vars(Base.tail(model_vars))
    end
    return model_vars_first
end
end # @muladd
