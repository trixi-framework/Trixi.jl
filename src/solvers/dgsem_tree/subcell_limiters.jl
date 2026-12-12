# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

abstract type AbstractSubcellLimiter end

@inline as_static_bool(b::Bool) = b ? True() : False()
@inline as_static_bool(b::True) = b
@inline as_static_bool(b::False) = b

"""
    SubcellLimiterIDP(equations::AbstractEquations, basis;
                      local_twosided_variables_cons = String[],
                      positivity_variables_cons = String[],
                      positivity_variables_nonlinear = [],
                      positivity_correction_factor = 0.1,
                      local_onesided_variables_nonlinear = [],
                      indicator = nothing,
                      bar_states = false,
                      small_stencil = true,
                      merge_interface_bounds = false,
                      max_iterations_newton = 10,
                      newton_tolerances = (1.0e-12, 1.0e-14))

Subcell invariant domain preserving (IDP) limiting used with [`VolumeIntegralSubcellLimiting`](@ref)
including:
- Local two-sided Zalesak-type limiting for conservative variables (`local_twosided_variables_cons`)
- Positivity limiting for conservative variables (`positivity_variables_cons`) and nonlinear variables
(`positivity_variables_nonlinear`)
- Local one-sided limiting for nonlinear variables, e.g. [`entropy_guermond_etal`](@ref) and [`entropy_math`](@ref)
with `local_onesided_variables_nonlinear`

To use these three limiting options use the following structure:

***Conservative variables*** to be limited are passed as a vector of strings, e.g.
`local_twosided_variables_cons = ["rho"]` and `positivity_variables_cons = ["rho"]`.
For ***nonlinear variables***, the wanted variable functions are passed within a vector: To ensure
positivity use a plain vector including the desired variables, e.g. `positivity_variables_nonlinear = [pressure]`.
For local one-sided limiting pass the variable function combined with the requested bound
(`min` or `max`) as a tuple. For instance, to impose a lower local bound on the modified specific
entropy by Guermond et al. use `local_onesided_variables_nonlinear = [(entropy_guermond_etal, min)]`.

The bounds can be calculated using the `bar_states` or the low-order FV solution. With
`merge_interface_bounds = true` (only for `bar_states = true` and `small_stencil = true` on a 2D
[`TreeMesh`](@ref)), the bounds of collocated nodes at element interfaces are merged. Otherwise,
the bounds of these nodes lack the information of the neighboring element. The positivity
limiter uses `positivity_correction_factor` such that `u^new >= positivity_correction_factor * u^FV`.
Local and global limiting of nonlinear variables uses a Newton-bisection method with a maximum of
`max_iterations_newton` iterations and relative and absolute tolerances of `newton_tolerances`.

Optionally, a smoothness `indicator` such as [`IndicatorHennemannGassner`](@ref) can be passed to
restrict the local limiting to non-smooth regions. In that case, the blending factors of the
positivity limiting, `alpha_positivity`, and of the local limiting, `alpha_local`, are computed
separately. They are combined element-wise using the indicator value `alpha_ind` in `[0, 1]` as
`alpha = alpha_positivity + alpha_ind * max(0, alpha_local - alpha_positivity)`,
i.e., the local limiting is added on top of the positivity limiting with the fraction `alpha_ind`.
Equivalently, `alpha` is the convex combination
`alpha = (1 - alpha_ind) * alpha_positivity + alpha_ind * max(alpha_positivity, alpha_local)`
of the blending factor for positivity limiting only and the one for positivity *and* local
limiting. Since `alpha >= alpha_positivity`, the positivity bounds are always enforced. The local
bounds are enforced completely only in elements with `alpha_ind = 1`, while the scheme falls back
to pure positivity limiting in smooth regions with `alpha_ind = 0`. At mortars, the maximum
indicator value of all adjacent elements is used.
Note that with an `indicator` the local bounds are only enforced fractionally. Therefore,
[`BoundsCheckCallback`](@ref) computes the deviations only with respect to the positivity bounds.

!!! note
    This limiter and the correction callback [`SubcellLimiterIDPCorrection`](@ref) only work together.
    Without the callback, no correction takes place, leading to a standard low-order FV scheme.

## References

- Rueda-Ramírez, Pazner, Gassner (2022)
  Subcell Limiting Strategies for Discontinuous Galerkin Spectral Element Methods
  [arXiv: 2202.00576](https://arxiv.org/abs/2202.00576)
  [DOI: 10.1016/j.compfluid.2022.105627](https://doi.org/10.1016/j.compfluid.2022.105627)
- Pazner (2021)
  Sparse invariant domain preserving discontinuous Galerkin methods with subcell convex limiting
  [arXiv: 2004.08503](https://arxiv.org/abs/2004.08503)
  [DOI: 10.1016/j.cma.2021.113876](https://doi.org/10.1016/j.cma.2021.113876)
"""
struct SubcellLimiterIDP{RealT <: Real, LimitingVariablesNonlinear,
                         LimitingOnesidedVariablesNonlinear, Indicator, BarStates,
                         SmallStencil, Cache} <:
       AbstractSubcellLimiter
    local_twosided::Bool
    local_twosided_variables_cons::Vector{Int}                 # Local two-sided limiting for conservative variables
    positivity::Bool
    positivity_variables_cons::Vector{Int}                     # Positivity for conservative variables
    positivity_variables_nonlinear::LimitingVariablesNonlinear # Positivity for nonlinear variables
    positivity_correction_factor::RealT
    local_onesided::Bool
    local_onesided_variables_nonlinear::LimitingOnesidedVariablesNonlinear # Local one-sided limiting for nonlinear variables
    indicator::Indicator
    bar_states::BarStates
    small_stencil::SmallStencil             # Use small stencil for computation of bar state bounds
    merge_interface_bounds::Bool            # Merge bounds of collocated nodes at element interfaces
    cache::Cache
    max_iterations_newton::Int
    newton_tolerances::Tuple{RealT, RealT}  # Relative and absolute tolerances for Newton's method
end

# this method is used when the limiter is constructed as for shock-capturing volume integrals
function SubcellLimiterIDP(equations::AbstractEquations, basis;
                           local_twosided_variables_cons = String[],
                           positivity_variables_cons = String[],
                           positivity_variables_nonlinear = [],
                           positivity_correction_factor = 0.1,
                           local_onesided_variables_nonlinear = [],
                           indicator = nothing,
                           bar_states = false,
                           small_stencil = true,
                           merge_interface_bounds = false,
                           max_iterations_newton = 10,
                           newton_tolerances = (1.0e-12, 1.0e-14))
    local_twosided = (length(local_twosided_variables_cons) > 0)
    local_onesided = (length(local_onesided_variables_nonlinear) > 0)
    positivity = (length(positivity_variables_cons) +
                  length(positivity_variables_nonlinear) > 0)

    if !isnothing(indicator) && ndims(equations) != 2
        error("The smoothness indicator is only implemented in 2D.")
    end

    if merge_interface_bounds
        if ndims(equations) != 2
            error("Merging the local bounds at interfaces is only implemented in 2D.")
        end
        if !(bar_states == true && small_stencil == true)
            error("Merging the local bounds at interfaces requires `bar_states = true` and `small_stencil = true`.")
        end
    end

    # The MPI-parallel `rhs!` implementations do not call the `calc_volume_integral!` method
    # specialized on `VolumeIntegralSubcellLimiting`, so neither the bar states nor the local
    # bounds would be computed. Additionally, the mortar limiting factors are not communicated
    # between ranks. Bail out here instead of silently computing a wrong solution.
    if mpi_isparallel()
        error("Subcell limiting is not supported with MPI.")
    end

    # When passing `min` or `max` in the elixir, the specific function of Base is used.
    # To speed up the simulation, we replace it with `Trixi.min` and `Trixi.max` respectively.
    local_onesided_variables_nonlinear_ = Tuple{Function, Function}[]
    for (variable, min_or_max) in local_onesided_variables_nonlinear
        if min_or_max === Base.max
            push!(local_onesided_variables_nonlinear_, (variable, max))
        elseif min_or_max === Base.min
            push!(local_onesided_variables_nonlinear_, (variable, min))
        elseif min_or_max === Trixi.max || min_or_max === Trixi.min
            push!(local_onesided_variables_nonlinear_, (variable, min_or_max))
        else
            error("Parameter $min_or_max is not a valid input. Use `max` or `min` instead.")
        end
    end
    local_onesided_variables_nonlinear_ = Tuple(local_onesided_variables_nonlinear_)
    positivity_variables_nonlinear = Tuple(positivity_variables_nonlinear)

    local_twosided_variables_cons_ = get_variable_index.(local_twosided_variables_cons,
                                                         equations)
    positivity_variables_cons_ = get_variable_index.(positivity_variables_cons,
                                                     equations)

    bound_keys = ()
    if local_twosided
        for v in local_twosided_variables_cons_
            v_string = string(v)
            bound_keys = (bound_keys..., Symbol(v_string, "_min"),
                          Symbol(v_string, "_max"))
        end
    end
    if local_onesided
        for (variable, min_or_max) in local_onesided_variables_nonlinear_
            bound_keys = (bound_keys...,
                          Symbol(string(variable), "_", string(min_or_max)))
        end
    end
    for v in positivity_variables_cons_
        was_limited_locally = local_twosided &&
                              (v in local_twosided_variables_cons_)
        enabled_indicator = !isnothing(indicator)
        if !was_limited_locally
            bound_keys = (bound_keys..., Symbol(string(v), "_min"))
        elseif enabled_indicator # && was_limited_locally
            bound_keys = (bound_keys..., Symbol(string(v), "_min_positivity"))
        end
    end
    for variable in positivity_variables_nonlinear
        bound_keys = (bound_keys..., Symbol(string(variable), "_min"))
    end

    bar_states = as_static_bool(bar_states)
    small_stencil = as_static_bool(small_stencil)
    # Only cache the variable values when they are needed for the limiter.
    # This is the case when local one-sided limiting is used.
    cache_variable_values = local_onesided
    # Only cache `alpha_local` if smoothness indicator is enabled.
    cache_alpha_local = !isnothing(indicator)
    cache = create_cache_subcell_limiter(SubcellLimiterIDP, equations, basis,
                                         bound_keys, bar_states,
                                         cache_variable_values, cache_alpha_local)

    return SubcellLimiterIDP{typeof(positivity_correction_factor),
                             typeof(positivity_variables_nonlinear),
                             typeof(local_onesided_variables_nonlinear_),
                             typeof(indicator),
                             typeof(bar_states),
                             typeof(small_stencil),
                             typeof(cache)}(local_twosided,
                                            local_twosided_variables_cons_,
                                            positivity, positivity_variables_cons_,
                                            positivity_variables_nonlinear,
                                            positivity_correction_factor,
                                            local_onesided,
                                            local_onesided_variables_nonlinear_,
                                            indicator,
                                            bar_states, small_stencil,
                                            merge_interface_bounds,
                                            cache,
                                            max_iterations_newton, newton_tolerances)
end

function Base.show(io::IO, limiter::SubcellLimiterIDP)
    @nospecialize limiter # reduce precompilation time
    (; local_twosided, positivity, local_onesided) = limiter

    print(io, "SubcellLimiterIDP(")
    if !(local_twosided || positivity || local_onesided)
        print(io, "No limiter selected => pure DG method")
    else
        features = String[]
        if local_twosided
            push!(features, "local min/max")
        end
        if positivity
            push!(features, "positivity")
        end
        if local_onesided
            push!(features, "local onesided")
        end
        join(io, features, ", ")
        print(io, "Limiter=($features), ")
    end
    print(io,
          "Local bounds with $(limiter.bar_states == true ? "Bar States" : "FV solution")")
    print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", limiter::SubcellLimiterIDP)
    @nospecialize limiter # reduce precompilation time
    (; local_twosided, positivity, local_onesided) = limiter

    if get(io, :compact, false)
        show(io, limiter)
    else
        if !(local_twosided || positivity || local_onesided)
            setup = ["Limiter" => "No limiter selected => pure DG method"]
        else
            setup = ["Limiter" => ""]
            if local_twosided
                push!(setup,
                      "" => "Local two-sided limiting for conservative variables $(limiter.local_twosided_variables_cons)")
            end
            if positivity
                if !isempty(limiter.positivity_variables_cons)
                    string = "conservative variables $(limiter.positivity_variables_cons)"
                    push!(setup, "" => "Positivity limiting for " * string)
                end
                if !isempty(limiter.positivity_variables_nonlinear)
                    string = "$(limiter.positivity_variables_nonlinear)"
                    push!(setup, "" => "Positivity limiting for " * string)
                end
                push!(setup,
                      "" => "- with positivity correction factor = $(limiter.positivity_correction_factor)")
            end
            if local_onesided
                for (variable, min_or_max) in limiter.local_onesided_variables_nonlinear
                    push!(setup, "" => "Local $min_or_max limiting for $variable")
                end
            end
            push!(setup,
                  "Local bounds with" => (limiter.bar_states == true ? "Bar States" :
                                          "FV solution"))
            if limiter.small_stencil == false
                push!(setup, "" => "Large stencil for bar state bounds")
            end
            if limiter.merge_interface_bounds
                push!(setup, "" => "Merged bounds at element interfaces")
            end
        end
        summary_box(io, "SubcellLimiterIDP", setup)
    end
end

# this method is used when the limiter is constructed as for shock-capturing volume integrals
function create_cache_subcell_limiter(limiter::Type{SubcellLimiterIDP},
                                      equations::AbstractEquations{NDIMS},
                                      basis::LobattoLegendreBasis,
                                      bound_keys,
                                      ::False,
                                      cache_variable_values,
                                      cache_alpha_local) where {NDIMS}
    # The number of elements is not yet known here. So, we initialize the container with 0 elements
    # and resize it later via `resize_cache_volume_integral!`
    # when the cache of the semidiscretization is created.
    subcell_limiter_coefficients = Trixi.ContainerSubcellLimiterIDP{NDIMS, real(basis)}(0,
                                                                                        nnodes(basis),
                                                                                        bound_keys,
                                                                                        cache_variable_values,
                                                                                        cache_alpha_local)

    # Memory for bounds checking routine with `BoundsCheckCallback`.
    # Local variable contains the maximum deviation since the last export.
    idp_bounds_delta_local = Dict{Symbol, real(basis)}()
    # Global variable contains the total maximum deviation.
    idp_bounds_delta_global = Dict{Symbol, real(basis)}()
    # Track whether all Newton solves converged within the iteration budget.
    # Set to `false` once the maximum number of iterations is reached.
    idp_newton_converged = Threads.Atomic{Bool}(true)
    for key in bound_keys
        idp_bounds_delta_local[key] = zero(real(basis))
        idp_bounds_delta_global[key] = zero(real(basis))
    end

    return (; subcell_limiter_coefficients, idp_bounds_delta_local,
            idp_bounds_delta_global, idp_newton_converged)
end

# adds the bar states storage
function create_cache_subcell_limiter(limiter::Type{SubcellLimiterIDP},
                                      equations::AbstractEquations{2},
                                      basis::LobattoLegendreBasis,
                                      bound_keys,
                                      ::True,
                                      cache_variable_values,
                                      cache_alpha_local)
    cache = create_cache_subcell_limiter(limiter, equations, basis, bound_keys, False(),
                                         cache_variable_values, cache_alpha_local)
    container_bar_states = Trixi.ContainerBarStates2D{real(basis)}(0,
                                                                   nvariables(equations),
                                                                   nnodes(basis))

    return (; container_bar_states, cache...)
end

function resize_cache_subcell_limiter!(limiter::SubcellLimiterIDP, new_size)
    resize!(limiter.cache.subcell_limiter_coefficients, new_size)

    if limiter.bar_states == true
        resize!(limiter.cache.container_bar_states, new_size)
    end

    return nothing
end

# The following functions are used to access the subcell limiter coefficients from the volume integral.
@inline function subcell_limiter_coefficients(volume_integral::VolumeIntegralSubcellLimiting)
    return volume_integral.limiter.cache.subcell_limiter_coefficients
end

@inline function subcell_limiter_coefficients(volume_integral::VolumeIntegralAdaptive)
    return subcell_limiter_coefficients(volume_integral.volume_integral_stabilized)
end

# While for the element-wise limiting with `VolumeIntegralShockCapturingHG` the indicator is
# called here to get up-to-date values for IO, this is not easily possible in this case
# because the calculation is very integrated into the method.
# See also https://github.com/trixi-framework/Trixi.jl/pull/1611#discussion_r1334553206.
# Therefore, the coefficients at `t=t^{n-1}` are saved. Thus, the coefficients of the first
# stored solution (initial condition) are not yet defined and were manually set to `NaN`.
function get_node_variable(::Val{:limiting_coefficient},
                           volume_integral::VolumeIntegralSubcellLimiting)
    return volume_integral.limiter.cache.subcell_limiter_coefficients.alpha
end
function get_node_variable(::Val{:limiting_coefficient},
                           volume_integral::VolumeIntegralAdaptive)
    return get_node_variable(Val(:limiting_coefficient),
                             volume_integral.volume_integral_stabilized)
end

function get_node_variable(::Val{:limiting_coefficient}, u, mesh, equations, dg, cache)
    return get_node_variable(Val(:limiting_coefficient), dg.volume_integral)
end
function get_node_variable(::Val{:limiting_coefficient}, u, mesh, equations, dg, cache,
                           equations_parabolic, cache_parabolic)
    return get_node_variable(Val(:limiting_coefficient), u, mesh, equations, dg, cache)
end

function (limiter::SubcellLimiterIDP)(u, semi, equations, dg::DGSEM,
                                      t, dt;
                                      kwargs...)
    @unpack alpha = limiter.cache.subcell_limiter_coefficients
    @trixi_timeit timer() "reset alpha" set_zero!(alpha, dg, semi.cache)

    if limiter.local_twosided
        @trixi_timeit timer() "local twosided" idp_local_twosided!(alpha, limiter,
                                                                   u, t, dt, semi)
    end
    if limiter.positivity
        @trixi_timeit timer() "positivity" idp_positivity!(alpha, limiter, u, dt, semi)
    end
    if limiter.local_onesided
        @trixi_timeit timer() "local onesided" idp_local_onesided!(alpha, limiter,
                                                                   u, t, dt, semi)
    end

    return nothing
end

function (limiter::SubcellLimiterIDP)(u, semi, equations, dg::DGSEM,
                                      t, dt, alpha_indicator;
                                      kwargs...)
    @unpack alpha, alpha_local = limiter.cache.subcell_limiter_coefficients
    @trixi_timeit timer() "reset alpha" set_zero!(alpha, dg, semi.cache)

    # Local limiting comes first, even though only a fraction `alpha_indicator` of it enters
    # the merged blending factor below. The local limiters are the ones computing (or, for
    # `bar_states=true`, consuming) the local bounds in `variable_bounds`. Running the
    # positivity limiting first would overwrite those bounds before they are used, both here
    # and in the subsequent mortar limiting, which only reads them.
    @trixi_timeit timer() "reset alpha local" set_zero!(alpha_local, dg, semi.cache)
    if limiter.local_twosided
        @trixi_timeit timer() "local twosided" idp_local_twosided!(alpha_local,
                                                                   limiter,
                                                                   u, t, dt, semi)
    end
    if limiter.local_onesided
        @trixi_timeit timer() "local onesided" idp_local_onesided!(alpha_local,
                                                                   limiter,
                                                                   u, t, dt, semi)
    end

    # positivity
    if limiter.positivity
        @trixi_timeit timer() "positivity" idp_positivity!(alpha, limiter, u, dt, semi)
    end

    merge_alphas!(alpha, alpha_local, alpha_indicator, dg, semi.cache)

    return nothing
end

###############################################################################
# Local minimum and maximum limiting (conservative variables)

@inline function idp_local_twosided!(alpha, limiter, u, t, dt, semi)
    for variable in limiter.local_twosided_variables_cons
        idp_local_twosided!(alpha, limiter, u, t, dt, semi, variable)
    end

    return nothing
end

##############################################################################
# Local minimum or maximum limiting (nonlinear variables)

@inline function idp_local_onesided!(alpha, limiter, u, t, dt, semi)
    for (variable, min_or_max) in limiter.local_onesided_variables_nonlinear
        idp_local_onesided!(alpha, limiter, u, t, dt, semi, variable, min_or_max)
    end

    return nothing
end

###############################################################################
# Global positivity limiting (conservative and nonlinear variables)

@inline function idp_positivity!(alpha, limiter, u, dt, semi)
    # Conservative variables
    @trixi_timeit timer() "conservative variables" for variable in limiter.positivity_variables_cons
        idp_positivity_conservative!(alpha, limiter, u, dt, semi, variable)
    end

    # Nonlinear variables
    @trixi_timeit timer() "nonlinear variables" for variable in limiter.positivity_variables_nonlinear
        idp_positivity_nonlinear!(alpha, limiter, u, dt, semi, variable)
    end

    return nothing
end

###############################################################################
# IDP mortar limiting
###############################################################################

@inline function calc_mortar_limiting_factor!(u, semi, t, dt)
    mesh, _, solver, cache = mesh_equations_solver_cache(semi)
    (; limiter) = solver.mortar
    (; local_twosided_variables_cons, positivity_variables_cons, positivity_variables_nonlinear, local_onesided_variables_nonlinear) = limiter

    (; limiting_factor) = cache.mortars
    @trixi_timeit timer() "reset alpha" limiting_factor.=zero(eltype(limiting_factor))

    @trixi_timeit timer() "local limiting: conservative variables" for var_index in local_twosided_variables_cons
        idp_mortar_local_twosided!(limiting_factor, u, dt, semi, mesh, var_index)
    end

    @trixi_timeit timer() "local limiting: nonlinear variables" for (variable, min_or_max) in local_onesided_variables_nonlinear
        idp_mortar_local_onesided!(limiting_factor, u, dt, semi, mesh,
                                   variable, min_or_max)
    end

    @trixi_timeit timer() "positivity: conservative variables" for var_index in positivity_variables_cons
        idp_mortar_positivity_conservative!(limiting_factor, u, dt, semi, mesh,
                                            var_index)
    end

    @trixi_timeit timer() "positivity: nonlinear variables" for variable in positivity_variables_nonlinear
        idp_mortar_positivity_nonlinear!(limiting_factor, u, dt, semi, mesh, variable)
    end

    return nothing
end

@inline function calc_mortar_limiting_factor!(u, semi, t, dt,
                                              alpha_indicator)
    mesh, _, solver, cache = mesh_equations_solver_cache(semi)
    (; limiter) = solver.mortar
    (; local_twosided_variables_cons, positivity_variables_cons,
    positivity_variables_nonlinear, local_onesided_variables_nonlinear) = limiter

    (; limiting_factor, limiting_factor_local) = cache.mortars
    @trixi_timeit timer() "reset alpha" limiting_factor.=zero(eltype(limiting_factor))

    # Same order as within the elements: local limiting first, then positivity.
    @trixi_timeit timer() "reset alpha local" limiting_factor_local.=zero(eltype(limiting_factor_local))
    @trixi_timeit timer() "local limiting: conservative variables" for var_index in local_twosided_variables_cons
        idp_mortar_local_twosided!(limiting_factor_local, u, dt, semi, mesh,
                                   var_index)
    end

    @trixi_timeit timer() "local limiting: nonlinear variables" for (variable, min_or_max) in local_onesided_variables_nonlinear
        idp_mortar_local_onesided!(limiting_factor_local, u, dt, semi, mesh,
                                   variable, min_or_max)
    end

    # positivity
    @trixi_timeit timer() "positivity: conservative variables" for var_index in positivity_variables_cons
        idp_mortar_positivity_conservative!(limiting_factor, u, dt, semi, mesh,
                                            var_index)
    end

    @trixi_timeit timer() "positivity: nonlinear variables" for variable in positivity_variables_nonlinear
        idp_mortar_positivity_nonlinear!(limiting_factor, u, dt, semi, mesh, variable)
    end

    merge_alphas_mortar!(limiting_factor, limiting_factor_local, alpha_indicator,
                         solver, mesh, cache)

    return nothing
end

###############################################################################
# Newton-bisection method

@inline function newton_loop!(alpha, bound, u, indices, variable, min_or_max,
                              initial_check, final_check,
                              equations, dt, limiter, antidiffusive_flux)
    newton_reltol, newton_abstol = limiter.newton_tolerances

    isone(alpha[indices...]) && return nothing # Skip if alpha is already 1
    iszero(antidiffusive_flux) && return nothing # Skip if antidiffusive flux vanishes

    beta = 1 - alpha[indices...]

    delta_u = dt * antidiffusive_flux
    u_curr = u + beta * delta_u

    # Evaluate state validity and goal function (if valid)
    is_valid, goal, state_data = newton_state_data(variable, bound, u_curr, equations)
    if is_valid
        # If state is valid, perform initial check and return if correction is not needed
        initial_check(min_or_max, bound, goal, newton_abstol) && return nothing
    end

    beta_L = zero(beta) # alpha = 1
    beta_R = beta # No higher beta (lower alpha) than the current one

    # Newton iterations
    for iter in 1:(limiter.max_iterations_newton)
        beta_old = beta

        # If the state is valid, evaluate d(goal)/d(beta)
        if is_valid
            dgoal_dbeta = newton_dgoal_dbeta(variable, u_curr, delta_u, equations,
                                             state_data)
        else # Otherwise, perform a bisection step
            dgoal_dbeta = zero(beta)
        end

        if !iszero(dgoal_dbeta)
            # Update beta with Newton's method
            beta = beta - goal / dgoal_dbeta
        end

        # Check bounds
        if (beta < beta_L) || (beta > beta_R) || iszero(dgoal_dbeta) || isnan(beta)
            # Out of bounds, do a bisection step
            beta = 0.5f0 * (beta_L + beta_R)
            # Get new u
            u_curr = u + beta * delta_u
            is_valid, goal, state_data = newton_state_data(variable, bound, u_curr,
                                                           equations)

            # If the state is invalid, finish bisection step without checking tolerance and iterate further
            if !is_valid
                beta_R = beta
                continue
            end

            # Check new beta for condition and update bounds
            if initial_check(min_or_max, bound, goal, newton_abstol)
                # New beta fulfills condition
                beta_L = beta
            else
                # New beta does not fulfill condition
                beta_R = beta
            end
        else
            # Get new u
            u_curr = u + beta * delta_u
            is_valid, goal, state_data = newton_state_data(variable, bound, u_curr,
                                                           equations)

            # If the state is invalid, redefine right bound without checking tolerance and iterate further
            if !is_valid
                beta_R = beta
                continue
            end
        end

        # Check relative tolerance
        if abs(beta_old - beta) <= newton_reltol
            break
        end

        # Check absolute tolerance
        if final_check(bound, goal, newton_abstol)
            break
        end

        if iter == limiter.max_iterations_newton
            limiter.cache.idp_newton_converged[] = false
        end
    end

    alpha[indices...] = 1 - beta # new alpha

    return nothing
end

### Auxiliary routines for Newton's bisection method ###
# Initial checks
@inline function initial_check_local_onesided_newton_idp(::typeof(min), bound,
                                                         goal, newton_abstol)
    return goal <= max(newton_abstol, abs(bound) * newton_abstol)
end

@inline function initial_check_local_onesided_newton_idp(::typeof(max), bound,
                                                         goal, newton_abstol)
    return goal >= -max(newton_abstol, abs(bound) * newton_abstol)
end

@inline initial_check_nonnegative_newton_idp(min_or_max, bound, goal, newton_abstol) = goal <=
                                                                                       0

# Goal and d(Goal)/d(u) function
@inline goal_function_newton_idp(variable, bound, u, equations) = bound -
                                                                  variable(u, equations)
@inline function dgoal_function_newton_idp(variable, u, delta_u, equations)
    return -dot(gradient_conservative(variable, u, equations), delta_u)
end

# Combined function for checking state validity and evaluating the goal function during Newton
# iterations. By default, both functions are evaluated separately and no additional data is returned.
# For improved performance, use specialized implementations via dispatch to avoid redundant recomputation.
# See `newton_state_data` below for an example specialization for `entropy_guermond_etal` for the
# compressible Euler equations.
@inline function newton_state_data(variable, bound, u, equations)
    is_valid = isvalid(u, equations)
    if is_valid
        goal = goal_function_newton_idp(variable, bound, u, equations)
        return is_valid, goal, nothing
    end

    return false, zero(bound), nothing
end

# Specialization of `newton_state_data` for the modified specific entropy of Guermond et al. (2019)
# for the compressible Euler equations. Saves computational costs by reusing intermediate variables.
# Returns data to avoid recomputation in the derivative evaluation.
@inline function newton_state_data(::typeof(entropy_guermond_etal), bound, u,
                                   equations::AbstractCompressibleEulerEquations)
    zero_uEltype = zero(eltype(u))

    if u[1] <= 0 # State is invalid
        named_tuple = (; kinetic_energy = zero_uEltype, internal_energy = zero_uEltype,
                       rho_to_minus_gamma = zero_uEltype)
        return false, zero(bound), named_tuple
    end

    # Computation along u(beta) = u + beta * delta_u for Guermond entropy in Euler:
    kinetic_energy = energy_kinetic(u, equations)
    internal_energy = u[end] - kinetic_energy

    # For Euler with gamma > 1, positivity of internal energy is equivalent
    # to positivity of pressure.
    if internal_energy <= 0
        named_tuple = (; kinetic_energy = zero_uEltype, internal_energy = zero_uEltype,
                       rho_to_minus_gamma = zero_uEltype)
        return false, zero(bound), named_tuple
    end

    # Modified specific entropy of Guermond et al. (2019)
    # s = internal_energy * rho^(-gamma),
    # goal = bound - s,
    rho_to_minus_gamma = (1 / u[1])^equations.gamma
    s = internal_energy * rho_to_minus_gamma
    goal = bound - s

    state_data = (; kinetic_energy, internal_energy, rho_to_minus_gamma)

    return true, goal, state_data
end

# By default, `newton_dgoal_dbeta` evaluates the derivative of the goal function without using
# additional data. For improved performance, use specialized implementations via dispatch to avoid
# redundant recomputation.
# See `newton_dgoal_dbeta` in `subcell_limiters_2d.jl` for an example specialization for
# `entropy_guermond_etal` for the 2D compressible Euler equations.
@inline function newton_dgoal_dbeta(variable, u, delta_u, equations, state_data)
    return dgoal_function_newton_idp(variable, u, delta_u, equations)
end

# Specialization of `newton_dgoal_dbeta` for the modified specific entropy of Guermond et al. (2019) for compressible Euler equations.
# Receives the additional data to avoid recomputation in the derivative evaluation.
@inline function newton_dgoal_dbeta(::typeof(entropy_guermond_etal),
                                    u, delta_u,
                                    equations::AbstractCompressibleEulerEquations,
                                    state_data)
    (; kinetic_energy, internal_energy, rho_to_minus_gamma) = state_data
    n_vars_m1 = nvariables(equations) - 1

    rho = u[1]
    rho_v = view(u, 2:n_vars_m1)

    # Derivative along u(beta) = u + beta * delta_u:
    # s(beta) = e_int(beta) * rho(beta)^(-gamma)
    # ds/d(beta) = rho^(-gamma) *
    #              (de_int/d(beta) - gamma * e_int * (d(rho)/d(beta)) / rho)
    # d(goal)/d(beta) = -ds/d(beta), since goal = bound - s.

    delta_rho = delta_u[1]
    delta_rho_v = view(delta_u, 2:n_vars_m1)
    delta_rho_e_total = delta_u[end]

    internal_energy_derivative = delta_rho_e_total -
                                 dot(rho_v, delta_rho_v) / rho +
                                 kinetic_energy * delta_rho / rho

    entropy_derivative = rho_to_minus_gamma *
                         (internal_energy_derivative -
                          equations.gamma * internal_energy * delta_rho / rho)

    return -entropy_derivative
end

# Final checks
# final check for one-sided local limiting
@inline function final_check_local_onesided_newton_idp(bound, goal, newton_abstol)
    return abs(goal) < max(newton_abstol, abs(bound) * newton_abstol)
end

# final check for nonnegativity limiting
@inline function final_check_nonnegative_newton_idp(bound, goal, newton_abstol)
    return (goal <= eps()) && (goal > -max(newton_abstol, abs(bound) * newton_abstol))
end

###############################################################################
# Auxiliary routine `get_boundary_outer_state` for non-periodic domains

"""
    get_boundary_outer_state(u_inner, t,
                             boundary_condition::AbstractBoundaryConditionOuterState,
                             orientation_or_normal, direction,
                             mesh, equations, dg, cache, indices...)
For subcell limiting, the calculation of local bounds for non-periodic domains requires the boundary
outer state. This function returns the boundary outer state for [`BoundaryConditionDirichlet`](@ref)
and [`BoundaryConditionFarField`](@ref) at time `t` and for node with spatial indices `indices`
at the boundary with `orientation_or_normal` and `direction`.

Should be used together with [`TreeMesh`](@ref) or [`StructuredMesh`](@ref).

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
@inline function get_boundary_outer_state(u_inner, t,
                                          boundary_condition::AbstractBoundaryConditionOuterState,
                                          orientation_or_normal, direction,
                                          mesh::Union{TreeMesh, StructuredMesh},
                                          equations, dg, cache, indices...)
    (; node_coordinates) = cache.elements

    x = get_node_coords(node_coordinates, equations, dg, indices...)
    orientation_or_normal_ = boundary_orientation_or_normal(orientation_or_normal, mesh,
                                                            cache, indices...)

    return boundary_outer_state(boundary_condition, u_inner, orientation_or_normal_,
                                direction, x, t, equations)
end

@inline function boundary_orientation_or_normal(orientation, mesh::TreeMesh, cache,
                                                indices...)
    return orientation
end

# The subcell limiters pass the contravariant vector of the `StructuredMesh` without the
# sign of the Jacobian, which is included in the normal direction passed to the boundary
# conditions in `calc_boundary_flux_by_direction!`.
@inline function boundary_orientation_or_normal(normal_direction, mesh::StructuredMesh,
                                                cache, indices...)
    (; inverse_jacobian) = cache.elements

    return sign(inverse_jacobian[indices...]) * normal_direction
end
end # @muladd
