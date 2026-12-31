# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

"""
    GlmSpeedCallback(; glm_scale=0.5, cfl=1.0, semi_indices=())

Update the divergence cleaning wave speed `c_h` according to the time step
computed in [`StepsizeCallback`](@ref) for the ideal GLM-MHD equations, the multi-component
GLM-MHD equations, and the multi-ion GLM-MHD equations.
If a [`StepsizeCallback`](@ref) is used, `cfl` must be set to the same value as there. Otherwise,
`c_h` is scaled by the ratio of the two CFL numbers.
As for standard [`StepsizeCallback`](@ref) `cfl` can be either set to a `Real` number or
a function of time `t` returning a `Real` number.

This callback can also be used with adaptive, error-based time stepping, i.e., without a
[`StepsizeCallback`](@ref). In this case, `c_h` is computed from the CFL-based time step for the
current solution instead of the time step chosen by the time integration method, and
`cfl` does not need to be specified.

The `glm_scale` ensures that the GLM wave speed is lower than the fastest physical waves in the MHD
solution and should thus be set to a value within the interval [0,1]. Note that `glm_scale = 0`
deactivates the divergence cleaning.

In case of coupled semidiscretizations, specify for which `semi_index`, i.e. index of the
semidiscretization, the divergence cleaning should be applied. See also
[`SemidiscretizationCoupled`](@ref).
Note: `SemidiscretizationCoupled` and all related features are considered experimental and
may change at any time.
"""
struct GlmSpeedCallback{RealT <: Real, CflType}
    glm_scale::RealT
    cfl::CflType
    semi_indices::Vector{Int}
end

function Base.show(io::IO, cb::DiscreteCallback{<:Any, <:GlmSpeedCallback})
    @nospecialize cb # reduce precompilation time

    glm_speed_callback = cb.affect!
    @unpack glm_scale, cfl, semi_indices = glm_speed_callback
    print(io, "GlmSpeedCallback(glm_scale=", glm_scale, ", cfl=", cfl, "semi_indices=",
          semi_indices, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain",
                   cb::DiscreteCallback{<:Any, <:GlmSpeedCallback})
    @nospecialize cb # reduce precompilation time

    if get(io, :compact, false)
        show(io, cb)
    else
        glm_speed_callback = cb.affect!

        setup = [
            "GLM wave speed scaling" => glm_speed_callback.glm_scale,
            "Expected CFL number" => glm_speed_callback.cfl,
            "Selected semidiscretizations" => glm_speed_callback.semi_indices
        ]
        summary_box(io, "GlmSpeedCallback", setup)
    end
end

function GlmSpeedCallback(; glm_scale = 0.5f0, cfl = 1.0f0, semi_indices = Int[])
    @assert 0<=glm_scale<=1 "glm_scale must be between 0 and 1"

    cfl_function = isa(cfl, Real) ? Returns(cfl) : cfl
    glm_speed_callback = GlmSpeedCallback{typeof(glm_scale), typeof(cfl_function)}(glm_scale,
                                                                                   cfl_function,
                                                                                   semi_indices)

    return DiscreteCallback(glm_speed_callback, glm_speed_callback, # the first one is the condition, the second the affect!
                            save_positions = (false, false),
                            initialize = initialize!)
end

function initialize!(cb::DiscreteCallback{Condition, Affect!}, u, t,
                     integrator) where {Condition, Affect! <: GlmSpeedCallback}
    return cb.affect!(integrator)
end

# this method is called to determine whether the callback should be activated
function (glm_speed_callback::GlmSpeedCallback)(u, t, integrator)
    return true
end

function update_cleaning_speed!(semi, glm_speed_callback, dt, t)
    @unpack glm_scale, cfl = glm_speed_callback

    mesh, equations, solver, cache = mesh_equations_solver_cache(semi)
    # compute time step for GLM linear advection equation with c_h=1 (redone due to the possible AMR)
    c_h_deltat = calc_dt_for_cleaning_speed(cfl(t), mesh, equations, solver, cache)

    # c_h is proportional to its own time step divided by the complete MHD time step
    # We use @reset here since the equations are immutable (to work on GPUs etc.).
    # Thus, we need to modify the equations field of the semidiscretization.
    # When using `real_type = Float32` in `trixi_adapt`, the `equations`
    # are converted correctly. However, callbacks are not adapted. To make it
    # easier for people to use the code without having to pay attention to the
    # types of `glm_scale` and `cfl` when constructing the `GlmSpeedCallback`,
    # we `convert` the numbers here for convenience. This is also done internally
    # for the `integrator` when updating `dt` via the `StepsizeCallback`.
    RealT = typeof(equations.c_h)
    @reset equations.c_h = convert(RealT, glm_scale * c_h_deltat) / dt
    semi.equations = equations

    return semi
end

# Time step of the complete MHD system used to scale the cleaning speed `c_h`
function calc_dt_for_glm_scaling(integrator, glm_speed_callback)
    if integrator.opts.adaptive
        # The proposed time step is not available yet when the callback is initialized.
        # Moreover, error-based time steps are not related to the fastest physical waves:
        # a small time step would result in a large `c_h`, making the system stiffer.
        # Thus, we compute a CFL-based time step here, which is only used to scale `c_h`.
        # This does not require a `StepsizeCallback`. Parabolic terms are ignored since
        # they do not affect the wave speeds. The value of `cfl` does not matter since `c_h`
        # is the ratio of two time steps that are both proportional to it.
        dt = calculate_dt(integrator.u, integrator.t, glm_speed_callback.cfl,
                          Returns(0), integrator.p)
        # `cfl` may have a different real type than the simulation
        return convert(typeof(get_proposed_dt(integrator)), dt)
    else
        return get_proposed_dt(integrator)
    end
end

# This method is called as callback after the StepsizeCallback during the time integration.
@inline function (glm_speed_callback::GlmSpeedCallback)(integrator)
    dt = calc_dt_for_glm_scaling(integrator, glm_speed_callback)
    semi = integrator.p

    # Call the appropriate update function (this indirection allows to specialize on,
    # e.g., the semidiscretization type)
    update_cleaning_speed!(semi, glm_speed_callback, dt, integrator.t)

    # avoid re-evaluating possible FSAL stages
    derivative_discontinuity!(integrator, false)

    return nothing
end

include("glm_speed_dg.jl")
end # @muladd
