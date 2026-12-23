# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

"""
    GarbageCollectionCallback(; interval, full_collection_growth = 2)

Callback that runs Julia's garbage collector (GC) only every `interval` accepted time
steps and disables it in between, from the initialization to the finalization of the
time integration. At each collection, the young objects are collected
(`GC.gc(false)`); all objects are collected (`GC.gc(true)`) if the live heap has grown
by more than the factor `full_collection_growth` since the last full collection.

This is meant for parallel runs with MPI. By default, the GC of each MPI rank runs
whenever the allocations of this rank call for it. With many ranks, some rank then
collects between almost any two synchronization points, e.g., the collective
operations of a mesh adaptation of the [`AMRCallback`](@ref), and all other ranks wait
for it. With this callback, all ranks collect at the same time steps. This matters
most for simulations with mesh adaptation, which allocate in every adaptation. Use the
same `interval` as for the `AMRCallback` and place this callback after it in the
`CallbackSet`, so that the garbage of each adaptation is collected right after it.

!!! warning "Memory"
    Between two collections, the heap grows by all allocations of `interval` time
    steps. If the time integration is interrupted by an error, the GC stays disabled;
    re-enable it with `GC.enable(true)`.
"""
mutable struct GarbageCollectionCallback
    const interval::Int
    const full_collection_growth::Float64
    # state of the GC before the time integration, restored at its end
    gc_enabled_before::Bool
    live_bytes_after_full::Int
    n_collections::Int
    n_full_collections::Int
end

function GarbageCollectionCallback(; interval, full_collection_growth = 2)
    if !(interval isa Integer && interval > 0)
        throw(ArgumentError("`interval` must be a positive integer (provided `interval = $interval`)"))
    end
    if !(full_collection_growth >= 1)
        throw(ArgumentError("`full_collection_growth` must be at least 1 (provided `full_collection_growth = $full_collection_growth`)"))
    end
    gc_callback = GarbageCollectionCallback(interval, full_collection_growth, true, 0,
                                            0, 0)

    return DiscreteCallback(gc_callback, gc_callback, # the first one is the condition, the second the affect!
                            save_positions = (false, false),
                            initialize = initialize!,
                            finalize = finalize_garbage_collection_callback)
end

function Base.show(io::IO, cb::DiscreteCallback{<:Any, <:GarbageCollectionCallback})
    @nospecialize cb # reduce precompilation time

    gc_callback = cb.affect!
    print(io, "GarbageCollectionCallback(interval=", gc_callback.interval, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain",
                   cb::DiscreteCallback{<:Any, <:GarbageCollectionCallback})
    @nospecialize cb # reduce precompilation time

    if get(io, :compact, false)
        show(io, cb)
    else
        gc_callback = cb.affect!

        setup = Pair{String, Any}[
            "interval" => gc_callback.interval,
            "full collection growth" => gc_callback.full_collection_growth
        ]
        summary_box(io, "GarbageCollectionCallback", setup)
    end
end

function initialize!(cb::DiscreteCallback{Condition, Affect!}, u, t,
                     integrator) where {Condition, Affect! <: GarbageCollectionCallback}
    gc_callback = cb.affect!
    gc_callback.n_collections = 0
    gc_callback.n_full_collections = 0
    # Start from a clean heap, then disable the GC until the next collection
    GC.enable(true)
    GC.gc(true)
    gc_callback.live_bytes_after_full = Base.gc_live_bytes()
    gc_callback.gc_enabled_before = GC.enable(false)

    # avoid re-evaluating possible FSAL stages
    derivative_discontinuity!(integrator, false)
    return nothing
end

function finalize_garbage_collection_callback(cb, u, t, integrator)
    GC.enable(cb.affect!.gc_enabled_before)
    return nothing
end

# this method is called to determine whether the callback should be activated
function (gc_callback::GarbageCollectionCallback)(u, t, integrator)
    # Only accepted steps count (callbacks are not activated after rejected steps), so
    # that all MPI ranks collect at the same time steps
    return integrator.stats.naccept % gc_callback.interval == 0
end

# this method is called when the callback is activated
function (gc_callback::GarbageCollectionCallback)(integrator)
    GC.enable(true)
    GC.gc(false)
    gc_callback.n_collections += 1
    if Base.gc_live_bytes() >
       gc_callback.full_collection_growth * gc_callback.live_bytes_after_full
        GC.gc(true)
        gc_callback.n_full_collections += 1
        gc_callback.live_bytes_after_full = Base.gc_live_bytes()
    end
    GC.enable(false)

    # avoid re-evaluating possible FSAL stages
    derivative_discontinuity!(integrator, false)
    return nothing
end
end # @muladd
