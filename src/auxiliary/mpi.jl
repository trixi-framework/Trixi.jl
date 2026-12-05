
"""
    init_mpi()

Initialize MPI by calling `MPI.Initialized()`. The function will check if MPI is already initialized
and if yes, do nothing, thus it is safe to call it multiple times.
"""
function init_mpi()
    if MPI_INITIALIZED[]
        return nothing
    end

    # MPI.jl handles multiple calls to MPI.Init appropriately. Thus, we don't need
    # any common checks of the form `if MPI.Initialized() ...`.
    # threadlevel=MPI.THREAD_FUNNELED: Only main thread makes MPI calls
    # finalize_atexit=true           : MPI.jl will call MPI.Finalize as `atexit` hook
    provided = MPI.Init(threadlevel = MPI.THREAD_FUNNELED, finalize_atexit = true)
    @assert provided>=MPI.THREAD_FUNNELED "MPI library with insufficient threading support"

    # Initialize global MPI state
    MPI_RANK[] = MPI.Comm_rank(MPI.COMM_WORLD)
    MPI_SIZE[] = MPI.Comm_size(MPI.COMM_WORLD)
    MPI_IS_PARALLEL[] = MPI_SIZE[] > 1
    MPI_IS_SERIAL[] = !MPI_IS_PARALLEL[]
    MPI_IS_ROOT[] = MPI_IS_SERIAL[] || MPI_RANK[] == 0
    MPI_INITIALIZED[] = true

    return nothing
end

const MPI_INITIALIZED = Ref(false)
const MPI_RANK = Ref(-1)
const MPI_SIZE = Ref(-1)
const MPI_IS_PARALLEL = Ref(false)
const MPI_IS_SERIAL = Ref(true)
const MPI_IS_ROOT = Ref(true)

@inline mpi_comm() = MPI.COMM_WORLD

@inline mpi_rank() = MPI_RANK[]

@inline mpi_nranks() = MPI_SIZE[]

@inline mpi_isparallel() = MPI_IS_PARALLEL[]

@inline mpi_isroot() = MPI_IS_ROOT[]

@inline mpi_root() = 0

@inline function mpi_println(args...)
    if mpi_isroot()
        println(args...)
    end
    return nothing
end
@inline function mpi_print(args...)
    if mpi_isroot()
        print(args...)
    end
    return nothing
end

"""
    ode_norm(u, t)

Implementation of the weighted L2 norm of Hairer and Wanner used for error-based
step size control in OrdinaryDiffEq.jl. This function is aware of the parallelization
approach used by Trixi.jl, e.g., MPI, multi-threading, or GPUs.

You must pass this function as a keyword argument `internalnorm = ode_norm`
to OrdinaryDiffEq.jl's `solve` when using error-based step size control with MPI
parallel execution of Trixi.jl. It is included in [`ode_default_options`](@ref).

See the "Advanced Adaptive Stepsize Control" section of the
[documentation](https://docs.sciml.ai/DiffEqDocs/stable/basics/common_solver_opts/).
"""
ode_norm(u::Number, t) = @fastmath abs(SciMLBase.value(u))
ode_norm(u::ForwardDiff.Dual, t) = sqrt(ode_norm_abs2(u))
function ode_norm(u::Union{AbstractArray, AbstractVectorOfArray}, t)
    local_sumabs2 = ode_sum(ode_norm_abs2, u) # sum(abs2, u)
    local_length = recursive_length(u)        # length(u)
    # As in OrdinaryDiffEq.jl, the norm of a state without entries is zero
    if mpi_isparallel()
        global_sumabs2, global_length = MPI.Allreduce([local_sumabs2, local_length], +,
                                                      mpi_comm())
        return sqrt(global_sumabs2 / max(global_length, 1))
    else
        return sqrt(local_sumabs2 / max(local_length, 1))
    end
end

"""
    ode_unstable_check(dt, u, semi, t)

Implementation of the basic check for instability used in OrdinaryDiffEq.jl.
Return `true` if `dt` is `NaN` or if any entry of `u` is not finite (`NaN` or `±Inf`),
as the default check of OrdinaryDiffEq.jl does. The check is aware of the
parallelization approach used by Trixi.jl, e.g., MPI, multi-threading, or GPUs.

You should pass this function as a keyword argument `unstable_check = ode_unstable_check`
to OrdinaryDiffEq.jl's `solve` when using MPI parallel execution of Trixi.jl.
It is included in [`ode_default_options`](@ref).

See the "Miscellaneous" section of the
[documentation](https://docs.sciml.ai/DiffEqDocs/stable/basics/common_solver_opts/).
"""
function ode_unstable_check(dt, u, semi, t)
    # The sum of `ode_nonfinite_indicator` is `NaN` if and only if `u` has a non-finite
    # entry. In contrast to `!isfinite(sum(u))`, this cannot overflow for large finite
    # values. With MPI, all ranks must take part in the reduction below, also if `dt`
    # is `NaN` on some ranks only.
    local_unstable = isnan(dt) || isnan(ode_sum(ode_nonfinite_indicator, u))
    if mpi_isparallel()
        return MPI.Allreduce!(Ref(Int(local_unstable)), Base.max, mpi_comm())[] > 0
    else
        return local_unstable
    end
end

# Sum `f(x)` over all scalar entries `x` of `u`. Nested arrays such as the
# `VectorOfArray`s of `StructArray`s of `SVector`s used by `DGMulti` solvers are
# traversed recursively. Arrays with a KernelAbstractions.jl backend (e.g., GPU arrays)
# are reduced on their backend; other arrays are reduced with multiple threads.
ode_sum(f::F, u::Number) where {F} = f(u)
ode_sum(f::F, u::AbstractArray) where {F} = ode_sum(f, trixi_backend(u), u)
# Static arrays are small and have no KernelAbstractions.jl backend
ode_sum(f::F, u::StaticArrays.StaticArray) where {F} = ode_sum_entry(f, u)
function ode_sum(f::F, u::ArrayPartition) where {F}
    return mapreduce(x -> ode_sum(f, x), +, u.x; init = ode_sum_zero(f, u))
end
# `AbstractVectorOfArray` is not a subtype of `AbstractArray` in RecursiveArrayTools.jl v3
function ode_sum(f::F, u::AbstractVectorOfArray) where {F}
    backend = trixi_backend(u)
    if backend === nothing
        return ode_sum(f, backend, parent(u))
    else
        # The inner arrays live on `backend`, but `parent(u)` is a host array
        return mapreduce(x -> ode_sum(f, backend, x), +, parent(u);
                         init = ode_sum_zero(f, parent(u)))
    end
end

ode_sum_zero(f::F, u) where {F} = zero(f(zero(recursive_bottom_eltype(typeof(u)))))

function ode_sum(f::F, ::Nothing, u::AbstractArray) where {F}
    inds = eachindex(IndexLinear(), u)
    n = length(inds)
    # The overhead of multithreading exceeds the cost of summing fewer than about
    # 2048 entries, so each chunk gets at least that many.
    nchunks = clamp(div(n, 2048), 1, Threads.nthreads())
    s = ode_sum_zero(f, u)
    # The Polyester.jl backend of `@threaded` supports only `isbits` reduction variables
    # (e.g., not `BigFloat`)
    if !isbits(s)
        return ode_sum_entry(f, u)
    end
    # Reduce over contiguous chunks so that the inner loop can use SIMD instructions.
    @threaded reduction=(+, s) for chunk in 1:nchunks
        first_index = first(inds) + div((chunk - 1) * n, nchunks)
        last_index = first(inds) + div(chunk * n, nchunks) - 1
        s_chunk = zero(s)
        @simd for i in first_index:last_index
            s_chunk += ode_sum_entry(f, u[i])
        end
        s += s_chunk
    end
    return s
end

function ode_sum(f::F, backend::Backend, u::AbstractArray) where {F}
    zero_ = ode_sum_zero(f, u)
    return mapreduce_accelerated(x -> ode_sum_entry(f, x), +, u, backend;
                                 init = zero_, neutral = zero_)
end

ode_sum_entry(f::F, x::Number) where {F} = f(x)
function ode_sum_entry(f::F, x::AbstractArray) where {F}
    return mapreduce(y -> ode_sum_entry(f, y), +, x; init = ode_sum_zero(f, x))
end

recursive_bottom_eltype(::Type{T}) where {T <: Number} = T
function recursive_bottom_eltype(::Type{T}) where {T <: AbstractArray}
    return recursive_bottom_eltype(eltype(T))
end

# `zero(x) * x` is zero for finite `x` and `NaN` for `x` that is `NaN` or `±Inf`.
# `SciMLBase.value` strips, e.g., partials of dual numbers and uncertainties of
# Measurements.jl, which `isnan` ignores as well.
function ode_nonfinite_indicator(x::Number)
    x_value = SciMLBase.value(x)
    return zero(x_value) * x_value
end

# Squared absolute value and number of real components of a scalar entry used by
# `ode_norm`. As in the default norm of OrdinaryDiffEq.jl, the partials of
# `ForwardDiff.Dual` numbers are included so that the step size control accounts for
# errors of derivatives computed by differentiating through the time integration.
# `SciMLBase.value` strips other additional information such as uncertainties of
# Measurements.jl, as in the default norm of OrdinaryDiffEq.jl.
ode_norm_abs2(x::Number) = abs2(SciMLBase.value(x))
function ode_norm_abs2(x::ForwardDiff.Dual)
    return ode_norm_abs2(ForwardDiff.value(x)) +
           sum(ode_norm_abs2, ForwardDiff.partials(x))
end

ode_norm_length(::Type{<:Number}) = 1
function ode_norm_length(::Type{<:ForwardDiff.Dual{Tag, V, N}}) where {Tag, V, N}
    return (N + 1) * ode_norm_length(V)
end

# Number of scalar entries of `u` counted as in `ode_sum`, i.e., the denominator of
# `ode_norm`
recursive_length(u::Number) = ode_norm_length(typeof(u))
recursive_length(u::AbstractVectorOfArray) = recursive_length(parent(u))
recursive_length(u::ArrayPartition) = sum(recursive_length, u.x; init = 0)
recursive_length(u::AbstractArray) = recursive_length(eltype(u), u)
recursive_length(::Type{T}, u) where {T <: Number} = ode_norm_length(T) * length(u)
function recursive_length(::Type{T},
                          u) where {S, T <: StaticArrays.StaticArray{S, <:Number}}
    return ode_norm_length(eltype(T)) * prod(StaticArrays.Size(T)) * length(u)
end
# Arrays of arrays, possibly of different sizes
recursive_length(::Type, u) = sum(recursive_length, u; init = 0)
