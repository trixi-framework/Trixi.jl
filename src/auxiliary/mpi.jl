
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
step size control in OrdinaryDiffEq.jl. These are aware of the parallelization
approach used by Trixi.jl, e.g., MPI, multi-threading, or GPUs.

You must pass this function as a keyword argument `internalnorm = ode_norm`
to OrdinaryDiffEq.jl's `solve` when using error-based step size control with MPI
parallel execution of Trixi.jl. It is included in [`ode_default_options`](@ref).

See the "Advanced Adaptive Stepsize Control" section of the
[documentation](https://docs.sciml.ai/DiffEqDocs/stable/basics/common_solver_opts/).
"""
ode_norm(u::Number, t) = @fastmath abs(u)
function ode_norm(u::AbstractArray, t)
    local_sumabs2 = ode_sum(abs2, u)   # sum(abs2, u)
    local_length = recursive_length(u) # length(u)
    if mpi_isparallel()
        global_sumabs2, global_length = MPI.Allreduce([local_sumabs2, local_length], +,
                                                      mpi_comm())
        return sqrt(global_sumabs2 / global_length)
    else
        return sqrt(local_sumabs2 / local_length)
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
    isnan(dt) && return true

    # `zero(x) * x` is zero for finite `x` and `NaN` for `x` that is `NaN` or `±Inf`.
    # Thus, the sum is `NaN` if and only if `u` has a non-finite entry. In contrast to
    # `!isfinite(sum(u))`, this cannot overflow for large finite values.
    local_unstable = isnan(ode_sum(x -> zero(x) * x, u))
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
ode_sum(f::F, u::AbstractArray) where {F} = ode_sum(f, trixi_backend(u), ode_sum_data(u))

ode_sum_data(u) = u
ode_sum_data(u::VectorOfArray) = parent(u)

function ode_sum(f::F, ::Nothing, u::AbstractArray) where {F}
    inds = eachindex(IndexLinear(), u)
    n = length(inds)
    # The overhead of multithreading exceeds the cost of summing fewer than about
    # 2048 entries, so each chunk gets at least that many.
    nchunks = clamp(div(n, 2048), 1, Threads.nthreads())
    s = zero(f(zero(recursive_bottom_eltype(typeof(u)))))
    # Reduce over contiguous chunks so that the inner loop can use SIMD instructions.
    @batch reduction=(+, s) for chunk in 1:nchunks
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
    zero_ = zero(f(zero(recursive_bottom_eltype(typeof(u)))))
    return mapreduce_accelerated(x -> ode_sum_entry(f, x), +, u, backend;
                                 init = zero_, neutral = zero_)
end

ode_sum_entry(f::F, x::Number) where {F} = f(x)
ode_sum_entry(f::F, x::AbstractArray) where {F} = sum(y -> ode_sum_entry(f, y), x)

recursive_bottom_eltype(::Type{T}) where {T <: Number} = T
function recursive_bottom_eltype(::Type{T}) where {T <: AbstractArray}
    return recursive_bottom_eltype(eltype(T))
end

recursive_length(u::Number) = length(u)
recursive_length(u::AbstractArray{<:Number}) = length(u)
recursive_length(u::AbstractArray{<:AbstractArray}) = sum(recursive_length, u)
function recursive_length(u::AbstractArray{<:StaticArrays.StaticArray{S,
                                                                      <:Number}}) where {S}
    return prod(StaticArrays.Size(eltype(u))) * length(u)
end
