# The following statements below outside the `@muladd begin ... end` block, as otherwise
# Revise.jl might be broken

include("containers.jl")
include("math.jl")

# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

"""
    PerformanceCounter()

A `PerformanceCounter` can be used to track the runtime performance of some calls.
Add a new runtime measurement via `put!(counter, runtime)` and get the averaged
runtime of all measurements added so far via `take!(counter)`, resetting the
`counter`.
"""
mutable struct PerformanceCounter
    ncalls_since_readout::Int
    runtime::Float64
end

PerformanceCounter() = PerformanceCounter(0, 0.0)

@inline function Base.take!(counter::PerformanceCounter)
    time_per_call = counter.runtime / counter.ncalls_since_readout
    counter.ncalls_since_readout = 0
    counter.runtime = 0.0
    return time_per_call
end

@inline function Base.put!(counter::PerformanceCounter, runtime::Real)
    counter.ncalls_since_readout += 1
    return counter.runtime += runtime
end

@inline ncalls(counter::PerformanceCounter) = counter.ncalls_since_readout

"""
    PerformanceCounterList{N}()

A `PerformanceCounterList{N}` can be used to track the runtime performance of
calls to multiple functions, adding them up.
Add a new runtime measurement via `put!(counter.counters[i], runtime)` and get
the averaged runtime of all measurements added so far via `take!(counter)`,
resetting the `counter`.
"""
struct PerformanceCounterList{N}
    counters::NTuple{N, PerformanceCounter}
    check_ncalls_consistency::Bool
end

function PerformanceCounterList{N}(check_ncalls_consistency) where {N}
    counters = ntuple(_ -> PerformanceCounter(), Val{N}())
    return PerformanceCounterList{N}(counters, check_ncalls_consistency)
end
PerformanceCounterList{N}() where {N} = PerformanceCounterList{N}(true)

@inline function Base.take!(counter_list::PerformanceCounterList)
    time_per_call = 0.0
    for c in counter_list.counters
        time_per_call += take!(c)
    end
    return time_per_call
end

@inline function ncalls(counter_list::PerformanceCounterList)
    ncalls_first = ncalls(first(counter_list.counters))

    if counter_list.check_ncalls_consistency
        for c in counter_list.counters
            if ncalls_first != ncalls(c)
                error("Some counters have a different number of calls. Using `ncalls` on the counter list is undefined behavior.")
            end
        end
    end

    return ncalls_first
end

"""
    @trixi_timeit_ext backend timer() "some label" expression

This macro is an extension of [`@trixi_timeit`](@ref) that also synchronizes the given `backend` after executing the given `expression`.
This is useful to get accurate timing measurements for GPU backends, where the execution of kernels is asynchronous.
The synchronization ensures that all GPU operations are completed before the timer is stopped.
The synchronization is skipped if timings are disabled, either via
`TrixiBase.disable_debug_timings()` (or the corresponding preference of TrixiBase.jl)
or via `TimerOutputs.disable_timer!(timer())`.

See also [`@trixi_timeit`](@ref).
"""
macro trixi_timeit_ext(backend, timer_output, label, expr)
    # Evaluate `timer_output` only once, since it is required to check whether the
    # timer is enabled
    to = gensym("timer_output")
    expr = quote
        local val = $(esc(expr))
        if $(esc(backend)) !== nothing && $(TrixiBase).timeit_debug_enabled() &&
           $to.enabled
            $(KernelAbstractions.synchronize)($(esc(backend)))
        end
        val
    end
    return quote
        local $to = $(esc(timer_output))
        @trixi_timeit($to, $(esc(label)), $(expr))
    end
end

# Compatibility shim for `AcceleratedKernels.mapreduce`, which takes the `backend` as
# positional argument in AcceleratedKernels.jl v0.4 but as keyword argument in v0.5.
# We support both versions since AcceleratedKernels.jl v0.5 is required for
# KernelAbstractions.jl v0.10, while some GPU backends still require
# KernelAbstractions.jl v0.9 (as of October 2026) and thus AcceleratedKernels.jl v0.4.
# Since `f` and `op` are only passed through, Julia would not specialize on them
# without the type parameters `F` and `Op`.
# TODO: Remove this shim once we require AcceleratedKernels.jl v0.5.
@static if pkgversion(AcceleratedKernels) >= v"0.5"
    @inline function mapreduce_accelerated(f::F, op::Op, src, backend;
                                           kwargs...) where {F, Op}
        return AcceleratedKernels.mapreduce(f, op, src; backend, kwargs...)
    end
else
    @inline function mapreduce_accelerated(f::F, op::Op, src, backend;
                                           kwargs...) where {F, Op}
        return AcceleratedKernels.mapreduce(f, op, src, backend; kwargs...)
    end
end

"""
    examples_dir()

Return the directory where the example files provided with Trixi.jl are located. If Trixi.jl is
installed as a regular package (with `]add Trixi`), these files are read-only and should *not* be
modified. To find out which files are available, use, e.g., `readdir`:

# Examples
```@example
readdir(examples_dir())
```
"""
examples_dir() = pkgdir(Trixi, "examples")

"""
    get_examples()

Return a list of all example elixirs that are provided by Trixi.jl. See also
[`examples_dir`](@ref) and [`default_example`](@ref).
"""
function get_examples()
    examples = String[]
    for (root, dirs, files) in walkdir(examples_dir())
        for f in files
            if startswith(f, "elixir_") && endswith(f, ".jl")
                push!(examples, joinpath(root, f))
            end
        end
    end

    return examples
end

"""
    default_example()

Return the path to an example elixir that can be used to quickly see Trixi.jl in action on a
[`TreeMesh`](@ref). See also [`examples_dir`](@ref) and [`get_examples`](@ref).
"""
function default_example()
    return joinpath(examples_dir(), "tree_2d_dgsem", "elixir_advection_basic.jl")
end

"""
    default_example_unstructured()

Return the path to an example elixir that can be used to quickly see Trixi.jl in action on an
[`UnstructuredMesh2D`](@ref). This simulation is run on the example curved, unstructured mesh
given in the Trixi.jl documentation regarding unstructured meshes.
"""
function default_example_unstructured()
    return joinpath(examples_dir(), "unstructured_2d_dgsem", "elixir_euler_basic.jl")
end

"""
    ode_default_options()

Return the default options for OrdinaryDiffEq's `solve`. Pass `ode_default_options()...` to `solve`
to only return the solution at the final time and to use [`ode_norm`](@ref) and
[`ode_unstable_check`](@ref) for error-based step size control and for checking for instabilities.
These are aware of the parallelization approach used by Trixi.jl, e.g., MPI, multi-threading, or GPUs.
For example, use `solve(ode, alg; ode_default_options()...)`.
"""
function ode_default_options()
    return (; save_everystep = false, internalnorm = ode_norm,
            unstable_check = ode_unstable_check)
end

# Print informative message at startup
function print_startup_message()
    s = """

      ████████╗██████╗ ██╗██╗  ██╗██╗
      ╚══██╔══╝██╔══██╗██║╚██╗██╔╝██║
         ██║   ██████╔╝██║ ╚███╔╝ ██║
         ██║   ██╔══██╗██║ ██╔██╗ ██║
         ██║   ██║  ██║██║██╔╝ ██╗██║
         ╚═╝   ╚═╝  ╚═╝╚═╝╚═╝  ╚═╝╚═╝
      """
    mpi_println(s)
    return nothing
end

"""
    get_name(x)

Returns a name of `x` ready for pretty printing.
By default, return `string(y)` if `x isa Val{y}` and return `string(x)` otherwise.

# Examples

```jldoctest
julia> Trixi.get_name("test")
"test"

julia> Trixi.get_name(Val(:test))
"test"
```
"""
get_name(x) = string(x)
get_name(::Val{x}) where {x} = string(x)

"""
    @threaded for ... end
    @threaded reduction=(op, var) for ... end
    @threaded reduction=((op1, var1), (op2, var2), ...) for ... end

Semantically the same as `Threads.@threads` when iterating over a `AbstractUnitRange`
but without guarantee that the underlying implementation uses `Threads.@threads`
or works for more general `for` loops.
In particular, there may be an additional check whether only one thread is used
to reduce the overhead of serial execution or the underlying threading capabilities
might be provided by other packages such as [Polyester.jl](https://github.com/JuliaSIMD/Polyester.jl).
The implementation is selected by the threading backend, see
[`Trixi.set_threading_backend!`](@ref).

With `reduction = (op, var)`, the loop body may update the local variable `var` with
the reduction operator `op` (one of `+`, `*`, `max`, `min`), e.g., `var = max(var, x)`
or `var += x`. Each task starts from the neutral element of `op` and the partial results
are combined with the value of `var` before the loop. The order in which the partial
results are combined is unspecified. Use a tuple of `(op, var)` tuples to reduce several
variables at once. With the `:polyester` backend, `var` must be `isbits`.

!!! warn
    This macro does not necessarily work for general `for` loops. For example,
    it does not necessarily support general iterables such as `eachline(filename)`.

Some discussion can be found at [https://discourse.julialang.org/t/overhead-of-threads-threads/53964](https://discourse.julialang.org/t/overhead-of-threads-threads/53964)
and [https://discourse.julialang.org/t/threads-threads-with-one-thread-how-to-remove-the-overhead/58435](https://discourse.julialang.org/t/threads-threads-with-one-thread-how-to-remove-the-overhead/58435).
"""
macro threaded(expr)
    # !!! danger "Heisenbug"
    #     Look at the comments for `wrap_array` when considering to change this macro.
    expr = @static if _PREFERENCE_THREADING === :polyester
        # Currently using `@batch` from Polyester.jl is more efficient,
        # bypasses the Julia task scheduler and provides parallelization with less overhead.
        quote
            $Trixi.@batch $(expr)
        end
    elseif _PREFERENCE_THREADING === :static ||
           _PREFERENCE_THREADING === :kernelabstractions
        # The following code is a simple version using only `Threads.@threads` from the
        # standard library with an additional check whether only a single thread is used
        # to reduce some overhead (and allocations) for serial execution.
        # If we want to execute on KernelAbstractions, we use the static backend here to fallback on,
        # for loops that do not yet support GPU execution.
        quote
            let
                if $Threads.nthreads() == 1
                    $(expr)
                else
                    $Threads.@threads :static $(expr)
                end
            end
        end
    elseif _PREFERENCE_THREADING === :serial
        quote
            $(expr)
        end
    end
    # Use `esc(quote ... end)` for nested macro calls as suggested in
    # https://github.com/JuliaLang/julia/issues/23221
    return esc(expr)
end

macro threaded(reduction_expr, loop)
    ops, vars = _threaded_parse_reduction(reduction_expr)
    if !(loop isa Expr && loop.head === :for)
        throw(ArgumentError("`@threaded reduction=...` expects a `for` loop"))
    end

    expr = @static if _PREFERENCE_THREADING === :polyester
        quote
            $Trixi.@batch $(reduction_expr) $(loop)
        end
    elseif _PREFERENCE_THREADING === :static ||
           _PREFERENCE_THREADING === :kernelabstractions
        quote
            let
                if $Threads.nthreads() == 1
                    $(loop)
                else
                    $(_threaded_reduction_static(ops, vars, loop))
                end
            end
        end
    elseif _PREFERENCE_THREADING === :serial
        quote
            $(loop)
        end
    end
    return esc(expr)
end

# Parse `reduction = (op, var)` or `reduction = ((op1, var1), (op2, var2), ...)`
# as used by `@batch` from Polyester.jl and return the operators and variables.
function _threaded_parse_reduction(reduction_expr)
    if !(reduction_expr isa Expr && reduction_expr.head === :(=) &&
         reduction_expr.args[1] === :reduction)
        throw(ArgumentError("`@threaded` expects `reduction = (op, var)` before the loop, " *
                            "got `$(reduction_expr)`"))
    end
    spec = reduction_expr.args[2]
    if !(spec isa Expr && spec.head === :tuple)
        throw(ArgumentError("invalid reduction specification `$(spec)`"))
    end
    pairs = all(x -> x isa Expr && x.head === :tuple, spec.args) ? spec.args : (spec,)

    ops = Symbol[]
    vars = Symbol[]
    for pair in pairs
        if !(length(pair.args) == 2 && pair.args[1] in (:+, :*, :max, :min) &&
             pair.args[2] isa Symbol)
            throw(ArgumentError("invalid reduction `$(pair)`, expected `(op, var)` " *
                                "with `op` one of `+`, `*`, `max`, `min`"))
        end
        push!(ops, pair.args[1])
        push!(vars, pair.args[2])
    end
    return ops, vars
end

# Neutral elements of the supported reduction operators, matching the ones used by
# Polyester.jl so that the threading backends behave consistently (e.g., for integers).
# Inside Trixi.jl, `max` and `min` refer to `Trixi.max` and `Trixi.min`, while code
# outside of Trixi.jl uses the versions from `Base`, so we support both.
_threaded_reduction_neutral(::typeof(+), x) = zero(x)
_threaded_reduction_neutral(::typeof(*), x) = one(x)
function _threaded_reduction_neutral(::Union{typeof(max), typeof(Base.max)}, x)
    return typemin(typeof(x))
end
function _threaded_reduction_neutral(::Union{typeof(min), typeof(Base.min)}, x)
    return typemax(typeof(x))
end

# Build a reduction loop based on `Threads.@threads :static`. The iterations are split
# into one contiguous chunk per thread. Each chunk works on its own copies of the
# reduction variables, starting from the neutral elements, and stores its partial results
# in a vector. Afterwards, the partial results are combined with the initial values.
# The reduction variables are shadowed by `let` inside the threaded loop so that the
# closure created by `Threads.@threads` neither reads nor assigns them, which would
# box them and make the code type-unstable.
function _threaded_reduction_static(ops, vars, loop)
    loop_spec, body = loop.args
    if !(loop_spec isa Expr && loop_spec.head === :(=))
        throw(ArgumentError("`@threaded reduction=...` supports only loops of the form " *
                            "`for x in iter`"))
    end
    loop_var, iter = loop_spec.args

    iter_ = gensym("iter")
    n = gensym("n")
    nchunks = gensym("nchunks")
    chunk = gensym("chunk")
    k = gensym("k")
    first_index = gensym("first_index")
    last_index = gensym("last_index")
    neutrals = [gensym(string("neutral_", var)) for var in vars]
    partials = [gensym(string("partials_", var)) for var in vars]

    init = Expr(:block)
    for (op, var, neutral, partial) in zip(ops, vars, neutrals, partials)
        push!(init.args,
              :($neutral = $Trixi._threaded_reduction_neutral($op, $var)),
              :($partial = Vector{typeof($neutral)}(undef, $nchunks)))
    end

    shadow = Expr(:block,
                  [:($var = $neutral) for (var, neutral) in zip(vars, neutrals)]...)
    store = Expr(:block,
                 [:($partial[$chunk] = $var) for (var, partial) in zip(vars, partials)]...)
    combine = Expr(:block)
    for (op, var, partial) in zip(ops, vars, partials)
        push!(combine.args,
              :(for $k in 1:($nchunks)
                    $var = $op($var, $partial[$k])
                end))
    end

    chunk_loop = quote
        $first_index = firstindex($iter_) + div(($chunk - 1) * $n, $nchunks)
        $last_index = firstindex($iter_) + div($chunk * $n, $nchunks) - 1
        for $loop_var in view($iter_, ($first_index):($last_index))
            $body
        end
        $store
    end
    # Interpolating the bindings into `let $shadow` does not create a valid `let`
    # expression, so we build it directly.
    shadowed_chunk_loop = Expr(:let, shadow, chunk_loop)

    return quote
        $iter_ = $iter
        $n = length($iter_)
        $nchunks = min($Threads.nthreads(), $n)
        $init
        $Threads.@threads :static for $chunk in 1:($nchunks)
            $shadowed_chunk_loop
        end
        $combine
    end
end

"""
    @autoinfiltrate
    @autoinfiltrate condition::Bool

Invoke the `@infiltrate` macro of the package Infiltrator.jl to create a breakpoint for ad-hoc
interactive debugging in the REPL. If the optional argument `condition` is given, the breakpoint is
only enabled if `condition` evaluates to `true`.

As opposed to using `Infiltrator.@infiltrate` directly, this macro does not require Infiltrator.jl
to be added as a dependency to Trixi.jl. As a bonus, the macro will also attempt to load the
Infiltrator module if it has not yet been loaded manually.

Note: For this macro to work, the Infiltrator.jl package needs to be installed in your current Julia
environment stack.

See also: [Infiltrator.jl](https://github.com/JuliaDebug/Infiltrator.jl)

!!! warning "Internal use only"
    Please note that this macro is intended for internal use only. It is *not* part of the public
    API of Trixi.jl, and it thus can altered (or be removed) at any time without it being considered
    a breaking change.
"""
macro autoinfiltrate(condition = true)
    pkgid = Base.PkgId(Base.UUID("5903a43b-9cc3-4c30-8d17-598619ec4e9b"), "Infiltrator")
    if !haskey(Base.loaded_modules, pkgid)
        try
            Base.eval(Main, :(using Infiltrator))
        catch err
            @error "Cannot load Infiltrator.jl. Make sure it is included in your environment stack."
        end
    end
    i = get(Base.loaded_modules, pkgid, nothing)
    lnn = LineNumberNode(__source__.line, __source__.file)

    if i === nothing
        return Expr(:macrocall,
                    Symbol("@warn"),
                    lnn,
                    "Could not load Infiltrator.")
    end

    return Expr(:macrocall,
                Expr(:., i, QuoteNode(Symbol("@infiltrate"))),
                lnn,
                esc(condition))
end

# Use the *experimental* feature in `Base` to add error hints for specific errors. We use it to
# warn users in case they try to execute functions that are extended in package extensions which
# have not yet been loaded.
#
# Reference: https://docs.julialang.org/en/v1/base/base/#Base.Experimental.register_error_hint
function register_error_hints()
    # We follow the advice in the docs and gracefully exit without doing anything if the experimental
    # features gets silently removed.
    if !isdefined(Base.Experimental, :register_error_hint)
        return nothing
    end

    Base.Experimental.register_error_hint(MethodError) do io, exc, argtypes, kwargs
        if exc.f in [iplot, iplot!] && isempty(methods(exc.f))
            print(io,
                  "\n$(exc.f) has no methods yet. It is part of a plotting extension of Trixi.jl " *
                  "that relies on Makie being loaded.\n" *
                  "To activate the extension, execute `using Makie`, `using CairoMakie`, " *
                  "`using GLMakie`, or load any other package that also uses Makie.")
        end
    end

    return nothing
end

# Check whether `src_url` points to a host operated by GitHub. Only in this
# case, we may add the `GITHUB_TOKEN` to the request headers, see
# [`download`](@ref); sending it to any other host would leak the token.
function is_github_url(src_url)
    # Extract the host from a URL of the form
    # `scheme://[userinfo@]host[:port]/path?query#fragment`
    m = match(r"^[A-Za-z][A-Za-z0-9+.-]*://(?:[^/?#@]*@)?([^/?#:]*)", String(src_url))
    m === nothing && return false

    host = lowercase(m.captures[1])
    return host == "github.com" || endswith(host, ".github.com") ||
           host == "githubusercontent.com" || endswith(host, ".githubusercontent.com")
end

"""
    Trixi.download(src_url, file_path)

Download a file from given `src_url` to given `file_path` if
`file_path` is not already a file. This function just returns
`file_path`.
This is a small wrapper of `Downloads.download(src_url, file_path)`
that avoids race conditions when multiple MPI ranks are used.
Furthermore, when run as part of a GitHub Action, it uses
token-authenticated downloads for files hosted on GitHub to avoid
GitHub's rate limiting for unauthenticated HTTP request. To use this
feature, provide the environment variable `GITHUB_TOKEN`.
"""
function download(src_url, file_path)
    # Note that `mpi_isroot()` is also `true` if running
    # in serial (without MPI).
    if mpi_isroot()
        if !isfile(file_path)
            headers = Pair{String, String}[]
            # Pass the GITHUB_TOKEN through to prevent rate-limiting - but only
            # when downloading from GitHub, so that we do not leak the token.
            token = get(ENV, "GITHUB_TOKEN", nothing)
            if token !== nothing && is_github_url(src_url)
                push!(headers, "authorization" => "Bearer $token")
            end
            try
                Downloads.download(src_url, file_path; headers)
            catch exc
                # Turn exception into something like a warning;
                # otherwise the other ranks will wait indefinitely at the barrier below.
                @error "Failed to download $src_url to $file_path" exception=exc
            end
        end
    end

    if mpi_isparallel()
        MPI.Barrier(mpi_comm())
    end

    return file_path
end
end # @muladd
