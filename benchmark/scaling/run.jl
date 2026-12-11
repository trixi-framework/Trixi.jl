# Measures the performance index (PID) of a scaling case and writes it as a benchmark part.
#
#   julia --threads=4 benchmark/scaling/run.jl <case> <name> <output>
#   mpiexec -n 4 julia benchmark/scaling/run.jl <case> <name> <output>
#
# A case is a Julia file that defines the `elixir` and its `trixi_include` `overrides`,
# for example `euler_source_terms.jl`.
# The overrides set `maxiters` and a `tspan` that the steps do not reach.
# The output holds the PID in seconds as the measurement `name` in the custom JSON format of
# github-action-benchmark, smaller is better.
# The overrides must disable the analysis callback, since it resets the call counter.
#
# The PID is the wall time per right-hand side evaluation and global degree of freedom,
# multiplied by the number of ranks and threads.
# It follows the definition of the `AnalysisCallback` and is constant under ideal scaling.
# The difference to a run with a single step removes the setup time from the measurement.
# Both runs are repeated, the fastest repetition filters out disturbances of single runs.
# Thread and rank placement is left to the caller.

using Trixi

case, name, output = ARGS
include(abspath(case))

function run_elixir(elixir, overrides)
    Trixi.MPI.Barrier(Trixi.mpi_comm())
    seconds = @elapsed trixi_include(elixir; overrides...)
    semi = @invokelatest Main.semi
    # Elixirs either solve into `sol` or step an `integrator`.
    solution = (@invokelatest isdefined(Main, :sol)) ? (@invokelatest Main.sol) :
               (@invokelatest Main.integrator).sol
    # Every run must take all `maxiters` steps, an earlier end time or an aborted run would
    # measure fewer steps.
    retcode = solution.retcode
    @assert Symbol(retcode)==:MaxIters "The elixir stopped with $retcode before maxiters."
    return seconds, Trixi.ncalls(semi.performance_counter), Trixi.ndofsglobal(semi)
end

const repetitions = 3
single_step = (; overrides..., maxiters = 1)
# The first run compiles the code.
run_elixir(elixir, single_step)
setup_seconds, setup_calls, _ = minimum(_ -> run_elixir(elixir, single_step), 1:repetitions)
seconds, calls, ndofs = minimum(_ -> run_elixir(elixir, overrides), 1:repetitions)
@assert calls > setup_calls

pid = (seconds - setup_seconds) * Trixi.mpi_nranks() * Threads.nthreads() /
      (ndofs * (calls - setup_calls))
if Trixi.mpi_isroot()
    mkpath(dirname(abspath(output)))
    write(output, """[{"name": "$name", "unit": "s", "value": $pid}]\n""")
    println("PID $pid s with $(Trixi.mpi_nranks()) ranks, $(Threads.nthreads()) threads, ",
            "$ndofs degrees of freedom and ",
            "$(calls - setup_calls) right-hand side evaluations.")
end
