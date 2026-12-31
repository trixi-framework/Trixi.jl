# The MPI example tests live in the `test_mpi_*.jl` files and are tagged `:mpi`.
# They are discovered automatically by `@run_package_tests` and run inside the
# `mpiexec`-launched worker process set up in `runtests.jl`. Items that fail
# often on Windows CI are additionally tagged `:mpi_skip_windows`.

@testitem "MPI supporting functionality" setup=[Setup] tags=[:mpi] begin
    using Trixi: Trixi, ode_norm, ode_unstable_check, SVector
    t = 0.5
    let u = 1.0
        @test ode_norm(u, t) ≈ Trixi.DiffEqBase.ODE_DEFAULT_NORM(u, t)
    end
    let u = [1.0, -2.0]
        @test ode_norm(u, t) ≈ Trixi.DiffEqBase.ODE_DEFAULT_NORM(u, t)
    end
    let u = [SVector(1.0, -2.0), SVector(0.5, -0.1)]
        @test ode_norm(u, t) ≈ Trixi.DiffEqBase.ODE_DEFAULT_NORM(u, t)
    end

    # The norm and the instability check are reduced over all MPI ranks
    let u = fill(Float64(Trixi.mpi_rank() + 1), 10)
        nranks = Trixi.mpi_nranks()
        @test ode_norm(u, t) ≈ sqrt(sum(abs2, 1:nranks) / nranks)
    end
    let u = ones(10)
        @test !ode_unstable_check(0.1, u, nothing, t)
        if Trixi.mpi_isroot()
            u[end] = NaN
        end
        @test ode_unstable_check(0.1, u, nothing, t)
    end
    # All ranks take part in the reduction, also if the time step is `NaN` on one rank
    let u = ones(10), dt = Trixi.mpi_isroot() ? NaN : 0.1
        @test ode_unstable_check(dt, u, nothing, t)
    end
end
