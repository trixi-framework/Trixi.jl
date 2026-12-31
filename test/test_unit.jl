@testsnippet UnitTests begin
    using LinearAlgebra: norm, dot
    using SparseArrays
    using DelimitedFiles: readdlm
    using ForwardDiff
    using Convex: Convex
    using ECOS: Optimizer
    using NLsolve: nlsolve
    import SparseConnectivityTracer: TracerSparsityDetector, jacobian_eltype,
                                     jacobian_sparsity
    import SparseMatrixColorings: ColoringProblem, GreedyColoringAlgorithm, coloring,
                                  column_colors
    import FiniteDiff: finite_difference_jacobian!
end

@testitem "Unit: Spectral analysis" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @testset "compute_kinetic_energy_spectrum" begin
        rho_2d = ones(4, 4)
        velocity_1_2d = ones(4, 4)
        velocity_2_2d = zeros(4, 4)

        wavenumbers_2d, energy_spectrum_2d = Trixi.compute_kinetic_energy_spectrum(velocity_1_2d,
                                                                                   velocity_2_2d)
        @test wavenumbers_2d == 0:3
        @test energy_spectrum_2d[1] ≈ 0.5
        @test all(isapprox.(energy_spectrum_2d[2:end], 0, atol = 100 * eps()))

        velocity_1_2d .= [sin(2 * pi * (i - 1) / size(rho_2d, 1))
                          for i in axes(rho_2d, 1), j in axes(rho_2d, 2)]
        velocity_2_2d .= [cos(2 * pi * (j - 1) / size(rho_2d, 2))
                          for i in axes(rho_2d, 1), j in axes(rho_2d, 2)]
        _, energy_spectrum_2d = Trixi.compute_kinetic_energy_spectrum(sqrt.(rho_2d) .*
                                                                      velocity_1_2d,
                                                                      sqrt.(rho_2d) .*
                                                                      velocity_2_2d)
        mean_kinetic_energy_2d = sum(@. 0.5 * rho_2d *
                                        (velocity_1_2d^2 + velocity_2_2d^2)) /
                                 length(rho_2d)
        @test sum(energy_spectrum_2d) ≈ mean_kinetic_energy_2d

        rho_3d = ones(4, 4, 4)
        velocity_1_3d = ones(4, 4, 4)
        velocity_2_3d = zeros(4, 4, 4)
        velocity_3_3d = zeros(4, 4, 4)

        wavenumbers_3d, energy_spectrum_3d = Trixi.compute_kinetic_energy_spectrum(velocity_1_3d,
                                                                                   velocity_2_3d,
                                                                                   velocity_3_3d)
        @test wavenumbers_3d == 0:3
        @test energy_spectrum_3d[1] ≈ 0.5
        @test all(isapprox.(energy_spectrum_3d[2:end], 0, atol = 100 * eps()))

        velocity_1_3d .= [sin(2 * pi * (i - 1) / size(rho_3d, 1))
                          for i in axes(rho_3d, 1), j in axes(rho_3d, 2),
                              k in axes(rho_3d, 3)]
        velocity_2_3d .= [cos(2 * pi * (j - 1) / size(rho_3d, 2))
                          for i in axes(rho_3d, 1), j in axes(rho_3d, 2),
                              k in axes(rho_3d, 3)]
        velocity_3_3d .= [sin(2 * pi * (k - 1) / size(rho_3d, 3))
                          for i in axes(rho_3d, 1), j in axes(rho_3d, 2),
                              k in axes(rho_3d, 3)]
        _, energy_spectrum_3d = Trixi.compute_kinetic_energy_spectrum(sqrt.(rho_3d) .*
                                                                      velocity_1_3d,
                                                                      sqrt.(rho_3d) .*
                                                                      velocity_2_3d,
                                                                      sqrt.(rho_3d) .*
                                                                      velocity_3_3d)
        mean_kinetic_energy_3d = sum(@. 0.5 * rho_3d *
                                        (velocity_1_3d^2 + velocity_2_3d^2 +
                                         velocity_3_3d^2)) /
                                 length(rho_3d)
        @test sum(energy_spectrum_3d) ≈ mean_kinetic_energy_3d
    end
end

@testitem "Unit: SerialTree" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @testset "constructors" begin
        @test_nowarn Trixi.SerialTree(Val(1), 10, 0.0, 1.0, true)
        @test_nowarn Trixi.SerialTree{1}(10, 0.0, 1.0, true)
    end

    @testset "helper functions" begin
        t = Trixi.SerialTree(Val(1), 10, 0.0, 1.0, true)
        @test_nowarn display(t)
        @test Trixi.ndims(t) == 1
        @test Trixi.has_any_neighbor(t, 1, 1) == true
        @test Trixi.isperiodic(t, 1) == true
        @test Trixi.n_children_per_cell(t) == 2
        @test Trixi.n_directions(t) == 2
    end

    @testset "refine!/coarsen!" begin
        t = Trixi.SerialTree(Val(1), 10, 0.0, 1.0, true)
        @test Trixi.refine!(t) == [1]
        @test Trixi.coarsen!(t) == [1]
        @test Trixi.refine!(t) == [1]
        @test Trixi.coarsen!(t, 1) == [1]
        @test Trixi.coarsen!(t) == Int[] # Coarsen twice to check degenerate case of single-cell tree
        @test Trixi.refine!(t) == [1]
        @test Trixi.refine!(t) == [2, 3]
        @test Trixi.coarsen_box!(t, [-0.5], [0.0]) == [2]
        @test Trixi.coarsen_box!(t, 0.0, 0.5) == [3]
        @test isnothing(Trixi.reset_data_structures!(t))
    end
end

@testitem "Unit: ParallelTree" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @testset "constructors" begin
        @test_nowarn Trixi.ParallelTree(Val(1), 10, 0.0, 1.0, true)
        @test_nowarn Trixi.ParallelTree{1}(10, 0.0, 1.0, true)
    end

    @testset "helper functions" begin
        t = Trixi.ParallelTree(Val(1), 10, 0.0, 1.0, true)
        @test isnothing(display(t))
        @test isnothing(Trixi.reset_data_structures!(t))
    end
end

@testitem "Unit: TreeMesh" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @testset "constructors" begin
        mesh = @inferred TreeMesh{1, Trixi.SerialTree{1, Float64}, Float64}(1, 5.0, 2.0,
                                                                            true)
        @test mesh isa TreeMesh

        # Invalid domain length check (TreeMesh expects a hypercube)
        # 2D
        @test_throws ArgumentError TreeMesh((-0.5, 0.0), (1.0, 2.0),
                                            initial_refinement_level = 2,
                                            periodicity = true)
        # 3D
        @test_throws ArgumentError TreeMesh((-0.5, 0.0, -0.2), (1.0, 2.0, 1.5),
                                            initial_refinement_level = 2,
                                            periodicity = true)

        # Keyword-only constructor
        mesh_ref = TreeMesh((-1.0, -1.0), (1.0, 1.0);
                            initial_refinement_level = 2)
        mesh_kw = TreeMesh(; coordinates_min = (-1.0, -1.0),
                           coordinates_max = (1.0, 1.0),
                           refinement_level = 2)
        @test Trixi.ncells(mesh_kw) == Trixi.ncells(mesh_ref)
        @test_throws ArgumentError TreeMesh(; coordinates_min = (-1.0, -1.0),
                                            coordinates_max = (1.0, 1.0, 1.0),
                                            refinement_level = 2)
    end

    @testset "helper functions" begin
        coordinates_min = (-0.5, -0.5, -0.5)
        coordinates_max = (0.5, 0.5, 0.5)

        for ndims in 1:3
            coords_min = coordinates_min[1:ndims]
            coords_max = coordinates_max[1:ndims]
            for ref_level in 0:2
                mesh = TreeMesh(coords_min, coords_max,
                                initial_refinement_level = ref_level,
                                periodicity = true)

                @test @inferred(Trixi.ndims(mesh)) == ndims
                @test @inferred(Trixi.ncells(mesh)) == (2^ndims)^ref_level
            end
        end
    end
end

@testitem "Unit: TreeMeshParallel" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @testset "partition!" begin
        @testset "mpi_nranks() = 2" begin
            Trixi.mpi_nranks() = 2
            let
                @test @inferred(Trixi.mpi_nranks()) == 2

                mesh = TreeMesh{2, Trixi.ParallelTree{2, Float64}, Float64}(30,
                                                                            (0.0, 0.0),
                                                                            1.0,
                                                                            true)
                # Refine twice
                Trixi.refine!(mesh.tree)
                Trixi.refine!(mesh.tree)

                # allow_coarsening = true
                Trixi.partition!(mesh)
                # Use parent for OffsetArray
                @test parent(mesh.n_cells_by_rank) == [11, 10]
                @test mesh.tree.mpi_ranks[1:21] ==
                      [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
                @test parent(mesh.first_cell_by_rank) == [1, 12]

                # allow_coarsening = false
                Trixi.partition!(mesh; allow_coarsening = false)
                @test parent(mesh.n_cells_by_rank) == [11, 10]
                @test mesh.tree.mpi_ranks[1:21] ==
                      [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
                @test parent(mesh.first_cell_by_rank) == [1, 12]
            end
            Trixi.mpi_nranks() = Trixi.MPI_SIZE[] # restore the original behavior
        end

        @testset "mpi_nranks() = 3" begin
            Trixi.mpi_nranks() = 3
            let
                @test Trixi.mpi_nranks() == 3

                mesh = TreeMesh{2, Trixi.ParallelTree{2, Float64}, Float64}(100,
                                                                            (0.0, 0.0),
                                                                            1.0,
                                                                            true)
                # Refine twice
                Trixi.refine!(mesh.tree)
                Trixi.refine!(mesh.tree)

                # allow_coarsening = true
                Trixi.partition!(mesh)
                # Use parent for OffsetArray
                @test parent(mesh.n_cells_by_rank) == [11, 5, 5]
                @test mesh.tree.mpi_ranks[1:21] ==
                      [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
                @test parent(mesh.first_cell_by_rank) == [1, 12, 17]

                # allow_coarsening = false
                Trixi.partition!(mesh; allow_coarsening = false)
                @test parent(mesh.n_cells_by_rank) == [9, 6, 6]
                @test mesh.tree.mpi_ranks[1:21] ==
                      [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]
                @test parent(mesh.first_cell_by_rank) == [1, 10, 16]
            end
            Trixi.mpi_nranks() = Trixi.MPI_SIZE[] # restore the original behavior
        end

        @testset "mpi_nranks() = 9" begin
            Trixi.mpi_nranks() = 9
            let
                @test Trixi.mpi_nranks() == 9

                mesh = TreeMesh{2, Trixi.ParallelTree{2, Float64}, Float64}(1000,
                                                                            (0.0, 0.0),
                                                                            1.0,
                                                                            true)
                # Refine twice
                Trixi.refine!(mesh.tree)
                Trixi.refine!(mesh.tree)
                Trixi.refine!(mesh.tree)
                Trixi.refine!(mesh.tree)

                # allow_coarsening = true
                Trixi.partition!(mesh)
                # Use parent for OffsetArray
                @test parent(mesh.n_cells_by_rank) ==
                      [44, 37, 38, 37, 37, 37, 38, 37, 36]
                @test parent(mesh.first_cell_by_rank) ==
                      [1, 45, 82, 120, 157, 194, 231, 269, 306]
            end
            Trixi.mpi_nranks() = Trixi.MPI_SIZE[] # restore the original behavior
        end

        @testset "mpi_nranks() = 3 non-uniform" begin
            Trixi.mpi_nranks() = 3
            let
                @test Trixi.mpi_nranks() == 3

                mesh = TreeMesh{2, Trixi.ParallelTree{2, Float64}, Float64}(100,
                                                                            (0.0, 0.0),
                                                                            1.0,
                                                                            true)
                # Refine whole tree
                Trixi.refine!(mesh.tree)
                # Refine left leaf
                Trixi.refine!(mesh.tree, [2])

                # allow_coarsening = true
                Trixi.partition!(mesh)
                # Use parent for OffsetArray
                @test parent(mesh.n_cells_by_rank) == [6, 1, 2]
                @test mesh.tree.mpi_ranks[1:9] == [0, 0, 0, 0, 0, 0, 1, 2, 2]
                @test parent(mesh.first_cell_by_rank) == [1, 7, 8]

                # allow_coarsening = false
                Trixi.partition!(mesh; allow_coarsening = false)
                @test parent(mesh.n_cells_by_rank) == [5, 2, 2]
                @test mesh.tree.mpi_ranks[1:9] == [0, 0, 0, 0, 0, 1, 1, 2, 2]
                @test parent(mesh.first_cell_by_rank) == [1, 6, 8]
            end
            Trixi.mpi_nranks() = Trixi.MPI_SIZE[] # restore the original behavior
        end

        @testset "not enough ranks" begin
            Trixi.mpi_nranks() = 3
            let
                @test Trixi.mpi_nranks() == 3

                mesh = TreeMesh{2, Trixi.ParallelTree{2, Float64}, Float64}(100,
                                                                            (0.0, 0.0),
                                                                            1.0,
                                                                            true)

                # Only one leaf
                @test_throws AssertionError("Too many ranks to properly partition the mesh!") Trixi.partition!(mesh)

                # Refine to 4 leaves
                Trixi.refine!(mesh.tree)

                # All four leaves will need to be on one rank to allow coarsening
                @test_throws AssertionError("Too many ranks to properly partition the mesh!") Trixi.partition!(mesh)
                @test_nowarn Trixi.partition!(mesh; allow_coarsening = false)
            end
            Trixi.mpi_nranks() = Trixi.MPI_SIZE[] # restore the original behavior
        end
    end
end

@testitem "Unit: curved mesh" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @testset "calc_jacobian_matrix" begin
        @testset "identity map" begin
            basis = LobattoLegendreBasis(5)
            nodes = Trixi.get_nodes(basis)
            jacobian_matrix = Array{Float64, 5}(undef, 2, 2, 6, 6, 1)

            node_coordinates = Array{Float64, 4}(undef, 2, 6, 6, 1)
            node_coordinates[1, :, :, 1] .= [nodes[i] for i in 1:6, j in 1:6]
            node_coordinates[2, :, :, 1] .= [nodes[j] for i in 1:6, j in 1:6]
            expected = zeros(2, 2, 6, 6, 1)
            expected[1, 1, :, :, 1] .= 1
            expected[2, 2, :, :, 1] .= 1
            @test Trixi.calc_jacobian_matrix!(jacobian_matrix, 1, node_coordinates,
                                              basis) ≈ expected
        end

        @testset "maximum exact polydeg" begin
            basis = LobattoLegendreBasis(3)
            nodes = Trixi.get_nodes(basis)
            jacobian_matrix = Array{Float64, 5}(undef, 2, 2, 4, 4, 1)

            # f(x, y) = [x^3, xy^2]
            node_coordinates = Array{Float64, 4}(undef, 2, 4, 4, 1)
            node_coordinates[1, :, :, 1] .= [nodes[i]^3 for i in 1:4, j in 1:4]
            node_coordinates[2, :, :, 1] .= [nodes[i] * nodes[j]^2
                                             for i in 1:4, j in 1:4]

            # Df(x, y) = [3x^2 0;
            #              y^2 2xy]
            expected = zeros(2, 2, 4, 4, 1)
            expected[1, 1, :, :, 1] .= [3 * nodes[i]^2 for i in 1:4, j in 1:4]
            expected[2, 1, :, :, 1] .= [nodes[j]^2 for i in 1:4, j in 1:4]
            expected[2, 2, :, :, 1] .= [2 * nodes[i] * nodes[j] for i in 1:4, j in 1:4]
            @test Trixi.calc_jacobian_matrix!(jacobian_matrix, 1, node_coordinates,
                                              basis) ≈ expected
        end
    end
end

@testitem "Unit: interpolation" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @testset "nodes and weights" begin
        @test Trixi.gauss_nodes_weights(1) == ([0.0], [2.0])

        @test Trixi.gauss_nodes_weights(2)[1] ≈ [-1 / sqrt(3), 1 / sqrt(3)]
        @test Trixi.gauss_nodes_weights(2)[2] == [1.0, 1.0]

        @test Trixi.gauss_nodes_weights(3)[1] ≈ [-sqrt(3 / 5), 0.0, sqrt(3 / 5)]
        @test Trixi.gauss_nodes_weights(3)[2] ≈ [5 / 9, 8 / 9, 5 / 9]
    end

    @testset "boundary interpolation" begin
        for p in 1:7
            basis = LobattoLegendreBasis(p)
            nodes = basis.nodes
            weights = basis.weights

            L_minus1 = Trixi.calc_L(-1.0, nodes, weights)
            Lhat_minus1 = Trixi.calc_Lhat(L_minus1, weights)
            @test basis.inverse_weights[1] == Lhat_minus1[1]

            L_plus1 = Trixi.calc_L(1.0, nodes, weights)
            Lhat_plus1 = Trixi.calc_Lhat(L_plus1, weights)
            @test basis.inverse_weights[p + 1] == Lhat_plus1[p + 1]
        end
    end

    @testset "multiply_dimensionwise" begin
        nodes_in = [0.0, 0.5, 1.0]
        nodes_out = [0.0, 1 / 3, 2 / 3, 1.0]
        matrix = Trixi.polynomial_interpolation_matrix(nodes_in, nodes_out)
        data_in = [3.0 4.5 6.0]
        @test isapprox(Trixi.multiply_dimensionwise(matrix, data_in), [3.0 4.0 5.0 6.0])

        n_vars = 3
        size_in = 2
        size_out = 3
        matrix = randn(size_out, size_in)
        # 1D
        data_in = randn(n_vars, size_in)
        data_out = Trixi.multiply_dimensionwise_naive(matrix, data_in)
        @test isapprox(data_out, Trixi.multiply_dimensionwise(matrix, data_in))
        # 2D
        data_in = randn(n_vars, size_in, size_in)
        data_out = Trixi.multiply_dimensionwise_naive(matrix, data_in)
        @test isapprox(data_out, Trixi.multiply_dimensionwise(matrix, data_in))
        # 3D
        data_in = randn(n_vars, size_in, size_in, size_in)
        data_out = Trixi.multiply_dimensionwise_naive(matrix, data_in)
        @test isapprox(data_out, Trixi.multiply_dimensionwise(matrix, data_in))
    end
end

@testitem "Unit: L2 projection" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @testset "calc_reverse_upper for LGL" begin
        @test isapprox(Trixi.calc_reverse_upper(2, Val(:gauss_lobatto)),
                       [[0.25, 0.25] [0.0, 0.5]])
    end
    @testset "calc_reverse_lower for LGL" begin
        @test isapprox(Trixi.calc_reverse_lower(2, Val(:gauss_lobatto)),
                       [[0.5, 0.0] [0.25, 0.25]])
    end
end

@testitem "Unit: GaussLegendreBasis" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    basis = GaussLegendreBasis(3)
    @test nnodes(basis) == 4
    @test_nowarn show(stdout, "text/plain", basis)

    solution_analyzer = Trixi.SolutionAnalyzer(basis)
    @test nnodes(solution_analyzer) == 7
    @test_nowarn show(stdout, "text/plain", solution_analyzer)
end

@testitem "Unit: Positivity limiter for AMRCallback" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Initial condition with simple discontinuity
    @inline function initial_condition_discontinuity(x, t, equations)
        if x[1] < -0.5
            scalar = 1.0e-4
        else
            scalar = 1.0
        end

        return SVector(scalar)
    end

    # Set up variables used for 1D, 2D and 3D tests
    solver = DGSEM(polydeg = 4, surface_flux = flux_lax_friedrichs)

    adaptor = Trixi.AdaptorL2(solver.basis)
    limiter! = PositivityPreservingLimiterZhangShu(thresholds = (5.0e-6,),
                                                   variables = (first,))

    @testset "1D" begin
        equations = LinearScalarAdvectionEquation1D(1.0)

        coordinates_min = (-1.0,)
        coordinates_max = (1.0,)
        mesh = TreeMesh(coordinates_min, coordinates_max,
                        initial_refinement_level = 0,
                        periodicity = true)

        semi = SemidiscretizationHyperbolic(mesh, equations,
                                            initial_condition_discontinuity, solver,
                                            boundary_conditions = boundary_condition_periodic)

        u_ode = compute_coefficients(initial_condition_discontinuity, 0.0, semi)

        # Refinement
        elements_to_refine = [1]
        Trixi.refine!(mesh.tree, elements_to_refine)

        Trixi.refine!(u_ode, adaptor, mesh, equations, solver, semi.cache,
                      elements_to_refine, limiter!)

        @test all(u_ode .>= 0.0)

        # Coarsening
        u_ode = compute_coefficients(initial_condition_discontinuity, 0.0, semi)

        parents_to_coarsen = [1]
        Trixi.coarsen!(mesh.tree, parents_to_coarsen)

        elements_to_coarsen = collect(1:2)
        Trixi.coarsen!(u_ode, adaptor, mesh, equations, solver, semi.cache,
                       elements_to_coarsen, limiter!)

        @test all(u_ode .>= 0.0)
    end

    @testset "2D" begin
        equations = LinearScalarAdvectionEquation2D((0.2, -0.7))

        coordinates_min = (-1.0, -1.0)
        coordinates_max = (1.0, 1.0)
        mesh = TreeMesh(coordinates_min, coordinates_max,
                        initial_refinement_level = 0,
                        periodicity = true)

        semi = SemidiscretizationHyperbolic(mesh, equations,
                                            initial_condition_discontinuity, solver,
                                            boundary_conditions = boundary_condition_periodic)

        u_ode = compute_coefficients(initial_condition_discontinuity, 0.0, semi)

        # Refinement
        elements_to_refine = [1]
        Trixi.refine!(mesh.tree, elements_to_refine)

        Trixi.refine!(u_ode, adaptor, mesh, equations, solver, semi.cache,
                      elements_to_refine, limiter!)

        @test all(u_ode .>= 0.0)

        # Coarsening
        u_ode = compute_coefficients(initial_condition_discontinuity, 0.0, semi)

        parents_to_coarsen = [1]
        Trixi.coarsen!(mesh.tree, parents_to_coarsen)

        elements_to_coarsen = collect(1:4)
        Trixi.coarsen!(u_ode, adaptor, mesh, equations, solver, semi.cache,
                       elements_to_coarsen, limiter!)

        @test all(u_ode .>= 0.0)
    end

    @testset "3D" begin
        equations = LinearScalarAdvectionEquation3D((0.2, -0.7, 0.5))

        coordinates_min = (-1.0, -1.0, -1.0)
        coordinates_max = (1.0, 1.0, 1.0)
        mesh = TreeMesh(coordinates_min, coordinates_max,
                        initial_refinement_level = 0,
                        periodicity = true)

        semi = SemidiscretizationHyperbolic(mesh, equations,
                                            initial_condition_discontinuity, solver,
                                            boundary_conditions = boundary_condition_periodic)

        u_ode = compute_coefficients(initial_condition_discontinuity, 0.0, semi)

        # Refinement
        elements_to_refine = [1]
        Trixi.refine!(mesh.tree, elements_to_refine)

        Trixi.refine!(u_ode, adaptor, mesh, equations, solver, semi.cache,
                      elements_to_refine, limiter!)

        @test all(u_ode .>= 0.0)

        # Coarsening
        u_ode = compute_coefficients(initial_condition_discontinuity, 0.0, semi)

        parents_to_coarsen = [1]
        Trixi.coarsen!(mesh.tree, parents_to_coarsen)

        elements_to_coarsen = collect(1:8)
        Trixi.coarsen!(u_ode, adaptor, mesh, equations, solver, semi.cache,
                       elements_to_coarsen, limiter!)

        @test all(u_ode .>= 0.0)
    end
end

@testitem "Unit: AMR with non-isbits element type" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Refining and coarsening must not read the newly allocated (uninitialized) memory
    # of the resized solution. For non-`isbits` element types such as `BigFloat`, this
    # memory is `#undef`. On Julia v1.10, AMR is not supported for such element types,
    # see https://github.com/trixi-framework/Trixi.jl/pull/3306.
    using OrdinaryDiffEqLowStorageRK: CarpenterKennedy2N54, solve
    function run_amr(RealT)
        equations = LinearScalarAdvectionEquation1D(1.0)
        solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs, RealT = RealT)
        mesh = TreeMesh((-5.0,), (5.0,), initial_refinement_level = 3,
                        periodicity = true)
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_gauss,
                                            solver;
                                            boundary_conditions = boundary_condition_periodic)
        ode = semidiscretize(semi, (0.0, 0.5))
        amr_controller = ControllerThreeLevel(semi,
                                              IndicatorNodalFunction((u, x, t) -> u[1],
                                                                     semi),
                                              base_level = 3,
                                              med_level = 4, med_threshold = 0.1,
                                              max_level = 5, max_threshold = 0.6)
        amr_callback = AMRCallback(semi, amr_controller, interval = 2,
                                   adapt_initial_condition = true,
                                   adapt_initial_condition_only_refine = true)
        sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
                    dt = 0.05, adaptive = false, callback = CallbackSet(amr_callback),
                    save_everystep = false)
        return sol, semi
    end
    if VERSION >= v"1.11"
        sol_float, semi_float = run_amr(Float64)
        sol_big, semi_big = run_amr(BigFloat)
        @test eltype(sol_big.u[end]) == BigFloat
        # AMR has refined the mesh
        @test Trixi.nelements(semi_big.solver, semi_big.cache) > 2^3
        @test Trixi.nelements(semi_big.solver, semi_big.cache) ==
              Trixi.nelements(semi_float.solver, semi_float.cache)
        @test Float64.(sol_big.u[end]) ≈ sol_float.u[end]
    end
end

@testitem "Unit: containers" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Set up mock container
    mutable struct MyContainer <: Trixi.AbstractContainer
        data::Vector{Int}
        capacity::Int
        length::Int
        dummy::Int
    end
    function MyContainer(data, capacity)
        c = MyContainer(Vector{Int}(undef, capacity + 1), capacity, length(data),
                        capacity + 1)
        c.data[eachindex(data)] .= data
        return c
    end
    MyContainer(data::AbstractArray) = MyContainer(data, length(data))
    Trixi.invalidate!(c::MyContainer, first, last) = (c.data[first:last] .= 0; c)
    function Trixi.raw_copy!(target::MyContainer, source::MyContainer, first, last,
                             destination)
        Trixi.copy_data!(target.data, source.data, first, last, destination)
        return target
    end
    Trixi.move_connectivity!(c::MyContainer, first, last, destination) = c
    Trixi.delete_connectivity!(c::MyContainer, first, last) = c
    function Trixi.reset_data_structures!(c::MyContainer)
        c.data = Vector{Int}(undef, c.capacity + 1)
        return c
    end
    function Base.:(==)(c1::MyContainer, c2::MyContainer)
        return (c1.capacity == c2.capacity &&
                c1.length == c2.length &&
                c1.dummy == c2.dummy &&
                c1.data[1:(c1.length)] == c2.data[1:(c2.length)])
    end

    @testset "size" begin
        c = MyContainer([1, 2, 3])
        @test size(c) == (3,)
    end

    @testset "resize!" begin
        c = MyContainer([1, 2, 3])
        @test length(resize!(c, 2)) == 2
    end

    @testset "copy!" begin
        c1 = MyContainer([1, 2, 3])
        c2 = MyContainer([4, 5])
        @test Trixi.copy!(c1, c2, 2, 1, 2) == MyContainer([1, 2, 3]) # no-op

        c1 = MyContainer([1, 2, 3])
        c2 = MyContainer([4, 5])
        @test Trixi.copy!(c1, c2, 1, 2, 2) == MyContainer([1, 4, 5])

        c1 = MyContainer([1, 2, 3])
        @test Trixi.copy!(c1, c2, 1, 2) == MyContainer([1, 4, 3])

        c1 = MyContainer([1, 2, 3])
        @test Trixi.copy!(c1, 2, 3, 1) == MyContainer([2, 3, 3])

        c1 = MyContainer([1, 2, 3])
        @test Trixi.copy!(c1, 1, 3) == MyContainer([1, 2, 1])
    end

    @testset "move!" begin
        c = MyContainer([1, 2, 3])
        @test Trixi.move!(c, 1, 1) == MyContainer([1, 2, 3]) # no-op

        c = MyContainer([1, 2, 3])
        @test Trixi.move!(c, 1, 2) == MyContainer([0, 1, 3])
    end

    @testset "remove_shift!" begin
        c = MyContainer([1, 2, 3, 4])
        @test Trixi.remove_shift!(c, 2, 1) == MyContainer([1, 2, 3, 4]) # no-op

        c = MyContainer([1, 2, 3, 4])
        @test Trixi.remove_shift!(c, 2, 2) == MyContainer([1, 3, 4], 4)

        c = MyContainer([1, 2, 3, 4])
        @test Trixi.remove_shift!(c, 2) == MyContainer([1, 3, 4], 4)
    end
end

@testitem "Unit: example elixirs" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @test basename(examples_dir()) == "examples"
    @test !isempty(get_examples())
    @test endswith(default_example(), "elixir_advection_basic.jl")
end

@testitem "Unit: HLL flux with vanishing wave speed estimates (#502)" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    equations = CompressibleEulerEquations1D(1.4)
    u = SVector(1.0, 0.0, 0.0)
    @test !any(isnan, flux_hll(u, u, 1, equations))
end

@testitem "Unit: DG L2 mortar container debug output" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    c2d = Trixi.TreeL2MortarContainer2D{Float64}(1, 1, 1)
    @test isnothing(display(c2d))
    c3d = Trixi.TreeL2MortarContainer3D{Float64}(1, 1, 1)
    @test isnothing(display(c3d))
end

@testitem "Unit: TreeMesh nonconservative mortar fluxes" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # On the same Cartesian, nonconforming mesh, the DGSEM discretizations on
    # `TreeMesh` and `P4estMesh` coincide. We compare their right-hand sides for
    # element-wise discontinuous data such that the nonconservative surface terms
    # at the mortars do not vanish. Since the domain is periodic and only the
    # element at the origin is refined, there are mortars with the large element
    # on the left and on the right side in each coordinate direction.
    function max_rhs_difference(mesh_tree, mesh_p4est, equations, solver, func)
        results = map((mesh_tree, mesh_p4est)) do mesh
            semi = SemidiscretizationHyperbolic(mesh, equations,
                                                initial_condition_constant, solver;
                                                boundary_conditions = boundary_condition_periodic)
            u_ode = compute_coefficients(0.0, semi)
            u = Trixi.wrap_array(u_ode, semi)
            (; node_coordinates) = semi.cache.elements
            ndims_ = ndims(mesh)
            node_indices = CartesianIndices(ntuple(_ -> Trixi.nnodes(solver), ndims_))
            for element in Trixi.eachelement(solver, semi.cache)
                # The element center is used to make the data discontinuous
                x_center = SVector(ntuple(d -> sum(node_coordinates[d, Tuple(I)...,
                                                                    element]
                                                   for I in node_indices) /
                                               length(node_indices), ndims_))
                for I in node_indices
                    x = SVector(ntuple(d -> node_coordinates[d, Tuple(I)..., element],
                                       ndims_))
                    u[:, Tuple(I)..., element] .= func(x, x_center, equations)
                end
            end
            du_ode = similar(u_ode)
            Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, 0.0)
            return copy(Trixi.wrap_array_native(du_ode, semi)), copy(node_coordinates)
        end
        (du_tree, x_tree), (du_p4est, x_p4est) = results
        @test size(du_tree) == size(du_p4est)
        @test all(isfinite, du_tree)
        @test all(isfinite, du_p4est)

        # The element ordering differs, so we match elements by their node coordinates
        max_difference = zero(eltype(du_tree))
        for element_tree in axes(du_tree, ndims(du_tree))
            x_element = selectdim(x_tree, ndims(x_tree), element_tree)
            element_p4est = findfirst(axes(du_p4est, ndims(du_p4est))) do element
                return isapprox(selectdim(x_p4est, ndims(x_p4est), element), x_element)
            end
            @test !isnothing(element_p4est)
            max_difference = max(max_difference,
                                 maximum(abs,
                                         selectdim(du_tree, ndims(du_tree),
                                                   element_tree) -
                                         selectdim(du_p4est, ndims(du_p4est),
                                                   element_p4est)))
        end
        return max_difference, maximum(abs, du_tree)
    end

    @testset "IdealGlmMhdEquations2D" begin
        equations = IdealGlmMhdEquations2D(1.4, initial_c_h = 1.0)
        solver = DGSEM(polydeg = 3,
                       surface_flux = (flux_lax_friedrichs, flux_nonconservative_powell),
                       volume_integral = VolumeIntegralFluxDifferencing((flux_central,
                                                                         flux_nonconservative_powell)))

        function func(x, x_center, equations::IdealGlmMhdEquations2D)
            h = 0.3 * sin(3 * x_center[1] + 5 * x_center[2])
            prim = SVector(1 + 0.2 * sin(x[1] + 2 * x[2]) + h, 0.1 + h, -0.2, 0.1,
                           1 + h^2, 0.3 + h, 0.2 * x[1], -0.1 + h, 0.0)
            return prim2cons(prim, equations)
        end

        # Refine the element at the origin
        mesh_tree = TreeMesh((0.0, 0.0), (2.0, 2.0), initial_refinement_level = 1,
                             refinement_patches = ((type = "box",
                                                    coordinates_min = (0.0, 0.0),
                                                    coordinates_max = (1.0, 1.0)),),
                             periodicity = true)
        mesh_p4est = P4estMesh((1, 1), polydeg = 1,
                               coordinates_min = (0.0, 0.0),
                               coordinates_max = (2.0, 2.0),
                               initial_refinement_level = 1, periodicity = true)
        refine_fn_c = @cfunction((p4est, which_tree, quadrant)->begin
                                     quadrant_obj = unsafe_load(quadrant)
                                     return Cint(quadrant_obj.x == 0 &&
                                                 quadrant_obj.y == 0 &&
                                                 quadrant_obj.level < 2)
                                 end,
                                 Cint,
                                 (Ptr{Trixi.p4est_t}, Ptr{Trixi.p4est_topidx_t},
                                  Ptr{Trixi.p4est_quadrant_t}))
        Trixi.refine_p4est!(mesh_p4est.p4est, false, refine_fn_c, C_NULL)
        max_difference, max_du = max_rhs_difference(mesh_tree, mesh_p4est, equations,
                                                    solver, func)
        @test max_du > 1
        @test max_difference < 1.0e-12 * max_du
    end

    @testset "IdealGlmMhdEquations3D" begin
        equations = IdealGlmMhdEquations3D(1.4, initial_c_h = 1.0)
        solver = DGSEM(polydeg = 3,
                       surface_flux = (flux_lax_friedrichs, flux_nonconservative_powell),
                       volume_integral = VolumeIntegralFluxDifferencing((flux_central,
                                                                         flux_nonconservative_powell)))

        function func(x, x_center, equations::IdealGlmMhdEquations3D)
            h = 0.3 * sin(3 * x_center[1] + 5 * x_center[2] - 2 * x_center[3])
            prim = SVector(1 + 0.2 * sin(x[1] + 2 * x[2] - x[3]) + h, 0.1 + h, -0.2,
                           0.1 - h, 1 + h^2, 0.3 + h, 0.2 * x[1], -0.1 + h,
                           0.0)
            return prim2cons(prim, equations)
        end

        # Refine the element at the origin
        mesh_tree = TreeMesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0),
                             initial_refinement_level = 1,
                             refinement_patches = ((type = "box",
                                                    coordinates_min = (0.0, 0.0, 0.0),
                                                    coordinates_max = (1.0, 1.0, 1.0)),),
                             periodicity = true)
        mesh_p4est = P4estMesh((1, 1, 1), polydeg = 1,
                               coordinates_min = (0.0, 0.0, 0.0),
                               coordinates_max = (2.0, 2.0, 2.0),
                               initial_refinement_level = 1, periodicity = true)
        refine_fn_c = @cfunction((p8est, which_tree, quadrant)->begin
                                     quadrant_obj = unsafe_load(quadrant)
                                     return Cint(quadrant_obj.x == 0 &&
                                                 quadrant_obj.y == 0 &&
                                                 quadrant_obj.z == 0 &&
                                                 quadrant_obj.level < 2)
                                 end,
                                 Cint,
                                 (Ptr{Trixi.p8est_t}, Ptr{Trixi.p4est_topidx_t},
                                  Ptr{Trixi.p8est_quadrant_t}))
        Trixi.refine_p4est!(mesh_p4est.p4est, false, refine_fn_c, C_NULL)
        max_difference, max_du = max_rhs_difference(mesh_tree, mesh_p4est, equations,
                                                    solver, func)
        @test max_du > 1
        @test max_difference < 1.0e-12 * max_du
    end
end

@testitem "Unit: TreeContainer1D nnodes(container)" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    capacity = 42
    n_variables = 9

    interface_container = Trixi.TreeInterfaceContainer1D{Float64}(capacity, n_variables)
    @test nnodes(interface_container) == 1

    boundary_container = Trixi.TreeBoundaryContainer1D{Float64, Float64}(capacity,
                                                                         n_variables)
    @test nnodes(boundary_container) == 1
end

@testitem "Unit: Printing indicators/controllers" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Note: Constructing indicators/controllers using the parameters below doesn't make sense. It's
    # just useful to run basic tests of `show` methods.

    c = ControllerThreeLevelCombined(1, 2, 3, 10.0, 11.0, 12.0, "primary", "secondary",
                                     "cache")
    @test_nowarn show(stdout, c)

    indicator_hg = IndicatorHennemannGassner(1.0, 0.0, true, "variable", "cache")
    @test_nowarn show(stdout, indicator_hg)

    limiter_idp = SubcellLimiterIDP(true, [1], true, [1], ["variable"], 0.1,
                                    true, [(entropy_guermond_etal, min)], "cache",
                                    1, (1.0, 1.0), 1.0)
    @test_nowarn show(stdout, limiter_idp)

    indicator_loehner = IndicatorLöhner(1.0, "variable", (; cache = nothing))
    @test_nowarn show(stdout, indicator_loehner)

    indicator_max = IndicatorMax("variable", (; cache = nothing))
    @test_nowarn show(stdout, indicator_max)

    indicator_entropy_correction = IndicatorEntropyCorrection(CompressibleEulerEquations1D(1.4),
                                                              LobattoLegendreBasis(3))
    @test_nowarn show(stdout, indicator_entropy_correction)

    # test Base.show for PositivityPreservingLimiterLiuZhang
    equations = LinearScalarAdvectionEquation1D(1.0)
    solver = DGSEM(polydeg = 3)
    mesh = TreeMesh(-1.0, 1.0, initial_refinement_level = 1, periodicity = true)
    semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_constant,
                                        solver;
                                        boundary_conditions = boundary_condition_periodic)
    local_limiter! = PositivityPreservingLimiterZhangShu(thresholds = (1e-3,),
                                                         variables = (first,))
    global_limiter! = PositivityPreservingLimiterLiuZhang(local_limiter!,
                                                          semi;
                                                          record_davis_yin_iterations = true)
    @test_nowarn show(stdout, global_limiter!)
    @test_nowarn show(stdout, "text/plain", global_limiter!)
    @test_nowarn show(IOContext(IOBuffer(), :compact => true), MIME"text/plain"(),
                      global_limiter!)
    @test_nowarn show(IOContext(IOBuffer(), :compact => false), MIME"text/plain"(),
                      global_limiter!)
end

@testitem "Unit: LBM 2D constructor" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Neither Mach number nor velocity set
    @test_throws ErrorException LatticeBoltzmannEquations2D(Ma = nothing, Re = 1000)
    # Both Mach number and velocity set
    @test_throws ErrorException LatticeBoltzmannEquations2D(Ma = 0.1, Re = 1000,
                                                            u0 = 1.0)
    # Neither Reynolds number nor viscosity set
    @test_throws ErrorException LatticeBoltzmannEquations2D(Ma = 0.1, Re = nothing)
    # Both Reynolds number and viscosity set
    @test_throws ErrorException LatticeBoltzmannEquations2D(Ma = 0.1, Re = 1000,
                                                            nu = 1.0)

    # No non-dimensional values set
    @test LatticeBoltzmannEquations2D(Ma = nothing, Re = nothing, u0 = 1.0,
                                      nu = 1.0) isa
          LatticeBoltzmannEquations2D
end

@testitem "Unit: LBM 3D constructor" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Neither Mach number nor velocity set
    @test_throws ErrorException LatticeBoltzmannEquations3D(Ma = nothing, Re = 1000)
    # Both Mach number and velocity set
    @test_throws ErrorException LatticeBoltzmannEquations3D(Ma = 0.1, Re = 1000,
                                                            u0 = 1.0)
    # Neither Reynolds number nor viscosity set
    @test_throws ErrorException LatticeBoltzmannEquations3D(Ma = 0.1, Re = nothing)
    # Both Reynolds number and viscosity set
    @test_throws ErrorException LatticeBoltzmannEquations3D(Ma = 0.1, Re = 1000,
                                                            nu = 1.0)

    # No non-dimensional values set
    @test LatticeBoltzmannEquations3D(Ma = nothing, Re = nothing, u0 = 1.0,
                                      nu = 1.0) isa
          LatticeBoltzmannEquations3D
end

@testitem "Unit: Linearized Euler constructors" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Mixed argument types are promoted
    equations = @inferred LinearizedEulerEquations1D(1, 2.0f0, 3.0)
    @test equations isa LinearizedEulerEquations1D{Float64}
    @test (equations.v_mean_global, equations.c_mean_global,
           equations.rho_mean_global) == (1.0, 2.0, 3.0)
    @test @inferred(LinearizedEulerEquations1D(1, 2, 3.0f0)) isa
          LinearizedEulerEquations1D{Float32}
    @test @inferred(LinearizedEulerEquations1D{Float32}(1, 2.0, 3)) isa
          LinearizedEulerEquations1D{Float32}
    equations = @inferred LinearizedEulerEquations2D((1, 2.0f0), 3, 4.0)
    @test equations isa LinearizedEulerEquations2D{Float64}
    @test equations.v_mean_global == SVector(1.0, 2.0)
    @test @inferred(LinearizedEulerEquations2D(SVector(1.0f0, 2.0f0), 3, 4)) isa
          LinearizedEulerEquations2D{Float32}
    @test @inferred(LinearizedEulerEquations2D{Float32}((1, 2.0), 3, 4)) isa
          LinearizedEulerEquations2D{Float32}
    equations = @inferred LinearizedEulerEquations3D(v_mean_global = (1, 2, 3.0f0),
                                                     c_mean_global = 4,
                                                     rho_mean_global = 5)
    @test equations isa LinearizedEulerEquations3D{Float32}
    @test equations.v_mean_global == SVector(1.0f0, 2.0f0, 3.0f0)
    @test @inferred(LinearizedEulerEquations3D(SVector(1, 2, 3), 4.0, 5)) isa
          LinearizedEulerEquations3D{Float64}
    @test @inferred(LinearizedEulerEquations3D{Float64}((1, 2, 3.0f0), 4, 5)) isa
          LinearizedEulerEquations3D{Float64}

    # Invalid mean values are rejected by all constructors
    msg_c = "c_mean_global must be positive"
    msg_rho = "rho_mean_global must be positive"
    @test_throws msg_c LinearizedEulerEquations1D(0.0, -1.0, 1.0)
    @test_throws msg_rho LinearizedEulerEquations1D(0.0, 1.0, -1.0)
    @test_throws msg_rho LinearizedEulerEquations1D(0, 1.0, -1.0f0)
    @test_throws msg_c LinearizedEulerEquations1D{Float64}(0.0, -1.0, 1.0)
    @test_throws msg_c LinearizedEulerEquations1D(0.0, 0.0, 1.0)
    @test_throws msg_rho LinearizedEulerEquations1D(0.0, 1.0, 0.0)
    @test_throws msg_rho LinearizedEulerEquations1D(0.0, 1.0, NaN)
    @test_throws msg_c LinearizedEulerEquations2D(SVector(0.0, 0.0), -1.0, 1.0)
    @test_throws msg_rho LinearizedEulerEquations2D((0.0, 0.0), 1.0, -1)
    @test_throws msg_c LinearizedEulerEquations2D((0.0, 0.0), 0, 1)
    @test_throws msg_c LinearizedEulerEquations3D(SVector(0.0, 0.0, 0.0), -1.0, 1.0)
    @test_throws msg_rho LinearizedEulerEquations3D((0, 0, 0), 1, 0)
    @test_throws msg_rho LinearizedEulerEquations3D(v_mean_global = (0.0, 0.0, 0.0),
                                                    c_mean_global = 1.0,
                                                    rho_mean_global = -1.0)
end

@testitem "Unit: LBM 2D functions" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Set up LBM struct and dummy distribution
    equation = LatticeBoltzmannEquations2D(Ma = 0.1, Re = 1000)
    u = Trixi.equilibrium_distribution(1, 2, 3, equation)

    # Component-wise velocity
    @test isapprox(Trixi.velocity(u, 1, equation), 2)
    @test isapprox(Trixi.velocity(u, 2, equation), 3)
end

@testitem "Unit: LBM 3D functions" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Set up LBM struct and dummy distribution
    equation = LatticeBoltzmannEquations3D(Ma = 0.1, Re = 1000)
    u = Trixi.equilibrium_distribution(1, 2, 3, 4, equation)

    # Component-wise velocity
    @test isapprox(velocity(u, 1, equation), 2)
    @test isapprox(velocity(u, 2, equation), 3)
    @test isapprox(velocity(u, 3, equation), 4)
end

@testitem "Unit: LBMCollisionCallback" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Printing of LBM collision callback
    callback = LBMCollisionCallback()
    @test_nowarn show(stdout, callback)
    println()
    @test_nowarn show(stdout, "text/plain", callback)
    println()
end

@testitem "Unit: Acoustic perturbation 2D varnames" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    v_mean_global = (0.0, 0.0)
    c_mean_global = 1.0
    rho_mean_global = 1.0
    equations = AcousticPerturbationEquations2D(v_mean_global, c_mean_global,
                                                rho_mean_global)

    @test Trixi.varnames(cons2state, equations) ==
          ("v1_prime", "v2_prime", "p_prime_scaled")
    @test Trixi.varnames(cons2mean, equations) ==
          ("v1_mean", "v2_mean", "c_mean", "rho_mean")
end

@testitem "Unit: Euler conversion between conservative/entropy variables" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    rho, v1, v2, v3, p = 1.0, 0.1, 0.2, 0.3, 2.0

    let equations = CompressibleEulerEquations1D(1.4)
        cons_vars = prim2cons(SVector(rho, v1, p), equations)
        entropy_vars = cons2entropy(cons_vars, equations)
        @test cons_vars ≈ entropy2cons(entropy_vars, equations)

        # test tuple args
        cons_vars = prim2cons((rho, v1, p), equations)
        entropy_vars = cons2entropy(cons_vars, equations)
        @test cons_vars ≈ entropy2cons(entropy_vars, equations)
    end

    # Test PassiveTracerEquations
    let flow_equations = CompressibleEulerEquations1D(1.4)
        equations = PassiveTracerEquations(flow_equations, n_tracers = 2)
        xi1, xi2 = 0.4, 0.5
        cons_ref = SVector(rho, rho * v1, p / 0.4 + 0.5 * (rho * v1 * v1), rho * xi1,
                           rho * xi2)
        cons_test = prim2cons(SVector(rho, v1, p, xi1, xi2), equations)
        @test cons_test ≈ cons_ref
        prim_test = cons2prim(cons_test, equations)
        @test prim_test ≈ SVector(rho, v1, p, xi1, xi2)
        flow_entropy = cons2entropy(cons_ref, flow_equations)

        entropy_ref = SVector(flow_entropy[1] - (xi1^2 + xi2^2),
                              (flow_entropy[i] for i in 2:nvariables(flow_equations))...,
                              2 * xi1, 2 * xi2)
        entropy_test = cons2entropy(cons_test, equations)
        @test entropy_test ≈ entropy_ref

        # Also test density, pressure, density_pressure and entropy here because there is currently
        # no specific space for testing them (e.g., in the other equations)
        @test density(cons_test, equations) ≈ rho
        @test pressure(cons_test, equations) ≈ p
        @test density_pressure(cons_test, equations) ≈ rho * p
        @test entropy(cons_test, equations) ≈
              entropy(cons_ref, flow_equations) + rho * (xi1^2 + xi2^2)

        tracers_ = Trixi.tracers(cons_test, equations)
        @test tracers_ ≈ SVector(xi1, xi2)
        rho_tracers_ = Trixi.rho_tracers(cons_test, equations)
        @test rho_tracers_ ≈ SVector(rho * xi1, rho * xi2)
    end

    let equations = CompressibleEulerEquations2D(1.4)
        cons_vars = prim2cons(SVector(rho, v1, v2, p), equations)
        entropy_vars = cons2entropy(cons_vars, equations)
        @test cons_vars ≈ entropy2cons(entropy_vars, equations)

        # test tuple args
        cons_vars = prim2cons((rho, v1, v2, p), equations)
        entropy_vars = cons2entropy(cons_vars, equations)
        @test cons_vars ≈ entropy2cons(entropy_vars, equations)
    end

    let equations = CompressibleEulerEquations3D(1.4)
        cons_vars = prim2cons(SVector(rho, v1, v2, v3, p), equations)
        entropy_vars = cons2entropy(cons_vars, equations)
        @test cons_vars ≈ entropy2cons(entropy_vars, equations)

        # test tuple args
        cons_vars = prim2cons((rho, v1, v2, v3, p), equations)
        entropy_vars = cons2entropy(cons_vars, equations)
        @test cons_vars ≈ entropy2cons(entropy_vars, equations)
    end
end

@testitem "Unit: Linear scalar advection conversion between conservative/entropy variables" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    for (equations, cons_vars) in ((LinearScalarAdvectionEquation1D(0.5),
                                    SVector(1.2)),
                                   (LinearScalarAdvectionEquation2D(0.5, -0.3),
                                    SVector(1.2)),
                                   (LinearScalarAdvectionEquation3D(0.5, -0.3, 0.7),
                                    SVector(1.2)))
        entropy_vars = cons2entropy(cons_vars, equations)
        @test entropy_vars == cons_vars
        @test entropy2cons(entropy_vars, equations) == cons_vars
    end
end

@testitem "Unit: Navier-Stokes conversion between conservative/primitive variables" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    rho, v1, v2, v3, p = 2.0, 0.1, 0.2, 0.3, 4.0
    mu, Prandtl = 0.01, 0.72

    let equations_hyperbolic = CompressibleEulerEquations1D(1.4)
        equations = CompressibleNavierStokesDiffusion1D(equations_hyperbolic;
                                                        mu, Prandtl)
        prim_vars = SVector(rho, v1, p)
        cons_vars = prim2cons(prim_vars, equations)
        @test prim_vars ≈ cons2prim(cons_vars, equations)
        @test cons_vars ≈ prim2cons(cons2prim(cons_vars, equations), equations)
    end

    let equations_hyperbolic = CompressibleEulerEquations2D(1.4)
        equations = CompressibleNavierStokesDiffusion2D(equations_hyperbolic;
                                                        mu, Prandtl)
        prim_vars = SVector(rho, v1, v2, p)
        cons_vars = prim2cons(prim_vars, equations)
        @test prim_vars ≈ cons2prim(cons_vars, equations)
        @test cons_vars ≈ prim2cons(cons2prim(cons_vars, equations), equations)
    end

    let equations_hyperbolic = CompressibleEulerEquations3D(1.4)
        equations = CompressibleNavierStokesDiffusion3D(equations_hyperbolic;
                                                        mu, Prandtl)
        prim_vars = SVector(rho, v1, v2, v3, p)
        cons_vars = prim2cons(prim_vars, equations)
        @test prim_vars ≈ cons2prim(cons_vars, equations)
        @test cons_vars ≈ prim2cons(cons2prim(cons_vars, equations), equations)
    end
end

@testitem "Unit: Navier-Stokes conversion of entropy variables with R != 1" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    # Check `entropy2velocity_temperature` and `convert_derivative_to_primitive`
    # against `cons2prim_temperature` and its derivative along a path in state space
    # computed by automatic differentiation. Using a specific gas constant R != 1
    # ensures that no factors of R are missing.
    mu, Prandtl, R = 0.01, 0.72, 2.5
    gradient_variables = GradientVariablesEntropy()

    test_cases = ((CompressibleNavierStokesDiffusion1D(CompressibleEulerEquations1D(1.4);
                                                       mu, Prandtl, R,
                                                       gradient_variables),
                   SVector(2.0, 0.1, 4.0), SVector(0.3, -0.2, 0.5)),
                  (CompressibleNavierStokesDiffusion2D(CompressibleEulerEquations2D(1.4);
                                                       mu, Prandtl, R,
                                                       gradient_variables),
                   SVector(2.0, 0.1, 0.2, 4.0), SVector(0.3, -0.2, 0.7, 0.5)),
                  (CompressibleNavierStokesDiffusion3D(CompressibleEulerEquations3D(1.4);
                                                       mu, Prandtl, R,
                                                       gradient_variables),
                   SVector(2.0, 0.1, 0.2, 0.3, 4.0),
                   SVector(0.3, -0.2, 0.7, -0.4, 0.5)))

    for (equations, prim_vars, prim_direction) in test_cases
        cons_vars(s) = prim2cons(prim_vars + s * prim_direction, equations)
        entropy_vars = cons2entropy(cons_vars(0.0), equations)

        @test Trixi.temperature(cons_vars(0.0), equations) ≈
              prim_vars[end] / (R * prim_vars[1])
        @test Trixi.entropy2velocity_temperature(entropy_vars, equations) ≈
              cons2prim_temperature(cons_vars(0.0), equations)[2:end]

        gradient_entropy_vars = ForwardDiff.derivative(s -> cons2entropy(cons_vars(s),
                                                                         equations),
                                                       0.0)
        gradient_prim_vars = ForwardDiff.derivative(s -> cons2prim_temperature(cons_vars(s),
                                                                               equations),
                                                    0.0)
        gradient_converted = Trixi.convert_derivative_to_primitive(entropy_vars,
                                                                   gradient_entropy_vars,
                                                                   equations)
        @test gradient_converted[2:end] ≈ gradient_prim_vars[2:end]
    end
end

@testitem "Unit: Navier-Stokes 1D viscous flux consistent with 2D and 3D" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    # For a flow depending only on x with zero transverse velocities, the viscous fluxes
    # in x-direction of the 2D and 3D equations reduce to the 1D viscous flux.
    # Prandtl = 3 ensures that the viscous stress (4/3 > gamma / Prandtl) determines
    # `max_visc_cond`.
    gamma, mu, R = 1.4, 0.01, 2.5
    euler_1d = CompressibleEulerEquations1D(gamma)
    euler_2d = CompressibleEulerEquations2D(gamma)
    euler_3d = CompressibleEulerEquations3D(gamma)

    # Viscous flux in x-direction for the state `prim_vars + x * prim_direction`
    function viscous_flux_x(prim_vars, prim_direction, equations)
        transformation = Trixi.gradient_variable_transformation(equations)
        w(x) = transformation(prim2cons(prim_vars + x * prim_direction, equations),
                              equations)
        u = w(0.0)
        gradient_x = ForwardDiff.derivative(w, 0.0)
        gradients = ntuple(i -> i == 1 ? gradient_x : zero(u), ndims(equations))
        return flux(u, gradients, 1, equations)
    end

    for gradient_variables in (GradientVariablesPrimitive(), GradientVariablesEntropy()),
        Prandtl in (0.72, 3.0)

        equations_1d = CompressibleNavierStokesDiffusion1D(euler_1d; mu, Prandtl, R,
                                                           gradient_variables)
        equations_2d = CompressibleNavierStokesDiffusion2D(euler_2d; mu, Prandtl, R,
                                                           gradient_variables)
        equations_3d = CompressibleNavierStokesDiffusion3D(euler_3d; mu, Prandtl, R,
                                                           gradient_variables)

        @test equations_1d.max_visc_cond == max(4 / 3, gamma / Prandtl)
        @test equations_1d.max_visc_cond == equations_2d.max_visc_cond
        @test equations_1d.max_visc_cond == equations_3d.max_visc_cond

        flux_1d = viscous_flux_x(SVector(2.0, 0.1, 4.0), SVector(0.3, -0.2, 0.5),
                                 equations_1d)
        flux_2d = viscous_flux_x(SVector(2.0, 0.1, 0.0, 4.0),
                                 SVector(0.3, -0.2, 0.0, 0.5), equations_2d)
        flux_3d = viscous_flux_x(SVector(2.0, 0.1, 0.0, 0.0, 4.0),
                                 SVector(0.3, -0.2, 0.0, 0.0, 0.5), equations_3d)
        @test flux_2d ≈ SVector(flux_1d[1], flux_1d[2], 0.0, flux_1d[3])
        @test flux_3d ≈ SVector(flux_1d[1], flux_1d[2], 0.0, 0.0, flux_1d[3])
    end

    # The constant 4/3 in `max_visc_cond` must be computed in the real type
    # of the equations.
    for RealT in (Float32, BigFloat)
        euler = CompressibleEulerEquations1D(RealT(gamma))
        equations = CompressibleNavierStokesDiffusion1D(euler; mu = RealT(mu),
                                                        Prandtl = RealT(3))
        @test equations.max_visc_cond isa RealT
        @test equations.max_visc_cond == RealT(4) / 3
    end
end

@testitem "Unit: Slip wall boundary condition for Navier-Stokes" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    using LinearAlgebra: dot, eigvals

    # The velocity at the wall in the `Gradient` stage is the interior velocity without its
    # normal component, i.e., the normal velocity vanishes. In the `Divergence`
    # stage, the tangential viscous stresses vanish and the normal viscous stress is taken
    # from the interior.
    x, t = nothing, 0.0
    normal_heat_flux = 0.3
    heat_bc = Adiabatic((x, t, equations) -> normal_heat_flux)
    boundary_condition = BoundaryConditionNavierStokesWall(Slip(), heat_bc)
    for (euler, NavierStokes, prim, normal, flux_inner) in ((CompressibleEulerEquations2D(1.4),
                                                             CompressibleNavierStokesDiffusion2D,
                                                             SVector(1.2, 1.0, 2.0, 3.0),
                                                             SVector(3.0, 4.0),
                                                             SVector(0.0, 0.5, 0.25,
                                                                     7.0)),
                                                            (CompressibleEulerEquations3D(1.4),
                                                             CompressibleNavierStokesDiffusion3D,
                                                             SVector(1.2, 1.0, 2.0, -1.0,
                                                                     3.0),
                                                             SVector(0.0, 3.0, 4.0),
                                                             SVector(0.0, 0.5, 0.25, -0.5,
                                                                     7.0))),
        gradient_variables in (GradientVariablesPrimitive(), GradientVariablesEntropy())

        n = ndims(euler)
        equations_parabolic = NavierStokes(euler; mu = 0.01, Prandtl = 0.72,
                                           gradient_variables)
        transformation = Trixi.gradient_variable_transformation(equations_parabolic)
        unit_normal = normal / norm(normal)

        w = transformation(prim2cons(prim, euler), equations_parabolic)
        w_wall = boundary_condition(w, w, normal, x, t, Trixi.Gradient(),
                                    equations_parabolic)
        v = prim[2:(n + 1)]
        v_wall = Trixi.convert_transformed_to_velocity_temperature(w_wall,
                                                                   equations_parabolic)[1:n]
        @test isapprox(dot(v_wall, unit_normal), 0, atol = 1.0e-14)
        @test v_wall ≈ v - dot(v, unit_normal) * unit_normal
        @test last(Trixi.convert_transformed_to_velocity_temperature(w_wall,
                                                                     equations_parabolic)) ≈
              last(Trixi.convert_transformed_to_velocity_temperature(w,
                                                                     equations_parabolic))
        v_mirror = v - 2 * dot(v, unit_normal) * unit_normal
        w_mirror = transformation(prim2cons(SVector(prim[1], v_mirror..., prim[end]),
                                            euler), equations_parabolic)
        @test w_wall ≈ 0.5 * (w + w_mirror)

        flux_wall = boundary_condition(flux_inner, w, normal, x, t, Trixi.Divergence(),
                                       equations_parabolic)
        traction = flux_inner[2:(n + 1)]
        @test flux_wall[1] == flux_inner[1]
        @test flux_wall[2:(n + 1)] ≈ dot(traction, unit_normal) * unit_normal
        @test flux_wall[end] ≈ normal_heat_flux * norm(normal)
    end

    # The parabolic operator with slip walls is stable: The eigenvalues of its Jacobian
    # (linearized at a uniform flow parallel to the walls) have nonpositive real parts.
    heat_bc = Adiabatic((x, t, equations) -> 0.0)
    boundary_condition = BoundaryConditionNavierStokesWall(Slip(), heat_bc)
    for (euler, NavierStokes, prim, trees_per_dimension, periodicity, polydeg) in ((CompressibleEulerEquations2D(1.4),
                                                                                    CompressibleNavierStokesDiffusion2D,
                                                                                    SVector(1.0,
                                                                                            0.3,
                                                                                            0.0,
                                                                                            1.0),
                                                                                    (2, 2),
                                                                                    (true,
                                                                                     false),
                                                                                    3),
                                                                                   (CompressibleEulerEquations3D(1.4),
                                                                                    CompressibleNavierStokesDiffusion3D,
                                                                                    SVector(1.0,
                                                                                            0.3,
                                                                                            0.0,
                                                                                            -0.2,
                                                                                            1.0),
                                                                                    (2, 2,
                                                                                     1),
                                                                                    (true,
                                                                                     false,
                                                                                     true),
                                                                                    2)),
        gradient_variables in (GradientVariablesPrimitive(), GradientVariablesEntropy())

        equations_parabolic = NavierStokes(euler; mu = 1.0, Prandtl = 0.72,
                                           gradient_variables)
        n = ndims(euler)
        mesh = P4estMesh(trees_per_dimension; polydeg, periodicity,
                         coordinates_min = ntuple(_ -> 0.0, n),
                         coordinates_max = ntuple(_ -> 1.0, n))
        initial_condition = (x, t, equations) -> prim2cons(prim, equations)
        solver = DGSEM(; polydeg, surface_flux = flux_lax_friedrichs)
        boundary_conditions = (; y_neg = boundary_condition_slip_wall,
                               y_pos = boundary_condition_slip_wall)
        boundary_conditions_parabolic = (; y_neg = boundary_condition,
                                         y_pos = boundary_condition)
        semi = SemidiscretizationHyperbolicParabolic(mesh, (euler, equations_parabolic),
                                                     initial_condition, solver;
                                                     boundary_conditions = (boundary_conditions,
                                                                            boundary_conditions_parabolic))
        eigenvalues = eigvals(jacobian_ad_forward_parabolic(semi))
        @test maximum(real, eigenvalues) < 1.0e-10 * maximum(abs, eigenvalues)
    end
end

@testitem "Unit: LaplaceDiffusionEntropyVariables apply_jacobian_entropy2cons" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    rho, v1, v2, v3, p = 1.0, 0.1, -0.2, 0.3, 2.0

    for (equations_parabolic, prim, dw) in ((LaplaceDiffusionEntropyVariables1D(0.01,
                                                                                CompressibleEulerEquations1D(1.4)),
                                             SVector(rho, v1, p),
                                             SVector(1.0, 0.1, 2.0)),
                                            (LaplaceDiffusionEntropyVariables2D(0.01,
                                                                                CompressibleEulerEquations2D(1.4)),
                                             SVector(rho, v1, v2, p),
                                             SVector(1.0, 0.1, -0.2, 2.0)),
                                            (LaplaceDiffusionEntropyVariables3D(0.01,
                                                                                CompressibleEulerEquations3D(1.4)),
                                             SVector(rho, v1, v2, v3, p),
                                             SVector(1.0, 0.1, -0.2, 0.3, 2.0)))
        equations = equations_parabolic.equations_hyperbolic
        w = cons2entropy(prim2cons(prim, equations), equations)
        jvp_specialized = Trixi.apply_jacobian_entropy2cons(dw, w, equations_parabolic)
        jvp_ad = invoke(Trixi.apply_jacobian_entropy2cons,
                        Tuple{typeof(dw), typeof(w), Trixi.AbstractEquations},
                        dw, w, equations)
        @test jvp_specialized ≈ jvp_ad
    end
end

@testitem "Unit: parabolic flux with diffusivities passed as an argument" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    using Trixi: diffusivities

    # Check that the flux is consistent with `diffusivities` and that it is linear in
    # the diffusivities, i.e., that no coefficient is hidden in the equations.
    function check_flux_diffusivities(u, gradients, equations_parabolic)
        coefficients = @inferred diffusivities(u, equations_parabolic)
        for orientation in 1:ndims(equations_parabolic)
            flux_reference = flux(u, gradients, orientation, equations_parabolic)
            @test flux_reference ≈ flux(u, gradients, orientation, coefficients,
                       equations_parabolic)
            @test 3 * flux_reference ≈ flux(u, gradients, orientation,
                       3 * coefficients, equations_parabolic)
        end
        return nothing
    end

    rho, v1, v2, v3, p = 1.0, 0.1, -0.2, 0.3, 2.0
    for ndims_ in 1:3
        gradients = ntuple(d -> SVector(ntuple(v -> sinpi(0.1 * v + 0.3 * d),
                                               ndims_ + 2)), ndims_)
        if ndims_ == 1
            equations = CompressibleEulerEquations1D(1.4)
            u = prim2cons(SVector(rho, v1, p), equations)
            navier_stokes = CompressibleNavierStokesDiffusion1D
            equations_laplace = (LaplaceDiffusion1D(0.01, equations),
                                 LaplaceDiffusionEntropyVariables1D(0.01, equations))
        elseif ndims_ == 2
            equations = CompressibleEulerEquations2D(1.4)
            u = prim2cons(SVector(rho, v1, v2, p), equations)
            navier_stokes = CompressibleNavierStokesDiffusion2D
            equations_laplace = (LaplaceDiffusion2D(0.01, equations),
                                 LaplaceDiffusionEntropyVariables2D(0.01, equations))
        else
            equations = CompressibleEulerEquations3D(1.4)
            u = prim2cons(SVector(rho, v1, v2, v3, p), equations)
            navier_stokes = CompressibleNavierStokesDiffusion3D
            equations_laplace = (LaplaceDiffusion3D(0.01, equations),
                                 LaplaceDiffusionEntropyVariables3D(0.01, equations))
        end

        for gradient_variables in (GradientVariablesPrimitive(),
                                   GradientVariablesEntropy())
            equations_parabolic = navier_stokes(equations; mu = 0.01, Prandtl = 0.72,
                                                gradient_variables)
            u_transformed = Trixi.gradient_variable_transformation(equations_parabolic)(u,
                                                                                        equations_parabolic)
            check_flux_diffusivities(u_transformed, gradients, equations_parabolic)
            @test diffusivities(u_transformed, equations_parabolic) ≈
                  SVector(0.01, 0.01 * equations_parabolic.kappa_over_mu)
        end

        for equations_parabolic in equations_laplace
            u_transformed = Trixi.gradient_variable_transformation(equations_parabolic)(u,
                                                                                        equations_parabolic)
            check_flux_diffusivities(u_transformed, gradients, equations_parabolic)
        end
    end

    let equations_parabolic = LinearDiffusionEquation1D(0.1)
        check_flux_diffusivities(SVector(1.0), (SVector(0.5),), equations_parabolic)
    end
    let equations_parabolic = LinearDiffusionEquation2D(0.1)
        check_flux_diffusivities(SVector(1.0), (SVector(0.5), SVector(-0.2)),
                                 equations_parabolic)
    end

    let equations = IdealGlmMhdEquations2D(1.4)
        equations_parabolic = ViscoResistiveMhd2D(equations; mu = 0.01, Prandtl = 0.72,
                                                  eta = 0.02)
        u = prim2cons(SVector(rho, v1, v2, v3, p, 0.5, -0.3, 0.2, 0.1), equations)
        gradients = ntuple(d -> SVector(ntuple(v -> sinpi(0.1 * v + 0.3 * d), 9)), 2)
        u_transformed = Trixi.gradient_variable_transformation(equations_parabolic)(u,
                                                                                    equations_parabolic)
        check_flux_diffusivities(u_transformed, gradients, equations_parabolic)
        @test diffusivities(u_transformed, equations_parabolic) ≈
              SVector(0.01, 0.01 * equations_parabolic.kappa_over_mu, 0.02)
    end
end

@testitem "Unit: diffusion models" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    using Trixi: Trixi, base_equations, diffusivities, nmodelvars
    using ForwardDiff: ForwardDiff

    equations = CompressibleEulerEquations2D(1.4)
    equations_laplace = LaplaceDiffusionEntropyVariables2D(0.01, equations)
    equations_navier_stokes = CompressibleNavierStokesDiffusion2D(equations;
                                                                  mu = 0.01,
                                                                  Prandtl = 0.72)
    basis = LobattoLegendreBasis(3)
    indicator = IndicatorHennemannGassner(equations, basis, alpha_max = 1.0,
                                          alpha_min = 0.001, alpha_smooth = false,
                                          variable = density_pressure)
    viscosity = ViscosityIndicatorWithScaling(equations, indicator, viscosity_scaling = 0.5)
    viscosity_ducros = ViscosityIndicatorWithScaling(equations, indicator,
                                                     viscosity_scaling = 0.5,
                                                     scaling_function = scaling_ducros)

    u = prim2cons(SVector(1.0, 0.1, -0.2, 2.0), equations)
    gradients = (SVector(0.1, -0.2, 0.3, 0.4), SVector(-0.3, 0.2, 0.1, -0.1))

    @testset "DiffusionModelLaplacian" begin
        model = @inferred DiffusionModelLaplacian(equations_laplace,
                                                  viscosity_ducros)
        @test base_equations(model) === equations_laplace
        @test base_equations(equations_laplace) === equations_laplace
        @test nmodelvars(model) == 1
        @test nvariables(model) == 4
        @test ndims(model) == 2
        @test Trixi.nauxvariables(model) == 0
        @test Trixi.varnames(cons2cons, model) == Trixi.varnames(cons2cons, equations)
        @test Trixi.gradient_variable_transformation(model) === cons2entropy
        @test Trixi.have_constant_diffusivity(model) == Trixi.False()
        @test max_diffusivity(u, model) == 0.01

        # The model variable is added to the diffusivity
        w = cons2entropy(u, equations)
        model_vars = SVector(0.23)
        for orientation in 1:2
            @test @inferred(flux(w, gradients, model_vars, orientation, model)) ≈
                  flux(w, gradients, orientation, 0.24, equations_laplace)
        end

        # The flux without model variables is not available
        @test_throws ArgumentError flux(w, gradients, 1, model)
        # Only Laplacian diffusion terms can be wrapped, i.e., no other diffusion model
        @test_throws MethodError DiffusionModelLaplacian(equations_navier_stokes,
                                                         viscosity)
        @test_throws MethodError DiffusionModelLaplacian(model, viscosity)
    end

    @testset "DiffusionModelNavierStokes" begin
        model = @inferred DiffusionModelNavierStokes(equations_navier_stokes,
                                                     viscosity; Prandtl = 0.9)
        @test base_equations(model) === equations_navier_stokes
        @test Trixi.have_constant_diffusivity(model) == Trixi.False()
        @test max_diffusivity(u, model) ≈ max_diffusivity(u, equations_navier_stokes)
        @test DiffusionModelNavierStokes(equations_navier_stokes, viscosity).Prandtl ==
              0.72

        # The heat capacity at constant pressure is `gamma / (gamma - 1)` for `R = 1`
        u_transformed = Trixi.cons2prim_temperature(u, equations_navier_stokes)
        mu, kappa = diffusivities(u_transformed, equations_navier_stokes)
        model_vars = SVector(0.2)
        for orientation in 1:2
            @test @inferred(flux(u_transformed, gradients, model_vars, orientation,
                                 model)) ≈
                  flux(u_transformed, gradients, orientation,
                       SVector(mu + 0.2, kappa + 0.2 * 3.5 / 0.9),
                       equations_navier_stokes)
        end

        @test_throws MethodError DiffusionModelNavierStokes(equations_laplace,
                                                            viscosity)
        @test_throws MethodError DiffusionModelNavierStokes(model, viscosity)
    end

    @testset "DiffusionModelSmagorinsky" begin
        model = @inferred DiffusionModelSmagorinsky(equations_navier_stokes)
        @test model.C_s == 0.17
        @test model.Prandtl_turbulent == 0.9
        @test base_equations(model) === equations_navier_stokes
        @test nmodelvars(model) == 1

        # The eddy viscosity `rho (C_s Delta)^2 |S|` and the eddy conductivity are
        # added. The model variable is the filter width `Delta`.
        u_transformed = Trixi.cons2prim_temperature(u, equations_navier_stokes)
        mu, kappa = diffusivities(u_transformed, equations_navier_stokes)
        filter_width = 0.3
        model_vars = SVector(filter_width)
        # The density is 1 and the derivatives of the velocities are the second and
        # third components of the derivatives of the primitive variables
        mu_t = (0.17 * filter_width)^2 *
               Trixi.strain_rate_magnitude(gradients[1][2:3], gradients[2][2:3])
        @test mu_t > 0
        for orientation in 1:2
            @test @inferred(flux(u_transformed, gradients, model_vars, orientation,
                                 model)) ≈
                  flux(u_transformed, gradients, orientation,
                       SVector(mu + mu_t, kappa + mu_t * 3.5 / 0.9),
                       equations_navier_stokes)
        end

        # The density is also computed from entropy variables
        equations_entropy = CompressibleNavierStokesDiffusion2D(equations;
                                                                mu = 0.01,
                                                                Prandtl = 0.72,
                                                                gradient_variables = GradientVariablesEntropy())
        @test Trixi.convert_transformed_to_density(u_transformed,
                                                   equations_navier_stokes) == u[1]
        @test @inferred(Trixi.convert_transformed_to_density(cons2entropy(u,
                                                                          equations),
                                                             equations_entropy)) ≈ u[1]

        @test_throws MethodError DiffusionModelSmagorinsky(equations_laplace)

        # Simple shear `v1 = y` and uniform compression `v = -x`
        @test Trixi.strain_rate_magnitude(SVector(0.0, 0.0), SVector(1.0, 0.0)) ≈ 1
        @test Trixi.strain_rate_magnitude(SVector(-1.0, 0.0), SVector(0.0, -1.0)) ≈ 2
        @test Trixi.strain_rate_magnitude(SVector(0.0, 0.0, 0.0),
                                          SVector(1.0, 0.0, 0.0),
                                          SVector(0.0, 0.0, 0.0)) ≈ 1
        @test Trixi.strain_rate_magnitude(SVector(-1.0, 0.0, 0.0),
                                          SVector(0.0, -1.0, 0.0),
                                          SVector(0.0, 0.0, -1.0)) ≈ sqrt(6)
    end

    @testset "DiffusionModelSum" begin
        equations_entropy = CompressibleNavierStokesDiffusion2D(equations; mu = 0.01,
                                                                Prandtl = 0.72,
                                                                gradient_variables = GradientVariablesEntropy())
        model_laplace = DiffusionModelLaplacian(equations_laplace, viscosity)
        model = @inferred DiffusionModelSum(equations_entropy, model_laplace)
        @test base_equations(model) === equations_entropy
        @test nvariables(model) == 4
        @test ndims(model) == 2
        @test Trixi.gradient_variable_transformation(model) === cons2entropy
        @test Trixi.have_constant_diffusivity(model) == Trixi.False()
        @test max_diffusivity(u, model) ≈ max_diffusivity(u, equations_entropy)

        # The fluxes of the members are added. The first member has no model variables.
        w = cons2entropy(u, equations)
        model_vars = (nothing, SVector(0.2))
        for orientation in 1:2
            @test @inferred(flux(w, gradients, model_vars, orientation, model)) ≈
                  flux(w, gradients, orientation, equations_entropy) +
                  flux(w, gradients, orientation, 0.21, equations_laplace)
        end
        @test Trixi.first_model_vars((nothing, [1.0], [2.0])) == [1.0]
        @test_throws ArgumentError Trixi.first_model_vars((nothing, nothing))

        # All members must use the same gradient variables
        @test_throws ArgumentError DiffusionModelSum(equations_navier_stokes,
                                                     model_laplace)
        @test_throws ArgumentError DiffusionModelSum(equations_laplace,
                                                     LaplaceDiffusionEntropyVariables1D(0.01,
                                                                                        CompressibleEulerEquations1D(1.4)))
        # A sum cannot be wrapped by a diffusion model or be a member of another sum
        @test_throws MethodError DiffusionModelLaplacian(DiffusionModelSum(equations_laplace),
                                                         viscosity)
        @test_throws ArgumentError DiffusionModelSum(model, model_laplace)
    end

    @testset "velocity derivatives" begin
        # Derivatives of the gradient variables corresponding to the same derivative
        # of the conservative variables
        du = SVector(0.1, -0.2, 0.3, 0.4)
        dv_reference = (ForwardDiff.jacobian(u -> cons2prim(u, equations), u) * du)[2:3]
        for equations_parabolic in (LaplaceDiffusion2D(0.01, equations),
                                    equations_laplace, equations_navier_stokes,
                                    CompressibleNavierStokesDiffusion2D(equations;
                                                                        mu = 0.01,
                                                                        Prandtl = 0.72,
                                                                        gradient_variables = GradientVariablesEntropy()))
            transformation = Trixi.gradient_variable_transformation(equations_parabolic)
            u_transformed = transformation(u, equations_parabolic)
            du_transformed = ForwardDiff.jacobian(u -> transformation(u,
                                                                      equations_parabolic),
                                                  u) * du
            @test @inferred(Trixi.convert_derivative_to_velocity(u_transformed,
                                                                 du_transformed,
                                                                 equations_parabolic)) ≈
                  dv_reference
        end
    end

    @testset "scaling_ducros" begin
        # Gradient variables are the conservative variables
        equations_parabolic = LaplaceDiffusion2D(0.01, equations)
        u_rest = prim2cons(SVector(1.0, 0.0, 0.0, 2.0), equations)
        # Uniform compression `v = -x`, simple shear `v1 = y`, and constant velocity
        compression = (SVector(0.0, -1.0, 0.0, 0.0), SVector(0.0, 0.0, -1.0, 0.0))
        shear = (SVector(0.0, 0.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0, 0.0))
        constant = (SVector(0.0, 0.0, 0.0, 0.0), SVector(0.0, 0.0, 0.0, 0.0))
        @test @inferred(scaling_ducros(u_rest, compression, equations_parabolic)) ≈ 1
        @test scaling_ducros(u_rest, shear, equations_parabolic) == 0
        @test scaling_ducros(u_rest, constant, equations_parabolic) == 0
        @test viscosity.scaling_function(u_rest, shear, equations_parabolic) == 1
        @test viscosity_ducros.scaling_function === scaling_ducros
    end

    @testset "unsupported discretizations" begin
        model = DiffusionModelLaplacian(equations_laplace, viscosity)
        mesh = TreeMesh((-1.0,), (1.0,), initial_refinement_level = 2,
                        periodicity = true)
        solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)
        @test_throws ArgumentError Trixi.create_cache_diffusion_model(mesh, model,
                                                                      solver,
                                                                      nothing, Float64)
    end
end

# It is for many equations possible to compute ρ ⋅ p more efficiently
# than computing the pressure (and density if needed) separately and then multiplying.
# This is due to the computation of the kinetic energy term, which usually involves
# dividing the squared momenta by the density, an operation that can be avoided
# when computing the product ρ ⋅ p directly.
@testitem "Unit: Test density_pressure" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    let equations = CompressibleEulerEquations1D(5 / 3)
        u = initial_condition_density_wave(SVector(1.0), 3.0, equations)
        rho = density(u, equations)
        p = pressure(u, equations)
        rho_p = density_pressure(u, equations)
        @test rho * p ≈ rho_p
    end

    let equations = CompressibleEulerEquations2D(2.0)
        u = initial_condition_eoc_test_coupled_euler_gravity(SVector(0.666, 0.25), 0.1,
                                                             equations)
        rho = density(u, equations)
        p = pressure(u, equations)
        rho_p = density_pressure(u, equations)
        @test rho * p ≈ rho_p
    end

    let equations = CompressibleEulerEquations3D(1.4)
        u = initial_condition_convergence_test(SVector(0.5, 0.1, -0.2), 1.5, equations)
        rho = density(u, equations)
        p = pressure(u, equations)
        rho_p = density_pressure(u, equations)
        @test rho * p ≈ rho_p
    end

    let equations = CompressibleEulerEquationsQuasi1D(1.4)
        u = initial_condition_convergence_test(SVector(2.0), 5.0, equations)
        rho = density(u, equations)
        p = pressure(u, equations)
        rho_p = density_pressure(u, equations)
        @test rho * p ≈ rho_p
    end

    let equations = IdealGlmMhdEquations1D(5 / 3)
        u = initial_condition_convergence_test(SVector(-1.0), 7.0, equations)
        rho = density(u, equations)
        p = pressure(u, equations)
        rho_p = density_pressure(u, equations)
        @test rho * p ≈ rho_p
    end

    let equations = IdealGlmMhdEquations2D(5 / 3)
        u = initial_condition_convergence_test(SVector(-1.0, 0.5), 0.1, equations)
        rho = density(u, equations)
        p = pressure(u, equations)
        rho_p = density_pressure(u, equations)
        @test rho * p ≈ rho_p
    end

    let equations = IdealGlmMhdEquations3D(5 / 3)
        u = initial_condition_convergence_test(SVector(-1.0, 0.5, 0.2), 0.8, equations)
        rho = density(u, equations)
        p = pressure(u, equations)
        rho_p = density_pressure(u, equations)
        @test rho * p ≈ rho_p
    end

    let equations = CompressibleEulerMulticomponentEquations1D(gammas = (1.4, 1.4),
                                                               gas_constants = (0.4,
                                                                                0.4))
        u = initial_condition_convergence_test(SVector(1.0), 42.0, equations)
        rho = density(u, equations)
        p = pressure(u, equations)
        rho_p = density_pressure(u, equations)
        @test rho * p ≈ rho_p
    end

    let equations = CompressibleEulerMulticomponentEquations2D(gammas = (1.4, 1.648),
                                                               gas_constants = (0.287,
                                                                                1.578))
        u = initial_condition_convergence_test(SVector(1.0, 0.1), 0.42, equations)
        rho = density(u, equations)
        p = pressure(u, equations)
        rho_p = density_pressure(u, equations)
        @test rho * p ≈ rho_p
    end

    let equations = IdealGlmMhdMulticomponentEquations1D(gammas = (2.0, 2.0, 2.0),
                                                         gas_constants = (2.0, 2.0,
                                                                          2.0))
        u = initial_condition_weak_blast_wave(SVector(0.5, 0.1), 0.0, equations)
        rho = density(u, equations)
        p = pressure(u, equations)
        rho_p = density_pressure(u, equations)
        @test rho * p ≈ rho_p
    end

    let equations = IdealGlmMhdMulticomponentEquations2D(gammas = (5 / 3, 5 / 3, 5 / 3),
                                                         gas_constants = (2.08, 2.08,
                                                                          2.08))
        u = initial_condition_convergence_test(SVector(-0.5, 0.1), 0.666, equations)
        rho = density(u, equations)
        p = pressure(u, equations)
        rho_p = density_pressure(u, equations)
        @test rho * p ≈ rho_p
    end
end

@testitem "Unit: hardened boundary_condition_slip_wall" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    let equations = CompressibleEulerEquations1D(1.4)
        # this state results in base < 0 in the implementation of
        # boundary_condition_slip_wall.
        u_inner = prim2cons(SVector(1.4, -6, 1), equations)

        x, t = 0, 0
        orientation = 1
        direction = 2 # even direction: v_normal stays <= 0
        surface_flux_function = flux_lax_friedrichs
        flux = boundary_condition_slip_wall(u_inner, orientation, direction, x, t,
                                            surface_flux_function, equations)

        # boundary_condition_slip_wall should return exactly zero
        @test flux == zero(flux)
    end

    let equations = CompressibleEulerEquations2D(1.4)
        # this state results in base < 0 in the implementation of
        # boundary_condition_slip_wall.
        u_inner = prim2cons(SVector(1.4, -6, 0, 1), equations)
        normal_direction = SVector(1.0, 0.0)

        x, t = 0, 0
        surface_flux_function = flux_lax_friedrichs
        flux = boundary_condition_slip_wall(u_inner, normal_direction, x, t,
                                            surface_flux_function, equations)

        # boundary_condition_slip_wall should return exactly zero
        @test flux == zero(flux)
    end

    let equations = CompressibleEulerEquations3D(1.4)
        # this state results in base < 0 in the implementation of
        # boundary_condition_slip_wall.
        u_inner = prim2cons(SVector(1.4, -6, 0, 0, 1), equations)
        normal_direction = SVector(1.0, 0.0, 0.0)

        x, t = 0, 0
        surface_flux_function = flux_lax_friedrichs
        flux = boundary_condition_slip_wall(u_inner, normal_direction, x, t,
                                            surface_flux_function, equations)

        # boundary_condition_slip_wall should return exactly zero
        @test flux == zero(flux)
    end
end

@testitem "Unit: Helmholtz ideal gas equation of state (AD vs analytical)" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    # Closed forms for ideal gas from Klein et al., Appendix E (E.1), in (V, T) variables
    function ideal_gas_analytical_helmholtz(V, T, eos::HelmholtzIdealGas)
        alpha = inv(eos.gamma - 1)
        p = eos.R * T / V
        s = eos.R * (1 + alpha + log((T^alpha) * V))
        e = eos.R * T * alpha
        return (; p, s, e)
    end

    rho = 1.225
    T = 300.15
    V = inv(rho)
    eos = HelmholtzIdealGas()
    ref = ideal_gas_analytical_helmholtz(V, T, eos)
    @test isapprox(pressure(V, T, eos), ref.p)
    @test isapprox(Trixi.entropy_specific(V, T, eos), ref.s)
    @test isapprox(energy_internal_specific(V, T, eos), ref.e)

    ig = IdealGas(1.4, eos.R)
    @test Trixi.speed_of_sound(V, T, eos) ≈ Trixi.speed_of_sound(V, T, ig)
    c_direct = Trixi.speed_of_sound(V, T, eos)
    c_fallback = invoke(Trixi.speed_of_sound,
                        Tuple{typeof(V), typeof(T), Trixi.AbstractHelmholtzEOS},
                        V, T, eos)
    @test c_direct ≈ c_fallback
    @test temperature(V, ref.e, eos) ≈ T
    e_h = energy_internal_specific(V, T, eos)
    p_h = pressure(V, T, eos)
    s_h = Trixi.entropy_specific(V, T, eos)
    @test Trixi.gibbs_free_energy(V, T, eos) ≈ e_h + p_h * V - T * s_h
end

@testitem "Unit: Euler characteristic far-field boundary" setup=[
    Setup, UnitTests
] tags=[:misc_part1] begin
    equations = CompressibleEulerEquations2D(1.4)
    normal = SVector(0.6, 0.8)
    tangent = SVector(-0.8, 0.6)
    x = SVector(0.2, 0.4)
    t = 0.1
    rho_inner, p_inner = 1.1, 0.9
    v_inner = 0.35 * normal - 0.15 * tangent
    u_inner = prim2cons(SVector(rho_inner, v_inner..., p_inner), equations)
    c_inner = sqrt(equations.gamma * p_inner / rho_inner)
    rho_freestream, p_freestream = 0.8, 0.75
    c_freestream = sqrt(equations.gamma * p_freestream / rho_freestream)

    # Inspect the exterior state supplied to the numerical flux.
    exterior_state(u_ll, u_rr, normal, equations) = u_rr

    for mach in (-1.5, -0.5, 0.0, 0.5, 1.5)
        v_freestream = iszero(mach) ? zero(normal) :
                       mach * c_freestream * normal + 0.25 * tangent
        u_freestream = prim2cons(SVector(rho_freestream, v_freestream..., p_freestream),
                                 equations)
        boundary_condition = BoundaryConditionFarField((x, t, equations) -> u_freestream)
        u_boundary = boundary_condition(u_inner, normal, x, t, exterior_state, equations)

        if mach < -1
            @test u_boundary == u_freestream
        elseif mach > 1
            @test u_boundary == u_inner
        else
            rho, v1, v2, p = cons2prim(u_boundary, equations)
            c = sqrt(equations.gamma * p / rho)
            v = SVector(v1, v2)
            acoustic_factor = 2 * equations.inv_gamma_minus_one
            @test dot(v, normal) + acoustic_factor * c ≈
                  dot(v_inner, normal) + acoustic_factor * c_inner
            @test dot(v, normal) - acoustic_factor * c ≈
                  mach * c_freestream - acoustic_factor * c_freestream

            # The tangential velocity vanishes for `mach == 0`, so the comparison needs an
            # absolute tolerance to allow for round-off errors of the projection.
            if mach > 0
                @test isapprox(dot(v, tangent), dot(v_inner, tangent); atol = 10 * eps())
                @test p / rho^equations.gamma ≈ p_inner / rho_inner^equations.gamma
            else
                @test isapprox(dot(v, tangent), dot(v_freestream, tangent);
                               atol = 10 * eps())
                @test p / rho^equations.gamma ≈
                      p_freestream / rho_freestream^equations.gamma
            end
        end

        surface_flux = flux_lax_friedrichs
        @test boundary_condition(u_inner, 3 * normal, x, t, surface_flux, equations) ≈
              3 * surface_flux(u_inner, u_boundary, normal, equations)

        # A non-symmetric numerical flux detects a swapped pair of states.
        for orientation in (1, 2), side in (-1, 1)
            direction = 2 * orientation - (side == -1)
            axis = orientation == 1 ? SVector(1.0, 0.0) : SVector(0.0, 1.0)
            expected = side * boundary_condition(u_inner, side * axis, x, t,
                                          surface_flux, equations)
            @test boundary_condition(u_inner, orientation, direction, x, t,
                                     surface_flux, equations) ≈ expected

            expected_curved = side * boundary_condition(u_inner, side * 3 * normal, x, t,
                                                 surface_flux, equations)
            @test boundary_condition(u_inner, 3 * normal, direction, x, t,
                                     surface_flux, equations) ≈ expected_curved
        end
    end

    # 1D and 3D characteristic far-field reconstruction across supersonic/subsonic regimes
    let equations_1d = CompressibleEulerEquations1D(1.4)
        normal_1d = SVector(-1.0)
        x_1d = SVector(0.2)
        u_inner_1d = prim2cons(SVector(rho_inner, -0.35, p_inner), equations_1d)
        c_inner_1d = sqrt(equations_1d.gamma * p_inner / rho_inner)
        for mach in (-1.5, -0.5, 0.0, 0.5, 1.5)
            v_fs_1d = mach * c_freestream * normal_1d
            u_fs_1d = prim2cons(SVector(rho_freestream, v_fs_1d..., p_freestream),
                                equations_1d)
            bc_1d = BoundaryConditionFarField((x, t, equations) -> u_fs_1d)
            u_b_1d = bc_1d(u_inner_1d, normal_1d, x_1d, t, exterior_state, equations_1d)
            if mach < -1
                @test u_b_1d == u_fs_1d
            elseif mach > 1
                @test u_b_1d == u_inner_1d
            else
                rho, v1, p = cons2prim(u_b_1d, equations_1d)
                c = sqrt(equations_1d.gamma * p / rho)
                v_n = v1 * normal_1d[1]
                acoustic_factor = 2 * equations_1d.inv_gamma_minus_one
                @test v_n + acoustic_factor * c ≈ 0.35 + acoustic_factor * c_inner_1d
                @test v_n - acoustic_factor * c ≈
                      mach * c_freestream - acoustic_factor * c_freestream
                ref_entropy = mach > 0 ? p_inner / rho_inner^equations_1d.gamma :
                              p_freestream / rho_freestream^equations_1d.gamma
                @test p / rho^equations_1d.gamma ≈ ref_entropy
            end
        end
    end

    let equations_3d = CompressibleEulerEquations3D(1.4)
        normal_3d = SVector(0.6, 0.8, 0.0)
        tangent1_3d = SVector(-0.8, 0.6, 0.0)
        tangent2_3d = SVector(0.0, 0.0, 1.0)
        x_3d = SVector(0.2, 0.4, -0.1)
        v_inner_3d = 0.35 * normal_3d - 0.15 * tangent1_3d + 0.2 * tangent2_3d
        u_inner_3d = prim2cons(SVector(rho_inner, v_inner_3d..., p_inner), equations_3d)
        c_inner_3d = sqrt(equations_3d.gamma * p_inner / rho_inner)
        for mach in (-1.5, -0.5, 0.0, 0.5, 1.5)
            v_fs_3d = iszero(mach) ? zero(normal_3d) :
                      mach * c_freestream * normal_3d + 0.25 * tangent1_3d -
                      0.1 * tangent2_3d
            u_fs_3d = prim2cons(SVector(rho_freestream, v_fs_3d..., p_freestream),
                                equations_3d)
            bc_3d = BoundaryConditionFarField((x, t, equations) -> u_fs_3d)
            u_b_3d = bc_3d(u_inner_3d, normal_3d, x_3d, t, exterior_state, equations_3d)
            if mach < -1
                @test u_b_3d == u_fs_3d
            elseif mach > 1
                @test u_b_3d == u_inner_3d
            else
                rho, v1, v2, v3, p = cons2prim(u_b_3d, equations_3d)
                c = sqrt(equations_3d.gamma * p / rho)
                v = SVector(v1, v2, v3)
                acoustic_factor = 2 * equations_3d.inv_gamma_minus_one
                @test dot(v, normal_3d) + acoustic_factor * c ≈
                      dot(v_inner_3d, normal_3d) + acoustic_factor * c_inner_3d
                @test dot(v, normal_3d) - acoustic_factor * c ≈
                      mach * c_freestream - acoustic_factor * c_freestream
                # The tangential velocity vanishes for `mach == 0`, so the comparison needs
                # an absolute tolerance to allow for round-off errors of the projection.
                if mach > 0
                    @test isapprox(dot(v, tangent1_3d), dot(v_inner_3d, tangent1_3d);
                                   atol = 10 * eps())
                    @test isapprox(dot(v, tangent2_3d), dot(v_inner_3d, tangent2_3d);
                                   atol = 10 * eps())
                    @test p / rho^equations_3d.gamma ≈
                          p_inner / rho_inner^equations_3d.gamma
                else
                    @test isapprox(dot(v, tangent1_3d), dot(v_fs_3d, tangent1_3d);
                                   atol = 10 * eps())
                    @test isapprox(dot(v, tangent2_3d), dot(v_fs_3d, tangent2_3d);
                                   atol = 10 * eps())
                    @test p / rho^equations_3d.gamma ≈
                          p_freestream / rho_freestream^equations_3d.gamma
                end
            end
        end
    end
end

@testitem "Unit: get_boundary_outer_state for BoundaryConditionFarField" setup=[
    Setup, UnitTests
] tags=[:misc_part1] begin
    equations = CompressibleEulerEquations2D(1.4)
    freestream(x, t, equations) = prim2cons(SVector(1.0, 0.3, -0.2, 1.0), equations)
    boundary_condition = BoundaryConditionFarField(freestream)
    u_freestream = freestream(SVector(0.0, 0.0), 0.0, equations)
    u_inner = u_freestream + SVector(0.05, -0.02, 0.03, 0.1)
    solver = DGSEM(polydeg = 2, surface_flux = flux_lax_friedrichs)

    # TreeMesh
    mesh_tree = TreeMesh((-1.0, -1.0), (1.0, 1.0); initial_refinement_level = 1,
                         periodicity = false)
    bcs_tuple = (x_neg = boundary_condition, x_pos = boundary_condition,
                 y_neg = boundary_condition, y_pos = boundary_condition)
    cache_tree = SemidiscretizationHyperbolic(mesh_tree, equations, freestream, solver;
                                              boundary_conditions = bcs_tuple).cache
    @test Trixi.get_boundary_outer_state(u_inner, 0.0, boundary_condition, 1, 1,
                                         mesh_tree, equations, solver, cache_tree,
                                         1, 1, 1) ≈
          Trixi.far_field_state(u_inner, u_freestream, SVector(-1.0, 0.0), equations)
    @test Trixi.get_boundary_outer_state(u_inner, 0.0, boundary_condition, 1, 2,
                                         mesh_tree, equations, solver, cache_tree,
                                         3, 1, 1) ≈
          Trixi.far_field_state(u_inner, u_freestream, SVector(1.0, 0.0), equations)

    # StructuredMesh with orientation-reversing mapping
    mapping_rev(xi, eta) = SVector(eta + 0.1 * xi^2, xi + 0.1 * xi * eta)
    mesh_struct = StructuredMesh((2, 2), mapping_rev; periodicity = false)
    cache_struct = SemidiscretizationHyperbolic(mesh_struct, equations, freestream, solver;
                                                boundary_conditions = bcs_tuple).cache
    Ja1 = Trixi.get_contravariant_vector(1, cache_struct.elements.contravariant_vectors,
                                         1, 1, 1)
    sign_jac = sign(cache_struct.elements.inverse_jacobian[1, 1, 1])
    outward_normal = -(sign_jac * Ja1) / norm(Ja1)
    @test Trixi.get_boundary_outer_state(u_inner, 0.0, boundary_condition, Ja1, 1,
                                         mesh_struct, equations, solver, cache_struct,
                                         1, 1, 1) ≈
          Trixi.far_field_state(u_inner, u_freestream, outward_normal, equations)

    # P4estMesh
    mapping(x, y) = SVector(x + 0.1 * x * y, y + 0.1 * x^2)
    mesh_p4est = P4estMesh((2, 2); polydeg = 2, mapping, periodicity = false)
    cache_p4est = SemidiscretizationHyperbolic(mesh_p4est, equations, freestream, solver;
                                               boundary_conditions = boundary_condition).cache
    normal_direction = SVector(-1.0, 0.25)
    @test Trixi.get_boundary_outer_state(u_inner, 0.0, boundary_condition,
                                         normal_direction, mesh_p4est, equations, solver,
                                         cache_p4est, 1, 1, 1) ≈
          Trixi.far_field_state(u_inner, u_freestream,
                                normal_direction / norm(normal_direction), equations)
end

@testitem "Unit: boundary_condition_do_nothing" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    rho, v1, v2, p = 1.0, 0.1, 0.2, 0.3, 2.0

    let equations = CompressibleEulerEquations2D(1.4)
        u = prim2cons(SVector(rho, v1, v2, p), equations)
        x = SVector(1.0, 2.0)
        t = 0.5
        surface_flux = flux_lax_friedrichs

        outward_direction = SVector(0.2, -0.3)
        @test flux(u, outward_direction, equations) ≈
              boundary_condition_do_nothing(u, outward_direction, x, t, surface_flux,
                                            equations)

        orientation = 2
        direction = 4
        @test flux(u, orientation, equations) ≈
              boundary_condition_do_nothing(u, orientation, direction, x, t,
                                            surface_flux, equations)

        # Parabolic solvers get the inner gradients or fluxes back
        equations_parabolic = LaplaceDiffusion2D(0.1, equations)
        flux_inner = SVector(1.0, 2.0, 3.0, 4.0)
        for operator_type in (Trixi.Gradient(), Trixi.Divergence())
            @test boundary_condition_do_nothing(flux_inner, u, outward_direction, x, t,
                                                operator_type, equations_parabolic) ==
                  flux_inner
            @test boundary_condition_do_nothing(flux_inner, nothing, orientation,
                                                direction, x, t, operator_type,
                                                equations_parabolic) == flux_inner
        end

        # Unsupported arguments are not silently accepted
        @test_throws MethodError boundary_condition_do_nothing(u, x, t, equations)
    end
end

@testitem "Unit: boundary_condition_do_nothing_non_conservative" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    rho, v1, v2, v3, p, B1, B2, B3, psi = 1.0, 0.1, 0.2, 0.3, 1.0, 0.0,
                                          40.0 / sqrt(4.0 * pi), 0.0, 0.0

    let equations = IdealGlmMhdEquations2D(1.4, initial_c_h = 1.0)
        u = prim2cons(SVector(rho, v1, v2, v3, p, B1, B2, B3, psi), equations)
        x = SVector(1.0, 2.0)
        t = 0.5
        surface_fluxes = (flux_lax_friedrichs, flux_nonconservative_powell)

        outward_direction = SVector(0.2, 0.3)

        @test all(isapprox(x, y)
                  for (x, y) in zip(ntuple(i -> surface_fluxes[i](u, u,
                                                                  outward_direction,
                                                                  equations), 2),
                                    boundary_condition_do_nothing(u, outward_direction,
                                                                  x, t, surface_fluxes,
                                                                  equations)))

        orientation = 2
        direction = 4

        @test all(isapprox(x, y)
                  for (x, y) in zip(ntuple(i -> surface_fluxes[i](u, u, orientation,
                                                                  equations), 2),
                                    boundary_condition_do_nothing(u, orientation,
                                                                  direction, x, t,
                                                                  surface_fluxes,
                                                                  equations)))
    end
end

@testitem "Unit: Reproducing ideal gas with ThermallyPerfectGas9PolyFit" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    R_specific = 287.0509010514002 # [J/(kg*K)]
    p_ref = 100000.0 # [Pa]
    T_ref = 298.15 # [K]

    gamma_target = 1.4
    cp_over_R = gamma_target / (gamma_target - 1)

    temp_bounds = SVector(eps(Float64), typemax(Float64))  # single wide interval, avoid eps/typemax edge cases
    a = Trixi.SMatrix{9, 1}([0.0, 0.0, cp_over_R, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    eos = ThermallyPerfectGas9PolyFit(R_specific = R_specific,
                                      temperature_bounds = temp_bounds,
                                      coefficients = a,
                                      p_ref = p_ref,
                                      T_ref = T_ref)

    rho = 1.255 # [kg/m^3]
    V = 1 / rho

    # 1. cp, cv, gamma match the ideal-gas properties
    cp = Trixi.heat_capacity_constant_pressure(T_ref, eos)
    cv = Trixi.heat_capacity_constant_volume(V, T_ref, eos)
    @test cp ≈ gamma_target / (gamma_target - 1) * R_specific
    @test cv ≈ 1 / (gamma_target - 1) * R_specific
    @test cp / cv ≈ gamma_target

    # 2. pressure matches ideal gas law
    @test pressure(V, T_ref, eos) ≈ rho * R_specific * T_ref

    # 3. internal energy matches u = cv * T (calorically perfect gas, up to a reference offset)
    T_test = 400.0
    e_internal1 = Trixi.energy_internal_specific(V, T_ref, eos)
    e_internal2 = Trixi.energy_internal_specific(V, T_test, eos)
    @test (e_internal2 - e_internal1) ≈ cv * (T_test - T_ref)

    # 4. entropy difference matches ideal-gas relation
    #    Δs = cp*ln(T2/T1) - R_specific*ln(p2/p1)
    p1 = pressure(V, T_ref, eos)
    p2 = pressure(V, T_test, eos)  # same V, different T -> different p
    s1 = Trixi.entropy_specific(V, T_ref, eos)
    s2 = Trixi.entropy_specific(V, T_test, eos)
    @test (s2 - s1) ≈ cp * log(T_test / T_ref) - R_specific * log(p2 / p1)

    # 5. check speed of sound
    @test Trixi.speed_of_sound(V, T_ref, eos) ≈
          sqrt(gamma_target * pressure(V, T_ref, eos) * V)
end

@testitem "Unit: Test consistency (fluxes, entropy/cons2entropy) for NonIdealCompressibleEulerEquations1D" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    eos = VanDerWaals(; a = 10, b = 0.01, R = 287, gamma = 1.4)
    equations = NonIdealCompressibleEulerEquations1D(eos)
    @test Trixi.get_name(equations) ==
          "NonIdealCompressibleEulerEquations1D{VanDerWaals}"
    q = SVector(2.0, 0.1, 10.0)
    V, v1, T = q
    u = thermo2cons(q, equations)

    @test density(u, equations) ≈ 0.5
    @test velocity(u, equations) ≈ 0.1
    @test density_pressure(u, equations) ≈ u[1] * pressure(V, T, eos)
    @test energy_internal_specific(u, equations) ≈ energy_internal_specific(V, T, eos)

    @test ForwardDiff.gradient(u -> entropy(u, equations), u) ≈
          cons2entropy(u, equations)
    @test flux_lax_friedrichs(u, u, 1, equations) ≈ flux(u, 1, equations)
    @test flux_hll(u, u, 1, equations) ≈ flux(u, 1, equations)

    @test flux_terashima_etal(u, u, 1, equations) ≈ flux(u, 1, equations)
    @test flux_central_terashima_etal(u, u, 1, equations) ≈ flux(u, 1, equations)

    # check that the fallback temperature and specialized temperature
    # return the same value
    V, v1, T = cons2thermo(u, equations)
    e_internal = energy_internal_specific(V, T, eos)
    @test temperature(V, e_internal, eos) ≈
          invoke(temperature, Tuple{Any, Any, Trixi.AbstractEquationOfState}, V,
                 e_internal, eos)
    @test cons2prim(u, equations) ≈
          SVector(u[1], v1, pressure(u, equations))

    # check that fallback calc_pressure_derivatives matches specialized routines
    @test Trixi.calc_pressure_derivatives(V, T, eos)[1] ≈
          invoke(Trixi.calc_pressure_derivatives,
                 Tuple{Any, Any, Trixi.AbstractEquationOfState}, V, T, eos)[1]
    @test Trixi.calc_pressure_derivatives(V, T, eos)[2] ≈
          invoke(Trixi.calc_pressure_derivatives,
                 Tuple{Any, Any, Trixi.AbstractEquationOfState}, V, T, eos)[2]

    eos = ThermallyPerfectGas9PolyFit()

    equations = NonIdealCompressibleEulerEquations1D(eos)

    # Mach 26 at 120km altitude, data from US Standard Atmosphere 1976
    rho = 2.22e-8 # [kg/m^3]
    V = inv(rho) # [m^3/kg]

    a = 380.4 # [m/s]
    v1 = 26 * a # [m/s]
    T = 360 # [K]
    q = SVector(V, v1, T)
    u = thermo2cons(q, equations)

    @test flux_lax_friedrichs(u, u, 1, equations) ≈ flux(u, 1, equations)
    @test flux_hll(u, u, 1, equations) ≈ flux(u, 1, equations)

    @test flux_terashima_etal(u, u, 1, equations) ≈ flux(u, 1, equations)
    @test flux_central_terashima_etal(u, u, 1, equations) ≈ flux(u, 1, equations)
end

@testitem "Unit: Test consistency (fluxes, entropy/cons2entropy) for NonIdealCompressibleEulerEquations2D" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    eos = VanDerWaals(; a = 10, b = 0.01, R = 287, gamma = 1.4)
    equations = NonIdealCompressibleEulerEquations2D(eos)
    q = SVector(2.0, 0.1, 0.2, 10.0)
    V, v1, v2, T = q
    u = thermo2cons(q, equations)

    @test density(u, equations) ≈ 0.5
    @test velocity(u, equations) ≈ SVector(0.1, 0.2)
    @test velocity(u, 1, equations) ≈ 0.1
    @test density_pressure(u, equations) ≈ u[1] * pressure(V, T, eos)
    @test energy_internal_specific(u, equations) ≈ energy_internal_specific(V, T, eos)
    @test energy_internal_specific(u, equations) ≈ energy_internal(u, equations) * V
    @test ForwardDiff.gradient(u -> entropy(u, equations), u) ≈
          cons2entropy(u, equations)
    for orientation in (1, 2)
        @test flux_lax_friedrichs(u, u, orientation, equations) ≈
              flux(u, orientation, equations)
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)

        @test flux_terashima_etal(u, u, orientation, equations) ≈
              flux(u, orientation, equations)
        @test flux_central_terashima_etal(u, u, orientation, equations) ≈
              flux(u, orientation, equations)
    end

    normal_direction = SVector(1, 2) / norm(SVector(1, 2))
    @test flux(u, normal_direction, equations) ≈
          flux(u, 1, equations) * normal_direction[1] +
          flux(u, 2, equations) * normal_direction[2]

    u_ll = u
    u_rr = thermo2cons(SVector(2.5, 0.2, 0.1, 8.0), equations)
    @test flux_terashima_etal(u_ll, u_rr, normal_direction, equations) ≈
          flux_terashima_etal(u_ll, u_rr, 1, equations) * normal_direction[1] +
          flux_terashima_etal(u_ll, u_rr, 2, equations) * normal_direction[2]
    @test flux_central_terashima_etal(u_ll, u_rr, normal_direction, equations) ≈
          flux_central_terashima_etal(u_ll, u_rr, 1, equations) * normal_direction[1] +
          flux_central_terashima_etal(u_ll, u_rr, 2, equations) * normal_direction[2]

    for _flux_function in (flux_lax_friedrichs, min_max_speed_davis)
        @test all(_flux_function(u_ll, u_rr, 1, equations) .≈
                  _flux_function(u_ll, u_rr, SVector(1, 0), equations))
        @test all(_flux_function(u_ll, u_rr, 2, equations) .≈
                  _flux_function(u_ll, u_rr, SVector(0, 1), equations))
    end

    # check consistency of slip wall boundary conditions
    for orientation in (1, 2)
        x, t = 0, 0
        direction = 1 # this variable is not used in `boundary_condition_slip_wall`
        normal_direction = orientation == 1 ? SVector(1.0, 0.0) : SVector(0.0, 1.0)
        @test boundary_condition_slip_wall(u, orientation, direction, x, t,
                                           flux_lax_friedrichs, equations) ≈
              boundary_condition_slip_wall(u, normal_direction, x, t,
                                           flux_lax_friedrichs, equations)
    end

    # check that the fallback temperature and specialized temperature
    # return the same value
    V, v1, v2, T = cons2thermo(u, equations)
    e = energy_internal_specific(V, T, eos)
    @test temperature(V, e, eos) ≈
          invoke(temperature, Tuple{Any, Any, Trixi.AbstractEquationOfState}, V, e, eos)

    # check that fallback calc_pressure_derivatives matches specialized routines
    @test Trixi.calc_pressure_derivatives(V, T, eos)[1] ≈
          invoke(Trixi.calc_pressure_derivatives,
                 Tuple{Any, Any, Trixi.AbstractEquationOfState}, V, T, eos)[1]
    @test Trixi.calc_pressure_derivatives(V, T, eos)[2] ≈
          invoke(Trixi.calc_pressure_derivatives,
                 Tuple{Any, Any, Trixi.AbstractEquationOfState}, V, T, eos)[2]

    eos = ThermallyPerfectGas9PolyFit()

    equations = NonIdealCompressibleEulerEquations2D(eos)

    # Mach 26 at 120km altitude, data from US Standard Atmosphere 1976
    rho = 2.22e-8 # [kg/m^3]
    V = inv(rho) # [m^3/kg]

    a = 380.4 # [m/s]

    aoa = deg2rad(40.0) # angle of attack

    v1 = 26 * a * cos(aoa) # [m/s]
    v2 = 26 * a * sin(aoa) # [m/s]
    T = 360 # [K]
    q = SVector(V, v1, v2, T)
    u = thermo2cons(q, equations)

    for orientation in (1, 2)
        @test flux_lax_friedrichs(u, u, orientation, equations) ≈
              flux(u, orientation, equations)
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)

        @test flux_terashima_etal(u, u, orientation, equations) ≈
              flux(u, orientation, equations)
        @test flux_central_terashima_etal(u, u, orientation, equations) ≈
              flux(u, orientation, equations)
    end
end

@testitem "Unit: StepsizeCallback" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Ensure a proper error is thrown if used with adaptive time integration schemes
    @test_trixi_include(joinpath(examples_dir(), "tree_2d_dgsem",
                                 "elixir_advection_diffusion.jl"),
                        tspan=(0, 0.05))

    @test_throws ArgumentError solve(ode, alg; ode_default_options()...,
                                     callback = StepsizeCallback(cfl = 1.0))
end

@testitem "Unit: GlmSpeedCallback time step for c_h = 1" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # The time step of the GLM waves with `c_h = 1` used by the `GlmSpeedCallback` must
    # agree for Cartesian elements on all mesh types and be invariant under rotations
    # of the mesh, see https://github.com/trixi-framework/Trixi.jl/issues/3336
    function dt_cleaning(mesh, equations, solver)
        semi = SemidiscretizationHyperbolic(mesh, equations,
                                            initial_condition_convergence_test, solver;
                                            boundary_conditions = boundary_condition_periodic)
        mesh, equations, solver, cache = Trixi.mesh_equations_solver_cache(semi)
        return Trixi.calc_dt_for_cleaning_speed(0.5, mesh, equations, solver, cache)
    end

    polydeg = 3
    volume_flux = (flux_hindenlang_gassner, flux_nonconservative_powell)
    dg = DGSEM(polydeg = polydeg, surface_flux = volume_flux,
               volume_integral = VolumeIntegralFluxDifferencing(volume_flux))

    # 2D
    equations = IdealGlmMhdEquations2D(5 / 3)
    dg_multi = DGMulti(polydeg = polydeg, element_type = Quad(),
                       approximation_type = Polynomial(),
                       surface_integral = SurfaceIntegralWeakForm(volume_flux),
                       volume_integral = VolumeIntegralFluxDifferencing(volume_flux))
    for level in (2, 3)
        n = 2^level
        dx = 2 / n
        # `cfl * 2 / (nnodes * ndims * inverse_jacobian)` with `inverse_jacobian = 2 / dx`
        dt_expected = 0.5 * dx / ((polydeg + 1) * ndims(equations))

        mesh = TreeMesh((-1.0, -1.0), (1.0, 1.0), initial_refinement_level = level,
                        periodicity = true)
        @test dt_cleaning(mesh, equations, dg) ≈ dt_expected

        mesh = StructuredMesh((n, n), (-1.0, -1.0), (1.0, 1.0), periodicity = true)
        @test dt_cleaning(mesh, equations, dg) ≈ dt_expected

        s, c = sincospi(1 / 6)
        mesh = StructuredMesh((n, n),
                              (xi, eta) -> SVector(c * xi - s * eta,
                                                   s * xi + c * eta),
                              periodicity = true)
        @test dt_cleaning(mesh, equations, dg) ≈ dt_expected

        mesh = P4estMesh((1, 1), polydeg = polydeg, initial_refinement_level = level,
                         coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                         periodicity = true)
        @test dt_cleaning(mesh, equations, dg) ≈ dt_expected

        mesh = T8codeMesh((n, n), polydeg = polydeg,
                          coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                          periodicity = true)
        @test dt_cleaning(mesh, equations, dg) ≈ dt_expected

        mesh = DGMultiMesh(dg_multi, (n, n), coordinates_min = (-1.0, -1.0),
                           coordinates_max = (1.0, 1.0), periodicity = true)
        @test dt_cleaning(mesh, equations, dg_multi) ≈ dt_expected
    end

    # 3D
    equations = IdealGlmMhdEquations3D(5 / 3)
    for level in (1, 2)
        n = 2^level
        dx = 2 / n
        dt_expected = 0.5 * dx / ((polydeg + 1) * ndims(equations))

        mesh = TreeMesh((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0),
                        initial_refinement_level = level, periodicity = true)
        @test dt_cleaning(mesh, equations, dg) ≈ dt_expected

        mesh = StructuredMesh((n, n, n), (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0),
                              periodicity = true)
        @test dt_cleaning(mesh, equations, dg) ≈ dt_expected

        mesh = P4estMesh((1, 1, 1), polydeg = polydeg, initial_refinement_level = level,
                         coordinates_min = (-1.0, -1.0, -1.0),
                         coordinates_max = (1.0, 1.0, 1.0), periodicity = true)
        @test dt_cleaning(mesh, equations, dg) ≈ dt_expected
    end
end

@testitem "Unit: TimeSeriesCallback" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Test the 2D TreeMesh version of the callback and some warnings
    @test_trixi_include(joinpath(examples_dir(), "tree_2d_dgsem",
                                 "elixir_acoustics_gaussian_source.jl"),
                        tspan=(0, 0.05))

    point_data_1 = time_series.affect!.point_data[1]
    @test all(isapprox.(point_data_1[1:7],
                        [-2.4417734981719132e-5, -3.4296207289200194e-5,
                            0.0018130846385739788, -0.5, 0.25, 1.0, 1.0]))
    @test_throws DimensionMismatch Trixi.get_elements_by_coordinates!([1, 2],
                                                                      rand(2, 4), mesh,
                                                                      solver, nothing)
    @test_nowarn show(stdout, time_series)
    @test_throws ArgumentError TimeSeriesCallback(semi, [(1.0, 1.0)]; interval = -1)
    @test_throws ArgumentError TimeSeriesCallback(semi, [1.0 1.0 1.0; 2.0 2.0 2.0])
end

@testitem "Unit: resize! RelaxationIntegrators" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    equations = LinearScalarAdvectionEquation1D(42.0)
    solver = DGSEM(polydeg = 0, surface_flux = flux_ranocha)
    mesh = TreeMesh((0.0,), (1.0,),
                    initial_refinement_level = 2,
                    periodicity = true)
    semi = SemidiscretizationHyperbolic(mesh, equations,
                                        initial_condition_convergence_test,
                                        solver;
                                        boundary_conditions = boundary_condition_periodic)
    u0 = zeros(4)
    tspan = (0.0, 1.0)
    ode = semidiscretize(semi, tspan)

    ode_alg = Trixi.RelaxationRK44() # SubDiagonalAlgorithm
    integrator = Trixi.init(ode, ode_alg; dt = 1.0) # SubDiagonalRelaxationIntegrator

    resize!(integrator, 1001)
    @test length(integrator.u) == 1001
    @test length(integrator.du) == 1001
    @test length(integrator.u_tmp) == 1001
    @test length(integrator.direction) == 1001

    ode_alg = Trixi.RelaxationCKL54() # vanderHouwenAlgorithm
    integrator = Trixi.init(ode, ode_alg; dt = 1.0) # vanderHouwenRelaxationIntegrator

    resize!(integrator, 42)
    @test length(integrator.u) == 42
    @test length(integrator.du) == 42
    @test length(integrator.u_tmp) == 42
    @test length(integrator.k_prev) == 42
    @test length(integrator.direction) == 42
end

@testitem "Unit: Consistency check for single point flux: CEMCE" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    equations = CompressibleEulerMulticomponentEquations2D(gammas = (1.4, 1.4),
                                                           gas_constants = (0.4, 0.4))
    u = SVector(0.1, -0.5, 1.0, 1.0, 2.0)

    orientations = [1, 2]
    for orientation in orientations
        @test flux(u, orientation, equations) ≈
              flux_ranocha(u, u, orientation, equations)
    end
end

@testitem "Unit: Consistency check for HLL flux (naive): CEE" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    flux_hll = FluxHLL(min_max_speed_naive)

    # Set up equations and dummy conservative variables state
    equations = CompressibleEulerEquations1D(1.4)
    u = SVector(1.1, 2.34, 5.5)

    orientations = [1]
    for orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    equations = CompressibleEulerEquations2D(1.4)
    u = SVector(1.1, -0.5, 2.34, 5.5)

    orientations = [1, 2]
    for orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    equations = CompressibleEulerEquations3D(1.4)
    u = SVector(1.1, -0.5, 2.34, 2.4, 5.5)

    orientations = [1, 2, 3]
    for orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end
end

@testitem "Unit: Consistency check for flux_chan_etal: CEEQ" setup=[Setup, UnitTests] tags=[:misc_part1] begin

    # Set up equations and dummy conservative variables state
    equations = CompressibleEulerEquationsQuasi1D(1.4)
    u = SVector(1.1, 2.34, 5.5, 2.73)

    orientations = [1]
    for orientation in orientations
        @test flux_chan_etal(u, u, orientation, equations) ≈
              flux(u, orientation, equations)
    end
end

@testitem "Unit: Consistency check for HLL flux (naive): LEE" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    flux_hll = FluxHLL(min_max_speed_naive)

    equations = LinearizedEulerEquations2D(SVector(1.0, 1.0), 1.0, 1.0)
    u = SVector(1.1, -0.5, 2.34, 5.5)

    orientations = [1, 2]
    for orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]

    for normal_direction in normal_directions
        @test flux_hll(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end
end

@testitem "Unit: Consistency check for HLL flux (naive): MHD" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    flux_hll = FluxHLL(min_max_speed_naive)

    equations = IdealGlmMhdEquations1D(1.4)
    u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1),
        SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2)]

    for u in u_values
        @test flux_hll(u, u, 1, equations) ≈ flux(u, 1, equations)
    end

    equations = IdealGlmMhdEquations2D(1.4, 5.0) #= c_h =#
    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]
    orientations = [1, 2]

    u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1, 0.0),
        SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2)]

    for u in u_values, orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    for u in u_values, normal_direction in normal_directions
        @test flux_hll(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end

    equations = IdealGlmMhdEquations3D(1.4, 5.0) #= c_h =#
    normal_directions = [SVector(1.0, 0.0, 0.0),
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 0.0, 1.0),
        SVector(0.5, -0.5, 0.2),
        SVector(-1.2, 0.3, 1.4)]
    orientations = [1, 2, 3]

    u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1, 0.0),
        SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2)]

    for u in u_values, orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    for u in u_values, normal_direction in normal_directions
        @test flux_hll(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end
end

@testitem "Unit: Consistency check for HLL flux with Davis wave speed estimates: CEE" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    flux_hll = FluxHLL(min_max_speed_davis)

    # Set up equations and dummy conservative variables state
    equations = CompressibleEulerEquations1D(1.4)
    u = SVector(1.1, 2.34, 5.5)

    orientations = [1]
    for orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    equations = CompressibleEulerEquations2D(1.4)
    u = SVector(1.1, -0.5, 2.34, 5.5)

    orientations = [1, 2]
    for orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]

    for normal_direction in normal_directions
        @test flux_hll(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end

    equations = CompressibleEulerEquations3D(1.4)
    u = SVector(1.1, -0.5, 2.34, 2.4, 5.5)

    orientations = [1, 2, 3]
    for orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    normal_directions = [SVector(1.0, 0.0, 0.0),
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 0.0, 1.0),
        SVector(0.5, -0.5, 0.2),
        SVector(-1.2, 0.3, 1.4)]

    for normal_direction in normal_directions
        @test flux_hll(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end
end

@testitem "Unit: Consistency check for HLL flux with Davis wave speed estimates: Polytropic CEE" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    flux_hll = FluxHLL(min_max_speed_davis)

    gamma = 1.4
    kappa = 0.5     # Scaling factor for the pressure.
    equations = PolytropicEulerEquations2D(gamma, kappa)
    u = SVector(1.1, -0.5, 2.34)

    orientations = [1, 2]
    for orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]

    for normal_direction in normal_directions
        @test flux_hll(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end
end

@testitem "Unit: Consistency check for Winters flux: Polytropic CEE" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    for gamma in [1.4, 1.0, 5 / 3]
        kappa = 0.5     # Scaling factor for the pressure.
        equations = PolytropicEulerEquations2D(gamma, kappa)
        u = SVector(1.1, -0.5, 2.34)

        orientations = [1, 2]
        for orientation in orientations
            @test flux_winters_etal(u, u, orientation, equations) ≈
                  flux(u, orientation, equations)
        end

        normal_directions = [SVector(1.0, 0.0),
            SVector(0.0, 1.0),
            SVector(0.5, -0.5),
            SVector(-1.2, 0.3)]

        for normal_direction in normal_directions
            @test flux_winters_etal(u, u, normal_direction, equations) ≈
                  flux(u, normal_direction, equations)
        end
    end
end

@testitem "Unit: Consistency check for Lax-Friedrich flux: Polytropic CEE" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    for gamma in [1.4, 1.0, 5 / 3]
        kappa = 0.5     # Scaling factor for the pressure.
        equations = PolytropicEulerEquations2D(gamma, kappa)
        u = SVector(1.1, -0.5, 2.34)

        orientations = [1, 2]
        for orientation in orientations
            @test flux_lax_friedrichs(u, u, orientation, equations) ≈
                  flux(u, orientation, equations)
        end

        normal_directions = [SVector(1.0, 0.0),
            SVector(0.0, 1.0),
            SVector(0.5, -0.5),
            SVector(-1.2, 0.3)]

        for normal_direction in normal_directions
            @test flux_lax_friedrichs(u, u, normal_direction, equations) ≈
                  flux(u, normal_direction, equations)
        end
    end
end

@testitem "Unit: Consistency check for HLL flux with Davis wave speed estimates: LEE" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    flux_hll = FluxHLL(min_max_speed_davis)

    equations = LinearizedEulerEquations2D(SVector(1.0, 1.0), 1.0, 1.0)
    u = SVector(1.1, -0.5, 2.34, 5.5)

    orientations = [1, 2]
    for orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]

    for normal_direction in normal_directions
        @test flux_hll(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end
end

@testitem "Unit: Consistency check for HLL flux with Davis wave speed estimates: MHD" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    flux_hll = FluxHLL(min_max_speed_davis)

    equations = IdealGlmMhdEquations1D(1.4)
    u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1),
        SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2)]

    for u in u_values
        @test flux_hll(u, u, 1, equations) ≈ flux(u, 1, equations)
    end

    equations = IdealGlmMhdEquations2D(1.4, 5.0) #= c_h =#
    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]
    orientations = [1, 2]

    u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1, 0.0),
        SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2)]

    for u in u_values, orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    for u in u_values, normal_direction in normal_directions
        @test flux_hll(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end

    equations = IdealGlmMhdEquations3D(1.4, 5.0) #= c_h =#
    normal_directions = [SVector(1.0, 0.0, 0.0),
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 0.0, 1.0),
        SVector(0.5, -0.5, 0.2),
        SVector(-1.2, 0.3, 1.4)]
    orientations = [1, 2, 3]

    u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1, 0.0),
        SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2)]

    for u in u_values, orientation in orientations
        @test flux_hll(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    for u in u_values, normal_direction in normal_directions
        @test flux_hll(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end
end

@testitem "Unit: Consistency check for HLLE flux: CEE" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Set up equations and dummy conservative variables state
    equations = CompressibleEulerEquations1D(1.4)
    u = SVector(1.1, 2.34, 5.5)

    orientations = [1]
    for orientation in orientations
        @test flux_hlle(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    equations = CompressibleEulerEquations2D(1.4)
    u = SVector(1.1, -0.5, 2.34, 5.5)

    orientations = [1, 2]
    for orientation in orientations
        @test flux_hlle(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]

    for normal_direction in normal_directions
        @test flux_hlle(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end

    equations = CompressibleEulerEquations3D(1.4)
    u = SVector(1.1, -0.5, 2.34, 2.4, 5.5)

    orientations = [1, 2, 3]
    for orientation in orientations
        @test flux_hlle(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    normal_directions = [SVector(1.0, 0.0, 0.0),
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 0.0, 1.0),
        SVector(0.5, -0.5, 0.2),
        SVector(-1.2, 0.3, 1.4)]

    for normal_direction in normal_directions
        @test flux_hlle(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end
end

@testitem "Unit: Consistency check for HLLE flux: MHD" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    equations = IdealGlmMhdEquations1D(1.4)
    u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1),
        SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2)]

    for u in u_values
        @test flux_hlle(u, u, 1, equations) ≈ flux(u, 1, equations)
        @test flux_hllc(u, u, 1, equations) ≈ flux(u, 1, equations)
    end

    equations = IdealGlmMhdEquations2D(1.4, 5.0) #= c_h =#
    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]
    orientations = [1, 2]

    u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1, 0.0),
        SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2)]

    for u in u_values, orientation in orientations
        @test flux_hlle(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    for u in u_values, normal_direction in normal_directions
        @test flux_hlle(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end

    equations = IdealGlmMhdEquations3D(1.4, 5.0) #= c_h =#
    normal_directions = [SVector(1.0, 0.0, 0.0),
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 0.0, 1.0),
        SVector(0.5, -0.5, 0.2),
        SVector(-1.2, 0.3, 1.4)]
    orientations = [1, 2, 3]

    u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1, 0.0),
        SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2)]

    for u in u_values, orientation in orientations
        @test flux_hlle(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    for u in u_values, normal_direction in normal_directions
        @test flux_hlle(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end
end

@testitem "Unit: Consistency check for HLLC flux: CEE" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Set up equations and dummy conservative variables state
    equations = CompressibleEulerEquations2D(1.4)
    u = SVector(1.1, -0.5, 2.34, 5.5)

    orientations = [1, 2]
    for orientation in orientations
        @test flux_hllc(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]

    for normal_direction in normal_directions
        @test flux_hllc(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end

    # check consistency between 1D and 2D HLLC fluxes
    u_1d = SVector(1.1, -0.5, 5.5)
    u_2d = SVector(u_1d[1], u_1d[2], 0.0, u_1d[3])
    normal_1d = SVector(-0.3)
    normal_2d = SVector(normal_1d[1], 0.0)
    equations_1d = CompressibleEulerEquations1D(1.4)
    equations_2d = CompressibleEulerEquations2D(1.4)
    flux_1d = flux_hllc(u_1d, u_1d, normal_1d, equations_1d)
    flux_2d = flux_hllc(u_2d, u_2d, normal_2d, equations_2d)
    @test flux_1d ≈ flux(u_1d, normal_1d, equations_1d)
    @test flux_1d ≈ flux_2d[[1, 2, 4]]

    # test when u_ll is not the same as u_rr
    u_rr_1d = SVector(2.1, 0.3, 0.1)
    u_rr_2d = SVector(u_rr_1d[1], u_rr_1d[2], 0.0, u_rr_1d[3])
    flux_1d = flux_hllc(u_1d, u_rr_1d, normal_1d, equations_1d)
    flux_2d = flux_hllc(u_2d, u_rr_2d, normal_2d, equations_2d)
    @test flux_1d ≈ flux_2d[[1, 2, 4]]

    equations = CompressibleEulerEquations3D(1.4)
    u = SVector(1.1, -0.5, 2.34, 2.4, 5.5)

    orientations = [1, 2, 3]
    for orientation in orientations
        @test flux_hllc(u, u, orientation, equations) ≈ flux(u, orientation, equations)
    end

    normal_directions = [SVector(1.0, 0.0, 0.0),
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 0.0, 1.0),
        SVector(0.5, -0.5, 0.2),
        SVector(-1.2, 0.3, 1.4)]

    for normal_direction in normal_directions
        @test flux_hllc(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end
end

@testitem "Unit: Consistency check for Godunov flux" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Set up equations and dummy conservative variables state
    # Burgers' Equation

    equation = InviscidBurgersEquation1D()
    u_values = [SVector(42.0), SVector(-42.0)]

    orientations = [1]
    for orientation in orientations, u in u_values
        @test flux_godunov(u, u, orientation, equation) ≈ flux(u, orientation, equation)
    end

    # Linear Advection 1D
    equation = LinearScalarAdvectionEquation1D(-4.2)
    u = SVector(3.14159)

    orientations = [1]
    for orientation in orientations
        @test flux_godunov(u, u, orientation, equation) ≈ flux(u, orientation, equation)
    end

    # Linear Advection 2D
    equation = LinearScalarAdvectionEquation2D(-4.2, 2.4)
    u = SVector(3.14159)

    orientations = [1, 2]
    for orientation in orientations
        @test flux_godunov(u, u, orientation, equation) ≈ flux(u, orientation, equation)
    end

    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]

    for normal_direction in normal_directions
        @test flux_godunov(u, u, normal_direction, equation) ≈
              flux(u, normal_direction, equation)
    end

    # Linear Advection 3D
    equation = LinearScalarAdvectionEquation3D(-4.2, 2.4, 1.2)
    u = SVector(3.14159)

    orientations = [1, 2, 3]
    for orientation in orientations
        @test flux_godunov(u, u, orientation, equation) ≈ flux(u, orientation, equation)
    end

    normal_directions = [SVector(1.0, 0.0, 0.0),
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 0.0, 1.0),
        SVector(0.5, -0.5, 0.2),
        SVector(-1.2, 0.3, 1.4)]

    for normal_direction in normal_directions
        @test flux_godunov(u, u, normal_direction, equation) ≈
              flux(u, normal_direction, equation)
    end

    # Linearized Euler 2D
    equation = LinearizedEulerEquations2D(v_mean_global = (0.5, -0.7),
                                          c_mean_global = 1.1,
                                          rho_mean_global = 1.2)
    u_values = [SVector(1.0, 0.5, -0.7, 1.0),
        SVector(1.5, -0.2, 0.1, 5.0)]

    orientations = [1, 2]
    for orientation in orientations, u in u_values
        @test flux_godunov(u, u, orientation, equation) ≈ flux(u, orientation, equation)
    end

    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]

    for normal_direction in normal_directions, u in u_values
        @test flux_godunov(u, u, normal_direction, equation) ≈
              flux(u, normal_direction, equation)
    end
end

@testitem "Unit: Godunov flux for hyperbolic diffusion 2D with normal_direction" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    using LinearAlgebra: eigen, Diagonal
    # Compare with the exact upwind flux 0.5 * A_n * (u_ll + u_rr) - 0.5 * |A_n| * [[u]]
    # of the linear system, where |A_n| = V |Λ| V⁻¹ is computed via an eigendecomposition
    # of the flux Jacobian A_n.
    equations = HyperbolicDiffusionEquations2D(nu = 1.3, Lr = 0.7)
    u_ll = SVector(1.0, 0.3, -0.2)
    u_rr = SVector(0.5, -0.7, 0.4)
    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(-1.0, 0.0),
        SVector(0.0, -1.0),
        SVector(0.6, 0.8),
        SVector(-1.2, 0.3)]

    for normal_direction in normal_directions
        # The flux is linear, so its Jacobian is given by the fluxes of unit vectors
        A_n = hcat((flux(SVector(ntuple(i -> i == j ? 1.0 : 0.0, 3)), normal_direction,
                         equations) for j in 1:3)...)
        Λ, V = eigen(A_n)
        abs_A_n = real.(V * Diagonal(abs.(Λ)) / V)
        f_exact = 0.5 * A_n * (u_ll + u_rr) - 0.5 * abs_A_n * (u_rr - u_ll)
        @test flux_godunov(u_ll, u_rr, normal_direction, equations) ≈ f_exact
    end

    for orientation in 1:2
        unit_normal = SVector(ntuple(i -> i == orientation ? 1.0 : 0.0, 2))
        @test flux_godunov(u_ll, u_rr, unit_normal, equations) ≈
              flux_godunov(u_ll, u_rr, orientation, equations)
        @test flux_godunov(u_ll, u_rr, -unit_normal, equations) ≈
              -flux_godunov(u_rr, u_ll, orientation, equations)
    end
end

@testitem "Unit: Consistency check for entropy-conserving Burgers flux" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    equations = InviscidBurgersEquation1D()
    u_ll = SVector(2.0)
    u_rr = SVector(-1.0)

    for normal_direction in (SVector(1.0), SVector(-1.2))
        @test flux_ec(u_ll, u_rr, normal_direction, equations) ≈
              normal_direction[1] * flux_ec(u_ll, u_rr, 1, equations)
    end

    u = SVector(42.0)
    normal_direction = SVector(-1.2)
    @test flux_ec(u, u, normal_direction, equations) ≈
          flux(u, normal_direction, equations)
end

@testitem "Unit: Consistency check for Engquist-Osher flux" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Set up equations and dummy conservative variables state
    equation = InviscidBurgersEquation1D()
    u_values = [SVector(42.0), SVector(-42.0)]

    orientations = [1]
    for orientation in orientations, u in u_values
        @test Trixi.flux_engquist_osher(u, u, orientation, equation) ≈
              flux(u, orientation, equation)
    end

    equation = LinearScalarAdvectionEquation1D(-4.2)
    u = SVector(3.14159)

    orientations = [1]
    for orientation in orientations
        @test Trixi.flux_engquist_osher(u, u, orientation, equation) ≈
              flux(u, orientation, equation)
    end
end

@testitem "Unit: Consistency check for flux splittings: CEE 1D" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    equations = CompressibleEulerEquations1D(1.4)
    # subsonic and supersonic states with positive and negative velocities
    u_values = [prim2cons(SVector(1.1, 0.3, 2.1), equations),
        prim2cons(SVector(0.7, -0.4, 1.3), equations),
        prim2cons(SVector(1.0, 3.5, 0.5), equations),
        prim2cons(SVector(0.5, -2.8, 0.4), equations)]
    splittings = [splitting_steger_warming, splitting_vanleer_haenel,
        splitting_coirier_vanleer, splitting_lax_friedrichs,
        SplittingGlobalLaxFriedrichs(5.0)]

    orientation = 1
    for splitting in splittings, u in u_values
        fm, fp = splitting(u, orientation, equations)
        @test fm ≈ splitting(u, Val{:minus}(), orientation, equations)
        @test fp ≈ splitting(u, Val{:plus}(), orientation, equations)
        @test fm + fp ≈ flux(u, orientation, equations)
    end
end

@testitem "Unit: SplittingGlobalLaxFriedrichs" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    λ = 2.5
    splitting = SplittingGlobalLaxFriedrichs(λ)
    @test repr(splitting) == "SplittingGlobalLaxFriedrichs(2.5)"

    # The upwind flux of the splitting is the central flux plus global Lax-Friedrichs
    # dissipation
    flux_upwind = FluxUpwind(splitting)
    flux_dissipation = FluxPlusDissipation(flux_central, DissipationGlobalLaxFriedrichs(λ))

    equations = CompressibleEulerEquations2D(1.4)
    u_ll = prim2cons(SVector(1.1, 0.3, -0.2, 2.1), equations)
    u_rr = prim2cons(SVector(0.7, -0.4, 0.5, 1.3), equations)
    for orientation_or_normal_direction in (1, 2, SVector(0.6, -0.8), SVector(1.5, 2.0))
        fm, fp = splitting(u_ll, orientation_or_normal_direction, equations)
        @test fm ≈ splitting(u_ll, Val{:minus}(), orientation_or_normal_direction,
                        equations)
        @test fp ≈ splitting(u_ll, Val{:plus}(), orientation_or_normal_direction,
                             equations)
        @test fm + fp ≈ flux(u_ll, orientation_or_normal_direction, equations)
        @test flux_upwind(u_ll, u_rr, orientation_or_normal_direction, equations) ≈
              flux_dissipation(u_ll, u_rr, orientation_or_normal_direction, equations)
    end

    # The `orientation` and `normal_direction` versions are consistent for axis-aligned
    # normals
    for (orientation, normal_direction) in ((1, SVector(1.0, 0.0)), (2, SVector(0.0, 1.0)))
        fm, fp = splitting(u_ll, orientation, equations)
        fm_normal, fp_normal = splitting(u_ll, normal_direction, equations)
        @test fm ≈ fm_normal
        @test fp ≈ fp_normal
        # As for the other splittings, the dissipation is not scaled by the length of the
        # `normal_direction`
        fm_normal, fp_normal = splitting(u_ll, 2 * normal_direction, equations)
        @test fm_normal + fp_normal ≈ 2 * (fm + fp)
        @test fp_normal - fm_normal ≈ fp - fm
    end

    # No dissipation is added to the mean values of the acoustic perturbation equations
    equations = AcousticPerturbationEquations2D(v_mean_global = (0.5, 0.3),
                                                c_mean_global = 2.0,
                                                rho_mean_global = 0.9)
    u_ll = SVector(0.1, 0.3, 0.5, -0.2, -0.9, 2.0, 1.3)
    u_rr = SVector(0.2, 0.4, 0.6, -0.1, -1.2, 1.8, 1.4)
    for orientation_or_normal_direction in (1, 2, SVector(0.6, -0.8), SVector(1.5, 2.0))
        fm, fp = splitting(u_ll, orientation_or_normal_direction, equations)
        @test iszero(fm[4:7])
        @test iszero(fp[4:7])
        @test fm + fp ≈ flux(u_ll, orientation_or_normal_direction, equations)
        diss = DissipationGlobalLaxFriedrichs(λ)(u_ll, u_rr,
                                                 orientation_or_normal_direction,
                                                 equations)
        @test iszero(diss[4:7])
        @test flux_upwind(u_ll, u_rr, orientation_or_normal_direction, equations) ≈
              flux_dissipation(u_ll, u_rr, orientation_or_normal_direction, equations)
    end

    # The splitting is available for all equations implementing `flux`
    equations = LinearScalarAdvectionEquation1D(-1.5)
    u = SVector(0.7)
    fm, fp = splitting(u, 1, equations)
    @test fm ≈ 0.5 * (flux(u, 1, equations) - λ * u)
    @test fp ≈ 0.5 * (flux(u, 1, equations) + λ * u)
end

@testitem "Unit: SurfaceIntegralUpwind" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    surface_integral = SurfaceIntegralUpwind(splitting_steger_warming)
    @test surface_integral isa SurfaceIntegralStrongForm
    @test surface_integral isa SurfaceIntegralUpwind
    @test surface_integral.surface_flux isa FluxUpwind
    @test surface_integral.surface_flux.splitting === splitting_steger_warming
    @test !(SurfaceIntegralStrongForm(flux_lax_friedrichs) isa SurfaceIntegralUpwind)
end

@testitem "Unit: Flux consistency checks LinearElasticityEquations1D" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    rho = 7800.0 # kg/m³
    lambda = 9.3288e10
    mu = lambda
    equations = LinearElasticityEquations1D(rho = rho, mu = mu, lambda = lambda)

    u = SVector(1.42, 2.666)

    orientation = 1
    @test flux_central(u, u, orientation, equations) ≈
          flux(u, orientation, equations)

    @test flux_lax_friedrichs(u, u, orientation, equations) ≈
          flux(u, orientation, equations)

    @test flux_hll(u, u, orientation, equations) ≈
          flux(u, orientation, equations)
end

@testitem "Unit: Entropy and exact solution of LinearElasticityEquations1D" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    equations = LinearElasticityEquations1D(rho = 2.0, mu = 1.0, lambda = 3.0)
    orientation = 1

    u = SVector(1.42, 2.666)
    @test ForwardDiff.gradient(u -> entropy(u, equations), u) ≈
          cons2entropy(u, equations)
    @test entropy(u, equations) ≈ energy_total(u, equations)

    # The entropy flux of a linear system is `w' * f(u) / 2` with the entropy
    # variables `w`. Conservation of the entropy requires that its derivative
    # with respect to `u` equals `w' * f'(u)`.
    entropy_flux(u) = 0.5 * dot(cons2entropy(u, equations), flux(u, orientation, equations))
    flux_jacobian = ForwardDiff.jacobian(u -> flux(u, orientation, equations), u)
    @test ForwardDiff.gradient(entropy_flux, u) ≈
          flux_jacobian' * cons2entropy(u, equations)

    # `initial_condition_convergence_test` is an exact solution: u_t + f(u)_x = 0
    for (x, t) in ((0.1, 0.0), (0.37, 0.3), (0.8, 1.7))
        u_t = ForwardDiff.derivative(t -> initial_condition_convergence_test(SVector(x), t,
                                                                             equations),
                                     t)
        f_x = ForwardDiff.derivative(x -> flux(initial_condition_convergence_test(SVector(x),
                                                                                  t,
                                                                                  equations),
                                               orientation, equations), x)
        @test isapprox(u_t + f_x, zero(u_t); atol = 100 * eps())
    end
end

@testitem "Unit: Consistency check for `gradient_conservative` routine" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    # Set up conservative variables, equations
    u = [
        0.5011914484393387,
        0.8829127712445113,
        0.43024132987932817,
        0.7560616633050348
    ]

    equations = CompressibleEulerEquations2D(1.4)

    # Define wrapper function for pressure in order to call default implementation
    function pressure_test(u, equations)
        return pressure(u, equations)
    end

    @test Trixi.gradient_conservative(pressure_test, u, equations) ≈
          Trixi.gradient_conservative(pressure, u, equations)
end

@testitem "Unit: Equivalent Fluxes" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Set up equations and dummy conservative variables state
    # Burgers' Equation

    equation = InviscidBurgersEquation1D()
    u_values = [SVector(42.0), SVector(-42.0)]

    orientations = [1]
    for orientation in orientations, u in u_values
        @test flux_godunov(0.75 * u, u, orientation, equation) ≈
              Trixi.flux_engquist_osher(0.75 * u, u, orientation, equation)
    end

    # Linear Advection 1D
    equation = LinearScalarAdvectionEquation1D(-4.2)
    u = SVector(3.14159)

    orientations = [1]
    for orientation in orientations
        @test flux_godunov(0.5 * u, u, orientation, equation) ≈
              flux_lax_friedrichs(0.5 * u, u, orientation, equation)
        @test flux_godunov(2 * u, u, orientation, equation) ≈
              Trixi.flux_engquist_osher(2 * u, u, orientation, equation)
    end

    # Linear Advection 2D
    equation = LinearScalarAdvectionEquation2D(-4.2, 2.4)
    u = SVector(3.14159)

    orientations = [1, 2]
    for orientation in orientations
        @test flux_godunov(0.25 * u, u, orientation, equation) ≈
              flux_lax_friedrichs(0.25 * u, u, orientation, equation)
    end

    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]

    for normal_direction in normal_directions
        @test flux_godunov(3 * u, u, normal_direction, equation) ≈
              flux_lax_friedrichs(3 * u, u, normal_direction, equation)
    end

    # Linear Advection 3D
    equation = LinearScalarAdvectionEquation3D(-4.2, 2.4, 1.2)
    u = SVector(3.14159)

    orientations = [1, 2, 3]
    for orientation in orientations
        @test flux_godunov(1.5 * u, u, orientation, equation) ≈
              flux_lax_friedrichs(1.5 * u, u, orientation, equation)
    end

    normal_directions = [SVector(1.0, 0.0, 0.0),
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 0.0, 1.0),
        SVector(0.5, -0.5, 0.2),
        SVector(-1.2, 0.3, 1.4)]

    for normal_direction in normal_directions
        @test flux_godunov(1.3 * u, u, normal_direction, equation) ≈
              flux_lax_friedrichs(1.3 * u, u, normal_direction, equation)
    end
end

@testitem "Unit: Consistency check for LMARS flux" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    equations = CompressibleEulerEquations2D(1.4)
    flux_lmars = FluxLMARS(340)

    normal_directions = [SVector(1.0, 0.0),
        SVector(0.0, 1.0),
        SVector(0.5, -0.5),
        SVector(-1.2, 0.3)]
    orientations = [1, 2]
    u_values = [SVector(1.0, 0.5, -0.7, 1.0),
        SVector(1.5, -0.2, 0.1, 5.0)]

    for u in u_values, orientation in orientations
        @test flux_lmars(u, u, orientation, equations) ≈
              flux(u, orientation, equations)
    end

    for u in u_values, normal_direction in normal_directions
        @test flux_lmars(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end

    equations = CompressibleEulerEquations3D(1.4)
    normal_directions = [SVector(1.0, 0.0, 0.0),
        SVector(0.0, 1.0, 0.0),
        SVector(0.0, 0.0, 1.0),
        SVector(0.5, -0.5, 0.2),
        SVector(-1.2, 0.3, 1.4)]
    orientations = [1, 2, 3]
    u_values = [SVector(1.0, 0.5, -0.7, 0.1, 1.0),
        SVector(1.5, -0.2, 0.1, 0.2, 5.0)]

    for u in u_values, orientation in orientations
        @test flux_lmars(u, u, orientation, equations) ≈
              flux(u, orientation, equations)
    end

    for u in u_values, normal_direction in normal_directions
        @test flux_lmars(u, u, normal_direction, equations) ≈
              flux(u, normal_direction, equations)
    end
end

@testitem "Unit: FluxRotated vs. direct implementation" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @timed_testset "CompressibleEulerMulticomponentEquations2D" begin
        equations = CompressibleEulerMulticomponentEquations2D(gammas = (1.4, 1.4),
                                                               gas_constants = (0.4,
                                                                                0.4))
        normal_directions = [SVector(1.0, 0.0),
            SVector(0.0, 1.0),
            SVector(0.5, -0.5),
            SVector(-1.2, 0.3)]
        u_values = [SVector(0.1, -0.5, 1.0, 1.0, 2.0),
            SVector(-0.1, -0.3, 1.2, 1.3, 1.4)]

        f_std = flux
        f_rot = FluxRotated(f_std)
        println(typeof(f_std))
        println(typeof(f_rot))
        for u in u_values,
            normal_direction in normal_directions

            @test f_rot(u, normal_direction, equations) ≈
                  f_std(u, normal_direction, equations)
        end
    end

    @timed_testset "CompressibleEulerEquations2D" begin
        equations = CompressibleEulerEquations2D(1.4)
        normal_directions = [SVector(1.0, 0.0),
            SVector(0.0, 1.0),
            SVector(0.5, -0.5),
            SVector(-1.2, 0.3)]
        u_values = [SVector(1.0, 0.5, -0.7, 1.0),
            SVector(1.5, -0.2, 0.1, 5.0)]
        fluxes = [flux_central, flux_ranocha, flux_shima_etal, flux_kennedy_gruber,
            FluxLMARS(340), flux_hll, FluxHLL(min_max_speed_davis), flux_hlle,
            flux_hllc, flux_chandrashekar
        ]

        for f_std in fluxes
            f_rot = FluxRotated(f_std)
            for u_ll in u_values, u_rr in u_values,
                normal_direction in normal_directions

                @test f_rot(u_ll, u_rr, normal_direction, equations) ≈
                      f_std(u_ll, u_rr, normal_direction, equations)
            end
        end
    end

    @timed_testset "CompressibleEulerEquations3D" begin
        equations = CompressibleEulerEquations3D(1.4)
        normal_directions = [SVector(1.0, 0.0, 0.0),
            SVector(0.0, 1.0, 0.0),
            SVector(0.0, 0.0, 1.0),
            SVector(0.5, -0.5, 0.2),
            SVector(-1.2, 0.3, 1.4)]
        u_values = [SVector(1.0, 0.5, -0.7, 0.1, 1.0),
            SVector(1.5, -0.2, 0.1, 0.2, 5.0)]
        fluxes = [flux_central, flux_ranocha, flux_shima_etal, flux_kennedy_gruber,
            FluxLMARS(340), flux_hll, FluxHLL(min_max_speed_davis), flux_hlle,
            flux_hllc, flux_chandrashekar
        ]

        for f_std in fluxes
            f_rot = FluxRotated(f_std)
            for u_ll in u_values, u_rr in u_values,
                normal_direction in normal_directions

                @test f_rot(u_ll, u_rr, normal_direction, equations) ≈
                      f_std(u_ll, u_rr, normal_direction, equations)
            end
        end
    end

    @timed_testset "IdealGlmMhdEquations2D" begin
        equations = IdealGlmMhdEquations2D(1.4, 5.0) #= c_h =#
        normal_directions = [SVector(1.0, 0.0),
            SVector(0.0, 1.0),
            SVector(0.5, -0.5),
            SVector(-1.2, 0.3)]
        u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1, 0.0),
            SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2)]
        fluxes = [
            flux_central,
            flux_hindenlang_gassner,
            FluxHLL(min_max_speed_davis),
            flux_hlle
        ]

        for f_std in fluxes
            f_rot = FluxRotated(f_std)
            for u_ll in u_values, u_rr in u_values,
                normal_direction in normal_directions

                @test f_rot(u_ll, u_rr, normal_direction, equations) ≈
                      f_std(u_ll, u_rr, normal_direction, equations)
            end
        end
    end

    @timed_testset "IdealGlmMhdEquations3D" begin
        equations = IdealGlmMhdEquations3D(1.4, 5.0) #= c_h =#
        normal_directions = [SVector(1.0, 0.0, 0.0),
            SVector(0.0, 1.0, 0.0),
            SVector(0.0, 0.0, 1.0),
            SVector(0.5, -0.5, 0.2),
            SVector(-1.2, 0.3, 1.4)]
        u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1, 0.0),
            SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2)]
        fluxes = [
            flux_central,
            flux_hindenlang_gassner,
            FluxHLL(min_max_speed_davis),
            flux_hlle
        ]

        for f_std in fluxes
            f_rot = FluxRotated(f_std)
            for u_ll in u_values, u_rr in u_values,
                normal_direction in normal_directions

                @test f_rot(u_ll, u_rr, normal_direction, equations) ≈
                      f_std(u_ll, u_rr, normal_direction, equations)
            end
        end
    end
end

@testitem "Unit: DissipationMatrixWintersEtal entropy dissipation and consistency tests" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    equations = CompressibleEulerEquations1D(1.4)
    dissipation_matrix_winters_etal = DissipationMatrixWintersEtal()

    # test constant preservation and entropy dissipation vector
    u_ll = prim2cons(SVector(1, 0, 2.0), equations)
    u_rr = prim2cons(SVector(1.1, 0, 2.0), equations)
    v_ll = cons2entropy(u_ll, equations)
    v_rr = cons2entropy(u_rr, equations)
    @test norm(dissipation_matrix_winters_etal(u_ll, u_rr, SVector(1.0), equations)) <
          100 * eps()
    @test dot(v_ll - v_rr,
              dissipation_matrix_winters_etal(u_ll, u_rr, SVector(1.0), equations)) ≥ 0

    # test non-unit vector
    u_ll = prim2cons(SVector(rand(), randn(), rand()), equations)
    u_rr = prim2cons(SVector(rand(), randn(), rand()), equations)
    v_ll = cons2entropy(u_ll, equations)
    v_rr = cons2entropy(u_rr, equations)
    @test dot(v_ll - v_rr,
              dissipation_matrix_winters_etal(u_ll, u_rr, SVector(1.0), equations)) ≥ 0
    @test dissipation_matrix_winters_etal(u_ll, u_rr, SVector(0.1), equations) ≈
          0.1 * dissipation_matrix_winters_etal(u_ll, u_rr, SVector(1.0), equations)

    equations = CompressibleEulerEquations2D(1.4)

    # test that 2D flux is consistent with 1D matrix flux
    u_ll = prim2cons(SVector(1, 0.1, 0, 1.0), equations)
    u_rr = prim2cons(SVector(1.1, -0.2, 0, 2.0), equations)
    v_ll = cons2entropy(u_ll, equations)
    v_rr = cons2entropy(u_rr, equations)
    normal = SVector(1.0, 0.0)
    ids = [1, 2, 4] # indices of 1D variables/fluxes within the 2D solution
    @test dissipation_matrix_winters_etal(u_ll, u_rr, normal, equations)[ids] ≈
          dissipation_matrix_winters_etal(u_ll[ids], u_rr[ids],
                                          SVector(1.0),
                                          CompressibleEulerEquations1D(1.4))

    # test 2D entropy dissipation
    u_ll = prim2cons(SVector(1, 1, -3, 100.0), equations)
    u_rr = prim2cons(SVector(100, -2, 4, 1.0), equations)
    v_ll = cons2entropy(u_ll, equations)
    v_rr = cons2entropy(u_rr, equations)
    dissipation = dissipation_matrix_winters_etal(u_ll, u_rr, SVector(1.0, 1.0),
                                                  equations)
    @test dot(v_ll - v_rr, dissipation) ≥ 0

    # test non-unit vector
    normal_direction = SVector(1.0, 2.0)
    @test dissipation_matrix_winters_etal(u_ll, u_rr, normal_direction, equations) ≈
          norm(normal_direction) * dissipation_matrix_winters_etal(u_ll, u_rr,
                                          normal_direction / norm(normal_direction),
                                          equations)

    # test that 3D flux is consistent with 1D and 2D versions
    equations = CompressibleEulerEquations3D(1.4)
    dissipation_matrix_winters_etal = DissipationMatrixWintersEtal()

    # test for consistency with 1D and 2D flux
    u_ll = prim2cons(SVector(1, 0.1, 0, 0, 1.0), equations)
    u_rr = prim2cons(SVector(1.1, -0.2, 0, 0, 2.0), equations)
    v_ll = cons2entropy(u_ll, equations)
    v_rr = cons2entropy(u_rr, equations)
    dissipation_3d = dissipation_matrix_winters_etal(u_ll, u_rr, SVector(1.0, 0.0, 0.0),
                                                     equations)
    dissipation_1d = dissipation_matrix_winters_etal(u_ll[[1, 2, 5]], u_rr[[1, 2, 5]],
                                                     SVector(1.0),
                                                     CompressibleEulerEquations1D(1.4))
    @test dissipation_3d[[1, 2, 5]] ≈ dissipation_1d

    u_ll = prim2cons(SVector(1, 0.1, 0.2, 0, 1.0), equations)
    u_rr = prim2cons(SVector(1.1, -0.2, -0.3, 0, 2.0), equations)
    v_ll = cons2entropy(u_ll, equations)
    v_rr = cons2entropy(u_rr, equations)
    dissipation_3d = dissipation_matrix_winters_etal(u_ll, u_rr, SVector(1.0, 1.0, 0.0),
                                                     equations)
    dissipation_2d = dissipation_matrix_winters_etal(u_ll[[1, 2, 3, 5]],
                                                     u_rr[[1, 2, 3, 5]],
                                                     SVector(1.0, 1.0),
                                                     CompressibleEulerEquations2D(1.4))
    @test dissipation_3d[[1, 2, 3, 5]] ≈ dissipation_2d

    # test 3D entropy dissipation
    u_ll = prim2cons(SVector(1, 0.1, 0.2, 0.3, 1.0), equations)
    u_rr = prim2cons(SVector(1.1, -0.2, -0.3, 0.4, 2.0), equations)
    v_ll = cons2entropy(u_ll, equations)
    v_rr = cons2entropy(u_rr, equations)
    dissipation_3d = dissipation_matrix_winters_etal(u_ll, u_rr, SVector(1.0, 2.0, 3.0),
                                                     equations)
    @test dot(v_ll - v_rr, dissipation_3d) ≥ 0

    # test non-unit vector
    normal_direction = SVector(1.0, 2.0, 3.0)
    @test dissipation_matrix_winters_etal(u_ll, u_rr, normal_direction, equations) ≈
          norm(normal_direction) * dissipation_matrix_winters_etal(u_ll, u_rr,
                                          normal_direction / norm(normal_direction),
                                          equations)
end

@testitem "Unit: Equivalent Wave Speed Estimates" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @timed_testset "Linearized Euler 3D" begin
        equations = LinearizedEulerEquations3D(v_mean_global = (0.42, 0.37, 0.7),
                                               c_mean_global = 1.0,
                                               rho_mean_global = 1.0)

        normal_x = SVector(1.0, 0.0, 0.0)
        normal_y = SVector(0.0, 1.0, 0.0)
        normal_z = SVector(0.0, 0.0, 1.0)

        u_ll = SVector(0.3, 0.5, -0.7, 0.1, 1.0)
        u_rr = SVector(0.5, -0.2, 0.1, 0.2, 5.0)

        @test all(isapprox(x, y)
                  for (x, y) in zip(max_abs_speed_naive(u_ll, u_rr, 1, equations),
                                    max_abs_speed_naive(u_ll, u_rr, normal_x,
                                                        equations)))
        @test all(isapprox(x, y)
                  for (x, y) in zip(max_abs_speed_naive(u_ll, u_rr, 2, equations),
                                    max_abs_speed_naive(u_ll, u_rr, normal_y,
                                                        equations)))
        @test all(isapprox(x, y)
                  for (x, y) in zip(max_abs_speed_naive(u_ll, u_rr, 3, equations),
                                    max_abs_speed_naive(u_ll, u_rr, normal_z,
                                                        equations)))

        @test all(isapprox(x, y)
                  for (x, y) in zip(min_max_speed_naive(u_ll, u_rr, 1, equations),
                                    min_max_speed_naive(u_ll, u_rr, normal_x,
                                                        equations)))
        @test all(isapprox(x, y)
                  for (x, y) in zip(min_max_speed_naive(u_ll, u_rr, 2, equations),
                                    min_max_speed_naive(u_ll, u_rr, normal_y,
                                                        equations)))
        @test all(isapprox(x, y)
                  for (x, y) in zip(min_max_speed_naive(u_ll, u_rr, 3, equations),
                                    min_max_speed_naive(u_ll, u_rr, normal_z,
                                                        equations)))

        @test all(isapprox(x, y)
                  for (x, y) in zip(min_max_speed_davis(u_ll, u_rr, 1, equations),
                                    min_max_speed_davis(u_ll, u_rr, normal_x,
                                                        equations)))
        @test all(isapprox(x, y)
                  for (x, y) in zip(min_max_speed_davis(u_ll, u_rr, 2, equations),
                                    min_max_speed_davis(u_ll, u_rr, normal_y,
                                                        equations)))
        @test all(isapprox(x, y)
                  for (x, y) in zip(min_max_speed_davis(u_ll, u_rr, 3, equations),
                                    min_max_speed_davis(u_ll, u_rr, normal_z,
                                                        equations)))
    end

    @timed_testset "IdealGlmMhdEquations2D" begin
        equations = IdealGlmMhdEquations2D(1.4, 5.0) #= c_h =#

        normal_directions = (SVector(1.0, 0.0), SVector(0.0, 1.0))

        # Different left and right states are required since the estimates
        # coincide for `u_ll == u_rr`
        u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1, 0.0),
            SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2),
            SVector(0.8, 1.3, 0.9, -0.3, 4.0, 0.5, 0.3, -0.4, 0.1)]

        for min_max_speed in (min_max_speed_naive, min_max_speed_davis),
            u_ll in u_values, u_rr in u_values

            for orientation in 1:2
                @test all(isapprox(x, y)
                          for (x, y) in zip(min_max_speed(u_ll, u_rr, orientation,
                                                          equations),
                                            min_max_speed(u_ll, u_rr,
                                                          normal_directions[orientation],
                                                          equations)))
            end

            # The estimates scale linearly with the (positive) length of the normal
            normal_direction = SVector(-1.2, 0.3)
            @test all(isapprox(x, 2.5 * y)
                      for (x, y) in zip(min_max_speed(u_ll, u_rr, 2.5 * normal_direction,
                                                      equations),
                                        min_max_speed(u_ll, u_rr, normal_direction,
                                                      equations)))
        end
    end

    @timed_testset "IdealGlmMhdEquations3D" begin
        equations = IdealGlmMhdEquations3D(1.4, 5.0) #= c_h =#

        normal_directions = (SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0),
                             SVector(0.0, 0.0, 1.0))

        # Different left and right states are required since the estimates
        # coincide for `u_ll == u_rr`
        u_values = [SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1, 0.0),
            SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2),
            SVector(0.8, 1.3, 0.9, -0.3, 4.0, 0.5, 0.3, -0.4, 0.1)]

        for min_max_speed in (min_max_speed_naive, min_max_speed_davis),
            u_ll in u_values, u_rr in u_values

            for orientation in 1:3
                @test all(isapprox(x, y)
                          for (x, y) in zip(min_max_speed(u_ll, u_rr, orientation,
                                                          equations),
                                            min_max_speed(u_ll, u_rr,
                                                          normal_directions[orientation],
                                                          equations)))
            end

            # The estimates scale linearly with the (positive) length of the normal
            normal_direction = SVector(-1.2, 0.3, 0.7)
            @test all(isapprox(x, 2.5 * y)
                      for (x, y) in zip(min_max_speed(u_ll, u_rr, 2.5 * normal_direction,
                                                      equations),
                                        min_max_speed(u_ll, u_rr, normal_direction,
                                                      equations)))
        end
    end

    @timed_testset "Maxwell 1D" begin
        equations = MaxwellEquations1D()

        u_values_left = [SVector(1.0, 0.0),
            SVector(0.0, 1.0),
            SVector(0.5, -0.5),
            SVector(-1.2, 0.3)]

        u_values_right = [SVector(1.0, 0.0),
            SVector(0.0, 1.0),
            SVector(0.5, -0.5),
            SVector(-1.2, 0.3)]
        for u_ll in u_values_left, u_rr in u_values_right
            @test all(isapprox(x, y)
                      for (x, y) in zip(min_max_speed_naive(u_ll, u_rr, 1, equations),
                                        min_max_speed_davis(u_ll, u_rr, 1, equations)))
        end
    end
end

@testitem "Unit: Equivalent Wave Speed Estimates: max_abs_speed(naive)" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    @timed_testset "AcousticPerturbationEquations2D" begin
        equations = AcousticPerturbationEquations2D(v_mean_global = (0.5, 0.3),
                                                    c_mean_global = 2.0,
                                                    rho_mean_global = 0.9)

        v1_prime_ll_rr = SVector(0.1, 0.2)
        v2_prime_ll_rr = SVector(0.3, 0.4)
        p_prime_scaled_ll_rr = SVector(0.5, 0.6)
        v1_mean_ll_rr = SVector(-0.2, -0.1)
        v2_mean_ll_rr = SVector(-0.9, -1.2)
        c_mean = 2.0 # Same for both to get same wave speed estimates
        rho_mean_ll_rr = SVector(1.3, 1.4)

        u_ll = SVector(v1_prime_ll_rr[1], v2_prime_ll_rr[1], p_prime_scaled_ll_rr[1],
                       v1_mean_ll_rr[1], v2_mean_ll_rr[1], c_mean, rho_mean_ll_rr[1])

        u_rr = SVector(v1_prime_ll_rr[2], v2_prime_ll_rr[2], p_prime_scaled_ll_rr[2],
                       v1_mean_ll_rr[2], v2_mean_ll_rr[2], c_mean, rho_mean_ll_rr[2])

        for orientation in [1, 2]
            @test max_abs_speed_naive(u_ll, u_rr, orientation, equations) ≈
                  max_abs_speed(u_ll, u_rr, orientation, equations)
        end

        normal_directions = [SVector(1.0, 0.0, 0.0),
            SVector(0.0, 1.0, 0.0),
            SVector(0.0, 0.0, 1.0),
            SVector(0.5, -0.5, 0.2),
            SVector(-1.2, 0.3, 1.4)]

        for normal_direction in normal_directions
            @test max_abs_speed_naive(u_ll, u_rr, normal_direction, equations) ≈
                  max_abs_speed(u_ll, u_rr, normal_direction, equations)
        end
    end

    @timed_testset "CompressibleEulerEquations1D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = CompressibleEulerEquations1D(gamma)

            p_rho_ratio = 42.0

            rho_ll_rr = SVector(2.0, 1.0)
            v_ll_rr = SVector(0.1, 0.2)
            p_ll_rr = SVector(p_rho_ratio * rho_ll_rr[1], p_rho_ratio * rho_ll_rr[2])

            u_ll = prim2cons(SVector(rho_ll_rr[1], v_ll_rr[1], p_ll_rr[1]), equations)
            u_rr = prim2cons(SVector(rho_ll_rr[2], v_ll_rr[2], p_ll_rr[2]), equations)

            @test max_abs_speed_naive(u_ll, u_rr, 1, equations) ≈
                  max_abs_speed(u_ll, u_rr, 1, equations)
        end
    end

    @timed_testset "Passive tracer equations" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            flow_equations = CompressibleEulerEquations1D(gamma)
            equations = PassiveTracerEquations(flow_equations, n_tracers = 2)

            p_rho_ratio = 42.0
            xi1_ll, xi1_rr = 0.1, 0.2
            xi2_ll, xi2_rr = 0.3, 0.4

            rho_ll_rr = SVector(2.0, 1.0)
            v_ll_rr = SVector(0.1, 0.2)
            p_ll_rr = SVector(p_rho_ratio * rho_ll_rr[1], p_rho_ratio * rho_ll_rr[2])

            u_ll = prim2cons(SVector(rho_ll_rr[1], v_ll_rr[1], p_ll_rr[1], xi1_ll,
                                     xi2_ll), equations)
            u_rr = prim2cons(SVector(rho_ll_rr[2], v_ll_rr[2], p_ll_rr[2], xi1_rr,
                                     xi2_rr), equations)

            @test max_abs_speed_naive(u_ll, u_rr, 1, equations) ≈
                  max_abs_speed_naive(u_ll, u_rr, 1, flow_equations)
            @test max_abs_speed(u_ll, u_rr, 1, equations) ≈
                  max_abs_speed(Trixi.flow_variables(u_ll, equations),
                                Trixi.flow_variables(u_rr, equations), 1,
                                flow_equations)
        end
    end

    @timed_testset "CompressibleEulerEquations2D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = CompressibleEulerEquations2D(gamma)

            p_rho_ratio = 27.0

            rho_ll_rr = SVector(2.0, 1.0)
            v1_ll_rr = SVector(0.1, 0.2)
            v2_ll_rr = SVector(0.4, 0.3)
            p_ll_rr = SVector(p_rho_ratio * rho_ll_rr[1], p_rho_ratio * rho_ll_rr[2])

            u_ll = prim2cons(SVector(rho_ll_rr[1], v1_ll_rr[1], v2_ll_rr[1],
                                     p_ll_rr[1]), equations)
            u_rr = prim2cons(SVector(rho_ll_rr[2], v1_ll_rr[2], v2_ll_rr[2],
                                     p_ll_rr[2]), equations)

            for orientation in [1, 2]
                @test max_abs_speed_naive(u_ll, u_rr, orientation, equations) ≈
                      max_abs_speed(u_ll, u_rr, orientation, equations)
            end

            normal_directions = [SVector(1.0, 0.0),
                SVector(0.0, 1.0),
                SVector(0.5, -0.5),
                SVector(-1.2, 0.3)]

            for normal_direction in normal_directions
                @test max_abs_speed_naive(u_ll, u_rr, normal_direction, equations) ≈
                      max_abs_speed(u_ll, u_rr, normal_direction, equations)
            end
        end
    end

    @timed_testset "CompressibleEulerEquations3D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = CompressibleEulerEquations3D(gamma)

            p_rho_ratio = 11.0

            rho_ll_rr = SVector(1.0, 2.0)
            v1_ll_rr = SVector(0.1, 0.2)
            v2_ll_rr = SVector(0.4, 0.3)
            v3_ll_rr = SVector(0.9, 0.8)
            p_ll_rr = SVector(p_rho_ratio * rho_ll_rr[1], p_rho_ratio * rho_ll_rr[2])

            u_ll = prim2cons(SVector(rho_ll_rr[1],
                                     v1_ll_rr[1], v2_ll_rr[1], v3_ll_rr[1],
                                     p_ll_rr[1]), equations)
            u_rr = prim2cons(SVector(rho_ll_rr[2],
                                     v1_ll_rr[2], v2_ll_rr[2], v3_ll_rr[2],
                                     p_ll_rr[2]), equations)

            for orientation in [1, 2, 3]
                @test max_abs_speed_naive(u_ll, u_rr, orientation, equations) ≈
                      max_abs_speed(u_ll, u_rr, orientation, equations)
            end

            normal_directions = [SVector(1.0, 0.0, 0.0),
                SVector(0.0, 1.0, 0.0),
                SVector(0.0, 0.0, 1.0),
                SVector(0.5, -0.5, 0.2),
                SVector(-1.2, 0.3, 1.4)]

            for normal_direction in normal_directions
                @test max_abs_speed_naive(u_ll, u_rr, normal_direction, equations) ≈
                      max_abs_speed(u_ll, u_rr, normal_direction, equations)
            end
        end
    end

    @timed_testset "CompressibleEulerMulticomponentEquations1D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = CompressibleEulerMulticomponentEquations1D(gammas = (gamma,
                                                                             gamma),
                                                                   gas_constants = (0.5,
                                                                                    0.4))

            p_rho_ratio = 42.0

            rho1_ll_rr = SVector(2.0, 1.0)
            rho2_ll_rr = SVector(2.0, 1.0)
            v_ll_rr = SVector(0.1, 0.2)
            p_ll_rr = SVector(p_rho_ratio * rho1_ll_rr[1], p_rho_ratio * rho1_ll_rr[2])

            u_ll = prim2cons(SVector(v_ll_rr[1], p_ll_rr[1], rho1_ll_rr[1],
                                     rho2_ll_rr[1]), equations)
            u_rr = prim2cons(SVector(v_ll_rr[2], p_ll_rr[2], rho1_ll_rr[2],
                                     rho2_ll_rr[2]), equations)

            @test max_abs_speed_naive(u_ll, u_rr, 1, equations) ≈
                  max_abs_speed(u_ll, u_rr, 1, equations)
        end
    end

    @timed_testset "CompressibleEulerMulticomponentEquations2D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = CompressibleEulerMulticomponentEquations2D(gammas = (gamma,
                                                                             gamma),
                                                                   gas_constants = (0.5,
                                                                                    0.6))

            p_rho_ratio = 27.0

            rho1_ll_rr = SVector(2.0, 1.0)
            rho2_ll_rr = SVector(2.0, 1.0)
            v1_ll_rr = SVector(0.1, 0.2)
            v2_ll_rr = SVector(0.4, 0.3)
            p_ll_rr = SVector(p_rho_ratio * rho1_ll_rr[1], p_rho_ratio * rho1_ll_rr[2])

            u_ll = prim2cons(SVector(v1_ll_rr[1], v2_ll_rr[1], p_ll_rr[1],
                                     rho1_ll_rr[1], rho2_ll_rr[1]), equations)
            u_rr = prim2cons(SVector(v1_ll_rr[2], v2_ll_rr[2], p_ll_rr[2],
                                     rho1_ll_rr[2], rho2_ll_rr[2]), equations)

            for orientation in [1, 2]
                @test max_abs_speed_naive(u_ll, u_rr, orientation, equations) ≈
                      max_abs_speed(u_ll, u_rr, orientation, equations)
            end

            @test max_abs_speed_naive(u_ll, u_rr, 1, equations) ≈
                  max_abs_speed_naive(u_ll, u_rr, SVector(1.0, 0.0), equations)
            @test max_abs_speed_naive(u_ll, u_rr, 2, equations) ≈
                  max_abs_speed_naive(u_ll, u_rr, SVector(0.0, 1.0), equations)
        end
    end

    @timed_testset "CompressibleEulerEquationsQuasi1D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = CompressibleEulerEquationsQuasi1D(gamma)

            p_rho_ratio = 11.0

            rho_ll_rr = SVector(1.0, 2.0)
            v_ll_rr = SVector(0.1, 0.2)
            a_ll_rr = SVector(0.3, 0.4)
            p_ll_rr = SVector(p_rho_ratio * rho_ll_rr[1], p_rho_ratio * rho_ll_rr[2])

            u_ll = prim2cons(SVector(rho_ll_rr[1], v_ll_rr[1], p_ll_rr[1], a_ll_rr[1]),
                             equations)
            u_rr = prim2cons(SVector(rho_ll_rr[2], v_ll_rr[2], p_ll_rr[2], a_ll_rr[2]),
                             equations)

            @test max_abs_speed_naive(u_ll, u_rr, 1, equations) ≈
                  max_abs_speed(u_ll, u_rr, 1, equations)

            @test u_ll ≈ entropy2cons(cons2entropy(u_ll, equations), equations)
        end
    end

    @timed_testset "IdealGlmMhdEquations1D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = IdealGlmMhdEquations1D(gamma)

            rho = 42.0
            v1_ll_rr = SVector(0.1, 0.2)
            v2_ll_rr = SVector(0.2, 0.1)
            v3 = 0.0
            p = 0.4
            B1 = 1.01
            B2 = -0.3
            B3 = 0.5

            u_ll = prim2cons(SVector(rho, v1_ll_rr[1], v2_ll_rr[1], v3, p, B1, B2, B3),
                             equations)

            u_rr = prim2cons(SVector(rho, v1_ll_rr[2], v2_ll_rr[2], v3, p, B1, B2, B3),
                             equations)

            @test max_abs_speed_naive(u_ll, u_rr, 1, equations) ≈
                  max_abs_speed(u_ll, u_rr, 1, equations)
        end
    end

    @timed_testset "IdealGlmMhdEquations2D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = IdealGlmMhdEquations2D(gamma)

            rho = 42.0
            v1_ll_rr = SVector(0.1, 0.2)
            v2_ll_rr = SVector(0.2, 0.1)
            v3 = 0.0
            p = 0.4
            B1 = 1.01
            B2 = -0.3
            B3 = 0.5
            psi = 0.1

            u_ll = prim2cons(SVector(rho, v1_ll_rr[1], v2_ll_rr[1], v3, p, B1, B2, B3,
                                     psi), equations)

            u_rr = prim2cons(SVector(rho, v1_ll_rr[2], v2_ll_rr[2], v3, p, B1, B2, B3,
                                     psi), equations)

            for orientation in [1, 2]
                @test max_abs_speed_naive(u_ll, u_rr, orientation, equations) ≈
                      max_abs_speed(u_ll, u_rr, orientation, equations)
            end

            normal_directions = [SVector(1.0, 0.0),
                SVector(0.0, 1.0),
                SVector(0.5, -0.5),
                SVector(-1.2, 0.3)]

            for normal_direction in normal_directions
                @test max_abs_speed_naive(u_ll, u_rr, normal_direction, equations) ≈
                      max_abs_speed(u_ll, u_rr, normal_direction, equations)
            end
        end
    end

    @timed_testset "IdealGlmMhdEquations3D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = IdealGlmMhdEquations3D(gamma)

            rho = 42.0
            v1 = 0.0
            v2_ll_rr = SVector(0.2, 0.1)
            v3_ll_rr = SVector(0.1, 0.2)
            p = 0.4
            B1 = 1.01
            B2 = -0.3
            B3 = 0.5
            psi = 0.1

            u_ll = prim2cons(SVector(rho, v1, v2_ll_rr[1], v3_ll_rr[1], p, B1, B2, B3,
                                     psi), equations)

            u_rr = prim2cons(SVector(rho, v1, v2_ll_rr[2], v3_ll_rr[2], p, B1, B2, B3,
                                     psi), equations)

            for orientation in [1, 2, 3]
                @test max_abs_speed_naive(u_ll, u_rr, orientation, equations) ≈
                      max_abs_speed(u_ll, u_rr, orientation, equations)
            end

            normal_directions = [SVector(1.0, 0.0, 0.0),
                SVector(0.0, 1.0, 0.0),
                SVector(0.0, 0.0, 1.0),
                SVector(0.5, -0.5, 0.2),
                SVector(-1.2, 0.3, 1.4)]

            for normal_direction in normal_directions
                @test max_abs_speed_naive(u_ll, u_rr, normal_direction, equations) ≈
                      max_abs_speed(u_ll, u_rr, normal_direction, equations)
            end
        end
    end

    @timed_testset "IdealGlmMhdMulticomponentEquations1D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = IdealGlmMhdMulticomponentEquations1D(gammas = (gamma,
                                                                       gamma),
                                                             gas_constants = (0.5,
                                                                              0.4))

            rho1_ll_rr = SVector(2.0, 1.0)
            rho2_ll_rr = SVector(2.0, 1.0)
            v1_ll_rr = SVector(0.1, 0.2)
            v2_ll_rr = SVector(0.2, 0.1)
            v3 = 0.0
            p = 0.4
            B1 = 1.01
            B2 = -0.3
            B3 = 0.5

            u_ll = prim2cons(SVector(v1_ll_rr[1], v2_ll_rr[1], v3, p, B1, B2, B3,
                                     rho1_ll_rr[1], rho2_ll_rr[1]), equations)
            u_rr = prim2cons(SVector(v1_ll_rr[2], v2_ll_rr[2], v3, p, B1, B2, B3,
                                     rho1_ll_rr[2], rho2_ll_rr[2]), equations)

            @test max_abs_speed_naive(u_ll, u_rr, 1, equations) ≈
                  max_abs_speed(u_ll, u_rr, 1, equations)
        end
    end

    @timed_testset "IdealGlmMhdMulticomponentEquations2D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = IdealGlmMhdMulticomponentEquations2D(gammas = (gamma,
                                                                       gamma),
                                                             gas_constants = (0.5,
                                                                              0.4))

            rho1_ll_rr = SVector(0.5, 0.5)
            rho2_ll_rr = SVector(0.5, 0.5)
            v1_ll_rr = SVector(0.1, 0.2)
            v2_ll_rr = SVector(0.2, 0.1)
            v3 = 0.0
            p = 0.4
            B1 = 1.1
            B2 = -0.3
            B3 = 0.4
            psi = 0.1

            u_ll = prim2cons(SVector(v1_ll_rr[1], v2_ll_rr[1], v3, p, B1, B2, B3, psi,
                                     rho1_ll_rr[1], rho2_ll_rr[1]), equations)
            u_rr = prim2cons(SVector(v1_ll_rr[2], v2_ll_rr[2], v3, p, B1, B2, B3, psi,
                                     rho1_ll_rr[2], rho2_ll_rr[2]), equations)

            for orientation in [1, 2]
                @test max_abs_speed_naive(u_ll, u_rr, orientation, equations) ≈
                      max_abs_speed(u_ll, u_rr, orientation, equations)
            end
        end
    end

    @timed_testset "IdealGlmMhdMultiIonEquations2D" begin
        equations = IdealGlmMhdMultiIonEquations2D(gammas = (1.4, 1.667),
                                                   charge_to_mass = (1.0, 2.0))

        B1 = 1.1
        B2 = -0.3
        B3 = 0.4
        rho1_ll_rr = SVector(0.5, 0.5)
        rho2_ll_rr = SVector(0.5, 0.5)
        vx1_ll_rr = SVector(0.1, 0.1)
        vx2_ll_rr = SVector(0.2, 0.2)
        vy1_ll_rr = SVector(0.3, 0.3)
        vy2_ll_rr = SVector(0.4, 0.4)
        vz1 = 0.0
        vz2 = 0.0
        p1 = 0.4
        p2 = 0.4
        psi = 0.1

        u_ll = prim2cons(SVector(B1, B2, B3, rho1_ll_rr[1], rho2_ll_rr[1],
                                 vx1_ll_rr[1], vy1_ll_rr[1], vx2_ll_rr[1], vy2_ll_rr[1],
                                 vz1, vz2, p1, p2, psi), equations)

        u_rr = prim2cons(SVector(B1, B2, B3, rho1_ll_rr[2], rho2_ll_rr[2],
                                 vx1_ll_rr[2], vy1_ll_rr[2], vx2_ll_rr[2], vy2_ll_rr[2],
                                 vz1, vz2, p1, p2, psi), equations)

        for orientation in [1, 2]
            @test max_abs_speed_naive(u_ll, u_rr, orientation, equations) ≈
                  max_abs_speed(u_ll, u_rr, orientation, equations)
        end

        normal_directions = [SVector(1.0, 0.0), SVector(0.0, 1.0), SVector(0.5, -0.5)]
        for normal_direction in normal_directions
            @test max_abs_speed_naive(u_ll, u_rr, normal_direction, equations) ≈
                  max_abs_speed(u_ll, u_rr, normal_direction, equations)
        end
    end

    @timed_testset "IdealGlmMhdMultiIonEquations3D" begin
        equations = IdealGlmMhdMultiIonEquations3D(gammas = (1.4, 1.667),
                                                   charge_to_mass = (1.0, 2.0))

        B1 = 1.1
        B2 = -0.3
        B3 = 0.4
        rho1_ll_rr = SVector(0.5, 0.5)
        rho2_ll_rr = SVector(0.5, 0.5)
        vx1_ll_rr = SVector(0.1, 0.1)
        vx2_ll_rr = SVector(0.2, 0.2)
        vy1_ll_rr = SVector(0.3, 0.3)
        vy2_ll_rr = SVector(0.4, 0.4)
        vz1_ll_rr = SVector(0.5, 0.5)
        vz2_ll_rr = SVector(0.6, 0.6)
        p1 = 0.4
        p2 = 0.4
        psi = 0.1

        u_ll = prim2cons(SVector(B1, B2, B3, rho1_ll_rr[1], rho2_ll_rr[1],
                                 vx1_ll_rr[1], vy1_ll_rr[1], vx2_ll_rr[1], vy2_ll_rr[1],
                                 vz1_ll_rr[1], vz2_ll_rr[1], p1, p2, psi), equations)

        u_rr = prim2cons(SVector(B1, B2, B3, rho1_ll_rr[2], rho2_ll_rr[2],
                                 vx1_ll_rr[2], vy1_ll_rr[2], vx2_ll_rr[2], vy2_ll_rr[2],
                                 vz1_ll_rr[2], vz2_ll_rr[2], p1, p2, psi), equations)

        for orientation in [1, 2, 3]
            @test max_abs_speed_naive(u_ll, u_rr, orientation, equations) ≈
                  max_abs_speed(u_ll, u_rr, orientation, equations)
        end

        normal_directions = [SVector(1.0, 0.0, 0.0),
            SVector(0.0, 1.0, 0.0),
            SVector(0.0, 0.0, 1.0),
            SVector(0.5, -0.5, 0.2),
            SVector(-1.2, 0.3, 1.4)]

        for normal_direction in normal_directions
            @test max_abs_speed_naive(u_ll, u_rr, normal_direction, equations) ≈
                  max_abs_speed(u_ll, u_rr, normal_direction, equations)
        end
    end

    @timed_testset "PolytropicEulerEquations2D" begin
        for gamma in [1.4, 5 / 3, 7 / 5]
            equations = PolytropicEulerEquations2D(gamma, gamma * 0.72)

            rho_ll_rr = SVector(2.0, 2.0)
            v1_ll_rr = SVector(0.1, 0.2)
            v2_ll_rr = SVector(0.4, 0.3)

            u_ll = prim2cons(SVector(rho_ll_rr[1], v1_ll_rr[1], v2_ll_rr[1]), equations)
            u_rr = prim2cons(SVector(rho_ll_rr[2], v1_ll_rr[2], v2_ll_rr[2]), equations)

            for orientation in [1, 2]
                @test max_abs_speed_naive(u_ll, u_rr, orientation, equations) ≈
                      max_abs_speed(u_ll, u_rr, orientation, equations)
            end

            normal_directions = [SVector(1.0, 0.0),
                SVector(0.0, 1.0),
                SVector(0.5, -0.5),
                SVector(-1.2, 0.3)]

            for normal_direction in normal_directions
                @test max_abs_speed_naive(u_ll, u_rr, normal_direction, equations) ≈
                      max_abs_speed(u_ll, u_rr, normal_direction, equations)
            end
        end
    end
end

@testsnippet NormalDirectionTests begin
    # Test cases for methods with a `normal_direction`, e.g., wave speed estimates and
    # numerical fluxes. These are used on curvilinear meshes, where the
    # `normal_direction` is not normalized but contains the surface scaling.
    # Each test case contains `equations`, three different states `u_values`, and the
    # numerical fluxes to test for these `equations`. We use different states since
    # many bugs are invisible for `u_ll == u_rr`.
    function normal_direction_test_cases()
        test_cases = Any[]

        equations = CompressibleEulerEquations1D(1.4)
        push!(test_cases,
              (; equations,
               u_values = [prim2cons(SVector(1.0, 0.3, 2.0), equations),
                   prim2cons(SVector(0.5, -0.7, 0.4), equations),
                   prim2cons(SVector(1.7, 1.2, 1.1), equations)],
               fluxes = [flux_central, flux_lax_friedrichs, flux_hllc, flux_ranocha,
                   flux_ranocha_turbo, DissipationMatrixWintersEtal(),
                   FluxPlusDissipation(flux_ranocha, DissipationMatrixWintersEtal())]))

        equations = InviscidBurgersEquation1D()
        push!(test_cases,
              (; equations,
               u_values = [SVector(1.0), SVector(-0.4), SVector(2.2)],
               fluxes = [flux_central, flux_lax_friedrichs, flux_ec]))

        # Primitive variables: rho, v1, p, a
        equations = CompressibleEulerEquationsQuasi1D(1.4)
        push!(test_cases,
              (; equations,
               u_values = [prim2cons(SVector(1.0, 0.3, 2.0, 0.8), equations),
                   prim2cons(SVector(0.5, -0.7, 0.4, 1.2), equations),
                   prim2cons(SVector(1.7, 1.2, 1.1, 0.5), equations)],
               fluxes = [flux_central, flux_lax_friedrichs, flux_chan_etal,
                   flux_nonconservative_chan_etal]))

        euler_fluxes = [flux_central, flux_lax_friedrichs,
            flux_hll, FluxRotated(flux_hll), FluxHLL(min_max_speed_naive), flux_hlle,
            flux_hllc, FluxLMARS(340.0),
            flux_ranocha, flux_ranocha_turbo, DissipationMatrixWintersEtal(),
            FluxPlusDissipation(flux_ranocha, DissipationMatrixWintersEtal()),
            flux_shima_etal, flux_shima_etal_turbo,
            flux_chandrashekar, flux_kennedy_gruber]

        equations = CompressibleEulerEquations2D(1.4)
        push!(test_cases,
              (; equations,
               u_values = [prim2cons(SVector(1.0, 0.3, -0.2, 2.0), equations),
                   prim2cons(SVector(0.5, -0.7, 0.4, 0.4), equations),
                   prim2cons(SVector(1.7, 1.2, 0.9, 1.1), equations)],
               fluxes = [euler_fluxes; FluxUpwind(splitting_lax_friedrichs);
                         FluxUpwind(splitting_vanleer_haenel);
                         FluxUpwind(splitting_drikakis_tsangaris);
                         FluxUpwind(SplittingGlobalLaxFriedrichs(3.0))]))

        equations = CompressibleEulerEquations3D(1.4)
        push!(test_cases,
              (; equations,
               u_values = [prim2cons(SVector(1.0, 0.3, -0.2, 0.1, 2.0), equations),
                   prim2cons(SVector(0.5, -0.7, 0.4, -0.6, 0.4), equations),
                   prim2cons(SVector(1.7, 1.2, 0.9, 0.3, 1.1), equations)],
               fluxes = euler_fluxes))

        # Primitive variables: v1, v2, p, rho1, rho2
        equations = CompressibleEulerMulticomponentEquations2D(gammas = (1.4, 1.648),
                                                               gas_constants = (0.287,
                                                                                1.578))
        push!(test_cases,
              (; equations,
               u_values = [prim2cons(SVector(0.3, -0.2, 2.0, 0.6, 0.4), equations),
                   prim2cons(SVector(-0.7, 0.4, 0.4, 0.1, 0.4), equations),
                   prim2cons(SVector(1.2, 0.9, 1.1, 1.2, 0.5), equations)],
               fluxes = [flux_central, flux_lax_friedrichs,
                   FluxLaxFriedrichs(max_abs_speed_naive), flux_ranocha,
                   FluxRotated(flux_ranocha)]))

        equations = PolytropicEulerEquations2D(1.4, 0.72)
        push!(test_cases,
              (; equations,
               u_values = [prim2cons(SVector(1.0, 0.3, -0.2), equations),
                   prim2cons(SVector(0.5, -0.7, 0.4), equations),
                   prim2cons(SVector(1.7, 1.2, 0.9), equations)],
               fluxes = [flux_central, flux_lax_friedrichs, flux_hll,
                   FluxHLL(min_max_speed_naive), flux_winters_etal]))

        # Thermodynamic variables: V, v1, v2, T
        eos = VanDerWaals(; a = 10, b = 0.01, R = 287, gamma = 1.4)
        equations = NonIdealCompressibleEulerEquations2D(eos)
        push!(test_cases,
              (; equations,
               u_values = [thermo2cons(SVector(2.0, 0.1, 0.2, 10.0), equations),
                   thermo2cons(SVector(2.5, -0.3, 0.1, 8.0), equations),
                   thermo2cons(SVector(1.5, 0.4, -0.6, 12.0), equations)],
               fluxes = [flux_central, flux_lax_friedrichs, flux_hll,
                   flux_terashima_etal, flux_central_terashima_etal]))

        tracer_fluxes = [flux_central, flux_lax_friedrichs,
            FluxTracerEquationsCentral(flux_ranocha),
            FluxTracerEquationsUpwind(flux_ranocha),
            FluxTracerEquationsUpwind(flux_lax_friedrichs)]

        # Primitive variables: rho, v1, v2, p, chi_1, chi_2
        equations = PassiveTracerEquations(CompressibleEulerEquations2D(1.4),
                                           n_tracers = 2)
        push!(test_cases,
              (; equations,
               u_values = [prim2cons(SVector(1.0, 0.3, -0.2, 2.0, 0.1, 0.7), equations),
                   prim2cons(SVector(0.5, -0.7, 0.4, 0.4, 0.5, 0.2), equations),
                   prim2cons(SVector(1.7, 1.2, 0.9, 1.1, 0.9, 0.4), equations)],
               fluxes = tracer_fluxes))

        # Primitive variables: rho, v1, v2, v3, p, chi_1, chi_2
        equations = PassiveTracerEquations(CompressibleEulerEquations3D(1.4),
                                           n_tracers = 2)
        push!(test_cases,
              (; equations,
               u_values = [prim2cons(SVector(1.0, 0.3, -0.2, 0.1, 2.0, 0.1, 0.7),
                                     equations),
                   prim2cons(SVector(0.5, -0.7, 0.4, -0.6, 0.4, 0.5, 0.2), equations),
                   prim2cons(SVector(1.7, 1.2, 0.9, 0.3, 1.1, 0.9, 0.4), equations)],
               fluxes = tracer_fluxes))

        mhd_fluxes = [flux_central, flux_lax_friedrichs,
            flux_hll, FluxRotated(flux_hll), FluxHLL(min_max_speed_naive), flux_hlle,
            flux_hindenlang_gassner,
            flux_nonconservative_powell, flux_nonconservative_powell_local_symmetric]
        for equations in (IdealGlmMhdEquations2D(1.4, 5.0),
                          IdealGlmMhdEquations3D(1.4, 5.0))
            fluxes = copy(mhd_fluxes)
            if ndims(equations) == 2
                push!(fluxes, flux_nonconservative_powell_local_jump)
            end
            push!(test_cases,
                  (; equations,
                   u_values = [prim2cons(SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1,
                                                 0.0),
                                         equations),
                       prim2cons(SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2),
                                 equations),
                       prim2cons(SVector(0.8, 1.3, 0.9, -0.3, 4.0, 0.5, 0.3, -0.4, 0.1),
                                 equations)],
                   fluxes))
        end

        multiion_fluxes = [flux_central, flux_lax_friedrichs,
            FluxLaxFriedrichs(max_abs_speed_naive), flux_ruedaramirez_etal,
            flux_nonconservative_ruedaramirez_etal,
            DissipationLaxFriedrichsEntropyVariables(),
            FluxPlusDissipation(flux_ruedaramirez_etal,
                                DissipationLaxFriedrichsEntropyVariables())]
        # The default `initial_c_h = NaN` would result in `NaN`s in the fluxes
        for equations in (IdealGlmMhdMultiIonEquations2D(gammas = (1.4, 1.667),
                                                         charge_to_mass = (1.0, 2.0),
                                                         initial_c_h = 0.5),
                          IdealGlmMhdMultiIonEquations3D(gammas = (1.4, 1.667),
                                                         charge_to_mass = (1.0, 2.0),
                                                         initial_c_h = 0.5))
            fluxes = copy(multiion_fluxes)
            if ndims(equations) == 2
                push!(fluxes, flux_nonconservative_central)
            end
            # Primitive variables: B1, B2, B3, (rho, v1, v2, v3, p) for each ion, psi
            push!(test_cases,
                  (; equations,
                   u_values = [prim2cons(SVector(1.1, -0.3, 0.4, 0.5, 0.1, 0.3, 0.0, 0.4,
                                                 0.7, -0.2, 0.4, 0.1, 0.6, 0.1), equations),
                       prim2cons(SVector(0.2, 0.5, -0.1, 1.2, -0.4, 0.2, 0.3, 1.1,
                                         0.3, 0.6, -0.5, 0.2, 0.9, -0.2), equations),
                       prim2cons(SVector(-0.6, 0.1, 0.3, 0.8, 0.7, -0.6, 0.1, 0.5,
                                         1.4, 0.2, 0.1, -0.3, 0.3, 0.05), equations)],
                   fluxes))
        end

        equations = LinearizedEulerEquations2D(v_mean_global = (0.5, -0.3),
                                               c_mean_global = 1.2,
                                               rho_mean_global = 0.9)
        push!(test_cases,
              (; equations,
               u_values = [SVector(0.3, 0.5, -0.7, 1.0),
                   SVector(0.5, -0.2, 0.1, 5.0),
                   SVector(-0.4, 0.8, 0.3, 0.2)],
               fluxes = [flux_central, flux_lax_friedrichs, flux_hll,
                   FluxHLL(min_max_speed_naive), flux_godunov]))

        equations = LinearizedEulerEquations3D(v_mean_global = (0.42, 0.37, -0.7),
                                               c_mean_global = 1.0,
                                               rho_mean_global = 1.0)
        push!(test_cases,
              (; equations,
               u_values = [SVector(0.3, 0.5, -0.7, 0.1, 1.0),
                   SVector(0.5, -0.2, 0.1, 0.2, 5.0),
                   SVector(-0.4, 0.8, 0.3, -0.6, 0.2)],
               fluxes = [flux_central, flux_lax_friedrichs, flux_hll,
                   FluxHLL(min_max_speed_naive)]))

        # Variables: v1_prime, v2_prime, p_prime_scaled, v1_mean, v2_mean, c_mean,
        # rho_mean
        equations = AcousticPerturbationEquations2D(v_mean_global = (0.5, 0.3),
                                                    c_mean_global = 2.0,
                                                    rho_mean_global = 0.9)
        push!(test_cases,
              (; equations,
               u_values = [SVector(0.1, 0.3, 0.5, -0.2, -0.9, 2.0, 1.3),
                   SVector(0.2, 0.4, 0.6, 0.6, -1.2, 1.5, 1.4),
                   SVector(-0.3, 0.1, 0.2, 0.1, 0.4, 0.8, 0.7)],
               fluxes = [flux_central, flux_lax_friedrichs,
                   DissipationLocalLaxFriedrichs()]))

        for equations in (LinearScalarAdvectionEquation2D(0.3, -0.7),
                          LinearScalarAdvectionEquation3D(0.3, -0.7, 0.4))
            push!(test_cases,
                  (; equations,
                   u_values = [SVector(1.0), SVector(-0.4), SVector(2.2)],
                   fluxes = [flux_central, flux_lax_friedrichs, flux_godunov]))
        end

        equations = HyperbolicDiffusionEquations2D()
        push!(test_cases,
              (; equations,
               u_values = [SVector(1.0, 0.3, -0.2),
                   SVector(0.5, -0.7, 0.4),
                   SVector(1.7, 1.2, 0.9)],
               fluxes = [flux_central, flux_lax_friedrichs, flux_godunov]))

        return test_cases
    end

    # A non-axis-aligned `normal_direction` with non-unit length
    function oblique_normal_direction(equations)
        if ndims(equations) == 1
            return SVector(-1.2)
        elseif ndims(equations) == 2
            return SVector(-1.2, 0.3)
        else
            return SVector(-1.2, 0.3, 0.7)
        end
    end

    # Return all specialized methods of the callable objects in `functions` defined in
    # Trixi.jl that take the arguments `(u_ll, u_rr, normal_direction, equations)`
    # (or `(u, normal_direction, equations)` for `n_args = 3`).
    # This skips only generic fallbacks for all `equations` or all equations in a given
    # number of dimensions, but not methods for families of equations such as
    # `AbstractIdealGlmMhdMultiIonEquations`.
    # Note that this uses some Julia internals (`method.sig` etc.) since there is no
    # public API to inspect method signatures.
    generic_equations_types = (Any, Trixi.AbstractEquations, Trixi.AbstractEquations{1},
                               Trixi.AbstractEquations{2}, Trixi.AbstractEquations{3})
    function specialized_normal_direction_methods(functions; n_args = 4)
        found_methods = Set{Method}()
        for f in functions, method in methods(f)
            parentmodule(method) === Trixi || continue
            # The first parameter is the type of the callable object itself
            parameters = Base.unwrap_unionall(method.sig).parameters
            length(parameters) == n_args + 1 || continue
            direction_type, equations_type = parameters[end - 1], parameters[end]
            direction_type isa Type && direction_type <: Integer && continue
            equations_type isa TypeVar && (equations_type = equations_type.ub)
            any(==(equations_type), generic_equations_types) && continue
            push!(found_methods, method)
        end
        return found_methods
    end

    # Check that all methods found by `specialized_normal_direction_methods` are
    # covered by the tests. Otherwise, print an informative error message since new
    # methods must be added manually to `normal_direction_test_cases`.
    function test_all_methods_tested(found_methods, tested_methods)
        untested_methods = setdiff(found_methods, tested_methods)
        if !isempty(untested_methods)
            message = """The following methods with a `normal_direction` are not tested.
                      Add the corresponding equations (and numerical fluxes) to
                      `normal_direction_test_cases` in `test/test_unit.jl`. New callable
                      flux or dissipation types must also be added to `numerical_fluxes`
                      in the test item "Unit: Numerical fluxes with normal_direction"."""
            @error message untested_methods=collect(untested_methods)
        end
        @test isempty(untested_methods)
    end
end

@testitem "Unit: Wave speed estimates with normal_direction" setup=[
    Setup,
    UnitTests,
    NormalDirectionTests
] tags=[:misc_part1] begin
    # Wave speed estimates with a `normal_direction` must
    # - agree with the `orientation` methods for axis-aligned unit normals,
    # - be homogeneous of degree one in the `normal_direction`, i.e., scale linearly
    #   with its (positive) length, and
    # - be consistent under reflection, i.e., flipping the `normal_direction` and
    #   swapping the left and right states.
    estimates = (max_abs_speed_naive, max_abs_speed,
                 min_max_speed_naive, min_max_speed_davis, min_max_speed_einfeldt)

    # The estimates are either scalars (`max_abs_speed`) or tuples (`min_max_speed`).
    # Thus, we compare them via `all(isapprox.(x, y))`, which handles both cases.
    tested_methods = Set{Method}()
    for test_case in normal_direction_test_cases(), estimate in estimates
        (; equations, u_values) = test_case
        normal_direction = oblique_normal_direction(equations)
        u = first(u_values)
        signature = Tuple{typeof(u), typeof(u), typeof(normal_direction),
                          typeof(equations)}
        hasmethod(estimate, signature) || continue
        push!(tested_methods, which(estimate, signature))
        # In 1D, `max_abs_speed` with a `normal_direction` falls back to
        # `max_abs_speed_naive` and does not agree with specialized `orientation`
        # methods of `max_abs_speed`.
        check_orientation = hasmethod(estimate,
                                      Tuple{typeof(u), typeof(u), Int,
                                            typeof(equations)}) &&
                            !(ndims(equations) == 1 && estimate === max_abs_speed)

        @testset "$(nameof(typeof(equations))), $(nameof(estimate))" begin
            for u_ll in u_values, u_rr in u_values
                if check_orientation
                    for orientation in 1:ndims(equations)
                        unit_normal = SVector(ntuple(i -> i == orientation ? 1.0 : 0.0,
                                                     ndims(equations)))
                        @test all(isapprox.(estimate(u_ll, u_rr, unit_normal, equations),
                                            estimate(u_ll, u_rr, orientation, equations)))
                    end
                end

                for factor in (2.5, 0.1)
                    @test all(isapprox.(estimate(u_ll, u_rr, factor * normal_direction,
                                                 equations),
                                        factor .*
                                        estimate(u_ll, u_rr, normal_direction, equations)))
                end

                speeds = estimate(u_ll, u_rr, normal_direction, equations)
                speeds_reflected = estimate(u_rr, u_ll, -normal_direction, equations)
                if speeds isa Tuple # (λ_min, λ_max)
                    @test all(isapprox.(speeds,
                                        (-speeds_reflected[2], -speeds_reflected[1])))
                else # λ_max
                    @test speeds ≈ speeds_reflected
                end
            end
        end
    end

    # Make sure that every specialized method of the wave speed estimates with a
    # `normal_direction` defined in Trixi.jl is tested above. If this test fails
    # after adding a new method, add the corresponding equations to
    # `normal_direction_test_cases`.
    found_methods = specialized_normal_direction_methods(estimates)
    test_all_methods_tested(found_methods, tested_methods)

    # Positive control: make sure that the method introspection above still works
    # and does not skip all methods silently
    known_method = which(max_abs_speed_naive,
                         Tuple{SVector{4, Float64}, SVector{4, Float64},
                               SVector{2, Float64}, CompressibleEulerEquations2D{Float64}})
    @test known_method in found_methods
end

@testitem "Unit: Numerical fluxes with normal_direction" setup=[
    Setup,
    UnitTests,
    NormalDirectionTests
] tags=[:misc_part1] begin
    # Numerical fluxes with a `normal_direction` must be homogeneous of degree one in
    # the `normal_direction`, i.e., scale linearly with its (positive) length.
    # This also applies to nonconservative fluxes and dissipation operators.
    # We use an absolute tolerance since some of them vanish, e.g., dissipation
    # operators for `u_ll == u_rr`. Since `isapprox` sets the default `rtol` to zero
    # if `atol` is given, we specify `rtol` as well.
    tested_methods = Set{Method}()
    for test_case in normal_direction_test_cases(), numerical_flux in test_case.fluxes
        (; equations, u_values) = test_case
        normal_direction = oblique_normal_direction(equations)
        u = first(u_values)
        push!(tested_methods,
              which(numerical_flux,
                    Tuple{typeof(u), typeof(u), typeof(normal_direction),
                          typeof(equations)}))

        @testset "$(nameof(typeof(equations))), $(numerical_flux)" begin
            for u_ll in u_values, u_rr in u_values, factor in (2.5, 0.1)
                @test isapprox(numerical_flux(u_ll, u_rr, factor * normal_direction,
                                              equations),
                               factor * numerical_flux(u_ll, u_rr, normal_direction,
                                              equations),
                               atol = 1.0e-14, rtol = 1.0e-12)
            end
        end
    end

    # Make sure that every specialized method of the numerical fluxes with a
    # `normal_direction` defined in Trixi.jl is tested above. If this test fails
    # after adding a new method, add the corresponding numerical flux or equations to
    # `normal_direction_test_cases`. We check all exported numerical fluxes
    # `flux_*` and instances of callable types with specialized methods.
    # Note that methods of callable types can only be found via instances of these
    # types. Thus, new callable flux or dissipation types with specialized methods
    # (as well as non-exported numerical fluxes) must be added to the list below.
    numerical_fluxes = Any[getfield(Trixi, name)
                           for name in names(Trixi)
                           if startswith(string(name), "flux_")]
    append!(numerical_fluxes,
            [FluxLMARS(340.0), FluxTracerEquationsCentral(flux_central),
                FluxTracerEquationsUpwind(flux_central), DissipationMatrixWintersEtal(),
                DissipationLocalLaxFriedrichs(),
                DissipationLaxFriedrichsEntropyVariables()])
    found_methods = specialized_normal_direction_methods(numerical_fluxes)
    test_all_methods_tested(found_methods, tested_methods)

    # Positive control: make sure that the method introspection above still works
    # and does not skip all methods silently
    known_method = which(flux_ranocha,
                         Tuple{SVector{4, Float64}, SVector{4, Float64},
                               SVector{2, Float64}, CompressibleEulerEquations2D{Float64}})
    @test known_method in found_methods

    # The physical flux with a `normal_direction` must be the corresponding linear
    # combination of the fluxes in the coordinate directions. This implies that it
    # scales correctly with the `normal_direction` and agrees with the `orientation`
    # methods for axis-aligned unit normals.
    tested_methods_flux = Set{Method}()
    for test_case in normal_direction_test_cases()
        (; equations, u_values) = test_case
        normal_direction = oblique_normal_direction(equations)
        push!(tested_methods_flux,
              which(flux,
                    Tuple{eltype(u_values), typeof(normal_direction),
                          typeof(equations)}))

        @testset "$(nameof(typeof(equations))), flux" begin
            for u in u_values
                @test isapprox(flux(u, normal_direction, equations),
                               sum(normal_direction[orientation] *
                                   flux(u, orientation, equations)
                                   for orientation in 1:ndims(equations)),
                               atol = 1.0e-14, rtol = 1.0e-12)
            end
        end
    end

    # Make sure that every specialized method of `flux` with a `normal_direction`
    # defined in Trixi.jl is tested above, and check the method introspection
    found_methods_flux = specialized_normal_direction_methods((flux,), n_args = 3)
    test_all_methods_tested(found_methods_flux, tested_methods_flux)
    known_method = which(flux,
                         Tuple{SVector{4, Float64}, SVector{2, Float64},
                               CompressibleEulerEquations2D{Float64}})
    @test known_method in found_methods_flux
end

@testitem "Unit: IdealGlmMhdMultiIon pressure" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # The pressure must be consistent with `cons2prim` and `prim2cons`, in particular
    # for a non-zero divergence cleaning field `psi`.
    # Primitive variables: B1, B2, B3, (rho, v1, v2, v3, p) for each species, psi
    prim = SVector(1.1, -0.3, 0.4,
                   0.5, 0.1, 0.3, -0.2, 0.4,
                   1.2, -0.2, 0.4, 0.6, 0.7,
                   0.8, 0.3, -0.5, 0.1, 1.3,
                   0.6)
    p_expected = SVector(0.4, 0.7, 1.3)
    for equations in (IdealGlmMhdMultiIonEquations2D(gammas = (1.4, 1.667, 1.6),
                                                     charge_to_mass = (1.0, 2.0, 3.0)),
                      IdealGlmMhdMultiIonEquations3D(gammas = (1.4, 1.667, 1.6),
                                                     charge_to_mass = (1.0, 2.0, 3.0)))
        u = prim2cons(prim, equations)
        p = pressure(u, equations)
        @test p ≈ p_expected
        @test p ≈ SVector(ntuple(k -> Trixi.get_component(k, cons2prim(u, equations),
                                                      equations)[5],
                             Val(ncomponents(equations))))
    end
end

@testitem "Unit: SimpleKronecker" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    N = 3

    NDIMS = 2
    r, s = StartUpDG.nodes(Quad(), N)
    V = StartUpDG.vandermonde(Quad(), N, r, s)
    r1D = StartUpDG.nodes(Line(), N)
    V1D = StartUpDG.vandermonde(Line(), N, r1D)

    x = r + s
    V_kron = Trixi.SimpleKronecker(NDIMS, V1D, eltype(x))

    b = similar(x)
    b_kron = similar(x)
    Trixi.mul!(b, V, x)
    Trixi.mul!(b_kron, V_kron, x)
    @test b ≈ b_kron
end

@testitem "Unit: SummationByPartsOperators + StartUpDG" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    global D = derivative_operator(SummationByPartsOperators.MattssonNordström2004(),
                                   derivative_order = 1,
                                   accuracy_order = 4,
                                   xmin = 0.0, xmax = 1.0,
                                   N = 10)
    dg = DGMulti(polydeg = 3, element_type = Quad(), approximation_type = D)

    @test StartUpDG.inverse_trace_constant(dg.basis) ≈ 50.8235294117647
end

@testitem "Unit: FDSBP on TreeMesh with quadrature not exact for constants" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    # A function space SBP operator on the nodes -1, 0, 1 that is exact for span{1, exp}.
    # Since this space does not contain the identity, the quadrature is not exact for
    # constants: the weights sum up to 2 sinh(1) instead of the length 2 of the interval.
    nodes = [-1.0, 0.0, 1.0]
    weights = [(exp(1) - 1) / 2, sinh(1), (1 - exp(-1)) / 2]
    Q = [-0.5 0.5 0.0; -0.5 0.0 0.5; 0.0 -0.5 0.5]
    D = SummationByPartsOperators.MatrixDerivativeOperator(-1.0, 1.0, nodes, weights,
                                                           Q ./ weights, 1, nothing)
    @test sum(weights) ≈ 2 * sinh(1)
    @test D * exp.(nodes) ≈ exp.(nodes)
    @test Trixi.reference_length(D) == 2

    solver = FDSBP(D, surface_integral = SurfaceIntegralStrongForm(flux_lax_friedrichs),
                   volume_integral = VolumeIntegralStrongForm())

    # Linear advection with a solution in the function space in each coordinate direction,
    # so the spatial semidiscretization is exact on a single cell of length 2.
    for ndims in 1:3
        advection_velocity = ntuple(_ -> 1.0, ndims)
        equations = ndims == 1 ? LinearScalarAdvectionEquation1D(advection_velocity...) :
                    ndims == 2 ? LinearScalarAdvectionEquation2D(advection_velocity...) :
                    LinearScalarAdvectionEquation3D(advection_velocity...)
        initial_condition = (x, t, equations) -> SVector(exp(sum(x) - ndims * t))
        mesh = TreeMesh(ntuple(_ -> -1.0, ndims), ntuple(_ -> 1.0, ndims),
                        initial_refinement_level = 0, periodicity = false)
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions = BoundaryConditionDirichlet(initial_condition))

        node_coordinates = semi.cache.elements.node_coordinates
        @test sort(unique(node_coordinates)) ≈ nodes

        u = compute_coefficients(0.0, semi)
        du = similar(u)
        Trixi.rhs_hyperbolic!(du, u, semi, 0.0)
        @test du ≈ -ndims * u
    end
end

@testitem "Unit: 1D non-periodic DGMultiMesh" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # checks whether or not boundary faces are initialized correctly for DGMultiMesh in 1D
    dg = DGMulti(polydeg = 1, element_type = Line(), approximation_type = Polynomial(),
                 surface_integral = SurfaceIntegralWeakForm(flux_central),
                 volume_integral = VolumeIntegralFluxDifferencing(flux_central))
    cells_per_dimension = (1,)
    mesh = DGMultiMesh(dg, cells_per_dimension, periodicity = false)

    @test mesh.boundary_faces[:entire_boundary] == [1, 2]
end

@testitem "Unit: DGMultiMesh mesh file with approximation type" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # The approximation type is stored in the mesh file to reconstruct the `RefElemData`
    # with the correct nodes when loading the mesh
    for (element_type, approximation_type) in ((Tri(), Polynomial()),
                                               (Tri(), SBP()),
                                               (Quad(), SBP()),
                                               (Quad(), GaussSBP()),
                                               (Tri(), SBP{Trixi.StartUpDG.Hicken}()),
                                               (Tri(),
                                                SBP{Trixi.StartUpDG.Kubatko{Trixi.StartUpDG.LegendreFaceNodes}}()))
        dg = DGMulti(polydeg = 3, element_type = element_type,
                     approximation_type = approximation_type)
        approximation_type_str = Trixi.get_approximation_type_string(dg.basis.approximation_type)
        approximation_type_loaded = Trixi.get_approximation_type_from_string(approximation_type_str)
        basis_loaded = DGMultiBasis(element_type, 3;
                                    approximation_type = approximation_type_loaded)
        @test basis_loaded.rst == dg.basis.rst

        mesh = DGMultiMesh(dg, (2, 2))
        mesh_file = Trixi.save_mesh_file(mesh, dg.basis, mktempdir())
        mesh_loaded = Trixi.load_mesh_serial(mesh_file, RealT = Float64)
        @test mesh_loaded.md.xyz == mesh.md.xyz
        @test all(map(isapprox, mesh_loaded.md.xyzq, mesh.md.xyzq))
        @test mesh_loaded.md.J ≈ mesh.md.J
    end

    @test_throws ArgumentError Trixi.get_approximation_type_from_string("Unknown")
end

@testitem "Unit: is_github_url" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # The `GITHUB_TOKEN` used by `Trixi.download` must only be sent to GitHub
    @test Trixi.is_github_url("https://github.com/trixi-framework/Trixi.jl")
    @test Trixi.is_github_url("https://raw.githubusercontent.com/foo/bar/baz.txt")
    @test Trixi.is_github_url("https://gist.githubusercontent.com/foo/bar/raw/baz.txt")
    @test Trixi.is_github_url("http://GitHub.com:443/foo?a=b#c")

    @test !Trixi.is_github_url("https://github.com@evil.com/foo")
    @test !Trixi.is_github_url("https://gist.github.com.example.com/foo")
    @test !Trixi.is_github_url("https://example.com/github.com/foo")
    @test !Trixi.is_github_url("https://user@example.com/foo")
    @test !Trixi.is_github_url("https://trixi-framework.github.io/assets/foo.txt")
    @test !Trixi.is_github_url("/local/path/to/file.txt")
end

@testitem "Unit: PERK Single p2 Constructors" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    path_coeff_file = mktempdir()
    Trixi.download("https://gist.githubusercontent.com/DanielDoehring/8db0808b6f80e59420c8632c0d8e2901/raw/39aacf3c737cd642636dd78592dbdfe4cb9499af/MonCoeffsS6p2.txt",
                   joinpath(path_coeff_file, "gamma_6.txt"))

    ode_algorithm = Trixi.PairedExplicitRK2(6, path_coeff_file)

    # Deterministic parts of the Butcher tableau (default `bS = 1` and `cS = 0.5`)
    @test isapprox(ode_algorithm.c, range(0, 0.5, length = 6); atol = 1e-14)
    @test ode_algorithm.b1 == 0
    @test ode_algorithm.bS == 1
    @test isapprox(transpose(ode_algorithm.a_matrix),
                   [0.12405417889682908 0.07594582110317093
                    0.16178873711001726 0.13821126288998273
                    0.16692313960864164 0.2330768603913584
                    0.12281292901258256 0.37718707098741744], atol = 1e-13)

    Trixi.download("https://gist.githubusercontent.com/DanielDoehring/c7a89eaaa857e87dde055f78eae9b94a/raw/2937f8872ffdc08e0dcf444ee35f9ebfe18735b0/Spectrum_2D_IsentropicVortex_CEE.txt",
                   joinpath(path_coeff_file, "spectrum_2d.txt"))

    eig_vals = readdlm(joinpath(path_coeff_file, "spectrum_2d.txt"), ComplexF64)
    tspan = (0.0, 1.0)
    ode_algorithm = Trixi.PairedExplicitRK2(12, tspan, vec(eig_vals))

    # The coefficients are computed by a bisection combined with an optimization of the
    # stability polynomial. Thus, the results depend on round-off, e.g., on the CPU
    # architecture. Thus, we use tolerances of 1e-7 for these quantities. We also check
    # properties of the Butcher tableau that hold up to machine precision by construction.
    @test isapprox(ode_algorithm.c, range(0, 0.5, length = 12); atol = 1e-14)
    @test ode_algorithm.b1 == 0
    @test ode_algorithm.bS == 1
    @test isapprox(ode_algorithm.dt_opt, 0.6250278064981103; atol = 1e-7)
    @test all(>=(0), ode_algorithm.a_matrix)
    @test isapprox(ode_algorithm.a_matrix[1, :] + ode_algorithm.a_matrix[2, :],
                   ode_algorithm.c[3:end]; atol = 1e-14)
    @test isapprox(transpose(ode_algorithm.a_matrix),
                   [0.06453812656711647 0.02637096434197444
                    0.09470601372274887 0.041657622640887494
                    0.12332877820069793 0.058489403617483886
                    0.14987015032771522 0.07740257694501203
                    0.1734211495362651 0.0993061231910076
                    0.19261978147948638 0.1255620367023318
                    0.20523340226247055 0.1584029613738931
                    0.20734890429023528 0.20174200480067384
                    0.1913514234997008 0.26319403104575373
                    0.13942836392866081 0.3605716360713392], atol = 1e-7)
end

@testitem "Unit: PERK Single p3 Constructors" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    path_coeff_file = mktempdir()
    Trixi.download("https://gist.githubusercontent.com/warisa-r/0796db36abcd5abe735ac7eebf41b973/raw/32889062fd5dcf7f450748f4f5f0797c8155a18d/a_8_8.txt",
                   joinpath(path_coeff_file, "a_8.txt"))

    ode_algorithm = Trixi.PairedExplicitRK3(8, path_coeff_file)

    # Deterministic parts of the Butcher tableau (default `cS2 = 1`)
    c_expected = [0, 0.2, 0.4, 0.6, 0.8, 1, 1, 0.5]
    @test isapprox(ode_algorithm.c, c_expected; atol = 1e-14)
    @test isapprox(transpose(ode_algorithm.a_matrix),
                   [0.3355167784195604 0.06448322158043965
                    0.4965349205803965 0.10346507941960345
                    0.6496890792935297 0.15031092070647037
                    0.789172498521197 0.21082750147880308
                    0.7522972036571336 0.2477027963428664
                    0.31192569908571666 0.18807430091428337], atol = 1e-13)

    Trixi.download("https://gist.githubusercontent.com/DanielDoehring/c7a89eaaa857e87dde055f78eae9b94a/raw/2937f8872ffdc08e0dcf444ee35f9ebfe18735b0/Spectrum_2D_IsentropicVortex_CEE.txt",
                   joinpath(path_coeff_file, "spectrum_2d.txt"))

    eig_vals = readdlm(joinpath(path_coeff_file, "spectrum_2d.txt"), ComplexF64)
    tspan = (0.0, 1.0)
    ode_algorithm = Trixi.PairedExplicitRK3(8, tspan, vec(eig_vals))

    # The coefficients depend on round-off, see the comment in the test of the
    # second-order method above. We also check the third-order condition.
    @test isapprox(ode_algorithm.c, c_expected; atol = 1e-14)
    @test isapprox(ode_algorithm.dt_opt, 0.3911191849038005; atol = 1e-7)
    @test all(>=(0), ode_algorithm.a_matrix)
    @test isapprox(ode_algorithm.a_matrix[1, :] + ode_algorithm.a_matrix[2, :],
                   ode_algorithm.c[3:end]; atol = 1e-14)
    @test isapprox(4 * ode_algorithm.a_matrix[2, end] + ode_algorithm.a_matrix[2, end - 1],
                   1; atol = 1e-14)
    @test isapprox(transpose(ode_algorithm.a_matrix),
                   [0.3359188409372204 0.0640811590627796
                    0.49546129071748163 0.10453870928251836
                    0.6479106760193197 0.15208932398068034
                    0.7874547514258144 0.21254524857418558
                    0.7518593997208064 0.24814060027919357
                    0.31203515006979843 0.1879648499302016], atol = 1e-7)
end

@testitem "Unit: PERK Single p4 Constructors" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    path_coeff_file = mktempdir()
    Trixi.download("https://gist.githubusercontent.com/DanielDoehring/c7a89eaaa857e87dde055f78eae9b94a/raw/2937f8872ffdc08e0dcf444ee35f9ebfe18735b0/Spectrum_2D_IsentropicVortex_CEE.txt",
                   joinpath(path_coeff_file, "spectrum_2d.txt"))

    eig_vals = readdlm(joinpath(path_coeff_file, "spectrum_2d.txt"), ComplexF64)
    tspan = (0.0, 1.0)
    ode_algorithm = Trixi.PairedExplicitRK4(8, tspan, vec(eig_vals))

    # Deterministic parts of the Butcher tableau (default `cS3 = 1`). The columns of
    # `a_matrix_constant` must sum to the last three entries of `c`.
    @test isapprox(ode_algorithm.c,
                   [0, 1, 1, 1, 1, 0.479274057836310, 0.5 + sqrt(3) / 6, 0.5 - sqrt(3) / 6];
                   atol = 1e-14)
    @test isapprox(ode_algorithm.a_matrix_constant,
                   [0.364422246578869 0.1397682537005989 0.1830127018922191
                    0.114851811257441 0.648906880894214 0.028312163512968]; atol = 1e-14)
    @test isapprox(vec(sum(ode_algorithm.a_matrix_constant, dims = 1)),
                   ode_algorithm.c[(end - 2):end]; atol = 1e-14)

    # The coefficients depend on round-off, see the comment in the test of the
    # second-order method above.
    @test isapprox(ode_algorithm.dt_opt, 0.2943810084834695; atol = 1e-7)
    @test all(>=(0), ode_algorithm.a_matrix)
    @test isapprox(ode_algorithm.a_matrix[1, :] + ode_algorithm.a_matrix[2, :],
                   ode_algorithm.c[3:(end - 3)]; atol = 1e-14)
    @test isapprox(transpose(ode_algorithm.a_matrix),
                   [0.947627488354466 0.05237251164553399
                    0.8906758884452134 0.10932411155478663
                    0.8282838115377149 0.17171618846228512], atol = 1e-7)
end

@testitem "Unit: Sutherlands Law" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Dry air (values from Wikipedia: https://de.wikipedia.org/wiki/Sutherland-Modell)
    T_ref = 291.15 # [K]
    C = 120.0 # Sutherland's constant [K]
    R_specific = 287.052874 # [J/(kg K)]
    mu_ref = 1.827e-5 # [kg/(m s)]
    prandtl_number() = 0.72
    gamma = 1.4

    function sutherland(T)
        T_ratio = T / T_ref
        return mu_ref * (T_ref + C) / (T + C) * T_ratio * sqrt(T_ratio)
    end

    # The viscosity is called with the transformed variables, see
    # `gradient_variable_transformation`.
    function mu(u_transformed, equations)
        T = last(Trixi.convert_transformed_to_velocity_temperature(u_transformed,
                                                                   equations))
        return sutherland(T)
    end

    equations = CompressibleEulerEquations2D(gamma)
    for gradient_variables in (GradientVariablesPrimitive(), GradientVariablesEntropy())
        equations_parabolic = CompressibleNavierStokesDiffusion2D(equations, mu = mu,
                                                                  Prandtl = prandtl_number(),
                                                                  R = R_specific,
                                                                  gradient_variables = gradient_variables)
        @test equations_parabolic.gamma == gamma
        @test :gamma in @inferred(propertynames(equations_parabolic))

        # Air at atmospheric pressure and 18°C, slightly moving
        p = 101325.0 # [Pa]
        T = T_ref
        rho = p / (R_specific * T)
        u = prim2cons(SVector(rho, 0.1, -0.2, p), equations_parabolic)
        @test Trixi.temperature(u, equations_parabolic) ≈ T

        transformation = Trixi.gradient_variable_transformation(equations_parabolic)
        mu_T = Trixi.dynamic_viscosity(transformation(u, equations_parabolic),
                                       equations_parabolic)
        @test mu_T ≈ mu_ref
        # Comparison value from https://www.engineeringtoolbox.com/air-absolute-kinematic-viscosity-d_601.html
        # at 18°C, which agrees with the reference value of Sutherland's law up to 1.5%
        @test isapprox(mu_T, 1.803e-5, rtol = 0.015)

        # Air at 100°C
        T = 373.15 # [K]
        rho = p / (R_specific * T)
        u = prim2cons(SVector(rho, 0.1, -0.2, p), equations_parabolic)
        mu_T = Trixi.dynamic_viscosity(transformation(u, equations_parabolic),
                                       equations_parabolic)
        @test mu_T ≈ sutherland(T)

        # Some parts of Trixi.jl only have access to the conservative variables
        @test Trixi.dynamic_viscosity_conservative(u, equations_parabolic) ≈ mu_T
        @test max_diffusivity(u, equations_parabolic) ≈
              mu_T / rho * equations_parabolic.max_visc_cond

        # Gradients of (rho, v1, v2, T) in x- and y-direction
        gradients_prim_1 = SVector(0.1, 0.2, 0.3, 0.4)
        gradients_prim_2 = SVector(-0.5, 0.6, -0.7, 0.8)
        # `viscous_stress_tensor` expects the gradients of the transformed variables,
        # which we compute from the gradients of (rho, v1, v2, T) by the chain rule
        prim_temperature = cons2prim_temperature(u, equations_parabolic)
        function prim_temperature2transformed(q)
            rho, v1, v2, T = q
            u_ = prim2cons(SVector(rho, v1, v2, R_specific * rho * T),
                           equations_parabolic)
            return transformation(u_, equations_parabolic)
        end
        gradients_1 = ForwardDiff.derivative(s -> prim_temperature2transformed(prim_temperature +
                                                                               s *
                                                                               gradients_prim_1),
                                             0.0)
        gradients_2 = ForwardDiff.derivative(s -> prim_temperature2transformed(prim_temperature +
                                                                               s *
                                                                               gradients_prim_2),
                                             0.0)
        tau = Trixi.viscous_stress_tensor(u, equations_parabolic,
                                          gradients_1, gradients_2)
        @test collect(tau) ≈
              mu_T .* [
            4 / 3 * 0.2 - 2 / 3 * (-0.7),
            0.6 + 0.3,
            4 / 3 * (-0.7) - 2 / 3 * 0.2
        ]
    end
end

@testitem "Unit: Slope Limiters" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    sl = 1.0
    sr = -1.0

    # Test for code coverage
    dummy = 42
    @test reconstruction_constant(dummy, sl, sr, dummy, dummy, dummy, dummy, dummy) ==
          (sl, sr)

    @test minmod(sl, sr) == 0.0
    @test monotonized_central(sl, sr) == 0.0
    @test superbee(sl, sr) == 0.0
    @test vanleer(sl, sr) == 0.0

    sr = 0.5
    @test minmod(sl, sr) == 0.5
    @test monotonized_central(sl, sr) == 0.75
    @test superbee(sl, sr) == 1.0
    @test isapprox(vanleer(sl, sr), 2 / 3)

    sl = -1.0
    sr = 0.0
    @test minmod(sl, sr) == 0.0
    @test monotonized_central(sl, sr) == 0.0
    @test superbee(sl, sr) == 0.0
    @test vanleer(sl, sr) == 0.0

    sr = -0.8
    @test minmod(sl, sr) == -0.8
    @test monotonized_central(sl, sr) == -0.9
    @test superbee(sl, sr) == -1.0
    @test isapprox(vanleer(sl, sr), -8 / 9)

    # Test symmetry
    @test minmod(sr, sl) == -0.8
    @test monotonized_central(sr, sl) == -0.9
    @test superbee(sr, sl) == -1.0
    @test isapprox(vanleer(sr, sl), -8 / 9)

    sl = 1.0
    sr = 0.0
    @test minmod(sl, sr) == 0.0
    @test monotonized_central(sl, sr) == 0.0
    @test superbee(sl, sr) == 0.0
    @test vanleer(sl, sr) == 0.0

    @test central_slope(sl, sr) == 0.5

    # Test van Leer zero case
    @test vanleer(0.0, 0.0) == 0.0

    sl = -1.0
    sr = -2.0
    @test koren(sl, sr) == -5 / 3
    @test koren(sl, sr) == koren_flipped(sr, sl)
    @test koren_symmetric(sl, sr) == -4 / 3

    sl = 0.0
    @test koren(sl, sr) == 0.0
    @test koren(sl, sr) == koren_flipped(sr, sl)
    @test koren_symmetric(sl, sr) == 0.0

    sr = 2.0
    @test koren(sl, sr) == 0.0
    @test koren(sl, sr) == koren_flipped(sr, sl)
    @test koren_symmetric(sl, sr) == 0.0

    sl = 1.0
    @test koren(sl, sr) == 5 / 3
    @test koren(sl, sr) == koren_flipped(sr, sl)
    @test koren_symmetric(sl, sr) == 4 / 3
end

# Velocity functions are present in many equations and are tested here
@testitem "Unit: Velocity functions for different equations" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    gamma = 1.4
    rho = pi * pi
    pres = sqrt(pi)
    v1, v2, v3 = pi, exp(1.0), exp(pi) # use pi, exp to test with non-trivial numbers
    v_vector = SVector(v1, v2, v3)
    normal_direction_2d = SVector(pi^2, pi^3)
    normal_direction_3d = SVector(normal_direction_2d..., pi^4)
    v_normal_1d = v1 * normal_direction_2d[1]
    v_normal_2d = v1 * normal_direction_2d[1] + v2 * normal_direction_2d[2]
    v_normal_3d = v_normal_2d + v3 * normal_direction_3d[3]

    equations_euler_1d = CompressibleEulerEquations1D(gamma)
    u = prim2cons(SVector(rho, v1, pres), equations_euler_1d)
    @test isapprox(velocity(u, equations_euler_1d), v1)
    orientation = 1 # 1D only has one orientation
    @test isapprox(velocity(u, orientation, equations_euler_1d), v1)

    equations_euler_2d = CompressibleEulerEquations2D(gamma)
    u = prim2cons(SVector(rho, v1, v2, pres), equations_euler_2d)
    @test isapprox(velocity(u, equations_euler_2d), SVector(v1, v2))
    @test isapprox(velocity(u, normal_direction_2d, equations_euler_2d), v_normal_2d)
    for orientation in 1:2
        @test isapprox(velocity(u, orientation, equations_euler_2d),
                       v_vector[orientation])
    end

    equations_euler_3d = CompressibleEulerEquations3D(gamma)
    u = prim2cons(SVector(rho, v1, v2, v3, pres), equations_euler_3d)
    @test isapprox(velocity(u, equations_euler_3d), SVector(v1, v2, v3))
    @test isapprox(velocity(u, normal_direction_3d, equations_euler_3d), v_normal_3d)
    for orientation in 1:3
        @test isapprox(velocity(u, orientation, equations_euler_3d),
                       v_vector[orientation])
    end

    rho1, rho2 = rho, rho * pi # use pi to test with non-trivial numbers
    gammas = (gamma, exp(gamma))
    gas_constants = (0.387, 1.678) # Standard numbers + 0.1

    equations_multi_euler_1d = CompressibleEulerMulticomponentEquations1D(; gammas,
                                                                          gas_constants)
    u = prim2cons(SVector(v1, pres, rho1, rho2), equations_multi_euler_1d)
    @test isapprox(velocity(u, equations_multi_euler_1d), v1)

    equations_multi_euler_2d = CompressibleEulerMulticomponentEquations2D(; gammas,
                                                                          gas_constants)
    u = prim2cons(SVector(v1, v2, pres, rho1, rho2), equations_multi_euler_2d)
    @test isapprox(velocity(u, equations_multi_euler_2d), SVector(v1, v2))
    @test isapprox(velocity(u, normal_direction_2d, equations_multi_euler_2d),
                   v_normal_2d)
    for orientation in 1:2
        @test isapprox(velocity(u, orientation, equations_multi_euler_2d),
                       v_vector[orientation])
    end

    kappa = 0.1 * pi # pi for non-trivial test
    equations_polytropic = PolytropicEulerEquations2D(gamma, kappa)
    u = prim2cons(SVector(rho, v1, v2), equations_polytropic)
    @test isapprox(velocity(u, equations_polytropic), SVector(v1, v2))
    equations_polytropic = CompressibleEulerMulticomponentEquations2D(; gammas,
                                                                      gas_constants)
    u = prim2cons(SVector(v1, v2, pres, rho1, rho2), equations_polytropic)
    @test isapprox(velocity(u, equations_polytropic), SVector(v1, v2))
    @test isapprox(velocity(u, normal_direction_2d, equations_polytropic), v_normal_2d)
    for orientation in 1:2
        @test isapprox(velocity(u, orientation, equations_polytropic),
                       v_vector[orientation])
    end

    B1, B2, B3 = pi^3, pi^4, pi^5
    equations_ideal_mhd_1d = IdealGlmMhdEquations1D(gamma)
    u = prim2cons(SVector(rho, v1, v2, v3, pres, B1, B2, B3), equations_ideal_mhd_1d)
    @test isapprox(velocity(u, equations_ideal_mhd_1d), SVector(v1, v2, v3))
    for orientation in 1:3
        @test isapprox(velocity(u, orientation, equations_ideal_mhd_1d),
                       v_vector[orientation])
    end

    psi = exp(0.1)
    equations_ideal_mhd_2d = IdealGlmMhdEquations2D(gamma)
    u = prim2cons(SVector(rho, v1, v2, v3, pres, B1, B2, B3, psi),
                  equations_ideal_mhd_2d)
    @test isapprox(velocity(u, equations_ideal_mhd_2d), SVector(v1, v2, v3))
    @test isapprox(velocity(u, normal_direction_2d, equations_ideal_mhd_2d),
                   v_normal_2d)
    for orientation in 1:3
        @test isapprox(velocity(u, orientation, equations_ideal_mhd_2d),
                       v_vector[orientation])
    end

    equations_ideal_mhd_3d = IdealGlmMhdEquations3D(gamma)
    u = prim2cons(SVector(rho, v1, v2, v3, pres, B1, B2, B3, psi),
                  equations_ideal_mhd_3d)
    @test isapprox(velocity(u, equations_ideal_mhd_3d), SVector(v1, v2, v3))
    @test isapprox(velocity(u, normal_direction_3d, equations_ideal_mhd_3d),
                   v_normal_3d)
    for orientation in 1:3
        @test isapprox(velocity(u, orientation, equations_ideal_mhd_3d),
                       v_vector[orientation])
    end
end

@testitem "Unit: Pretty_form output for lake_at_rest_error" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    @test Trixi.pretty_form_utf(lake_at_rest_error) == "∑|H₀-(h+b)|"
    @test Trixi.pretty_form_ascii(lake_at_rest_error) == "|H0-(h+b)|"
end

# Ensure consistency for nonconservative fluxes used in the subcell-limiting. Specifically, test
# that flux_noncons_local_structured = flux_noncons_local * flux_noncons_structured.
@testitem "Unit: Nonconservative fluxes for subcell-limiting" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    equations = IdealGlmMhdEquations2D(1.4)
    u_ll = SVector(1.0, 0.4, -0.5, 0.1, 1.0, 0.1, -0.2, 0.1, 0.0)
    u_rr = SVector(1.5, -0.2, 0.1, 0.2, 5.0, -0.1, 0.1, 0.2, 0.2)

    ## Tests for flux_nonconservative_powell_local_symmetric
    # Implementation for meshes with orientation
    for orientation in 1:2
        flux_noncons = zero(u_ll)
        for noncons in 1:Trixi.n_nonconservative_terms(flux_nonconservative_powell_local_symmetric)
            flux_noncons += flux_nonconservative_powell_local_symmetric(u_ll, 1,
                                                                        equations,
                                                                        Trixi.NonConservativeLocal(),
                                                                        noncons) .*
                            flux_nonconservative_powell_local_symmetric(u_ll, u_rr, 1,
                                                                        equations,
                                                                        Trixi.NonConservativeSymmetric(),
                                                                        noncons)
        end

        @test flux_noncons ≈
              flux_nonconservative_powell_local_symmetric(u_ll, u_rr, 1, equations)
    end

    # Implementation for meshes with normal_direction
    for (orientation, normal_direction) in enumerate((SVector(1.0, 0.0),
                                                      SVector(0.0, 1.0)))
        flux_noncons = zero(u_ll)
        for noncons in 1:Trixi.n_nonconservative_terms(flux_nonconservative_powell_local_symmetric)
            flux_noncons += flux_nonconservative_powell_local_symmetric(u_ll,
                                                                        normal_direction,
                                                                        equations,
                                                                        Trixi.NonConservativeLocal(),
                                                                        noncons) .*
                            flux_nonconservative_powell_local_symmetric(u_ll, u_rr,
                                                                        normal_direction,
                                                                        equations,
                                                                        Trixi.NonConservativeSymmetric(),
                                                                        noncons)
        end

        @test flux_noncons ≈
              flux_nonconservative_powell_local_symmetric(u_ll, u_rr, normal_direction,
                                                          equations)
        @test flux_noncons ≈
              flux_nonconservative_powell_local_symmetric(u_ll, u_rr, orientation,
                                                          equations)
    end

    ## Tests for flux_nonconservative_powell_local_jump
    # Implementation for meshes with orientation
    for orientation in 1:2
        flux_noncons = zero(u_ll)
        for noncons in 1:Trixi.n_nonconservative_terms(flux_nonconservative_powell_local_jump)
            flux_noncons += flux_nonconservative_powell_local_jump(u_ll, 1, equations,
                                                                   Trixi.NonConservativeLocal(),
                                                                   noncons) .*
                            flux_nonconservative_powell_local_jump(u_ll, u_rr, 1,
                                                                   equations,
                                                                   Trixi.NonConservativeJump(),
                                                                   noncons)
        end

        @test flux_noncons ≈
              flux_nonconservative_powell_local_jump(u_ll, u_rr, 1, equations)
    end

    # Implementation for meshes with normal_direction
    for (orientation, normal_direction) in enumerate((SVector(1.0, 0.0),
                                                      SVector(0.0, 1.0)))
        flux_noncons = zero(u_ll)
        for noncons in 1:Trixi.n_nonconservative_terms(flux_nonconservative_powell_local_jump)
            flux_noncons += flux_nonconservative_powell_local_jump(u_ll,
                                                                   normal_direction,
                                                                   equations,
                                                                   Trixi.NonConservativeLocal(),
                                                                   noncons) .*
                            flux_nonconservative_powell_local_jump(u_ll, u_rr,
                                                                   normal_direction,
                                                                   normal_direction,
                                                                   equations,
                                                                   Trixi.NonConservativeJump(),
                                                                   noncons)
        end

        @test flux_noncons ≈
              flux_nonconservative_powell_local_jump(u_ll, u_rr, normal_direction,
                                                     equations)
        @test flux_noncons ≈
              flux_nonconservative_powell_local_jump(u_ll, u_rr, orientation,
                                                     equations)
    end
end

@testitem "Unit: SparseConnectivityTracer FiniteDiff Jacobian" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    ###############################################################################
    ### equations, solver, mesh ###

    advection_velocities = (0.2, -0.7)
    equations = LinearScalarAdvectionEquation2D(advection_velocities)

    float_type = Float64 # Datatype for the actual simulation
    solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs, RealT = float_type)

    coordinates_min = (-1.0, -1.0)
    coordinates_max = (1.0, 1.0)

    mesh = TreeMesh(coordinates_min, coordinates_max,
                    initial_refinement_level = 4,
                    periodicity = true)
    ###############################################################################
    ### semidiscretization for sparsity detection ###

    jac_detector = TracerSparsityDetector()
    # We need to construct the semidiscretization with the correct
    # sparsity-detection ready datatype, which is retrieved here
    jac_eltype = jacobian_eltype(float_type, jac_detector)

    # Semidiscretization for sparsity pattern detection
    semi_jac_type = SemidiscretizationHyperbolic(mesh, equations,
                                                 initial_condition_convergence_test,
                                                 solver;
                                                 boundary_conditions = boundary_condition_periodic,
                                                 uEltype = jac_eltype) # Need to supply Jacobian element type

    tspan = (0.0, 1.0) # Re-used for wrapping `rhs` below

    # Call `semidiscretize` to create the ODE problem to have access to the
    # initial condition based on which the sparsity pattern is computed
    ode_jac_type = semidiscretize(semi_jac_type, tspan)
    u0_ode = ode_jac_type.u0
    du_ode = similar(u0_ode)

    ###############################################################################
    ### Compute the Jacobian sparsity pattern ###

    # Wrap the `Trixi.rhs_hyperbolic!` function to match the signature `f!(du, u)`, see
    # https://juliadiff.org/SparseConnectivityTracer.jl/stable/user/api/#ADTypes.jacobian_sparsity
    rhs_jac_type! = function (du_ode, u0_ode)
        Trixi.rhs_hyperbolic!(du_ode, u0_ode, semi_jac_type, tspan[1])
    end

    jac_prototype = jacobian_sparsity(rhs_jac_type!, du_ode, u0_ode, jac_detector)

    coloring_prob = ColoringProblem(; structure = :nonsymmetric, partition = :column)
    coloring_alg = GreedyColoringAlgorithm(; decompression = :direct)
    coloring_result = coloring(jac_prototype, coloring_prob, coloring_alg)
    coloring_vec = column_colors(coloring_result)

    ###############################################################################
    ### float-type semidiscretization ###

    semi_float_type = SemidiscretizationHyperbolic(mesh, equations,
                                                   initial_condition_convergence_test,
                                                   solver;
                                                   boundary_conditions = boundary_condition_periodic)

    ode_float_type = semidiscretize(semi_float_type, tspan)
    u0_ode = ode_float_type.u0
    du_ode = similar(u0_ode)
    N = length(u0_ode)

    @test Trixi.default_rhs(semi_float_type) === Trixi.rhs_hyperbolic!

    rhs_float_type! = function (du_ode, u0_ode)
        Trixi.rhs_hyperbolic!(du_ode, u0_ode, semi_float_type, tspan[1])
    end

    ###############################################################################
    ### sparsity-aware finite diff ###

    jac_sparse_finite_diff = spzeros(N, N)
    finite_difference_jacobian!(jac_sparse_finite_diff, rhs_float_type!,
                                u0_ode, sparsity = jac_prototype,
                                colorvec = coloring_vec)

    jac_finite_diff = jacobian_fd(semi_float_type)

    @test isapprox(jac_finite_diff, jac_sparse_finite_diff; rtol = 5e-8)
    @test isapprox(jac_finite_diff, Matrix(jac_sparse_finite_diff); rtol = 5e-8)
    @test isapprox(sparse(jac_finite_diff), jac_sparse_finite_diff; rtol = 5e-8)
end

@testitem "Unit: Parabolic-Hyperbolic Problem Sparsity Pattern" setup=[Setup, UnitTests] tags=[:misc_part1] begin

    # Poor-mans rebuild of `SplitODEProblem` from SciML
    function rhs_hyperbolic_parabolic!(du_ode, u_ode,
                                       semi::SemidiscretizationHyperbolicParabolic, t)
        du_para = similar(du_ode) # This obviously allocates, but fine for this test
        Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, t)
        Trixi.rhs_parabolic!(du_para, u_ode, semi, t)

        Trixi.@threaded for i in eachindex(du_ode)
            du_ode[i] = du_ode[i] + du_para[i]
        end
        return nothing
    end

    ###############################################################################
    ### equations, solver, mesh ###

    advection_velocity = 1.5
    equations_hyperbolic = LinearScalarAdvectionEquation1D(advection_velocity)
    diffusivity() = 5.0e-2
    equations_parabolic = LaplaceDiffusion1D(diffusivity(), equations_hyperbolic)

    solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)

    coordinates_min = -1.0
    coordinates_max = 1.0

    mesh = TreeMesh(coordinates_min, coordinates_max,
                    initial_refinement_level = 4,
                    periodicity = true)

    ###############################################################################
    ### semidiscretization for sparsity detection ###

    jac_detector = TracerSparsityDetector()
    # We need to construct the semidiscretization with the correct
    # sparsity-detection ready datatype, which is retrieved here
    jac_eltype = jacobian_eltype(real(solver), jac_detector)

    # Semidiscretization for sparsity pattern detection
    semi_jac_type = SemidiscretizationHyperbolicParabolic(mesh,
                                                          (equations_hyperbolic,
                                                           equations_parabolic),
                                                          initial_condition_convergence_test,
                                                          solver;
                                                          boundary_conditions = (boundary_condition_periodic,
                                                                                 boundary_condition_periodic),
                                                          uEltype = jac_eltype) # Need to supply Jacobian element type

    @test_throws ArgumentError Trixi.default_rhs(semi_jac_type)

    tspan = (0.0, 1.5) # Re-used for wrapping `rhs` below

    # Call `semidiscretize` to create the ODE problem to have access to the
    # initial condition based on which the sparsity pattern is computed
    ode_jac_type = semidiscretize(semi_jac_type, tspan)
    u0_ode = ode_jac_type.u0
    du_ode = similar(u0_ode)

    ###############################################################################
    ### Compute the Jacobian sparsity pattern ###

    # Only the parabolic part of the `SplitODEProblem` is treated implicitly so we only need the parabolic Jacobian, see
    # https://docs.sciml.ai/DiffEqDocs/stable/types/split_ode_types/#SciMLBase.SplitFunction
    # Thus, we perform sparsity detection on `rhs_parabolic!` only,
    # which is equivalent to doing sparsity detection on the entire hyperbolic-parabolic problem,
    # at least for the DGSEM & Bassi-Rebay 1 parabolic solver.
    # This test validates this.

    # Wrap the `Trixi.rhs_parabolic!` function to match the signature `f!(du, u)`, see
    # https://juliadiff.org/SparseConnectivityTracer.jl/stable/user/api/#ADTypes.jacobian_sparsity
    rhs_parabolic_wrapped! = (du_ode, u0_ode) -> Trixi.rhs_parabolic!(du_ode,
                                                                      u0_ode,
                                                                      semi_jac_type,
                                                                      tspan[1])

    jac_prototype_parabolic = jacobian_sparsity(rhs_parabolic_wrapped!,
                                                du_ode, u0_ode,
                                                jac_detector)

    ###############################################################################
    ### Compare sparsity pattern detected using `rhs_parabolic!` only to ###
    ### sparsity pattern detected on the combined hyperbolic-parabolic RHS ###

    rhs_hyp_para_wrapped! = (du_ode, u0_ode) -> rhs_hyperbolic_parabolic!(du_ode,
                                                                          u0_ode,
                                                                          semi_jac_type,
                                                                          tspan[1])

    jac_prototype_hyperbolic_parabolic = jacobian_sparsity(rhs_hyp_para_wrapped!,
                                                           du_ode, u0_ode,
                                                           jac_detector)

    # Given that the stencil for the BR1 parabolic solver is for the DGSEM always larger than that of a hyperbolic solver,
    # the sparsity pattern of the parabolic part of a hyperbolic-parabolic problem always includes the hyperbolic one
    @test jac_prototype_parabolic == jac_prototype_hyperbolic_parabolic
end

@testitem "Unit: TreeMesh and StructuredMesh boundary condition argument checks" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    solver = DGSEM(polydeg = 1)
    ic = initial_condition_convergence_test
    bc = boundary_condition_periodic
    bc_dn = boundary_condition_do_nothing
    # 1D
    eq1d = LinearScalarAdvectionEquation1D(1.0)
    tree_mesh1d_periodic = TreeMesh((-1.0,), (1.0,), initial_refinement_level = 1,
                                    periodicity = true)
    structured_mesh1d_periodic = StructuredMesh((4,), (-1.0,), (1.0,),
                                                periodicity = true)
    for mesh1d_periodic in (tree_mesh1d_periodic,
                            structured_mesh1d_periodic)
        # Passing Tuples and arrays is not allowed
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh1d_periodic, eq1d,
                                                                ic, solver;
                                                                boundary_conditions = (bc,
                                                                                       bc))
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh1d_periodic, eq1d,
                                                                ic, solver;
                                                                boundary_conditions = [bc,
                                                                    bc])
        @test_nowarn SemidiscretizationHyperbolic(mesh1d_periodic, eq1d,
                                                  initial_condition_convergence_test,
                                                  solver;
                                                  boundary_conditions = bc)
        # Not passing periodic boundary conditions in NamedTuple for periodic mesh is allowed
        @test_nowarn SemidiscretizationHyperbolic(mesh1d_periodic, eq1d,
                                                  ic, solver;
                                                  boundary_conditions = (;
                                                                         x_neg = bc,))
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh1d_periodic, eq1d,
                                                                ic, solver;
                                                                boundary_conditions = (;
                                                                                       x_neg = bc_dn,))
        # Wrong keys NamedTuple
        @test_throws ErrorException SemidiscretizationHyperbolic(mesh1d_periodic, eq1d,
                                                                 ic, solver;
                                                                 boundary_conditions = (;
                                                                                        x_neg = bc,
                                                                                        y_pos = bc))
    end
    # non-periodic mesh
    tree_mesh1d_nonperiodic = TreeMesh((-1.0,), (1.0,), initial_refinement_level = 1,
                                       periodicity = false)
    structured_mesh1d_nonperiodic = StructuredMesh((4,), (-1.0,), (1.0,),
                                                   periodicity = false)
    for mesh1d_nonperiodic in (tree_mesh1d_nonperiodic,
                               structured_mesh1d_nonperiodic)
        @test_nowarn SemidiscretizationHyperbolic(mesh1d_nonperiodic,
                                                  eq1d, ic, solver;
                                                  boundary_conditions = (;
                                                                         x_neg = bc_dn,
                                                                         x_pos = bc_dn))
        # periodic boundary conditions for non-periodic mesh is not allowed
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh1d_nonperiodic,
                                                                eq1d, ic, solver;
                                                                boundary_conditions = bc)
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh1d_nonperiodic,
                                                                eq1d, ic, solver;
                                                                boundary_conditions = (;
                                                                                       x_neg = bc_dn,
                                                                                       x_pos = bc))
        # not passing non-periodic boundary conditions for non-periodic mesh is not allowed
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh1d_nonperiodic,
                                                                eq1d, ic, solver;
                                                                boundary_conditions = (;
                                                                                       x_neg = bc_dn,))
    end
    # 2D
    eq2d = LinearScalarAdvectionEquation2D((1.0, -1.0))
    tree_mesh2d_periodic = TreeMesh((-1.0, -1.0), (1.0, 1.0),
                                    initial_refinement_level = 1,
                                    periodicity = true)
    structured_mesh2d_periodic = StructuredMesh((4, 4), (-1.0, -1.0), (1.0, 1.0),
                                                periodicity = true)
    for mesh2d_periodic in (tree_mesh2d_periodic,
                            structured_mesh2d_periodic)
        # Passing Tuples and arrays is not allowed
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh2d_periodic, eq2d,
                                                                ic, solver;
                                                                boundary_conditions = (bc,
                                                                                       bc,
                                                                                       bc,
                                                                                       bc))
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh2d_periodic, eq2d,
                                                                ic, solver;
                                                                boundary_conditions = [bc,
                                                                    bc, bc, bc])
        @test_nowarn SemidiscretizationHyperbolic(mesh2d_periodic, eq2d,
                                                  ic, solver;
                                                  boundary_conditions = bc)
        @test_nowarn SemidiscretizationHyperbolic(mesh2d_periodic, eq2d,
                                                  ic, solver;
                                                  boundary_conditions = (; x_neg = bc,
                                                                         x_pos = bc,
                                                                         y_neg = bc,
                                                                         y_pos = bc))
        # Not passing periodic boundary conditions in NamedTuple for periodic mesh is allowed
        @test_nowarn SemidiscretizationHyperbolic(mesh2d_periodic, eq2d,
                                                  ic, solver;
                                                  boundary_conditions = (;
                                                                         x_neg = bc,))
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh2d_periodic, eq2d,
                                                                ic, solver;
                                                                boundary_conditions = (;
                                                                                       x_neg = bc_dn,))
        # Wrong keys NamedTuple
        @test_throws ErrorException SemidiscretizationHyperbolic(mesh2d_periodic, eq2d,
                                                                 ic, solver;
                                                                 boundary_conditions = (;
                                                                                        x_neg = bc,
                                                                                        x_pos = bc,
                                                                                        z_neg = bc,
                                                                                        z_pos = bc))
    end
    # non-periodic mesh
    tree_mesh2d_nonperiodic = TreeMesh((-1.0, -1.0), (1.0, 1.0),
                                       initial_refinement_level = 1,
                                       periodicity = false)
    structured_mesh2d_nonperiodic = StructuredMesh((4, 4), (-1.0, -1.0), (1.0, 1.0),
                                                   periodicity = false)
    for mesh2d_nonperiodic in (tree_mesh2d_nonperiodic,
                               structured_mesh2d_nonperiodic)
        @test_nowarn SemidiscretizationHyperbolic(mesh2d_nonperiodic,
                                                  eq2d, ic, solver;
                                                  boundary_conditions = (;
                                                                         x_neg = bc_dn,
                                                                         x_pos = bc_dn,
                                                                         y_neg = bc_dn,
                                                                         y_pos = bc_dn))
        # periodic boundary conditions for non-periodic mesh is not allowed
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh2d_nonperiodic,
                                                                eq2d, ic, solver;
                                                                boundary_conditions = bc)
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh2d_nonperiodic,
                                                                eq2d, ic, solver;
                                                                boundary_conditions = (;
                                                                                       x_neg = bc_dn,
                                                                                       x_pos = bc,
                                                                                       y_neg = bc,
                                                                                       y_pos = bc))
        # not passing non-periodic boundary conditions for non-periodic mesh is not allowed
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh2d_nonperiodic,
                                                                eq2d, ic, solver;
                                                                boundary_conditions = (;
                                                                                       x_neg = bc_dn,
                                                                                       x_pos = bc_dn,
                                                                                       y_neg = bc_dn))
    end
    # partially periodic
    tree_mesh2d_partial_periodic = TreeMesh((-1.0, -1.0), (1.0, 1.0),
                                            initial_refinement_level = 1,
                                            periodicity = (true, false))
    structured_mesh2d_partial_periodic = StructuredMesh((4, 4), (-1.0, -1.0),
                                                        (1.0, 1.0),
                                                        periodicity = (true, false))
    for mesh2d_partial_periodic in (tree_mesh2d_partial_periodic,
                                    structured_mesh2d_partial_periodic)
        # Specifying all boundary conditions is allowed
        @test_nowarn SemidiscretizationHyperbolic(mesh2d_partial_periodic,
                                                  eq2d, ic, solver;
                                                  boundary_conditions = (;
                                                                         x_neg = bc,
                                                                         x_pos = bc,
                                                                         y_neg = bc_dn,
                                                                         y_pos = bc_dn))
        # Only specifying non-periodic boundary conditions is allowed when using NamedTuple
        @test_nowarn SemidiscretizationHyperbolic(mesh2d_partial_periodic,
                                                  eq2d, ic, solver;
                                                  boundary_conditions = (;
                                                                         y_neg = bc_dn,
                                                                         y_pos = bc_dn))
        # For partially periodic mesh, need to specify separate boundary conditions
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh2d_partial_periodic,
                                                                eq2d, ic, solver;
                                                                boundary_conditions = bc_dn)
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh2d_partial_periodic,
                                                                eq2d, ic, solver;
                                                                boundary_conditions = bc)
        # Non-periodic boundary condition on periodic direction
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh2d_partial_periodic,
                                                                eq2d, ic, solver;
                                                                boundary_conditions = (;
                                                                                       x_neg = bc_dn,
                                                                                       x_pos = bc_dn,
                                                                                       y_neg = bc_dn,
                                                                                       y_pos = bc_dn))
    end
    # 3D
    eq3d = LinearScalarAdvectionEquation3D((1.0, 1.0, -1.0))
    tree_mesh3d_periodic = TreeMesh((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0),
                                    initial_refinement_level = 1,
                                    periodicity = true)
    structured_mesh3d_periodic = StructuredMesh((4, 4, 4), (-1.0, -1.0, -1.0),
                                                (1.0, 1.0, 1.0),
                                                periodicity = true)
    for mesh3d_periodic in (tree_mesh3d_periodic,
                            structured_mesh3d_periodic)
        # Passing Tuples and arrays is not allowed
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh3d_periodic, eq3d,
                                                                ic, solver;
                                                                boundary_conditions = (bc,
                                                                                       bc,
                                                                                       bc,
                                                                                       bc,
                                                                                       bc,
                                                                                       bc))
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh3d_periodic, eq3d,
                                                                ic, solver;
                                                                boundary_conditions = [bc,
                                                                    bc, bc, bc, bc, bc])
        @test_nowarn SemidiscretizationHyperbolic(mesh3d_periodic, eq3d,
                                                  ic, solver;
                                                  boundary_conditions = bc)
        @test_nowarn SemidiscretizationHyperbolic(mesh3d_periodic, eq3d,
                                                  ic, solver;
                                                  boundary_conditions = (; x_neg = bc,
                                                                         x_pos = bc,
                                                                         y_neg = bc,
                                                                         y_pos = bc,
                                                                         z_neg = bc,
                                                                         z_pos = bc))
        # Not passing periodic boundary conditions in NamedTuple for periodic mesh is allowed
        @test_nowarn SemidiscretizationHyperbolic(mesh3d_periodic, eq3d,
                                                  ic, solver;
                                                  boundary_conditions = (;
                                                                         x_neg = bc,))
        # Passing non-periodic boundary conditions for periodic mesh is not allowed
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh3d_periodic, eq3d,
                                                                ic, solver;
                                                                boundary_conditions = (;
                                                                                       x_neg = bc_dn,))
        # Wrong keys NamedTuple
        @test_throws ErrorException SemidiscretizationHyperbolic(mesh3d_periodic, eq3d,
                                                                 ic, solver;
                                                                 boundary_conditions = (;
                                                                                        x_neg = bc,
                                                                                        x_pos = bc,
                                                                                        y_neg = bc,
                                                                                        y_pos = bc,
                                                                                        z_neg = bc,
                                                                                        pos = bc))
    end
    # non-periodic mesh
    tree_mesh3d_nonperiodic = TreeMesh((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0),
                                       initial_refinement_level = 1,
                                       periodicity = false)
    structured_mesh3d_nonperiodic = StructuredMesh((4, 4, 4), (-1.0, -1.0, -1.0),
                                                   (1.0, 1.0, 1.0),
                                                   periodicity = false)
    for mesh3d_nonperiodic in (tree_mesh3d_nonperiodic,
                               structured_mesh3d_nonperiodic)
        # Passing all non-periodic boundary conditions for non-periodic mesh is allowed
        @test_nowarn SemidiscretizationHyperbolic(mesh3d_nonperiodic,
                                                  eq3d, ic, solver;
                                                  boundary_conditions = (;
                                                                         x_neg = bc_dn,
                                                                         x_pos = bc_dn,
                                                                         y_neg = bc_dn,
                                                                         y_pos = bc_dn,
                                                                         z_neg = bc_dn,
                                                                         z_pos = bc_dn))
        # periodic boundary conditions for non-periodic mesh is not allowed
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh3d_nonperiodic,
                                                                eq3d, ic, solver;
                                                                boundary_conditions = bc)
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh3d_nonperiodic,
                                                                eq3d, ic, solver;
                                                                boundary_conditions = (;
                                                                                       x_neg = bc_dn,
                                                                                       x_pos = bc,
                                                                                       y_neg = bc,
                                                                                       y_pos = bc,
                                                                                       z_neg = bc,
                                                                                       z_pos = bc))
        # not passing non-periodic boundary conditions for non-periodic mesh is not allowed
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh3d_nonperiodic,
                                                                eq3d, ic, solver;
                                                                boundary_conditions = (;
                                                                                       x_neg = bc_dn,
                                                                                       x_pos = bc_dn,
                                                                                       y_neg = bc_dn,
                                                                                       y_pos = bc_dn,
                                                                                       z_neg = bc_dn))
    end
    # partially periodic
    tree_mesh3d_partial_periodic = TreeMesh((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0),
                                            initial_refinement_level = 1,
                                            periodicity = (false, true, true))
    structured_mesh3d_partial_periodic = StructuredMesh((4, 4, 4), (-1.0, -1.0, -1.0),
                                                        (1.0, 1.0, 1.0),
                                                        periodicity = (false, true,
                                                                       true))
    for mesh3d_partial_periodic in (tree_mesh3d_partial_periodic,
                                    structured_mesh3d_partial_periodic)
        # Specifying all boundary conditions is allowed
        @test_nowarn SemidiscretizationHyperbolic(mesh3d_partial_periodic,
                                                  eq3d, ic, solver;
                                                  boundary_conditions = (;
                                                                         x_neg = bc_dn,
                                                                         x_pos = bc_dn,
                                                                         y_neg = bc,
                                                                         y_pos = bc,
                                                                         z_neg = bc,
                                                                         z_pos = bc))
        # Only specifying non-periodic boundary conditions is allowed when using NamedTuple
        @test_nowarn SemidiscretizationHyperbolic(mesh3d_partial_periodic,
                                                  eq3d, ic, solver;
                                                  boundary_conditions = (;
                                                                         x_neg = bc_dn,
                                                                         x_pos = bc_dn))
        # For partially periodic mesh, need to specify separate boundary conditions
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh3d_partial_periodic,
                                                                eq3d, ic, solver;
                                                                boundary_conditions = bc_dn)
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh3d_partial_periodic,
                                                                eq3d, ic, solver;
                                                                boundary_conditions = bc)
        # Non-periodic boundary condition on periodic direction
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh3d_partial_periodic,
                                                                eq3d, ic, solver;
                                                                boundary_conditions = (;
                                                                                       x_neg = bc_dn,
                                                                                       x_pos = bc_dn,
                                                                                       y_neg = bc_dn,
                                                                                       y_pos = bc_dn,
                                                                                       z_neg = bc,
                                                                                       z_pos = bc_dn))
    end
end

@testitem "Unit: ndims function for SemidiscretizationHyperbolicSplit" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    gamma = 1004 / 717
    equations = CompressibleEulerEquations2D(gamma)

    polydeg = 2
    basis = LobattoLegendreBasis(polydeg)

    volume_integral_explicit = VolumeIntegralFluxDifferencing(flux_ranocha)
    solver_explicit = DGSEM(basis, flux_ranocha, volume_integral_explicit)

    volume_integral_implicit = VolumeIntegralFluxDifferencing(flux_ranocha)
    solver_implicit = DGSEM(basis, flux_ranocha, volume_integral_implicit)

    coordinates_min = (0.0, 0.0)
    coordinates_max = (20_000.0, 10_000.0)
    trees_per_dimension = (16, 8)
    mesh = P4estMesh(trees_per_dimension; polydeg = polydeg,
                     coordinates_min = coordinates_min,
                     coordinates_max = coordinates_max,
                     periodicity = (true, false), initial_refinement_level = 0)

    boundary_conditions = (; y_neg = boundary_condition_slip_wall,
                           y_pos = boundary_condition_slip_wall)

    initial_condition = initial_condition_convergence_test

    semi = SemidiscretizationHyperbolicSplit(mesh,
                                             (equations, equations),
                                             initial_condition,
                                             (solver_implicit, solver_explicit);
                                             boundary_conditions = (boundary_conditions,
                                                                    boundary_conditions),
                                             source_terms = (nothing, nothing),)

    @test Trixi.ndims(semi) == 2
end

@testitem "Unit: Unified mesh constructor signatures (StructuredMesh)" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    # 1D: keyword interface (2^2 = 4 cells per dimension)
    mesh_1d_ref = StructuredMesh((4,), (-1.0,), (1.0,))
    mesh_1d_kw = StructuredMesh(; coordinates_min = (-1.0,), coordinates_max = (1.0,),
                                refinement_level = 2)
    @test mesh_1d_ref.cells_per_dimension == mesh_1d_kw.cells_per_dimension

    # 2D: keyword interface
    mesh_2d_ref = StructuredMesh((4, 4), (-1.0, -1.0), (1.0, 1.0))
    mesh_2d_kw = StructuredMesh(; coordinates_min = (-1.0, -1.0),
                                coordinates_max = (1.0, 1.0),
                                refinement_level = 2)
    @test mesh_2d_ref.cells_per_dimension == mesh_2d_kw.cells_per_dimension

    # 3D: keyword interface
    mesh_3d_ref = StructuredMesh((4, 4, 4), (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    mesh_3d_kw = StructuredMesh(; coordinates_min = (-1.0, -1.0, -1.0),
                                coordinates_max = (1.0, 1.0, 1.0),
                                refinement_level = 2)
    @test mesh_3d_ref.cells_per_dimension == mesh_3d_kw.cells_per_dimension
    @test_throws ArgumentError StructuredMesh(; coordinates_min = (-1.0, -1.0),
                                              coordinates_max = (1.0, 1.0, 1.0),
                                              refinement_level = 2)
end

@testitem "Unit: Unified mesh constructor signatures (DGMultiMesh)" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    dg_1d = DGMulti(polydeg = 2, element_type = Line(),
                    approximation_type = Polynomial(),
                    surface_integral = SurfaceIntegralWeakForm(flux_central),
                    volume_integral = VolumeIntegralFluxDifferencing(flux_central))

    # 1D: keyword interface (2^2 = 4 elements)
    mesh_1d_ref = DGMultiMesh(dg_1d, (4,))
    mesh_1d_kw = DGMultiMesh(dg_1d; coordinates_min = (-1.0,), coordinates_max = (1.0,),
                             refinement_level = 2)
    @test mesh_1d_ref.md.num_elements == mesh_1d_kw.md.num_elements

    dg_2d = DGMulti(polydeg = 2, element_type = Quad(),
                    approximation_type = Polynomial(),
                    surface_integral = SurfaceIntegralWeakForm(flux_central),
                    volume_integral = VolumeIntegralFluxDifferencing(flux_central))

    # 2D: keyword interface
    mesh_2d_ref = DGMultiMesh(dg_2d, (4, 4))
    mesh_2d_kw = DGMultiMesh(dg_2d; coordinates_min = (-1.0, -1.0),
                             coordinates_max = (1.0, 1.0), refinement_level = 2)
    @test mesh_2d_ref.md.num_elements == mesh_2d_kw.md.num_elements
    @test_throws ArgumentError DGMultiMesh(dg_2d; coordinates_min = (-1.0, -1.0),
                                           coordinates_max = (1.0, 1.0, 1.0),
                                           refinement_level = 2)
end

@testitem "Unit: P4estMesh structured connectivity is complete" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Without all corners (and edges in 3D) connecting trees, `p4est_balance` does not
    # always produce a balanced forest, see https://github.com/cburstedde/p4est/issues/112,
    # https://github.com/trixi-framework/Trixi.jl/issues/1358, and
    # https://github.com/trixi-framework/Trixi.jl/pull/2289.
    # Refining the quadrant at the origin of each tree recursively to level 5 is enough to
    # trigger this for incomplete connectivities.
    function refine_corner_2d(p4est, which_tree, quadrant)
        q = unsafe_load(quadrant)
        return Cint(q.x == 0 && q.y == 0 && q.level < 5)
    end
    refine_corner_2d_c = @cfunction(refine_corner_2d, Cint,
                                    (Ptr{Trixi.p4est_t}, Ptr{Trixi.p4est_topidx_t},
                                     Ptr{Trixi.p4est_quadrant_t}))

    function refine_corner_3d(p8est, which_tree, quadrant)
        q = unsafe_load(quadrant)
        return Cint(q.x == 0 && q.y == 0 && q.z == 0 && q.level < 5)
    end
    refine_corner_3d_c = @cfunction(refine_corner_3d, Cint,
                                    (Ptr{Trixi.p8est_t}, Ptr{Trixi.p4est_topidx_t},
                                     Ptr{Trixi.p8est_quadrant_t}))

    # Check that the trees are ordered lexicographically and connected via their faces
    # as expected, with zero-based tree and face indices
    function has_lexicographic_faces(connectivity, trees_per_dimension, periodicity)
        n_dims = length(trees_per_dimension)
        n_trees = prod(trees_per_dimension)
        tree_to_tree = unsafe_wrap(Array, connectivity.tree_to_tree, (2 * n_dims, n_trees))
        tree_to_face = unsafe_wrap(Array, connectivity.tree_to_face, (2 * n_dims, n_trees))
        linear_indices = LinearIndices(trees_per_dimension)
        result = true
        for cell in CartesianIndices(trees_per_dimension), dim in 1:n_dims, side in 0:1
            tree = linear_indices[cell]
            face = 2 * (dim - 1) + side
            neighbor_index = cell[dim] + 2 * side - 1
            if 1 <= neighbor_index <= trees_per_dimension[dim] || periodicity[dim]
                neighbor = Base.setindex(Tuple(cell),
                                         mod1(neighbor_index, trees_per_dimension[dim]),
                                         dim)
                expected = (linear_indices[neighbor...] - 1, xor(face, 1))
            else
                expected = (tree - 1, face)
            end
            result &= (tree_to_tree[face + 1, tree], tree_to_face[face + 1, tree]) ==
                      expected
        end
        return result
    end

    for trees_per_dimension in ((1, 1), (2, 1), (3, 2)),
        periodicity in ((false, false), (true, false), (true, true))

        mesh = P4estMesh(trees_per_dimension; polydeg = 1,
                         coordinates_min = (0.0, 0.0), coordinates_max = (1.0, 1.0),
                         periodicity)
        @test has_lexicographic_faces(mesh.p4est.connectivity, trees_per_dimension,
                                      periodicity)

        # A single call to `p4est_balance` is sufficient. Call it directly since
        # `balance!` calls it twice for connectivities without corners.
        Trixi.refine_p4est!(mesh.p4est, true, refine_corner_2d_c, C_NULL)
        Trixi.p4est_balance(mesh.p4est, Trixi.P4EST_CONNECT_FACE, C_NULL)
        @test Trixi.p4est_is_balanced(mesh.p4est, Trixi.P4EST_CONNECT_FACE) == 1

        # Remove all corners to obtain a connectivity containing only face connections,
        # e.g., as created by older versions of Trixi.jl, for which `balance!` calls
        # `p4est_balance` twice
        mesh = P4estMesh(trees_per_dimension; polydeg = 1,
                         coordinates_min = (0.0, 0.0), coordinates_max = (1.0, 1.0),
                         periodicity)
        Trixi.p4est_connectivity_reduce(mesh.p4est.connectivity)
        Trixi.refine_p4est!(mesh.p4est, true, refine_corner_2d_c, C_NULL)
        Trixi.balance!(mesh)
        @test Trixi.p4est_is_balanced(mesh.p4est, Trixi.P4EST_CONNECT_FACE) == 1
    end

    for trees_per_dimension in ((1, 1, 1), (2, 1, 2), (2, 2, 2)),
        periodicity in ((false, false, false), (true, false, true), (true, true, true))

        mesh = P4estMesh(trees_per_dimension; polydeg = 1,
                         coordinates_min = (0.0, 0.0, 0.0),
                         coordinates_max = (1.0, 1.0, 1.0), periodicity)
        @test has_lexicographic_faces(mesh.p4est.connectivity, trees_per_dimension,
                                      periodicity)

        # `balance!` calls `p8est_balance` only once
        Trixi.refine_p4est!(mesh.p4est, true, refine_corner_3d_c, C_NULL)
        Trixi.balance!(mesh)
        @test Trixi.p8est_is_balanced(mesh.p4est, Trixi.P8EST_CONNECT_FACE) == 1
    end
end

@testitem "Unit: P4estMeshCubedSphere connectivity is complete" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Without all edges and corners connecting trees, `p8est_balance` does not always
    # produce a balanced forest, see https://github.com/cburstedde/p4est/issues/112.
    # Refining the quadrant at the origin of each tree recursively to level 5 is enough to
    # trigger this for incomplete connectivities.
    function refine_corner_3d(p8est, which_tree, quadrant)
        q = unsafe_load(quadrant)
        return Cint(q.x == 0 && q.y == 0 && q.z == 0 && q.level < 5)
    end
    refine_corner_3d_c = @cfunction(refine_corner_3d, Cint,
                                    (Ptr{Trixi.p8est_t}, Ptr{Trixi.p4est_topidx_t},
                                     Ptr{Trixi.p8est_quadrant_t}))

    for (trees_per_face_dimension, layers) in ((1, 2), (2, 1), (3, 2))
        mesh = P4estMeshCubedSphere(trees_per_face_dimension, layers, 0.5, 0.5;
                                    polydeg = 1)

        # `p4est` only stores edges and corners connecting trees that are not all
        # connected via faces. These are the radial edges at the vertices of the cube
        # surface where four trees meet (all except the 8 corners of the cube), and
        # all tangential edges and the corners where four trees meet between two layers.
        n = trees_per_face_dimension
        @test mesh.p4est.connectivity.num_edges[] ==
              (6 * n^2 - 6) * layers + 12 * n^2 * (layers - 1)
        @test mesh.p4est.connectivity.num_corners[] == (6 * n^2 - 6) * (layers - 1)

        # `balance!` calls `p8est_balance` only once
        Trixi.refine_p4est!(mesh.p4est, true, refine_corner_3d_c, C_NULL)
        Trixi.balance!(mesh)
        @test Trixi.p8est_is_balanced(mesh.p4est, Trixi.P8EST_CONNECT_FACE) == 1
    end
end

@testitem "Unit: TreeMesh initial capacity" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    for NDIMS in 1:3
        coords_min = ntuple(_ -> -1.0, NDIMS)
        coords_max = ntuple(_ -> 1.0, NDIMS)
        mesh = TreeMesh(coords_min, coords_max; initial_refinement_level = 2)
        expected_capacity = sum((2^NDIMS)^l for l in 0:2)
        @test @inferred(Trixi.ncells(mesh)) == 2^(NDIMS * 2)
        @test mesh.tree.capacity == expected_capacity
        @test mesh.tree.capacity >= mesh.tree.length
    end
end

@testitem "Unit: TreeMesh auto-growth matches large-capacity tree" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    for NDIMS in 1:2
        RealT = Float64
        TreeType = Trixi.SerialTree{NDIMS, RealT}
        domain_center = SVector{NDIMS, RealT}(ntuple(_ -> 0.0, NDIMS))
        domain_length = convert(RealT, 2.0)

        # Reference: large capacity, no growth needed
        mesh_ref = TreeMesh{NDIMS, TreeType, RealT}(10_000, domain_center,
                                                    domain_length)
        Trixi.init_refinement!(mesh_ref, 3, (), ())

        # Small: deliberately tiny initial capacity, must grow
        mesh_small = TreeMesh{NDIMS, TreeType, RealT}(2, domain_center,
                                                      domain_length)
        Trixi.init_refinement!(mesh_small, 3, (), ())

        # Post-construction AMR: refine all leaf cells once on both trees
        Trixi.refine!(mesh_ref.tree)
        Trixi.refine!(mesh_small.tree)

        tr = mesh_ref.tree
        ts = mesh_small.tree

        @test ts.length == tr.length
        @test ts.capacity >= ts.length
        @test ts.parent_ids[1:(ts.length)] == tr.parent_ids[1:(tr.length)]
        @test ts.child_ids[:, 1:(ts.length)] == tr.child_ids[:, 1:(tr.length)]
        @test ts.neighbor_ids[:, 1:(ts.length)] == tr.neighbor_ids[:, 1:(tr.length)]
        @test ts.levels[1:(ts.length)] == tr.levels[1:(tr.length)]
        @test ts.coordinates[:, 1:(ts.length)] ≈ tr.coordinates[:, 1:(tr.length)]
        @test ts.original_cell_ids[1:(ts.length)] == tr.original_cell_ids[1:(tr.length)]
        # Wrapped matrix sizes must match current capacity
        @test size(ts.child_ids) == (2^NDIMS, ts.capacity + 1)
        @test size(ts.neighbor_ids) == (2 * NDIMS, ts.capacity + 1)
        @test size(ts.coordinates) == (NDIMS, ts.capacity + 1)
    end
end

@testitem "Unit: load_mesh derives TreeMesh capacity from n_cells" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    mktempdir() do dir
        mesh = TreeMesh((-1.0, -1.0), (1.0, 1.0);
                        initial_refinement_level = 2)
        mesh_file = Trixi.save_mesh_file(mesh, dir)

        loaded = Trixi.load_mesh_serial(mesh_file; RealT = Float64)
        @test loaded.tree.capacity == mesh.tree.length
        @test loaded.tree.length == mesh.tree.length
        @test loaded.tree.parent_ids[1:(loaded.tree.length)] ==
              mesh.tree.parent_ids[1:(mesh.tree.length)]
        @test loaded.tree.child_ids[:, 1:(loaded.tree.length)] ==
              mesh.tree.child_ids[:, 1:(mesh.tree.length)]
        @test loaded.tree.neighbor_ids[:, 1:(loaded.tree.length)] ==
              mesh.tree.neighbor_ids[:, 1:(mesh.tree.length)]
        @test loaded.tree.levels[1:(loaded.tree.length)] ==
              mesh.tree.levels[1:(mesh.tree.length)]
        @test loaded.tree.coordinates[:, 1:(loaded.tree.length)] ≈
              mesh.tree.coordinates[:, 1:(mesh.tree.length)]
        @test loaded.tree.center_level_0 == mesh.tree.center_level_0
        @test loaded.tree.length_level_0 == mesh.tree.length_level_0
        @test loaded.tree.periodicity == mesh.tree.periodicity
        @test loaded.current_filename == mesh_file
        @test loaded.unsaved_changes == false
    end
end

@testitem "Unit: removed TreeMesh capacity keyword is rejected" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    removed_kw = Symbol("n_cells", "_max")
    kwargs = (; initial_refinement_level = 1, removed_kw => 10)
    @test_throws MethodError TreeMesh((-1.0,), (1.0,); kwargs...)
end

@testitem "Unit: load_mesh_serial reconstructs StructuredMesh mapping" setup=[
    Setup, UnitTests] tags=[:misc_part1] begin
    mktempdir() do dir
        # Mapping stored as a function definition with an arbitrary name, as
        # obtained from `mapping2string` for named mapping functions (e.g.
        # `mapping_left` in `elixir_lbm_eulerpolytropic_coupled.jl`). Here,
        # `mapping_as_string` is passed explicitly since `CodeTracking` cannot
        # resolve function definitions in local scopes.
        mapping_as_string = """
        function mapping_left(xi, eta)
            return SVector(2 * xi - 1, eta)
        end
        """
        mapping = (xi, eta) -> SVector(2 * xi - 1, eta)
        mesh = StructuredMesh((2, 2), mapping; periodicity = (false, true),
                              mapping_as_string = mapping_as_string)
        mesh_file = Trixi.save_mesh_file(mesh, dir)

        loaded = Trixi.load_mesh_serial(mesh_file; RealT = Float64)
        @test size(loaded) == size(mesh)
        @test loaded.periodicity == mesh.periodicity
        # Call through `invokelatest` since the reconstructed mapping was just eval'ed
        @test Base.invokelatest(loaded.mapping, 0.5, 0.25) ≈ SVector(0.0, 0.25)

        # Mapping stored as a function named `mapping`
        mapping_as_string = """
        function mapping(xi, eta)
            return SVector(2 * xi + 1, eta)
        end
        """
        mapping = (xi, eta) -> SVector(2 * xi + 1, eta)
        mesh = StructuredMesh((2, 2), mapping; periodicity = (false, true),
                              mapping_as_string = mapping_as_string)
        mesh_file = Trixi.save_mesh_file(mesh, dir)

        loaded = Trixi.load_mesh_serial(mesh_file; RealT = Float64)
        @test Base.invokelatest(loaded.mapping, -0.5, 0.25) ≈ SVector(0.0, 0.25)

        # Mapping stored as a code string assigning the mapping to a variable,
        # as created for `transfinite_mapping` or `coordinates2mapping`
        mesh = StructuredMesh((2, 2), (-2.0, -1.0), (0.0, 1.0),
                              periodicity = (false, true))
        mesh_file = Trixi.save_mesh_file(mesh, dir)

        loaded = Trixi.load_mesh_serial(mesh_file; RealT = Float64)
        @test Base.invokelatest(loaded.mapping, 0.0, 0.0) ≈ SVector(-1.0, 0.0)
        @test Base.invokelatest(loaded.mapping, -1.0, -1.0) ≈ SVector(-2.0, -1.0)

        # Mapping stored as a short-form function definition with an arbitrary name
        mapping_as_string = "mapping_right(xi, eta) = SVector(2 * xi + 3, eta)"
        mapping = (xi, eta) -> SVector(2 * xi + 3, eta)
        mesh = StructuredMesh((2, 2), mapping; periodicity = (false, true),
                              mapping_as_string = mapping_as_string)
        mesh_file = Trixi.save_mesh_file(mesh, dir)

        loaded = Trixi.load_mesh_serial(mesh_file; RealT = Float64)
        @test Base.invokelatest(loaded.mapping, -1.0, 0.25) ≈ SVector(1.0, 0.25)

        # Mapping stored as a long-form function definition with a `where`
        # clause, as obtained from `mapping2string` for parameterized mappings
        mapping_as_string = """
        function mapping(xi::T, eta::T) where {T}
            return SVector(2 * xi - 1, eta)
        end
        """
        mapping = (xi, eta) -> SVector(2 * xi - 1, eta)
        mesh = StructuredMesh((2, 2), mapping; periodicity = (false, true),
                              mapping_as_string = mapping_as_string)
        mesh_file = Trixi.save_mesh_file(mesh, dir)

        loaded = Trixi.load_mesh_serial(mesh_file; RealT = Float64)
        @test Base.invokelatest(loaded.mapping, 0.5, 0.25) ≈ SVector(0.0, 0.25)

        # Mapping stored as a short-form function definition with a `where` clause
        mapping_as_string = "mapping2(xi::T, eta::T) where {T} = SVector(2 * xi - 1, eta)"
        mapping = (xi, eta) -> SVector(2 * xi - 1, eta)
        mesh = StructuredMesh((2, 2), mapping; periodicity = (false, true),
                              mapping_as_string = mapping_as_string)
        mesh_file = Trixi.save_mesh_file(mesh, dir)

        loaded = Trixi.load_mesh_serial(mesh_file; RealT = Float64)
        @test Base.invokelatest(loaded.mapping, 0.5, 0.25) ≈ SVector(0.0, 0.25)

        # Mapping stored as a macro-prefixed function definition
        mapping_as_string = """
        @inline function mapping(xi, eta)
            return SVector(2 * xi - 1, eta)
        end
        """
        mapping = (xi, eta) -> SVector(2 * xi - 1, eta)
        mesh = StructuredMesh((2, 2), mapping; periodicity = (false, true),
                              mapping_as_string = mapping_as_string)
        mesh_file = Trixi.save_mesh_file(mesh, dir)

        loaded = Trixi.load_mesh_serial(mesh_file; RealT = Float64)
        @test Base.invokelatest(loaded.mapping, 0.5, 0.25) ≈ SVector(0.0, 0.25)

        # A mapping named `mapping` defined anywhere in the code takes
        # precedence over the mapping defined by the last expression,
        # see the `StructuredMesh` docs
        mapping_as_string = """
        function mapping(xi, eta)
            return SVector(0.0, 0.0)
        end
        mapping_right(xi, eta) = SVector(2 * xi - 1, eta)
        """
        mapping = (xi, eta) -> SVector(2 * xi - 1, eta)
        mesh = StructuredMesh((2, 2), mapping; periodicity = (false, true),
                              mapping_as_string = mapping_as_string)
        mesh_file = Trixi.save_mesh_file(mesh, dir)

        loaded = Trixi.load_mesh_serial(mesh_file; RealT = Float64)
        @test Base.invokelatest(loaded.mapping, 0.5, 0.25) ≈ SVector(0.0, 0.0)

        # Mesh file created from a `StructuredMeshView` is reconstructed as a
        # plain `StructuredMesh` over the extent of the view (the parent mesh
        # is not part of the file). The view is periodic in a direction if
        # the parent mesh is periodic there and the view spans the full
        # direction
        parent = StructuredMesh((4, 4), (-1.0, -1.0), (1.0, 1.0); periodicity = true)
        view = StructuredMeshView(parent; indices_min = (1, 1), indices_max = (2, 4))
        mesh_file = Trixi.save_mesh_file(view, dir)

        loaded = Trixi.load_mesh_serial(mesh_file; RealT = Float64)
        @test typeof(loaded) <: StructuredMesh
        @test size(loaded) == (2, 4)
        @test loaded.periodicity == (false, true)
        @test Base.invokelatest(loaded.mapping, 0.0, 0.0) ≈ SVector(-0.5, 0.0)

        # Mesh files of a `StructuredMeshView` without the `periodicity`
        # attribute are reconstructed as non-periodic meshes
        mesh_file_no_periodicity = joinpath(dir, "mesh_no_periodicity.h5")
        Trixi.h5open(mesh_file_no_periodicity, "w") do file
            Trixi.attributes(file)["mesh_type"] = "StructuredMeshView"
            Trixi.attributes(file)["ndims"] = 2
            Trixi.attributes(file)["size"] = collect((2, 4))
            Trixi.attributes(file)["mapping"] = view.mapping_as_string
        end

        loaded = Trixi.load_mesh_serial(mesh_file_no_periodicity; RealT = Float64)
        @test !any(loaded.periodicity)
        @test size(loaded) == (2, 4)

        # Mesh files from a `StructuredMesh` without the `periodicity`
        # attribute are invalid
        invalid_mesh_file = joinpath(dir, "mesh_invalid.h5")
        Trixi.h5open(invalid_mesh_file, "w") do file
            Trixi.attributes(file)["mesh_type"] = "StructuredMesh"
            Trixi.attributes(file)["ndims"] = 2
            Trixi.attributes(file)["size"] = collect((2, 2))
            Trixi.attributes(file)["mapping"] = view.mapping_as_string
        end

        @test_throws KeyError Trixi.load_mesh_serial(invalid_mesh_file;
                                                     RealT = Float64)
    end

    # Name extraction from semicolon-separated and nested statements
    @test Trixi.mapping_name_from_code("a = 1; begin b = 2; my_map = a + b end") ===
          :my_map

    # A mapping named `mapping` defined anywhere takes precedence over the
    # mapping defined by the last expression, see the `StructuredMesh` docs
    @test Trixi.mapping_name_from_code("mapping(xi, eta) = SVector(xi, eta)\nmapping_left(xi, eta) = SVector(xi, eta)") ===
          :mapping

    # Name extraction from `where` clauses, return-type annotations, and macros
    @test Trixi.mapping_name_from_code("""
    function mapping(xi::T, eta::T) where {T}
        return SVector(xi, eta)
    end
    """) === :mapping
    @test Trixi.mapping_name_from_code("mapping2(xi::T) where {T} = SVector(xi)") ===
          :mapping2
    @test Trixi.mapping_name_from_code("""
    @inline function mapping(xi, eta)
        return SVector(xi, eta)
    end
    """) === :mapping
    @test Trixi.mapping_name_from_code("""
    function mapping(xi)::SVector
        return SVector(xi)
    end
    """) === :mapping

    # Invalid code strings cannot be turned into a mapping
    @test_throws ErrorException Trixi.mapping_name_from_code("")
    @test_throws ErrorException Trixi.mapping_name_from_code("# only a comment")
    @test_throws ErrorException Trixi.mapping_name_from_code("1 + 1")
end

@testitem "Unit: calc_depressed_cubic_roots three-root branch" setup=[Setup, UnitTests] tags=[
    :misc_part1
] begin
    cubic_residual(p, q, m) = m^3 + p * m + q

    @testset "p = -12, q = 10 (formerly acos domain error)" begin
        p, q = -12.0, 10.0
        n_roots, roots = Trixi.calc_depressed_cubic_roots(p, q)
        @test n_roots == 3
        @test all(isfinite, roots)
        for i in 1:n_roots
            @test cubic_residual(p, q, roots[i])≈0.0 atol=1.0e-12 rtol=1.0e-12
        end
    end

    @testset "p = -12, q = 3 (formerly large residuals)" begin
        p, q = -12.0, 3.0
        n_roots, roots = Trixi.calc_depressed_cubic_roots(p, q)
        @test n_roots == 3
        @test all(isfinite, roots)
        for i in 1:n_roots
            @test cubic_residual(p, q, roots[i])≈0.0 atol=1.0e-12 rtol=1.0e-12
        end
    end
end

@testitem "Unit: Euler admissible projection for PositivityPreservingLimiterLiuZhang" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    @testset "1D projection with different density and internal energy floors" begin
        equations = CompressibleEulerEquations1D(1.4)
        u = SVector(0.5, 1.0, 0.1)
        lower_bounds = (1.0, 0.1)
        variables = (density, energy_internal)

        u_projected = Trixi.project_to_admissible_set(u, lower_bounds, variables, equations)
        arithmetic_tol = Trixi.euler_arithmetic_tol(lower_bounds[1], lower_bounds[2])

        @test u_projected[1] >= lower_bounds[1]
        @test energy_internal(u_projected, equations) >= lower_bounds[2] - arithmetic_tol

        @test u_projected[1] ≈ 1.0
        @test u_projected[2]≈0.7709169970592479 rtol=1e-12
        @test u_projected[3]≈0.39715650817742415 rtol=1e-12
    end

    @testset "Consistency between 1D and 2D projections when v2 = 0" begin
        equations_1d = CompressibleEulerEquations1D(1.4)
        equations_2d = CompressibleEulerEquations2D(1.4)
        u_1d = SVector(0.5, 1.0, 0.1)
        u_2d = SVector(0.5, 1.0, 0.0, 0.1)
        lower_bounds = (1.0, 0.1)
        variables = (density, energy_internal)

        u_projected_1d = Trixi.project_to_admissible_set(u_1d, lower_bounds, variables,
                                                         equations_1d)
        u_projected_2d = Trixi.project_to_admissible_set(u_2d, lower_bounds, variables,
                                                         equations_2d)

        @test u_projected_2d[1] ≈ u_projected_1d[1]
        @test u_projected_2d[2] ≈ u_projected_1d[2]
        @test u_projected_2d[4] ≈ u_projected_1d[3]
        @test u_projected_2d[3] == 0.0
    end

    @testset "2D projection with different density and internal energy floors" begin
        equations = CompressibleEulerEquations2D(1.4)
        u = SVector(0.5, 1.0, -2.0, 0.1)
        lower_bounds = (1.0, 0.1)
        variables = (density, energy_internal)

        u_projected = Trixi.project_to_admissible_set(u, lower_bounds, variables, equations)
        arithmetic_tol = Trixi.euler_arithmetic_tol(lower_bounds[1], lower_bounds[2])

        @test u_projected[1] > lower_bounds[1]
        @test energy_internal(u_projected, equations) > lower_bounds[2] - arithmetic_tol
    end

    # this test failed without the rationalized approximation of
    # 0.5 * (rho - sqrt_discriminant_rho) in PositivityPreservingLimiterLiuZhang.
    @testset "2D projection near zero momentum boundary" begin
        equations = CompressibleEulerEquations2D(1.4)
        u = SVector(0.9376339560775117,
                    1.353902558446827e-8,
                    6.230911048510285e-9,
                    -3.779101287247884)
        lower_bounds = (1e-8, 2.5e-8)
        variables = (density, energy_internal)

        u_proj = Trixi.project_to_admissible_set(u, lower_bounds, variables, equations)
        arithmetic_tol = Trixi.euler_arithmetic_tol(lower_bounds[1], lower_bounds[2])

        @test u_proj[1]≈0.9376339560775118 rtol=1e-12
        @test u_proj[2]≈6.637197729990257e-9 rtol=1e-12
        @test u_proj[3]≈3.05456167498393e-9 rtol=1e-12
        @test u_proj[4]≈2.5000000028466725e-8 rtol=1e-12
        @test energy_internal(u_proj, equations) >= lower_bounds[2] - arithmetic_tol
    end
end

@testitem "Unit: check_axes with explicit axes" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    A = zeros(2, 3)
    @test Trixi.check_axes(A, (Base.OneTo(2), Base.OneTo(3))) === nothing
    @test_throws DimensionMismatch Trixi.check_axes(A, (Base.OneTo(2), Base.OneTo(4)))
    @test_throws DimensionMismatch Trixi.check_axes(A, (Base.OneTo(2),))
    # The error message reports both the axes found and the axes expected
    err = try
        Trixi.check_axes(A, (Base.OneTo(3), Base.OneTo(3)))
    catch e
        e
    end
    @test err isa DimensionMismatch
    @test occursin(string(axes(A)), err.msg)
    @test occursin(string((Base.OneTo(3), Base.OneTo(3))), err.msg)

    # Thread-local storage with one array per thread
    for values in ([zeros(2, 3) for _ in 1:Threads.maxthreadid()],
                   Trixi.VecOfArrays([zeros(2, 3) for _ in 1:Threads.maxthreadid()]))
        @test Trixi.check_axes_threaded(values, (Base.OneTo(2), Base.OneTo(3))) ===
              nothing
        @test_throws DimensionMismatch Trixi.check_axes_threaded(values,
                                                                 (Base.OneTo(3),
                                                                  Base.OneTo(3)))
    end
    too_few_values = [zeros(2, 3) for _ in 1:(Threads.maxthreadid() - 1)]
    @test_throws DimensionMismatch Trixi.check_axes_threaded(too_few_values,
                                                             (Base.OneTo(2),
                                                              Base.OneTo(3)))
end

@testitem "Unit: check_axes rejects wrongly-shaped u and du" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # We only need the semidiscretizations of the elixirs below. Thus, we do not run the
    # simulations by replacing `sol = solve(...)` with `sol = nothing`. This avoids
    # compiling the time integration methods and the callbacks, which dominated the run
    # time of this test.
    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "tree_1d_dgsem",
                           "elixir_euler_source_terms.jl"); sol = nothing)

    @testset "TreeMesh{1}" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)

        @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

        u_too_few = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)
        u_too_many = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh, equations, dg,
                                                        cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh, equations, dg,
                                                        cache)

        for container in (cache.elements, cache.interfaces, cache.boundaries)
            @test Trixi.check_axes(container, equations, dg, cache) === nothing
        end
    end

    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "tree_2d_dgsem",
                           "elixir_euler_source_terms.jl"); sol = nothing)

    @testset "TreeMesh{2}" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)

        @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

        u_too_few = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)
        u_too_many = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh, equations, dg,
                                                        cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh, equations, dg,
                                                        cache)

        for container in (cache.elements, cache.interfaces, cache.boundaries,
                          cache.mortars)
            @test Trixi.check_axes(container, equations, dg, cache) === nothing
        end
    end

    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "tree_3d_dgsem",
                           "elixir_euler_mortar.jl"); sol = nothing)

    @testset "TreeMesh{3}" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)

        @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

        u_too_few = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)
        u_too_many = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh, equations, dg,
                                                        cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh, equations, dg,
                                                        cache)

        for container in (cache.elements, cache.interfaces, cache.boundaries,
                          cache.mortars)
            @test Trixi.check_axes(container, equations, dg, cache) === nothing
        end
    end

    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "structured_1d_dgsem",
                           "elixir_euler_source_terms_nonperiodic.jl"); sol = nothing)

    @testset "StructuredMesh{1}" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)

        @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

        u_too_few = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)
        u_too_many = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh, equations, dg,
                                                        cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh, equations, dg,
                                                        cache)

        @test Trixi.check_axes(cache.elements, equations, dg, cache) === nothing
        @test Trixi.check_axes_surface_flux_values(cache.elements.surface_flux_values,
                                                   mesh, equations,
                                                   dg, cache) === nothing
    end

    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "structured_2d_dgsem",
                           "elixir_euler_source_terms_nonperiodic.jl"); sol = nothing)

    @testset "StructuredMesh{2}" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)

        @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

        u_too_few = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)
        u_too_many = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh, equations, dg,
                                                        cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh, equations, dg,
                                                        cache)

        @test Trixi.check_axes(cache.elements, equations, dg, cache) === nothing
    end

    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "unstructured_2d_dgsem",
                           "elixir_euler_basic.jl"); sol = nothing)

    @testset "UnstructuredMesh2D" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)

        @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

        u_too_few = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)
        u_too_many = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh, equations, dg,
                                                        cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh, equations, dg,
                                                        cache)

        # Make sure that the elixir has all kinds of surfaces
        @test Trixi.ninterfaces(dg, cache) > 0
        @test Trixi.nboundaries(dg, cache) > 0
        for container in (cache.elements, cache.interfaces, cache.boundaries)
            @test Trixi.check_axes(container, equations, dg, cache) === nothing
        end
    end

    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "structured_3d_dgsem",
                           "elixir_euler_source_terms_nonperiodic_curved.jl");
                  sol = nothing)

    @testset "StructuredMesh{3}" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)

        @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

        u_too_few = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)
        u_too_many = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh, equations, dg,
                                                        cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh, equations, dg,
                                                        cache)

        @test Trixi.check_axes(cache.elements, equations, dg, cache) === nothing
    end

    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "p4est_2d_dgsem",
                           "elixir_euler_source_terms_nonconforming_unstructured_flag.jl");
                  sol = nothing)

    @testset "P4estMesh{2}" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)

        @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

        u_too_few = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)
        u_too_many = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh, equations, dg,
                                                        cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh, equations, dg,
                                                        cache)

        # Make sure that the elixir has all kinds of surfaces
        @test Trixi.ninterfaces(dg, cache) > 0
        @test Trixi.nboundaries(dg, cache) > 0
        @test Trixi.nmortars(dg, cache) > 0
        for container in (cache.elements, cache.interfaces, cache.boundaries,
                          cache.mortars)
            @test Trixi.check_axes(container, equations, dg, cache) === nothing
        end

        # The number of dimensions of the mesh determines the expected axes of
        # `surface_flux_values`, e.g., for 2D manifolds in 3D space as in TrixiAtmo.jl
        (; surface_flux_values) = cache.elements
        @test Trixi.check_axes_surface_flux_values(surface_flux_values, mesh,
                                                   equations, dg, cache) === nothing
        equations_3d = CompressibleEulerEquations3D(1.4)
        surface_flux_values_3d = similar(surface_flux_values,
                                         nvariables(equations_3d),
                                         size(surface_flux_values)[2:end]...)
        @test Trixi.check_axes_surface_flux_values(surface_flux_values_3d, mesh,
                                                   equations_3d, dg, cache) === nothing
        @test_throws DimensionMismatch Trixi.check_axes_surface_flux_values(surface_flux_values_3d,
                                                                            Val(3),
                                                                            equations_3d,
                                                                            dg, cache)
        @test_throws DimensionMismatch Trixi.check_axes_surface_flux_values(surface_flux_values,
                                                                            mesh,
                                                                            equations_3d,
                                                                            dg, cache)
    end

    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "t8code_2d_dgsem",
                           "elixir_euler_source_terms_nonconforming_unstructured_flag.jl");
                  sol = nothing)

    @testset "T8codeMesh{2}" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)

        @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

        u_too_few = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)
        u_too_many = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh, equations, dg,
                                                        cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh, equations, dg,
                                                        cache)

        # Make sure that the elixir has all kinds of surfaces
        @test Trixi.ninterfaces(dg, cache) > 0
        @test Trixi.nboundaries(dg, cache) > 0
        @test Trixi.nmortars(dg, cache) > 0
        for container in (cache.elements, cache.interfaces, cache.boundaries,
                          cache.mortars)
            @test Trixi.check_axes(container, equations, dg, cache) === nothing
        end
    end

    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "p4est_2d_dgsem",
                           "elixir_advection_diffusion_nonperiodic_amr.jl"); sol = nothing)
    # Refine the mesh as the AMR callback does for the initial condition when running
    # the simulation. This creates mortars and resizes the parabolic cache.
    @test amr_callback.affect!(ode.u0, semi, first(tspan), 0; only_refine = true)

    @testset "P4estMesh{2}, parabolic" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        (; equations_parabolic, cache_parabolic) = semi
        (; u_transformed, gradients, flux_parabolic) = cache_parabolic.parabolic_container

        for array in (u_transformed, gradients..., flux_parabolic...)
            @test Trixi.check_axes(array, mesh, equations_parabolic, dg, cache) ===
                  nothing
        end

        u_too_few = similar(u_transformed, size(u_transformed)[1:(end - 1)]...,
                            size(u_transformed, ndims(u_transformed)) - 1)
        u_too_many = similar(u_transformed, size(u_transformed)[1:(end - 1)]...,
                             size(u_transformed, ndims(u_transformed)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh,
                                                        equations_parabolic, dg, cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh,
                                                        equations_parabolic, dg, cache)

        # Make sure that the elixir has all kinds of surfaces
        @test Trixi.ninterfaces(dg, cache) > 0
        @test Trixi.nboundaries(dg, cache) > 0
        @test Trixi.nmortars(dg, cache) > 0
        # The parabolic terms reuse the containers of the hyperbolic `cache`
        for container in (cache.elements, cache.interfaces, cache.boundaries,
                          cache.mortars)
            @test Trixi.check_axes(container, equations_parabolic, dg, cache) ===
                  nothing
        end
        @test Trixi.check_axes_surface_flux_values(cache.elements.surface_flux_values,
                                                   mesh, equations_parabolic,
                                                   dg, cache) === nothing
    end

    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "p4est_3d_dgsem",
                           "elixir_euler_source_terms_nonconforming_unstructured_curved.jl");
                  sol = nothing)

    @testset "P4estMesh{3}" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)

        @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

        u_too_few = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)
        u_too_many = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh, equations, dg,
                                                        cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh, equations, dg,
                                                        cache)

        # Make sure that the elixir has all kinds of surfaces
        @test Trixi.ninterfaces(dg, cache) > 0
        @test Trixi.nboundaries(dg, cache) > 0
        @test Trixi.nmortars(dg, cache) > 0
        for container in (cache.elements, cache.interfaces, cache.boundaries,
                          cache.mortars)
            @test Trixi.check_axes(container, equations, dg, cache) === nothing
        end
    end

    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "t8code_3d_dgsem",
                           "elixir_euler_source_terms_nonconforming_unstructured_curved.jl");
                  sol = nothing)

    @testset "T8codeMesh{3}" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        u = Trixi.wrap_array(Trixi.compute_coefficients(0.0, semi), semi)

        @test Trixi.check_axes(u, mesh, equations, dg, cache) === nothing

        u_too_few = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)
        u_too_many = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) + 1)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_few, mesh, equations, dg,
                                                        cache)
        @test_throws DimensionMismatch Trixi.check_axes(u_too_many, mesh, equations, dg,
                                                        cache)

        # Make sure that the elixir has all kinds of surfaces
        @test Trixi.ninterfaces(dg, cache) > 0
        @test Trixi.nboundaries(dg, cache) > 0
        @test Trixi.nmortars(dg, cache) > 0
        for container in (cache.elements, cache.interfaces, cache.boundaries,
                          cache.mortars)
            @test Trixi.check_axes(container, equations, dg, cache) === nothing
        end
    end
end

@testitem "Unit: PassiveTracerEquations slip wall and Lax-Friedrichs flux" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    equations = PassiveTracerEquations(CompressibleEulerEquations2D(1.4), n_tracers = 2)
    flow_equations = equations.flow_equations
    u_inner = prim2cons(SVector(1.2, 0.4, -0.3, 0.9, 0.7, -0.2), equations)
    u_flow_inner = Trixi.flow_variables(u_inner, equations)
    normal_direction = SVector(0.3, 0.8)
    x = SVector(0.0, 0.0)
    t = 0.0

    # The mass flux and thus the tracer fluxes vanish at the wall
    flux_wall = boundary_condition_slip_wall(u_inner, normal_direction, x, t,
                                             flux_lax_friedrichs, equations)
    @test flux_wall[1] == 0
    @test flux_wall[5] == 0
    @test flux_wall[6] == 0
    # The flow fluxes are those of the slip wall of the flow equations
    @test flux_wall[2:4] ≈
          boundary_condition_slip_wall(u_flow_inner, normal_direction, x, t,
                                       flux_lax_friedrichs, flow_equations)[2:4]

    # `StructuredMesh` version with `normal_direction` and `direction`
    for direction in 1:4
        flux_wall_structured = boundary_condition_slip_wall(u_inner, normal_direction,
                                                            direction,
                                                            x, t, flux_lax_friedrichs,
                                                            equations)
        @test flux_wall_structured[1] == 0
        @test flux_wall_structured[5] == 0
        @test flux_wall_structured[6] == 0
        @test flux_wall_structured[2:4] ≈
              boundary_condition_slip_wall(u_flow_inner, normal_direction, direction,
                                           x, t, flux_lax_friedrichs,
                                           flow_equations)[2:4]
    end

    # `TreeMesh` version with `orientation` and `direction`. For the unit normals,
    # it agrees with the `StructuredMesh` version.
    for orientation in 1:2, direction in (2 * orientation - 1, 2 * orientation)
        flux_wall_tree = boundary_condition_slip_wall(u_inner, orientation, direction,
                                                      x, t, flux_lax_friedrichs, equations)
        @test flux_wall_tree[1] == 0
        @test flux_wall_tree[5] == 0
        @test flux_wall_tree[6] == 0
        @test flux_wall_tree[2:4] ≈
              boundary_condition_slip_wall(u_flow_inner, orientation, direction,
                                           x, t, flux_lax_friedrichs,
                                           flow_equations)[2:4]
        normal_direction_unit = SVector(ntuple(i -> i == orientation ? 1.0 : 0.0, 2))
        @test flux_wall_tree ≈
              boundary_condition_slip_wall(u_inner, normal_direction_unit, direction,
                                           x, t, flux_lax_friedrichs, equations)
    end

    # The Lax-Friedrichs flux uses the wave speed estimate `max_abs_speed`
    # of the flow equations. For these states (fast flow with a small speed of sound
    # on the left, slow flow with a large speed of sound on the right),
    # `max_abs_speed` is smaller than `max_abs_speed_naive`.
    u_ll = prim2cons(SVector(1.0, 2.0, 0.0, 0.1, 0.3, -0.2), equations)
    u_rr = prim2cons(SVector(1.0, 0.0, 0.1, 2.0, 0.7, 0.4), equations)
    normal_direction = SVector(0.6, 0.8)
    u_flow_ll = Trixi.flow_variables(u_ll, equations)
    u_flow_rr = Trixi.flow_variables(u_rr, equations)
    @test max_abs_speed(u_ll, u_rr, normal_direction, equations) ≈
          max_abs_speed(u_flow_ll, u_flow_rr, normal_direction, equations.flow_equations) <
          max_abs_speed_naive(u_ll, u_rr, normal_direction, equations)
    @test flux_lax_friedrichs(u_ll, u_rr, normal_direction, equations)[1:4] ≈
          flux_lax_friedrichs(u_flow_ll, u_flow_rr, normal_direction,
                              equations.flow_equations)
end

@testitem "Unit: check_flux_differencing_shared_memory" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # One workgroup of the flux differencing GPU kernels handles all nodes of an
    # element, i.e., `nnodes^ndims` nodes. With `polydeg = 10`, this exceeds the
    # workgroup size limit in 3D but not in 2D.
    solver = DGSEM(polydeg = 10, surface_flux = flux_lax_friedrichs,
                   volume_integral = VolumeIntegralFluxDifferencing(flux_central))

    mesh = P4estMesh((1, 1), polydeg = 1,
                     coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                     periodicity = true)
    equations = LinearScalarAdvectionEquation2D(1.0, 1.0)
    semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_constant,
                                        solver;
                                        boundary_conditions = boundary_condition_periodic)
    @test_nowarn Trixi.check_flux_differencing_shared_memory(HalfSweep(), semi)
    @test_nowarn Trixi.check_flux_differencing_shared_memory(FullSweep(), semi)

    mesh = P4estMesh((1, 1, 1), polydeg = 1,
                     coordinates_min = (-1.0, -1.0, -1.0),
                     coordinates_max = (1.0, 1.0, 1.0),
                     periodicity = true)
    equations = LinearScalarAdvectionEquation3D(1.0, 1.0, 1.0)
    semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_constant,
                                        solver;
                                        boundary_conditions = boundary_condition_periodic)
    @test_logs (:warn, r"workgroup size") Trixi.check_flux_differencing_shared_memory(HalfSweep(),
                                                                                      semi)

    # Both kernels stage the solution and the auxiliary variables in shared memory,
    # and `HalfSweep` also stores the fluxes there. With `polydeg = 12`, this fits
    # into 48 KiB for one variable, but not together with three auxiliary variables.
    solver = DGSEM(polydeg = 12, surface_flux = flux_lax_friedrichs,
                   volume_integral = VolumeIntegralFluxDifferencing(flux_central))
    semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_constant,
                                        solver;
                                        boundary_conditions = boundary_condition_periodic)
    @test_logs (:warn, r"workgroup size") Trixi.check_flux_differencing_shared_memory(FullSweep(),
                                                                                      semi)
    @test_logs (:warn, r"workgroup size") Trixi.check_flux_differencing_shared_memory(HalfSweep(),
                                                                                      semi)
    equations = ConservativeLinearScalarAdvectionEquation3D()
    aux_field(x, equations) = SVector(1.0, 0.0, 0.0)
    semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_constant,
                                        solver;
                                        boundary_conditions = boundary_condition_periodic,
                                        aux_field)
    @test_logs (:warn, r"shared memory") (:warn, r"workgroup size") Trixi.check_flux_differencing_shared_memory(FullSweep(),
                                                                                                                semi)
    @test_logs (:warn, r"shared memory") (:warn, r"workgroup size") Trixi.check_flux_differencing_shared_memory(HalfSweep(),
                                                                                                                semi)

    # With nine variables and `polydeg = 7`, `FullSweep` requires 36 KiB and
    # `HalfSweep` twice as much
    volume_flux = (flux_hindenlang_gassner, flux_nonconservative_powell)
    solver = DGSEM(polydeg = 7,
                   surface_flux = (flux_lax_friedrichs, flux_nonconservative_powell),
                   volume_integral = VolumeIntegralFluxDifferencing(volume_flux))
    semi = SemidiscretizationHyperbolic(mesh, IdealGlmMhdEquations3D(5 / 3),
                                        initial_condition_constant, solver;
                                        boundary_conditions = boundary_condition_periodic)
    @test_nowarn Trixi.check_flux_differencing_shared_memory(FullSweep(), semi)
    @test_logs (:warn, r"shared memory") Trixi.check_flux_differencing_shared_memory(HalfSweep(),
                                                                                     semi)
end

@testitem "Unit: NodeIndex and BoundaryConditionCoupled indices" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # The node indices are stored efficiently as plain bits
    @test isbitstype(NTuple{3, NodeIndex.T})
    @test sizeof(NTuple{3, NodeIndex.T}) == 3

    @test Trixi.indices2direction((NodeIndex.End, NodeIndex.IForward)) == 2
    @test Trixi.indices2direction((NodeIndex.IForward, NodeIndex.JBackward,
                                   NodeIndex.Begin)) == 5
    @test Trixi.surface_indices((NodeIndex.IBackward, NodeIndex.End,
                                 NodeIndex.JForward)) ==
          (NodeIndex.IBackward, NodeIndex.JForward)

    coupling_converter = (x, u, equations_other, equations_own) -> u
    bc = BoundaryConditionCoupled(2, (NodeIndex.End, NodeIndex.IForward), Float64,
                                  coupling_converter)
    @test bc.indices == (NodeIndex.End, NodeIndex.IForward)
    @test bc.other_orientation == 1

    bc = BoundaryConditionCoupled(2, (NodeIndex.IBackward, NodeIndex.Begin), Float64,
                                  coupling_converter)
    @test bc.indices == (NodeIndex.IBackward, NodeIndex.Begin)
    @test bc.other_orientation == 2

    # `indices` must be `NodeIndex` values; `Symbol`s are rejected
    @test_throws MethodError BoundaryConditionCoupled(2, (:end, :i_forward), Float64,
                                                      coupling_converter)
end

@testitem "Unit: trixi_adapt and semidiscretize" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Backend to check the defaults of GPU backends without a GPU.
    # `KernelAbstractions.GPU` is deprecated in KernelAbstractions.jl v0.10.
    struct DummyGPUBackend <: Trixi.KernelAbstractions.Backend end

    mesh = P4estMesh((2, 2), polydeg = 1,
                     coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                     periodicity = true)
    equations = LinearScalarAdvectionEquation2D(1.0, 1.0)
    solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs,
                   volume_integral = VolumeIntegralFluxDifferencing(flux_central))
    semi = SemidiscretizationHyperbolic(mesh, equations,
                                        initial_condition_convergence_test, solver;
                                        boundary_conditions = boundary_condition_periodic)

    # Without keyword arguments, nothing is adapted
    @test trixi_adapt(semi) === semi
    # The tuning is part of the `cache` from the beginning. Settings that are `nothing`
    # select the defaults of the backend.
    @test semi.cache.tuning === Tuning()
    @test Trixi.resolve_tuning(Trixi.KernelAbstractions.CPU(), semi.cache.tuning) ===
          Tuning(flux_differencing_kernel = FullSweep())
    @test Trixi.resolve_tuning(Trixi.KernelAbstractions.CPU(),
                               Tuning(flux_differencing_kernel = FullSweepGlobal())) ===
          Tuning(flux_differencing_kernel = FullSweepGlobal())
    @test Trixi.resolve_tuning(DummyGPUBackend(), semi.cache.tuning) ===
          Tuning(flux_differencing_kernel = HalfSweep())

    # Only the real type is changed, the current array type is kept
    @test Trixi.storage_type(semi) === Array
    semi32 = trixi_adapt(semi; real_type = Float32)
    @test real(semi32) == Float32
    @test Trixi.storage_type(semi32) === Array
    @test Trixi.storage_type(semi32.cache.elements) === Array
    # The containers of other meshes do not support other array types
    semi_tree = SemidiscretizationHyperbolic(TreeMesh((-1.0, -1.0), (1.0, 1.0),
                                                      initial_refinement_level = 1,
                                                      periodicity = true),
                                             equations, initial_condition_convergence_test,
                                             solver;
                                             boundary_conditions = boundary_condition_periodic)
    @test Trixi.storage_type(semi_tree) === Array
    @test semi32.cache.tuning === Tuning()
    # Other meshes do not support tuning
    @test_throws ArgumentError trixi_adapt(semi_tree;
                                           tuning = Tuning(flux_differencing_kernel = FullSweep()))

    # An explicitly selected kernel is kept when adapting the semidiscretization again
    semi_global = trixi_adapt(semi;
                              tuning = Tuning(flux_differencing_kernel = FullSweepGlobal()))
    @test real(semi_global) == Float64
    @test semi_global.cache.tuning.flux_differencing_kernel === FullSweepGlobal()
    semi_global32 = trixi_adapt(semi_global; storage_type = Array, real_type = Float32)
    @test real(semi_global32) == Float32
    @test semi_global32.cache.tuning.flux_differencing_kernel === FullSweepGlobal()
    # Settings that are `nothing` keep their current value
    @test Tuning() === Tuning(flux_differencing_kernel = nothing)
    # Invalid settings throw an error when creating the `Tuning`
    @test_throws MethodError Tuning(flux_differencing_kernel = :invalid)
    @test_throws MethodError Tuning(:invalid)
    @test trixi_adapt(semi_global; tuning = Tuning()).cache.tuning ===
          semi_global.cache.tuning
    @test Trixi.merge_tuning(Tuning(flux_differencing_kernel = HalfSweep()),
                             Tuning(flux_differencing_kernel = FullSweep())) ===
          Tuning(flux_differencing_kernel = FullSweep())

    # `remake` keeps the tuning, but drops it if the new semidiscretization does not
    # support it
    semi_global_remade = Trixi.remake(semi_global)
    @test semi_global_remade !== semi_global
    @test semi_global_remade.cache.tuning === semi_global.cache.tuning
    @test Trixi.remake(semi_global32).cache.tuning === semi_global32.cache.tuning
    @test Trixi.copy_tuning(semi_tree, semi_global) === semi_tree
    semi_hyp_para = SemidiscretizationHyperbolicParabolic(mesh,
                                                          (equations,
                                                           LaplaceDiffusion2D(0.1,
                                                                              equations)),
                                                          initial_condition_convergence_test,
                                                          solver;
                                                          boundary_conditions = (boundary_condition_periodic,
                                                                                 boundary_condition_periodic))
    semi_hyp_para_global = trixi_adapt(semi_hyp_para;
                                       tuning = Tuning(flux_differencing_kernel = FullSweepGlobal()))
    @test Trixi.remake(semi_hyp_para_global).cache.tuning ===
          semi_hyp_para_global.cache.tuning

    # The tuning is available for all volume integrals and does not change the
    # volume integral cache
    solver_weak_form = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)
    semi_weak_form = SemidiscretizationHyperbolic(mesh, equations,
                                                  initial_condition_convergence_test,
                                                  solver_weak_form;
                                                  boundary_conditions = boundary_condition_periodic)
    @test semi_weak_form.cache.tuning === Trixi.default_tuning()
    @test real(trixi_adapt(semi_weak_form; real_type = Float32)) == Float32
    semi_weak_form_full = trixi_adapt(semi_weak_form;
                                      tuning = Tuning(flux_differencing_kernel = FullSweep()))
    @test semi_weak_form_full.cache.tuning.flux_differencing_kernel === FullSweep()

    # The `cache` of a `P4estMeshView` is created differently
    mesh_view = P4estMeshView(mesh, [1, 2])
    cache_view = Trixi.create_cache_hyperbolic(mesh_view, equations, solver,
                                               nothing, Float64)
    @test cache_view.tuning === Trixi.default_tuning()

    # The GPU resource limits are not checked for CPU arrays, see also
    # "Unit: check_flux_differencing_shared_memory"
    mesh_3d = P4estMesh((1, 1, 1), polydeg = 1,
                        coordinates_min = (-1.0, -1.0, -1.0),
                        coordinates_max = (1.0, 1.0, 1.0),
                        periodicity = true)
    solver_3d = DGSEM(polydeg = 10, surface_flux = flux_lax_friedrichs,
                      volume_integral = VolumeIntegralFluxDifferencing(flux_central))
    semi_3d = SemidiscretizationHyperbolic(mesh_3d,
                                           LinearScalarAdvectionEquation3D(1.0, 1.0, 1.0),
                                           initial_condition_constant, solver_3d;
                                           boundary_conditions = boundary_condition_periodic)
    @test semi_3d.cache.tuning === Tuning()
    semi_3d_full_sweep = @test_logs min_level=Base.CoreLogging.Warn trixi_adapt(semi_3d;
                                                                                storage_type = Array,
                                                                                tuning = Tuning(flux_differencing_kernel = FullSweep()))
    @test semi_3d_full_sweep.cache.tuning.flux_differencing_kernel === FullSweep()

    # `semidiscretize` uses the real type of `semi` for the time span
    ode = semidiscretize(semi32, (0.0, 1.0))
    @test ode.p === semi32
    @test ode.tspan === (0.0f0, 1.0f0)
    @test ode.u0 isa Vector{Float32}
    ode = semidiscretize(semi, (0.0f0, 1.0f0))
    @test ode.p === semi
    @test ode.tspan === (0.0, 1.0)

    # The `SummaryCallback` warns if the time type differs from the real type of
    # the semidiscretization, e.g., when passing `dt = 1.0e-3` for `Float32`
    ode = semidiscretize(semi32, (0.0, 2.0e-3))
    callbacks = CallbackSet(SummaryCallback())
    alg = Trixi.CarpenterKennedy2N54()
    @test_logs (:warn, r"The time `t` has the type Float64") match_mode=:any redirect_stdout(devnull) do
        Trixi.solve(ode, alg; dt = 1.0e-3, callback = callbacks)
    end
    @test_logs min_level=Base.CoreLogging.Warn redirect_stdout(devnull) do
        Trixi.solve(ode, alg; dt = 1.0f-3, callback = callbacks)
    end

    # Custom semidiscretizations do not need to implement `real`, see the tutorial
    # `docs/literate/src/files/custom_semidiscretization.jl`
    struct CustomSemidiscretization{Semi} <: Trixi.AbstractSemidiscretization
        semi::Semi
    end
    Base.ndims(semi::CustomSemidiscretization) = ndims(semi.semi)
    function Trixi.mesh_equations_solver_cache(semi::CustomSemidiscretization)
        return Trixi.mesh_equations_solver_cache(semi.semi)
    end
    function rhs_custom!(du_ode, u_ode, semi_custom, t)
        return Trixi.rhs_hyperbolic!(du_ode, u_ode, semi_custom.semi, t)
    end
    semi_custom = CustomSemidiscretization(semi32)
    @test !applicable(real, semi_custom)
    @test Trixi.convert_tspan(semi_custom, (0.0, 1.0)) === (0.0, 1.0)
    ode = semidiscretize(semi32, (0.0f0, 2.0f-3))
    ode_custom = Trixi.ODEProblem(rhs_custom!, ode.u0, (0.0, 2.0e-3), semi_custom)
    @test_logs min_level=Base.CoreLogging.Warn redirect_stdout(devnull) do
        Trixi.solve(ode_custom, alg; dt = 1.0e-3, callback = callbacks)
    end
end

@testitem "Unit: trixi_adapt with BoundaryConditionDirichlet and BoundaryConditionNeumann" setup=[Setup] tags=[:misc_part1] begin
    using Adapt: Adapt

    # Boundary value function with data that `trixi_adapt` converts
    struct BoundaryValueConstant{RealT}
        u::RealT
    end
    function Adapt.adapt_structure(::Trixi.TrixiAdaptor{<:Any, RealT},
                                   boundary_value::BoundaryValueConstant) where {RealT}
        return BoundaryValueConstant(convert(RealT, boundary_value.u))
    end
    (boundary_value::BoundaryValueConstant)(x, t, equations) = SVector(boundary_value.u)

    mesh = P4estMesh((2, 2), polydeg = 1,
                     coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                     periodicity = false)
    equations = LinearScalarAdvectionEquation2D(1.0, 1.0)
    equations_parabolic = LaplaceDiffusion2D(0.1, equations)
    solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)
    boundary_condition = BoundaryConditionDirichlet(BoundaryValueConstant(1.0))
    boundary_conditions = (; x_neg = boundary_condition, x_pos = boundary_condition,
                           y_neg = boundary_condition, y_pos = boundary_condition)
    boundary_condition_parabolic = BoundaryConditionNeumann(BoundaryValueConstant(0.0))
    boundary_conditions_parabolic = (; x_neg = boundary_condition_parabolic,
                                     x_pos = boundary_condition_parabolic,
                                     y_neg = boundary_condition_parabolic,
                                     y_pos = boundary_condition_parabolic)
    semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                                 initial_condition_constant, solver;
                                                 boundary_conditions = (boundary_conditions,
                                                                        boundary_conditions_parabolic))

    semi32 = trixi_adapt(semi; real_type = Float32)
    (boundary_condition32,) = semi32.boundary_conditions.boundary_condition_types
    @test boundary_condition32.boundary_value_function.u isa Float32
    (boundary_condition_parabolic32,) = semi32.boundary_conditions_parabolic.boundary_condition_types
    @test boundary_condition_parabolic32.boundary_normal_flux_function.u isa Float32
end

@testitem "Unit: trixi_adapt with boundary conditions containing arrays" setup=[Setup] tags=[:misc_part1] begin
    using Adapt: Adapt

    # Boundary value function with mutable data, which `trixi_adapt` copies
    struct BoundaryValueArray{V}
        u::V
    end
    Adapt.@adapt_structure BoundaryValueArray
    (boundary_value::BoundaryValueArray)(x, t, equations) = SVector(boundary_value.u[1])
    boundary_data(bc::BoundaryConditionDirichlet) = bc.boundary_value_function.u
    boundary_data(bc::BoundaryConditionNeumann) = bc.boundary_normal_flux_function.u

    mesh = P4estMesh((2, 2), polydeg = 1,
                     coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                     periodicity = false, initial_refinement_level = 1)
    equations = LinearScalarAdvectionEquation2D(1.0, 1.0)
    equations_parabolic = LaplaceDiffusion2D(0.1, equations)
    solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)
    boundary_condition_x = BoundaryConditionDirichlet(BoundaryValueArray([1.0]))
    boundary_condition_y = BoundaryConditionDirichlet(BoundaryValueArray([2.0]))
    boundary_conditions = (; x_neg = boundary_condition_x, x_pos = boundary_condition_x,
                           y_neg = boundary_condition_y, y_pos = boundary_condition_y)
    boundary_condition_parabolic = BoundaryConditionNeumann(BoundaryValueArray([0.5]))
    boundary_conditions_parabolic = (; x_neg = boundary_condition_parabolic,
                                     x_pos = boundary_condition_parabolic,
                                     y_neg = boundary_condition_parabolic,
                                     y_pos = boundary_condition_parabolic)
    semi = SemidiscretizationHyperbolicParabolic(mesh, (equations, equations_parabolic),
                                                 initial_condition_constant, solver;
                                                 boundary_conditions = (boundary_conditions,
                                                                        boundary_conditions_parabolic))
    semi32 = trixi_adapt(semi; real_type = Float32)

    for (container, container32) in ((semi.boundary_conditions,
                                      semi32.boundary_conditions),
                                     (semi.boundary_conditions_parabolic,
                                      semi32.boundary_conditions_parabolic))
        @test all(boundary_condition -> eltype(boundary_data(boundary_condition)) ==
                                        Float32,
                  container32.boundary_condition_types)
        # `reinit!` (called after AMR) identifies the boundary conditions via `===`
        for (name, boundary_condition) in pairs(container.boundary_conditions)
            j = findfirst(bc -> bc === boundary_condition,
                          container.boundary_condition_types)
            @test container32.boundary_conditions[name] ===
                  container32.boundary_condition_types[j]
        end
        Trixi.reinit!(container32, semi32.cache)
        @test container32.boundary_indices == container.boundary_indices
        @test container32.boundary_symbol_indices == container.boundary_symbol_indices
    end

    u_ode = compute_coefficients(0.0, semi)
    du_ode = similar(u_ode)
    u_ode32 = compute_coefficients(0.0f0, semi32)
    du_ode32 = similar(u_ode32)
    for rhs! in (Trixi.rhs_hyperbolic!, Trixi.rhs_parabolic!)
        rhs!(du_ode, u_ode, semi, 0.0)
        rhs!(du_ode32, u_ode32, semi32, 0.0f0)
        @test eltype(du_ode32) == Float32
        @test isapprox(du_ode32, du_ode; rtol = 10 * eps(Float32))
    end
end

@testitem "Unit: trixi_adapt with BoundaryConditionFarField" setup=[Setup] tags=[:misc_part1] begin
    using Adapt: Adapt

    # Freestream value function with mutable data, which `trixi_adapt` copies
    struct FreestreamValueArray{V}
        u::V
    end
    Adapt.@adapt_structure FreestreamValueArray
    function (freestream::FreestreamValueArray)(x, t, equations)
        return SVector(freestream.u[1], freestream.u[2], freestream.u[3],
                       freestream.u[4])
    end

    mesh = P4estMesh((2, 2), polydeg = 1,
                     coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                     periodicity = false, initial_refinement_level = 1)
    equations = CompressibleEulerEquations2D(1.4)
    solver = DGSEM(polydeg = 2, surface_flux = flux_lax_friedrichs)
    u_x = collect(prim2cons(SVector(1.0, 0.3, -0.2, 1.0), equations))
    u_y = collect(prim2cons(SVector(1.1, 0.2, 0.1, 0.9), equations))
    boundary_condition_x = BoundaryConditionFarField(FreestreamValueArray(u_x))
    boundary_condition_y = BoundaryConditionFarField(FreestreamValueArray(u_y))
    boundary_conditions = (; x_neg = boundary_condition_x, x_pos = boundary_condition_x,
                           y_neg = boundary_condition_y, y_pos = boundary_condition_y)
    semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition_constant,
                                        solver;
                                        boundary_conditions = boundary_conditions)
    semi32 = trixi_adapt(semi; real_type = Float32)

    container = semi.boundary_conditions
    container32 = semi32.boundary_conditions
    @test all(bc -> eltype(bc.boundary_value_function.u) == Float32,
              container32.boundary_condition_types)
    # `reinit!` (called after AMR) identifies the boundary conditions via `===`
    for (name, boundary_condition) in pairs(container.boundary_conditions)
        j = findfirst(bc -> bc === boundary_condition,
                      container.boundary_condition_types)
        @test container32.boundary_conditions[name] ===
              container32.boundary_condition_types[j]
    end
    Trixi.reinit!(container32, semi32.cache)
    @test container32.boundary_indices == container.boundary_indices
    @test container32.boundary_symbol_indices == container.boundary_symbol_indices

    u_ode = compute_coefficients(0.0, semi)
    du_ode = similar(u_ode)
    u_ode32 = compute_coefficients(0.0f0, semi32)
    du_ode32 = similar(u_ode32)
    Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, 0.0)
    Trixi.rhs_hyperbolic!(du_ode32, u_ode32, semi32, 0.0f0)
    @test eltype(du_ode32) == Float32
    @test isapprox(du_ode32, du_ode; rtol = 10 * eps(Float32))
end

@testitem "Unit: PassiveTracerEquations entropy-conservative and entropy-stable fluxes" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    equations = PassiveTracerEquations(CompressibleEulerEquations2D(1.4), n_tracers = 2)

    # Pairs of states in primitive variables (ρ, v₁, v₂, p, χ₁, χ₂), with
    # subsonic and supersonic velocities and tracers with jumps of both signs
    prim_pairs = [
        (SVector(1.0, 0.1, 0.2, 1.0, 0.5, -0.3),
         SVector(1.2, -0.3, 0.4, 0.8, 0.9, 0.1)),
        (SVector(0.6, 1.5, -0.4, 0.5, -1.0, 2.0),
         SVector(1.4, 0.7, 0.9, 1.3, 0.4, -0.6)),
        (SVector(2.0, -2.5, 0.3, 0.4, 0.0, 1.0),
         SVector(0.3, -1.8, -0.2, 0.2, 1.5, 1.0)),
        (SVector(0.9, 0.0, 0.0, 1.1, 0.2, 0.2),
         SVector(0.9, 0.0, 0.0, 1.1, 0.7, -0.4))]
    orientations_or_normals = (1, 2, SVector(0.6, -0.8), SVector(-1.3, 0.4))

    # Jump of the entropy potential ρ v⋅n (as for the Euler equations)
    function psi_jump(u_ll, u_rr, orientation::Integer)
        return u_rr[orientation + 1] - u_ll[orientation + 1]
    end
    function psi_jump(u_ll, u_rr, normal_direction::AbstractVector)
        return (u_rr[2] - u_ll[2]) * normal_direction[1] +
               (u_rr[3] - u_ll[3]) * normal_direction[2]
    end

    # Entropy conservation of `FluxTracerEquationsCentral(flux_ranocha)` and entropy
    # stability of `FluxTracerEquationsUpwind` for the entropy of the tracer equations
    flux_ec = FluxTracerEquationsCentral(flux_ranocha)
    fluxes_es = (FluxTracerEquationsUpwind(flux_lax_friedrichs),
                 FluxTracerEquationsUpwind(FluxPlusDissipation(flux_ranocha,
                                                               DissipationLocalLaxFriedrichs())))
    for (prim_ll, prim_rr) in prim_pairs, orientation_or_normal in orientations_or_normals
        u_ll = prim2cons(prim_ll, equations)
        u_rr = prim2cons(prim_rr, equations)
        w_jump = cons2entropy(u_rr, equations) - cons2entropy(u_ll, equations)
        psi = psi_jump(u_ll, u_rr, orientation_or_normal)
        @test isapprox(dot(w_jump, flux_ec(u_ll, u_rr, orientation_or_normal, equations)),
                       psi; atol = 1.0e-12 * (1 + abs(psi)))
        for flux_es in fluxes_es
            @test dot(w_jump, flux_es(u_ll, u_rr, orientation_or_normal, equations)) <=
                  psi + 1.0e-12 * (1 + abs(psi))
        end
    end

    # The flow fluxes are those of the flow flux, and the tracers are upwinded with
    # its mass flux
    u_ll = prim2cons(prim_pairs[1][1], equations)
    u_rr = prim2cons(prim_pairs[1][2], equations)
    flow_equations = equations.flow_equations
    for orientation_or_normal in orientations_or_normals
        flux_upwind = FluxTracerEquationsUpwind(flux_lax_friedrichs)(u_ll, u_rr,
                                                                     orientation_or_normal,
                                                                     equations)
        flux_flow = flux_lax_friedrichs(Trixi.flow_variables(u_ll, equations),
                                        Trixi.flow_variables(u_rr, equations),
                                        orientation_or_normal, flow_equations)
        @test flux_upwind[1:4] ≈ flux_flow
        f_rho = flux_flow[1]
        chi_ll = Trixi.tracers(u_ll, equations)
        chi_rr = Trixi.tracers(u_rr, equations)
        @test flux_upwind[5:6] ≈
              f_rho * (chi_ll + chi_rr) / 2 - abs(f_rho) * (chi_rr - chi_ll) / 2
    end

    # Consistency: for equal states, the upwind flux is the physical flux
    u = prim2cons(prim_pairs[2][1], equations)
    for orientation_or_normal in orientations_or_normals
        @test FluxTracerEquationsUpwind(flux_lax_friedrichs)(u, u, orientation_or_normal,
                                                             equations) ≈
              flux(u, orientation_or_normal, equations)
    end
end

@testitem "Unit: Nested volume integrals" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    equations = CompressibleEulerEquations2D(1.4)
    basis = LobattoLegendreBasis(3)
    indicator_sc = IndicatorHennemannGassner(equations, basis,
                                             variable = density_pressure)
    volume_integral_wf = VolumeIntegralWeakForm()
    volume_integral_fd = VolumeIntegralFluxDifferencing(flux_ranocha)
    volume_integral_fv = VolumeIntegralPureLGLFiniteVolume(flux_hllc)
    volume_integral_adaptive = VolumeIntegralAdaptive(indicator = IndicatorEntropyChange(),
                                                      volume_integral_default = volume_integral_wf,
                                                      volume_integral_stabilized = volume_integral_fd)
    volume_integral = VolumeIntegralShockCapturingHGType(indicator_sc;
                                                         volume_integral_default = volume_integral_adaptive,
                                                         volume_integral_blend_high_order = volume_integral_fd,
                                                         volume_integral_blend_low_order = volume_integral_fv)

    # Tree of volume integrals
    @test Trixi.volume_integral_children(volume_integral_wf) === ()
    @test Trixi.volume_integral_children(volume_integral) ===
          (volume_integral_adaptive, volume_integral_fd, volume_integral_fv)
    visited = Any[]
    Trixi.foreach_volume_integral(volume_integral) do volume_integral_
        push!(visited, volume_integral_)
        return nothing
    end
    # `map` stops at the end of the shorter collection, so check the length first
    @test length(visited) == 6
    @test all(map(===, visited,
                  [volume_integral, volume_integral_adaptive, volume_integral_wf,
                      volume_integral_fd, volume_integral_fd, volume_integral_fv]))

    # Entries with the same name are shared if they are compatible
    cache1 = (; a = [zeros(2, 3)], b = 1)
    cache2 = (; a = [zeros(2, 3)], c = 2.0)
    cache = Trixi.merge_shared(cache1, cache2)
    @test keys(cache) == (:a, :b, :c)
    @test cache.a === cache2.a
    @test_throws ArgumentError Trixi.merge_shared(cache1, (; a = [zeros(2, 4)]))
    @test_throws ArgumentError Trixi.merge_shared(cache1, (; b = 1.0))

    # The subcell finite volume buffers of the children are shared
    mesh = TreeMesh((-1.0, -1.0), (1.0, 1.0), initial_refinement_level = 2,
                    periodicity = true)
    function create_semi(volume_integral)
        solver = DGSEM(basis, flux_hllc, volume_integral)
        return SemidiscretizationHyperbolic(mesh, equations, initial_condition_constant,
                                            solver;
                                            boundary_conditions = boundary_condition_periodic)
    end
    semi = create_semi(volume_integral)
    @test haskey(semi.cache, :fstar1_L_threaded)

    # Per-instance state stored in the volume integral objects is sized when the cache
    # is created, also for nested volume integrals
    indicator_entropy_correction = IndicatorEntropyCorrection(equations, basis)
    volume_integral_entropy_correction = VolumeIntegralAdaptive(indicator = indicator_entropy_correction,
                                                                volume_integral_default = volume_integral_wf,
                                                                volume_integral_stabilized = volume_integral_fv)
    semi = create_semi(VolumeIntegralShockCapturingHGType(indicator_sc;
                                                          volume_integral_default = volume_integral_entropy_correction,
                                                          volume_integral_blend_high_order = volume_integral_fd,
                                                          volume_integral_blend_low_order = volume_integral_fv))
    @test length(indicator_entropy_correction.cache.alpha) ==
          nelements(semi.solver, semi.cache)

    # At most one subcell limiter is supported, and only in some positions
    limiter_idp = SubcellLimiterIDP(equations, basis;
                                    positivity_variables_cons = ["rho"])
    volume_integral_sl = VolumeIntegralSubcellLimiting(limiter_idp;
                                                       volume_flux_dg = flux_ranocha,
                                                       volume_flux_fv = flux_hllc)
    @test_throws ArgumentError create_semi(VolumeIntegralAdaptive(indicator = indicator_sc,
                                                                  volume_integral_default = volume_integral_sl,
                                                                  volume_integral_stabilized = volume_integral_fd))
    @test_throws ArgumentError create_semi(VolumeIntegralAdaptive(indicator = indicator_sc,
                                                                  volume_integral_default = volume_integral_sl,
                                                                  volume_integral_stabilized = volume_integral_sl))
    # The subcell finite volume buffers are created for `volume_integral_low_order`
    @test_throws ArgumentError create_semi(VolumeIntegralSubcellLimiting(limiter_idp;
                                                                         volume_flux_dg = flux_ranocha,
                                                                         volume_integral_low_order = volume_integral_wf))
    semi = create_semi(VolumeIntegralAdaptive(indicator = indicator_sc,
                                              volume_integral_default = volume_integral_wf,
                                              volume_integral_stabilized = volume_integral_sl))
    @test haskey(semi.cache, :fstar1_L_threaded)
    @test haskey(semi.cache, :antidiffusive_fluxes)
    @test size(limiter_idp.cache.subcell_limiter_coefficients.alpha, 3) ==
          nelements(semi.solver, semi.cache)

    # The storage of subcell limiting is resized after mesh adaptation.
    # Fill the antidiffusive fluxes with `NaN`s first so that the check of the
    # element interfaces below does not depend on the content of the new memory.
    for antidiffusive_flux in (semi.cache.antidiffusive_fluxes.antidiffusive_flux1_L,
                               semi.cache.antidiffusive_fluxes.antidiffusive_flux1_R,
                               semi.cache.antidiffusive_fluxes.antidiffusive_flux2_L,
                               semi.cache.antidiffusive_fluxes.antidiffusive_flux2_R)
        fill!(antidiffusive_flux, NaN)
    end
    new_size = nelements(semi.solver, semi.cache) + 3
    Trixi.reinit_cache_all_volume_integrals!(semi.cache, mesh, semi.solver, new_size)
    (; antidiffusive_flux1_L, antidiffusive_flux2_R) = semi.cache.antidiffusive_fluxes
    @test size(antidiffusive_flux1_L, 4) == new_size
    @test size(limiter_idp.cache.subcell_limiter_coefficients.alpha, 3) == new_size
    # The antidiffusive fluxes at the element interfaces are zero
    @test iszero(antidiffusive_flux1_L[:, 1, :, :])
    @test iszero(antidiffusive_flux1_L[:, end, :, :])
    @test iszero(antidiffusive_flux2_R[:, :, 1, :])
    @test iszero(antidiffusive_flux2_R[:, :, end, :])

    # Subcell limiting is not supported for all meshes
    equations_1d = CompressibleEulerEquations1D(1.4)
    mesh_1d = TreeMesh(-1.0, 1.0, initial_refinement_level = 2, periodicity = true)
    limiter_idp_1d = SubcellLimiterIDP(equations_1d, basis;
                                       positivity_variables_cons = ["rho"])
    solver_1d = DGSEM(basis, flux_hllc,
                      VolumeIntegralSubcellLimiting(limiter_idp_1d;
                                                    volume_flux_dg = flux_ranocha,
                                                    volume_flux_fv = flux_hllc))
    @test_throws ArgumentError SemidiscretizationHyperbolic(mesh_1d, equations_1d,
                                                            initial_condition_constant,
                                                            solver_1d;
                                                            boundary_conditions = boundary_condition_periodic)
end

@testitem "Unit: Auxiliary variables" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Whether auxiliary variables are used is a fixed property of the equations
    equations = ConservativeLinearScalarAdvectionEquation3D()
    equations_no_aux = LinearScalarAdvectionEquation3D(0.5, -0.3, 0.2)
    @test nauxvariables(equations) == 3
    @test eachauxvariable(equations) == Base.OneTo(3)
    @test nauxvariables(equations_no_aux) == 0
    @test isempty(eachauxvariable(equations_no_aux))
    @test Trixi.auxvarnames(equations) == ("a1", "a2", "a3")
    @test Trixi.auxvarnames(equations_no_aux) == ()

    mesh = P4estMesh((2, 2, 2), polydeg = 1, coordinates_min = (-1.0, -1.0, -1.0),
                     coordinates_max = (1.0, 1.0, 1.0), periodicity = true)
    solver = DGSEM(polydeg = 2, surface_flux = flux_lax_friedrichs)
    initial_condition(x, t, equations) = SVector(sinpi(x[1] + x[2] + x[3]))
    # The auxiliary variables have to be continuous across the periodic boundaries
    aux_field(x, equations) = SVector(1 + 0.125f0 * sinpi(x[1]), 0.5f0 * sinpi(x[2]),
                                      -0.25f0 * cospi(x[3]))

    @timed_testset "Equations with auxiliary variables require aux_field" begin
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh, equations,
                                                                initial_condition,
                                                                solver;
                                                                boundary_conditions = boundary_condition_periodic)
        # `aux_field` has to return the correct number of auxiliary variables
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh, equations,
                                                                initial_condition,
                                                                solver;
                                                                boundary_conditions = boundary_condition_periodic,
                                                                aux_field = (x, equations) -> SVector(1,
                                                                                                      2))

        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions = boundary_condition_periodic,
                                            aux_field)
        (; aux, aux_interface) = semi.cache.aux_vars
        @test size(aux) == (3, 3, 3, 3, 8)
        @test !any(isnan, aux)
        @test !any(isnan, aux_interface)
        # The auxiliary variables are evaluated at the node coordinates
        node_coordinates = semi.cache.elements.node_coordinates
        @test all(aux[:, i, j, k, element] ≈
                  aux_field(node_coordinates[:, i, j, k, element], equations)
                  for i in 1:3, j in 1:3, k in 1:3, element in 1:8)
        # The auxiliary variables are continuous, so both sides of an interface agree
        @test aux_interface[1, :, :, :, :] ≈ aux_interface[2, :, :, :, :]
        @test_nowarn show(devnull, MIME"text/plain"(), semi)
        @test_nowarn show(devnull, MIME"text/plain"(), equations)
    end

    @timed_testset "Remake and automatic differentiation" begin
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions = boundary_condition_periodic,
                                            aux_field)
        @test Trixi.get_aux_field(semi.cache) === aux_field

        # `remake` evaluates the same `aux_field` again by default
        semi_remade = Trixi.remake(semi)
        @test semi_remade.cache.aux_vars.aux == semi.cache.aux_vars.aux
        @test semi_remade.cache.aux_vars.aux_interface ==
              semi.cache.aux_vars.aux_interface
        @test semi_remade.cache.aux_vars.aux_mortar == semi.cache.aux_vars.aux_mortar

        # `remake` is used to compute Jacobians via automatic differentiation
        @test jacobian_ad_forward(semi) ≈ jacobian_fd(semi)
    end

    @timed_testset "trixi_adapt" begin
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions = boundary_condition_periodic,
                                            aux_field)

        # The auxiliary variables are adapted together with the semidiscretization
        semi32 = trixi_adapt(semi; real_type = Float32)
        (; aux, aux_interface, aux_mortar) = semi32.cache.aux_vars
        @test aux isa Array{Float32, 5}
        @test aux_interface isa Array{Float32, 5}
        @test aux_mortar isa Array{Float32, 6}
        @test aux ≈ semi.cache.aux_vars.aux
        @test aux_interface ≈ semi.cache.aux_vars.aux_interface
        @test semi32.cache.aux_vars.aux_field === aux_field
        u_ode = compute_coefficients(0.0f0, semi32)
        du_ode = similar(u_ode)
        Trixi.rhs_hyperbolic!(du_ode, u_ode, semi32, 0.0f0)
        @test eltype(du_ode) == Float32
        @test all(isfinite, du_ode)
    end

    @timed_testset "Analysis and output functions get the auxiliary variables" begin
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions = boundary_condition_periodic,
                                            aux_field)
        u_ode = compute_coefficients(0.0, semi)
        # `integrate` calls `func(u, aux, equations)`.
        # The mean values of `aux[1] = 1 + 0.125 * sinpi(x[1])` and
        # `aux[2] = 0.5 * sinpi(x[2])` are one and zero.
        @test Trixi.integrate((u, aux, equations) -> aux[1], u_ode, semi) ≈ 1
        @test isapprox(Trixi.integrate((u, aux, equations) -> aux[2], u_ode, semi), 0;
                       atol = 1.0e-14)

        # Plots use `cons2prim(u, aux, equations)` by default
        @test Trixi.digest_solution_variables(equations, nothing) === cons2prim

        # Plots along a curve interpolate `aux[1]` in the same way as a solution
        # `u = aux[1]`. The mesh with `polydeg = 1` uses the search of p4est, the mesh
        # with `polydeg = 2` the general implementation.
        first_aux(u, aux, equations) = SVector(aux[1])
        mesh_quadratic = P4estMesh((2, 2, 2), polydeg = 2,
                                   coordinates_min = (-1.0, -1.0, -1.0),
                                   coordinates_max = (1.0, 1.0, 1.0), periodicity = true)
        for mesh_ in (mesh, mesh_quadratic)
            semi_ = SemidiscretizationHyperbolic(mesh_, equations,
                                                 initial_condition, solver;
                                                 boundary_conditions = boundary_condition_periodic,
                                                 aux_field)
            u_ode_ = compute_coefficients(0.0, semi_)
            aux_as_u_ode = vec(semi_.cache.aux_vars.aux[1, :, :, :, :])
            point = (0.1, -0.2, 0.3)
            pd_aux = PlotData1D(u_ode_, semi_; solution_variables = first_aux, point,
                                variable_names = ["a1"])
            pd_u = PlotData1D(aux_as_u_ode, semi_; solution_variables = cons2cons, point)
            @test pd_aux.data ≈ pd_u.data
        end
    end

    @timed_testset "No auxiliary variables for equations without them" begin
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh, equations_no_aux,
                                                                initial_condition,
                                                                solver;
                                                                boundary_conditions = boundary_condition_periodic,
                                                                aux_field)

        semi = SemidiscretizationHyperbolic(mesh, equations_no_aux, initial_condition,
                                            solver;
                                            boundary_conditions = boundary_condition_periodic)
        @test !haskey(semi.cache, :aux_vars)
        @test Trixi.get_aux_vars(semi.cache) === nothing
        @test Trixi.get_aux_interface_vars(semi.cache) === nothing
        @test Trixi.get_aux_mortar_vars(semi.cache) === nothing
        @test Trixi.get_aux_node_vars(nothing, equations_no_aux, solver, 1, 1, 1, 1) ===
              ()
        @test Trixi.get_aux_surface_node_vars(nothing, equations_no_aux, typeof(solver),
                                              1, 1, 1) === ()
    end

    @timed_testset "SemidiscretizationHyperbolicParabolic" begin
        equations_parabolic = LaplaceDiffusion3D(0.1, equations)
        equations_parabolic_no_aux = LaplaceDiffusion3D(0.1, equations_no_aux)
        @test nauxvariables(equations_parabolic) == 3
        @test Trixi.auxvarnames(equations_parabolic) == ("a1", "a2", "a3")
        @test nauxvariables(equations_parabolic_no_aux) == 0
        boundary_conditions = (boundary_condition_periodic, boundary_condition_periodic)

        @test_throws ArgumentError SemidiscretizationHyperbolicParabolic(mesh,
                                                                         (equations,
                                                                          equations_parabolic),
                                                                         initial_condition,
                                                                         solver;
                                                                         boundary_conditions)
        @test_throws ArgumentError SemidiscretizationHyperbolicParabolic(mesh,
                                                                         (equations_no_aux,
                                                                          equations_parabolic_no_aux),
                                                                         initial_condition,
                                                                         solver;
                                                                         boundary_conditions,
                                                                         aux_field)
        # The parabolic terms receive the auxiliary variables of the hyperbolic terms
        @test_throws ArgumentError SemidiscretizationHyperbolicParabolic(mesh,
                                                                         (equations,
                                                                          equations_parabolic_no_aux),
                                                                         initial_condition,
                                                                         solver;
                                                                         boundary_conditions,
                                                                         aux_field)

        semi = SemidiscretizationHyperbolicParabolic(mesh,
                                                     (equations, equations_parabolic),
                                                     initial_condition, solver;
                                                     boundary_conditions, aux_field)
        @test occursin("auxiliary variables",
                       sprint(show, MIME"text/plain"(), semi))

        # `remake` evaluates the same `aux_field` again by default
        semi_remade = Trixi.remake(semi)
        @test Trixi.get_aux_field(semi_remade.cache) === aux_field
        @test semi_remade.cache.aux_vars.aux == semi.cache.aux_vars.aux

        # `remake` is used to compute Jacobians via automatic differentiation
        A, _ = linear_structure_parabolic(semi)
        @test jacobian_ad_forward_parabolic(semi) ≈ Matrix(A)
    end

    @timed_testset "Parabolic boundary conditions" begin
        # The boundary values of `LaplaceDiffusion3D` do not depend on the auxiliary
        # variables
        equations_parabolic = LaplaceDiffusion3D(0.1, equations)
        flux_inner = SVector(5.0)
        u = SVector(2.0)
        aux = SVector(3.0, -1.0, 0.5)
        normal_direction = SVector(0.0, 2.0, 0.0)
        x = SVector(0.1, 0.2, 0.3)
        t = 0.5

        boundary_value(x, t, equations) = SVector(x[1] + t)
        boundary_condition = BoundaryConditionDirichlet(boundary_value)
        @test boundary_condition(flux_inner, u, aux, normal_direction, x, t,
                                 Trixi.Gradient(), equations_parabolic) ≈ SVector(0.6)
        @test boundary_condition(flux_inner, u, aux, normal_direction, x, t,
                                 Trixi.Divergence(), equations_parabolic) == flux_inner

        # The prescribed normal flux is scaled by `norm(normal_direction)`
        boundary_normal_flux(x, t, equations) = SVector(x[2] - t)
        boundary_condition = BoundaryConditionNeumann(boundary_normal_flux)
        @test boundary_condition(flux_inner, u, aux, normal_direction, x, t,
                                 Trixi.Gradient(), equations_parabolic) == flux_inner
        @test boundary_condition(flux_inner, u, aux, normal_direction, x, t,
                                 Trixi.Divergence(), equations_parabolic) ≈ SVector(-0.6)
    end
end

@testitem "Unit: FluxTurbo with auxiliary variables" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # The default precomputed variables of `FluxTurbo` are the conserved variables followed
    # by the auxiliary variables, and the default `flux_turbo` calls the fluxes with the
    # auxiliary variables of both nodes
    normal_direction = SVector(0.2, -0.3, 0.9)
    u_ll = SVector(1.2)
    u_rr = SVector(0.7)
    aux_ll = SVector(0.3, -0.5, 1.1)
    aux_rr = SVector(0.4, 0.2, -0.6)

    # Conservative equation
    equations = ConservativeLinearScalarAdvectionEquation3D()
    @test Trixi.nturbovars(flux_central, equations) == Val(4)
    turbo_ll = Trixi.cons2turbo(flux_central, u_ll..., aux_ll..., equations)
    turbo_rr = Trixi.cons2turbo(flux_central, u_rr..., aux_rr..., equations)
    @test turbo_ll == (u_ll..., aux_ll...)
    @test Trixi.flux_turbo(flux_central, turbo_ll..., turbo_rr..., normal_direction...,
                           equations) ≈
          flux_central(u_ll, u_rr, aux_ll, aux_rr, normal_direction, equations)
    # The fallback used outside of the turbo kernels forwards the auxiliary variables to
    # the wrapped flux
    @test FluxTurbo(flux_central)(u_ll, u_rr, aux_ll, aux_rr, normal_direction,
                                  equations) ==
          flux_central(u_ll, u_rr, aux_ll, aux_rr, normal_direction, equations)
    # The default `flux_turbo` detects precomputed variables without the auxiliary
    # variables
    @test_throws "requires the default layout of `cons2turbo`" Trixi.flux_turbo(flux_central,
                                                                                u_ll...,
                                                                                u_rr...,
                                                                                normal_direction...,
                                                                                equations)

    # Nonconservative equation: the node receiving the nonconservative flux passes its
    # own state and auxiliary variables first
    equations = NonconservativeLinearScalarAdvectionEquation3D()
    numerical_flux = (flux_central, flux_nonconservative_central)
    @test Trixi.nturbovars(numerical_flux, equations) == Val(4)
    turbo_ll = Trixi.cons2turbo(numerical_flux, u_ll..., aux_ll..., equations)
    turbo_rr = Trixi.cons2turbo(numerical_flux, u_rr..., aux_rr..., equations)
    flux_left, flux_right = Trixi.flux_turbo(numerical_flux, turbo_ll..., turbo_rr...,
                                             normal_direction..., equations)
    flux = flux_central(u_ll, u_rr, aux_ll, aux_rr, normal_direction, equations)
    @test flux_left ≈
          flux +
          0.5 * flux_nonconservative_central(u_ll, u_rr, aux_ll, aux_rr,
                                       normal_direction, equations)
    @test flux_right ≈
          flux +
          0.5 * flux_nonconservative_central(u_rr, u_ll, aux_rr, aux_ll,
                                       normal_direction, equations)

    # Equations without auxiliary variables are not affected
    equations = CompressibleEulerEquations3D(1.4)
    @test Trixi.nturbovars(flux_shima_etal, equations) == Val(5)
    u_ll = prim2cons(SVector(1.0, 0.1, -0.2, 0.3, 1.0), equations)
    u_rr = prim2cons(SVector(1.1, -0.1, 0.2, 0.1, 0.9), equations)
    turbo_ll = Trixi.cons2turbo(flux_shima_etal, u_ll..., equations)
    turbo_rr = Trixi.cons2turbo(flux_shima_etal, u_rr..., equations)
    @test Trixi.flux_turbo(flux_shima_etal, turbo_ll..., turbo_rr...,
                           normal_direction..., equations) ≈
          flux_shima_etal(u_ll, u_rr, normal_direction, equations)
end

@testitem "Unit: Auxiliary variables at mortars" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # We only need the statically refined mesh of the elixir. Thus, we do not run the
    # simulation by replacing `sol = solve(...)` with `sol = nothing`.
    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "p4est_3d_dgsem",
                           "elixir_advectionconservative_source_terms_nonconforming.jl");
                  sol = nothing)
    @test Trixi.nmortars(semi.cache.mortars) > 0
    aux_mortar = semi.cache.aux_vars.aux_mortar
    @test !any(isnan, aux_mortar)
    # The auxiliary variables of the large elements are interpolated to the surface nodes
    # of the small elements. In general, they differ from the values of the small elements.
    @test !(aux_mortar[1, :, :, :, :, :] ≈ aux_mortar[2, :, :, :, :, :])

    # Both sides agree if the auxiliary variables are polynomials of degree `polydeg`
    aux_field_polynomial(x, equations) = SVector(1 + x[1]^3, x[2] * x[3], -x[1]^2 * x[3])
    semi_polynomial = SemidiscretizationHyperbolic(mesh, equations, initial_condition,
                                                   solver; boundary_conditions,
                                                   aux_field = aux_field_polynomial)
    aux_mortar = semi_polynomial.cache.aux_vars.aux_mortar
    @test !any(isnan, aux_mortar)
    @test aux_mortar[1, :, :, :, :, :] ≈ aux_mortar[2, :, :, :, :, :]
end

@testitem "Unit: boundary_condition_do_nothing with auxiliary variables" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    equations = ConservativeLinearScalarAdvectionEquation3D()
    equations_noncons = NonconservativeLinearScalarAdvectionEquation3D()
    u = SVector(2.0)
    aux = SVector(3.0, -1.0, 0.5)
    outward_direction = SVector(0.2, -0.3, 0.4)
    x = SVector(0.1, 0.2, 0.3)
    t = 0.5

    @test boundary_condition_do_nothing(u, aux, outward_direction, x, t,
                                        flux_lax_friedrichs, equations) ≈
          flux(u, aux, outward_direction, equations)

    surface_fluxes = (flux_lax_friedrichs, flux_nonconservative_central)
    flux_cons, flux_noncons = boundary_condition_do_nothing(u, aux, outward_direction,
                                                            x, t, surface_fluxes,
                                                            equations_noncons)
    @test flux_cons ≈ flux_lax_friedrichs(u, u, aux, aux, outward_direction,
                              equations_noncons)
    @test flux_noncons ≈ flux_nonconservative_central(u, u, aux, aux,
                                       outward_direction,
                                       equations_noncons)

    # Parabolic boundary conditions with the same number of arguments return the inner
    # gradients or fluxes
    equations_parabolic = LaplaceDiffusion3D(0.1, equations)
    flux_inner = SVector(5.0)
    @test boundary_condition_do_nothing(flux_inner, u, outward_direction, x, t,
                                        Trixi.Gradient(), equations_parabolic) ==
          flux_inner
    @test boundary_condition_do_nothing(flux_inner, nothing, outward_direction, x, t,
                                        Trixi.Divergence(), equations_parabolic) ==
          flux_inner
    @test boundary_condition_do_nothing(flux_inner, u, aux, outward_direction, x, t,
                                        Trixi.Gradient(), equations_parabolic) ==
          flux_inner
    @test boundary_condition_do_nothing(flux_inner, u, aux, outward_direction, x, t,
                                        Trixi.Divergence(), equations_parabolic) ==
          flux_inner

    # A constant state is preserved for a constant velocity
    mesh = P4estMesh((2, 2, 2), polydeg = 1, coordinates_min = (-1.0, -1.0, -1.0),
                     coordinates_max = (1.0, 1.0, 1.0), periodicity = false)
    initial_condition_constant(x, t, equations) = SVector(1.0)
    aux_field(x, equations) = SVector(1.0, 0.5, 0.25)
    solvers = (DGSEM(polydeg = 2, surface_flux = flux_lax_friedrichs),
               DGSEM(polydeg = 2, surface_flux = surface_fluxes,
                     volume_integral = VolumeIntegralFluxDifferencing((flux_central,
                                                                       flux_nonconservative_central))))
    for (equations_, solver) in zip((equations, equations_noncons), solvers)
        semi = SemidiscretizationHyperbolic(mesh, equations_, initial_condition_constant,
                                            solver;
                                            boundary_conditions = boundary_condition_do_nothing,
                                            aux_field)
        u_ode = compute_coefficients(0.0, semi)
        du_ode = similar(u_ode)
        Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, 0.0)
        @test maximum(abs, du_ode) < 1.0e-12
    end

    # The same holds in 2D
    mesh_2d = P4estMesh((2, 2), polydeg = 1, coordinates_min = (-1.0, -1.0),
                        coordinates_max = (1.0, 1.0), periodicity = false)
    aux_field_2d(x, equations) = SVector(1.0, 0.5)
    equations_2d = (ConservativeLinearScalarAdvectionEquation2D(),
                    NonconservativeLinearScalarAdvectionEquation2D())
    for (equations_, solver) in zip(equations_2d, solvers)
        semi = SemidiscretizationHyperbolic(mesh_2d, equations_,
                                            initial_condition_constant, solver;
                                            boundary_conditions = boundary_condition_do_nothing,
                                            aux_field = aux_field_2d)
        u_ode = compute_coefficients(0.0, semi)
        du_ode = similar(u_ode)
        Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, 0.0)
        @test maximum(abs, du_ode) < 1.0e-12
    end
end

@testitem "Unit: Consistency check for ConservativeLinearScalarAdvectionEquation3D" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    equations = ConservativeLinearScalarAdvectionEquation3D()

    # Different states and auxiliary variables on both sides
    u_ll = SVector(0.4)
    u_rr = SVector(-0.2)
    aux_ll = SVector(0.5, -0.3, 0.2)
    aux_rr = SVector(-0.4, 0.1, 0.6)
    normal_direction = SVector(-1.2, 0.3, 0.7)
    unit_normals = (SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0),
                    SVector(0.0, 0.0, 1.0))

    @timed_testset "Consistency with the physical flux" begin
        for u in (u_ll, u_rr), aux in (aux_ll, aux_rr)
            for orientation in 1:3
                @test flux_central(u, u, aux, aux, orientation, equations) ≈
                      flux(u, aux, orientation, equations)
                @test flux_lax_friedrichs(u, u, aux, aux, orientation, equations) ≈
                      flux(u, aux, orientation, equations)
            end
            @test flux_central(u, u, aux, aux, normal_direction, equations) ≈
                  flux(u, aux, normal_direction, equations)
            @test flux_lax_friedrichs(u, u, aux, aux, normal_direction, equations) ≈
                  flux(u, aux, normal_direction, equations)
        end
    end

    @timed_testset "Agreement of normal_direction and orientation methods" begin
        for orientation in 1:3
            unit_normal = unit_normals[orientation]
            @test flux(u_ll, aux_ll, unit_normal, equations) ≈
                  flux(u_ll, aux_ll, orientation, equations)
            @test max_abs_speed(u_ll, u_rr, aux_ll, aux_rr, unit_normal, equations) ≈
                  max_abs_speed(u_ll, u_rr, aux_ll, aux_rr, orientation, equations)
            @test flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr, unit_normal,
                                      equations) ≈
                  flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr, orientation,
                                      equations)
        end
    end

    @timed_testset "Homogeneity in normal_direction" begin
        for factor in (2.5, 0.1)
            @test flux(u_ll, aux_ll, factor * normal_direction, equations) ≈
                  factor * flux(u_ll, aux_ll, normal_direction, equations)
            @test max_abs_speed(u_ll, u_rr, aux_ll, aux_rr, factor * normal_direction,
                                equations) ≈
                  factor *
                  max_abs_speed(u_ll, u_rr, aux_ll, aux_rr, normal_direction, equations)
            @test flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr,
                                      factor * normal_direction, equations) ≈
                  factor * flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr,
                                      normal_direction, equations)
        end
    end

    @timed_testset "Constant velocity agrees with LinearScalarAdvectionEquation3D" begin
        equations_constant = LinearScalarAdvectionEquation3D(aux_ll...)
        for orientation in 1:3
            @test flux(u_ll, aux_ll, orientation, equations) ≈
                  flux(u_ll, orientation, equations_constant)
            @test max_abs_speed(u_ll, u_rr, aux_ll, aux_ll, orientation, equations) ≈
                  max_abs_speed_naive(u_ll, u_rr, orientation, equations_constant)
        end
        @test flux(u_ll, aux_ll, normal_direction, equations) ≈
              flux(u_ll, normal_direction, equations_constant)
        @test max_abs_speed(u_ll, u_rr, aux_ll, aux_ll, normal_direction, equations) ≈
              max_abs_speed_naive(u_ll, u_rr, normal_direction, equations_constant)
        @test flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_ll, normal_direction,
                                  equations) ≈
              flux_lax_friedrichs(u_ll, u_rr, normal_direction, equations_constant)
        @test all(Trixi.max_abs_speeds(u_ll, aux_ll, equations) .≈
                  Trixi.max_abs_speeds(equations_constant))
    end
end

@testitem "Unit: Consistency check for NonconservativeLinearScalarAdvectionEquation3D" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    equations = NonconservativeLinearScalarAdvectionEquation3D()
    @test Trixi.have_nonconservative_terms(equations) == Trixi.True()
    @test nauxvariables(equations) == 3

    # Different states and auxiliary variables on both sides
    u_ll = SVector(0.4)
    u_rr = SVector(-0.2)
    aux_ll = SVector(0.5, -0.3, 0.2)
    aux_rr = SVector(-0.4, 0.1, 0.6)
    normal_direction = SVector(-1.2, 0.3, 0.7)
    unit_normals = (SVector(1.0, 0.0, 0.0), SVector(0.0, 1.0, 0.0),
                    SVector(0.0, 0.0, 1.0))

    @timed_testset "Vanishing physical flux" begin
        for orientation in 1:3
            @test flux(u_ll, aux_ll, orientation, equations) == zero(u_ll)
        end
        @test flux(u_ll, aux_ll, normal_direction, equations) == zero(u_ll)
    end

    @timed_testset "Consistency of the nonconservative flux" begin
        # For equal states, the central nonconservative flux is twice the advection
        # velocity in normal direction times the state, since it is scaled by 0.5 in
        # Trixi.jl
        for u in (u_ll, u_rr), aux in (aux_ll, aux_rr)
            @test flux_nonconservative_central(u, u, aux, aux, normal_direction,
                                               equations) ≈
                  2 * dot(aux, normal_direction) * u
        end
        # Only the auxiliary variables of the element receiving the flux are used
        @test flux_nonconservative_central(u_ll, u_rr, aux_ll, aux_rr, normal_direction,
                                           equations) ≈
              dot(aux_ll, normal_direction) * (u_ll + u_rr)
    end

    @timed_testset "Agreement of normal_direction and orientation methods" begin
        for orientation in 1:3
            unit_normal = unit_normals[orientation]
            @test flux_nonconservative_central(u_ll, u_rr, aux_ll, aux_rr, unit_normal,
                                               equations) ≈
                  flux_nonconservative_central(u_ll, u_rr, aux_ll, aux_rr, orientation,
                                               equations)
            @test flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr, unit_normal,
                                      equations) ≈
                  flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr, orientation,
                                      equations)
        end
    end

    @timed_testset "Homogeneity in normal_direction" begin
        for factor in (2.5, 0.1)
            @test flux_nonconservative_central(u_ll, u_rr, aux_ll, aux_rr,
                                               factor * normal_direction, equations) ≈
                  factor * flux_nonconservative_central(u_ll, u_rr, aux_ll, aux_rr,
                                               normal_direction, equations)
            @test flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr,
                                      factor * normal_direction, equations) ≈
                  factor * flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr,
                                      normal_direction, equations)
        end
    end

    @timed_testset "Constant velocity agrees with the conservative form" begin
        # For a constant advection velocity, the nonconservative discretization with
        # central fluxes and local Lax-Friedrichs dissipation is the same as the
        # conservative one (up to round-off errors)
        mesh = P4estMesh((2, 2, 2), polydeg = 1, coordinates_min = (-1.0, -1.0, -1.0),
                         coordinates_max = (1.0, 1.0, 1.0), periodicity = false)
        aux_field(x, equations) = SVector(0.75f0, -0.5f0, 0.25f0)
        function initial_condition(x, t, equations)
            return SVector(1 + 0.5f0 * sinpi(x[1] + 2 * x[2] - x[3]))
        end
        boundary_conditions = BoundaryConditionDirichlet(initial_condition)

        solver_nonconservative = DGSEM(polydeg = 3,
                                       surface_flux = (flux_lax_friedrichs,
                                                       flux_nonconservative_central),
                                       volume_integral = VolumeIntegralFluxDifferencing((flux_central,
                                                                                         flux_nonconservative_central)))
        semi_nonconservative = SemidiscretizationHyperbolic(mesh, equations,
                                                            initial_condition,
                                                            solver_nonconservative;
                                                            boundary_conditions,
                                                            aux_field)

        solver_conservative = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs,
                                    volume_integral = VolumeIntegralFluxDifferencing(flux_central))
        semi_conservative = SemidiscretizationHyperbolic(mesh,
                                                         ConservativeLinearScalarAdvectionEquation3D(),
                                                         initial_condition,
                                                         solver_conservative;
                                                         boundary_conditions,
                                                         aux_field)

        u_ode = compute_coefficients(0.0, semi_nonconservative)
        du_ode_nonconservative = similar(u_ode)
        du_ode_conservative = similar(u_ode)
        Trixi.rhs_hyperbolic!(du_ode_nonconservative, u_ode, semi_nonconservative, 0.0)
        Trixi.rhs_hyperbolic!(du_ode_conservative, u_ode, semi_conservative, 0.0)
        @test du_ode_nonconservative ≈ du_ode_conservative
    end
end

@testitem "Unit: Auxiliary variables 2D" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    equations = ConservativeLinearScalarAdvectionEquation2D()
    @test nauxvariables(equations) == 2
    @test Trixi.auxvarnames(equations) == ("a1", "a2")

    mesh = P4estMesh((2, 2), polydeg = 1, coordinates_min = (-1.0, -1.0),
                     coordinates_max = (1.0, 1.0), periodicity = true)
    solver = DGSEM(polydeg = 2, surface_flux = flux_lax_friedrichs)
    initial_condition(x, t, equations) = SVector(sinpi(x[1] + x[2]))
    # The auxiliary variables have to be continuous across the periodic boundaries
    aux_field(x, equations) = SVector(1 + 0.125f0 * sinpi(x[1]), 0.5f0 * sinpi(x[2]))

    @timed_testset "Initialization" begin
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions = boundary_condition_periodic,
                                            aux_field)
        (; aux, aux_interface, aux_mortar) = semi.cache.aux_vars
        @test size(aux) == (2, 3, 3, 4)
        @test size(aux_interface) == (2, 2, 3, Trixi.ninterfaces(semi.cache.interfaces))
        @test size(aux_mortar) == (2, 2, 2, 3, 0)
        @test !any(isnan, aux)
        @test !any(isnan, aux_interface)
        # The auxiliary variables are evaluated at the node coordinates
        node_coordinates = semi.cache.elements.node_coordinates
        @test all(aux[:, i, j, element] ≈
                  aux_field(node_coordinates[:, i, j, element], equations)
                  for i in 1:3, j in 1:3, element in 1:4)
        # The auxiliary variables are continuous, so both sides of an interface agree
        @test aux_interface[1, :, :, :] ≈ aux_interface[2, :, :, :]
    end

    @timed_testset "Analysis functions get the auxiliary variables" begin
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions = boundary_condition_periodic,
                                            aux_field)
        u_ode = compute_coefficients(0.0, semi)
        # `integrate` calls `func(u, aux, equations)`.
        # The mean values of `aux[1] = 1 + 0.125 * sinpi(x[1])` and
        # `aux[2] = 0.5 * sinpi(x[2])` are one and zero.
        @test Trixi.integrate((u, aux, equations) -> aux[1], u_ode, semi) ≈ 1
        @test isapprox(Trixi.integrate((u, aux, equations) -> aux[2], u_ode, semi), 0;
                       atol = 1.0e-14)

        # The entropy variables of `ConservativeLinearScalarAdvectionEquation2D` are the
        # conservative variables, so the relaxation methods integrate `u ⋅ u` here
        u = Trixi.wrap_array(u_ode, semi)
        @test Trixi.integrate_w_dot_stage(u, u, mesh, equations, solver, semi.cache) ≈
              Trixi.integrate((u, aux, equations) -> u[1]^2, u_ode, semi)

        @test PlotData2D(u_ode, semi) isa Trixi.PlotData2DTriangulated

        # Plots interpolate `aux[1]` in the same way as a solution `u = aux[1]`.
        # Along a curve, the mesh with `polydeg = 1` uses the search of p4est, the mesh
        # with `polydeg = 2` the general implementation.
        first_aux(u, aux, equations) = SVector(aux[1])
        function Trixi.varnames(::typeof(first_aux),
                                ::ConservativeLinearScalarAdvectionEquation2D)
            return ("a1",)
        end
        mesh_quadratic = P4estMesh((2, 2), polydeg = 2,
                                   coordinates_min = (-1.0, -1.0),
                                   coordinates_max = (1.0, 1.0), periodicity = true)
        curve = vcat(range(-0.9, 0.9, length = 17)', fill(-0.2, 1, 17))
        for mesh_ in (mesh, mesh_quadratic)
            semi_ = SemidiscretizationHyperbolic(mesh_, equations,
                                                 initial_condition, solver;
                                                 boundary_conditions = boundary_condition_periodic,
                                                 aux_field)
            u_ode_ = compute_coefficients(0.0, semi_)
            aux_as_u_ode = vec(semi_.cache.aux_vars.aux[1, :, :, :])
            pd_aux = PlotData2D(u_ode_, semi_; solution_variables = first_aux)
            pd_u = PlotData2D(aux_as_u_ode, semi_; solution_variables = cons2cons)
            @test pd_aux.data ≈ pd_u.data
            @test pd_aux.face_data ≈ pd_u.face_data
            pd_aux = PlotData1D(u_ode_, semi_; solution_variables = first_aux, curve,
                                variable_names = ["a1"])
            pd_u = PlotData1D(aux_as_u_ode, semi_; solution_variables = cons2cons, curve)
            @test pd_aux.data ≈ pd_u.data
        end
    end

    @timed_testset "Unsupported meshes and solvers" begin
        # The interface values are copied from the volume nodes, which requires
        # Gauss-Lobatto-Legendre nodes
        solver_gauss = DGSEM(polydeg = 2, surface_flux = flux_lax_friedrichs,
                             basis_type = GaussLegendreBasis)
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh, equations,
                                                                initial_condition,
                                                                solver_gauss;
                                                                boundary_conditions = boundary_condition_periodic,
                                                                aux_field)

        mesh_tree = TreeMesh((-1.0, -1.0), (1.0, 1.0), initial_refinement_level = 1,
                             periodicity = true)
        @test_throws ArgumentError SemidiscretizationHyperbolic(mesh_tree, equations,
                                                                initial_condition,
                                                                solver;
                                                                boundary_conditions = boundary_condition_periodic,
                                                                aux_field)
    end
end

@testitem "Unit: Auxiliary variables at mortars 2D" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # We only need the statically refined mesh of the elixir. Thus, we do not run the
    # simulation by replacing `sol = solve(...)` with `sol = nothing`.
    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "p4est_2d_dgsem",
                           "elixir_advectionconservative_source_terms_nonconforming.jl");
                  sol = nothing)
    @test Trixi.nmortars(semi.cache.mortars) > 0
    aux_mortar = semi.cache.aux_vars.aux_mortar
    @test !any(isnan, aux_mortar)
    # The auxiliary variables of the large elements are interpolated to the surface nodes
    # of the small elements. In general, they differ from the values of the small elements.
    @test !(aux_mortar[1, :, :, :, :] ≈ aux_mortar[2, :, :, :, :])

    # Both sides agree if the auxiliary variables are polynomials of degree `polydeg`
    aux_field_polynomial(x, equations) = SVector(1 + x[1]^3, x[1] * x[2]^2)
    semi_polynomial = SemidiscretizationHyperbolic(mesh, equations, initial_condition,
                                                   solver; boundary_conditions,
                                                   aux_field = aux_field_polynomial)
    aux_mortar = semi_polynomial.cache.aux_vars.aux_mortar
    @test !any(isnan, aux_mortar)
    @test aux_mortar[1, :, :, :, :] ≈ aux_mortar[2, :, :, :, :]
end

@testitem "Unit: Consistency check for ConservativeLinearScalarAdvectionEquation2D" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    equations = ConservativeLinearScalarAdvectionEquation2D()

    # Different states and auxiliary variables on both sides
    u_ll = SVector(0.4)
    u_rr = SVector(-0.2)
    aux_ll = SVector(0.5, -0.3)
    aux_rr = SVector(-0.4, 0.6)
    normal_direction = SVector(-1.2, 0.3)
    unit_normals = (SVector(1.0, 0.0), SVector(0.0, 1.0))

    @timed_testset "Consistency with the physical flux" begin
        for u in (u_ll, u_rr), aux in (aux_ll, aux_rr)
            for orientation in 1:2
                @test flux_central(u, u, aux, aux, orientation, equations) ≈
                      flux(u, aux, orientation, equations)
                @test flux_lax_friedrichs(u, u, aux, aux, orientation, equations) ≈
                      flux(u, aux, orientation, equations)
            end
            @test flux_central(u, u, aux, aux, normal_direction, equations) ≈
                  flux(u, aux, normal_direction, equations)
            @test flux_lax_friedrichs(u, u, aux, aux, normal_direction, equations) ≈
                  flux(u, aux, normal_direction, equations)
        end
    end

    @timed_testset "Agreement of normal_direction and orientation methods" begin
        for orientation in 1:2
            unit_normal = unit_normals[orientation]
            @test flux(u_ll, aux_ll, unit_normal, equations) ≈
                  flux(u_ll, aux_ll, orientation, equations)
            @test max_abs_speed(u_ll, u_rr, aux_ll, aux_rr, unit_normal, equations) ≈
                  max_abs_speed(u_ll, u_rr, aux_ll, aux_rr, orientation, equations)
            @test flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr, unit_normal,
                                      equations) ≈
                  flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr, orientation,
                                      equations)
        end
    end

    @timed_testset "Homogeneity in normal_direction" begin
        for factor in (2.5, 0.1)
            @test flux(u_ll, aux_ll, factor * normal_direction, equations) ≈
                  factor * flux(u_ll, aux_ll, normal_direction, equations)
            @test max_abs_speed(u_ll, u_rr, aux_ll, aux_rr, factor * normal_direction,
                                equations) ≈
                  factor *
                  max_abs_speed(u_ll, u_rr, aux_ll, aux_rr, normal_direction, equations)
            @test flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr,
                                      factor * normal_direction, equations) ≈
                  factor * flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr,
                                      normal_direction, equations)
        end
    end

    @timed_testset "Constant velocity agrees with LinearScalarAdvectionEquation2D" begin
        equations_constant = LinearScalarAdvectionEquation2D(aux_ll...)
        for orientation in 1:2
            @test flux(u_ll, aux_ll, orientation, equations) ≈
                  flux(u_ll, orientation, equations_constant)
            @test max_abs_speed(u_ll, u_rr, aux_ll, aux_ll, orientation, equations) ≈
                  max_abs_speed_naive(u_ll, u_rr, orientation, equations_constant)
        end
        @test flux(u_ll, aux_ll, normal_direction, equations) ≈
              flux(u_ll, normal_direction, equations_constant)
        @test max_abs_speed(u_ll, u_rr, aux_ll, aux_ll, normal_direction, equations) ≈
              max_abs_speed_naive(u_ll, u_rr, normal_direction, equations_constant)
        @test flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_ll, normal_direction,
                                  equations) ≈
              flux_lax_friedrichs(u_ll, u_rr, normal_direction, equations_constant)
        @test all(Trixi.max_abs_speeds(u_ll, aux_ll, equations) .≈
                  Trixi.max_abs_speeds(equations_constant))
    end
end

@testitem "Unit: Consistency check for NonconservativeLinearScalarAdvectionEquation2D" setup=[
    Setup,
    UnitTests
] tags=[:misc_part1] begin
    equations = NonconservativeLinearScalarAdvectionEquation2D()
    @test Trixi.have_nonconservative_terms(equations) == Trixi.True()
    @test nauxvariables(equations) == 2

    # Different states and auxiliary variables on both sides
    u_ll = SVector(0.4)
    u_rr = SVector(-0.2)
    aux_ll = SVector(0.5, -0.3)
    aux_rr = SVector(-0.4, 0.6)
    normal_direction = SVector(-1.2, 0.3)
    unit_normals = (SVector(1.0, 0.0), SVector(0.0, 1.0))

    @timed_testset "Vanishing physical flux" begin
        for orientation in 1:2
            @test flux(u_ll, aux_ll, orientation, equations) == zero(u_ll)
        end
        @test flux(u_ll, aux_ll, normal_direction, equations) == zero(u_ll)
    end

    @timed_testset "Consistency of the nonconservative flux" begin
        # For equal states, the central nonconservative flux is twice the advection
        # velocity in normal direction times the state, since it is scaled by 0.5 in
        # Trixi.jl
        for u in (u_ll, u_rr), aux in (aux_ll, aux_rr)
            @test flux_nonconservative_central(u, u, aux, aux, normal_direction,
                                               equations) ≈
                  2 * dot(aux, normal_direction) * u
        end
        # Only the auxiliary variables of the element receiving the flux are used
        @test flux_nonconservative_central(u_ll, u_rr, aux_ll, aux_rr, normal_direction,
                                           equations) ≈
              dot(aux_ll, normal_direction) * (u_ll + u_rr)
    end

    @timed_testset "Agreement of normal_direction and orientation methods" begin
        for orientation in 1:2
            unit_normal = unit_normals[orientation]
            @test flux_nonconservative_central(u_ll, u_rr, aux_ll, aux_rr, unit_normal,
                                               equations) ≈
                  flux_nonconservative_central(u_ll, u_rr, aux_ll, aux_rr, orientation,
                                               equations)
            @test flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr, unit_normal,
                                      equations) ≈
                  flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr, orientation,
                                      equations)
        end
    end

    @timed_testset "Homogeneity in normal_direction" begin
        for factor in (2.5, 0.1)
            @test flux_nonconservative_central(u_ll, u_rr, aux_ll, aux_rr,
                                               factor * normal_direction, equations) ≈
                  factor * flux_nonconservative_central(u_ll, u_rr, aux_ll, aux_rr,
                                               normal_direction, equations)
            @test flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr,
                                      factor * normal_direction, equations) ≈
                  factor * flux_lax_friedrichs(u_ll, u_rr, aux_ll, aux_rr,
                                      normal_direction, equations)
        end
    end

    @timed_testset "Constant velocity agrees with the conservative form" begin
        # For a constant advection velocity, the nonconservative discretization with
        # central fluxes and local Lax-Friedrichs dissipation is the same as the
        # conservative one (up to round-off errors). The mesh is statically refined to
        # include mortars.
        trixi_include(@__MODULE__,
                      joinpath(examples_dir(), "p4est_2d_dgsem",
                               "elixir_advectionconservative_source_terms_nonconforming.jl");
                      sol = nothing)
        aux_field_constant(x, equations) = SVector(0.75f0, -0.5f0)
        function initial_condition_nonperiodic(x, t, equations)
            return SVector(1 + 0.5f0 * sinpi(x[1] + 2 * x[2]))
        end
        boundary_conditions = BoundaryConditionDirichlet(initial_condition_nonperiodic)

        solver_nonconservative = DGSEM(polydeg = 3,
                                       surface_flux = (flux_lax_friedrichs,
                                                       flux_nonconservative_central),
                                       volume_integral = VolumeIntegralFluxDifferencing((flux_central,
                                                                                         flux_nonconservative_central)))
        semi_nonconservative = SemidiscretizationHyperbolic(mesh,
                                                            NonconservativeLinearScalarAdvectionEquation2D(),
                                                            initial_condition_nonperiodic,
                                                            solver_nonconservative;
                                                            boundary_conditions,
                                                            aux_field = aux_field_constant)

        solver_conservative = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs,
                                    volume_integral = VolumeIntegralFluxDifferencing(flux_central))
        semi_conservative = SemidiscretizationHyperbolic(mesh,
                                                         ConservativeLinearScalarAdvectionEquation2D(),
                                                         initial_condition_nonperiodic,
                                                         solver_conservative;
                                                         boundary_conditions,
                                                         aux_field = aux_field_constant)

        u_ode = compute_coefficients(0.0, semi_nonconservative)
        du_ode_nonconservative = similar(u_ode)
        du_ode_conservative = similar(u_ode)
        Trixi.rhs_hyperbolic!(du_ode_nonconservative, u_ode, semi_nonconservative, 0.0)
        Trixi.rhs_hyperbolic!(du_ode_conservative, u_ode, semi_conservative, 0.0)
        @test du_ode_nonconservative ≈ du_ode_conservative
    end
end

@testitem "Unit: check_axes of the storage of volume integrals" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Check the storage of all volume integrals in the tree with root `dg.volume_integral`
    # for correct and wrongly sized subcell finite volume buffers
    function test_check_axes_volume_integrals(semi)
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        (; volume_integral) = dg
        @test Trixi.check_axes_volume_integrals(mesh, equations, volume_integral,
                                                dg, cache) === nothing
        @test (@allocated Trixi.check_axes_volume_integrals(mesh, equations,
                                                            volume_integral,
                                                            dg, cache)) == 0

        # A composite with `volume_integral` as a child checks the whole tree
        volume_integral_nested = VolumeIntegralAdaptive(indicator = IndicatorEntropyChange(),
                                                        volume_integral_default = VolumeIntegralWeakForm(),
                                                        volume_integral_stabilized = volume_integral)

        # Wrong number of subcell interfaces
        fstar1_L_wrong = [similar(f, size(f, 1), size(f, 2) - 1, size(f)[3:end]...)
                          for f in cache.fstar1_L_threaded]
        cache_wrong = (; cache..., fstar1_L_threaded = fstar1_L_wrong)
        @test_throws DimensionMismatch Trixi.check_axes_volume_integrals(mesh, equations,
                                                                         volume_integral,
                                                                         dg, cache_wrong)
        @test_throws DimensionMismatch Trixi.check_axes_volume_integrals(mesh, equations,
                                                                         volume_integral_nested,
                                                                         dg, cache_wrong)
        # Volume integrals without storage of their own do not check anything
        @test Trixi.check_axes_volume_integral(mesh, equations,
                                               VolumeIntegralWeakForm(),
                                               dg, cache_wrong) === nothing

        # Too few thread-local buffers
        cache_wrong = (; cache...,
                       fstar1_R_threaded = cache.fstar1_R_threaded[1:(end - 1)])
        @test_throws DimensionMismatch Trixi.check_axes_volume_integrals(mesh, equations,
                                                                         volume_integral,
                                                                         dg, cache_wrong)

        # Subcell normal vectors of non-Cartesian meshes for a wrong number of elements
        if haskey(cache, :normal_vectors)
            normal_vectors_wrong = deepcopy(cache.normal_vectors)
            resize!(normal_vectors_wrong, nelements(dg, cache) + 1)
            cache_wrong = (; cache..., normal_vectors = normal_vectors_wrong)
            @test_throws DimensionMismatch Trixi.check_axes_volume_integrals(mesh,
                                                                             equations,
                                                                             volume_integral,
                                                                             dg,
                                                                             cache_wrong)
        end

        return nothing
    end

    # We only need the semidiscretizations of most elixirs below. Thus, we do not run
    # the simulations by replacing `sol = solve(...)` with `sol = nothing`.
    for (mesh_name, elixir) in (("TreeMesh{1}",
                                 joinpath("tree_1d_dgsem",
                                          "elixir_euler_sedov_blast_wave.jl")),
                                ("StructuredMesh{1}",
                                 joinpath("structured_1d_dgsem",
                                          "elixir_euler_shu_osher_nonuniform_fvO2.jl")),
                                ("TreeMesh{2}",
                                 joinpath("tree_2d_dgsem", "elixir_euler_blast_wave.jl")),
                                ("StructuredMesh{2}",
                                 joinpath("structured_2d_dgsem", "elixir_euler_sedov.jl")),
                                ("TreeMesh{3}",
                                 joinpath("tree_3d_dgsem",
                                          "elixir_euler_sedov_blast_wave.jl")),
                                ("P4estMesh{3}",
                                 joinpath("p4est_3d_dgsem", "elixir_euler_sedov.jl")))
        trixi_include(@__MODULE__, joinpath(examples_dir(), elixir); sol = nothing)
        @testset "$mesh_name" begin
            # The elixir defines new methods, so we need the latest world age
            Base.invokelatest(test_check_axes_volume_integrals, semi)
        end
    end

    # The subcell normal vectors are resized and reinitialized after mesh adaptation
    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "p4est_2d_dgsem",
                           "elixir_euler_blast_wave_amr.jl"); maxiters = 1)
    @testset "P4estMesh{2} with AMR" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        # The initial mesh has `initial_refinement_level = 1`
        @test nelements(dg, cache) != 4 * Trixi.ntrees(mesh)
        test_check_axes_volume_integrals(semi)
    end

    # The shock-capturing composites check their inputs, the storage of the tree of
    # volume integrals, and the blending factors returned by the indicator
    trixi_include(@__MODULE__,
                  joinpath(examples_dir(), "tree_2d_dgsem",
                           "elixir_euler_blast_wave.jl"); sol = nothing)

    struct IndicatorWrongSize end
    function (::IndicatorWrongSize)(u, mesh, equations, dg, cache; kwargs...)
        return zeros(eltype(u), nelements(dg, cache) - 1)
    end

    @testset "Shock-capturing composites" begin
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        nonconservative_terms = Trixi.have_nonconservative_terms(equations)
        # `u` does not keep `u_ode` alive
        u_ode = Trixi.compute_coefficients(0.0, semi)
        u = Trixi.wrap_array(u_ode, semi)
        GC.@preserve u_ode begin
            du = zero(u)
            du_wrong = similar(du, size(du)[1:(end - 1)]..., size(du, ndims(du)) - 1)

            (; volume_integral) = dg
            @test volume_integral isa Trixi.VolumeIntegralShockCapturingHGType
            (; indicator, volume_integral_default, volume_integral_blend_high_order,
            volume_integral_blend_low_order) = volume_integral
            volume_integral_adaptive = VolumeIntegralAdaptive(; indicator,
                                                              volume_integral_default,
                                                              volume_integral_stabilized = volume_integral_blend_low_order)

            for volume_integral_ in (volume_integral, volume_integral_adaptive)
                @test Trixi.calc_volume_integral!(nothing, du, u, mesh,
                                                  nonconservative_terms, equations,
                                                  volume_integral_, dg, cache) === nothing
                @test_throws DimensionMismatch Trixi.calc_volume_integral!(nothing,
                                                                           du_wrong,
                                                                           u, mesh,
                                                                           nonconservative_terms,
                                                                           equations,
                                                                           volume_integral_,
                                                                           dg, cache)
            end

            volume_integral_wrong_alpha = Trixi.VolumeIntegralShockCapturingHGType(IndicatorWrongSize();
                                                                                   volume_integral_default,
                                                                                   volume_integral_blend_high_order,
                                                                                   volume_integral_blend_low_order)
            @test_throws DimensionMismatch Trixi.calc_volume_integral!(nothing, du, u, mesh,
                                                                       nonconservative_terms,
                                                                       equations,
                                                                       volume_integral_wrong_alpha,
                                                                       dg, cache)

            # The subcell interface coordinates of the second-order finite volume method
            # must be computed from a basis with as many nodes as the basis of the solver
            @test Trixi.polydeg(dg) == 3
            for basis_ in (LobattoLegendreBasis(2), LobattoLegendreBasis(5))
                volume_integral_wrong_basis = VolumeIntegralShockCapturingRRG(basis_,
                                                                              indicator)
                @test_throws DimensionMismatch Trixi.calc_volume_integral!(nothing, du, u,
                                                                           mesh,
                                                                           nonconservative_terms,
                                                                           equations,
                                                                           volume_integral_wrong_basis,
                                                                           dg, cache)
            end
            volume_integral_rrg = VolumeIntegralShockCapturingRRG(dg.basis, indicator)
            @test Trixi.calc_volume_integral!(nothing, du, u, mesh, nonconservative_terms,
                                              equations, volume_integral_rrg,
                                              dg, cache) === nothing
        end
    end

    # The entropy correction volume integrals store the result of their default volume
    # integral in thread-local buffers of their indicator, which are shaped like `du` of
    # a single element, and check them together with their blending factors
    @testset "Entropy correction composites" begin
        (; volume_integral) = solver
        (; indicator, volume_integral_blend_low_order) = volume_integral
        volume_integral_wf = VolumeIntegralWeakForm()
        function create_semi(volume_integral_)
            return SemidiscretizationHyperbolic(mesh, equations, initial_condition,
                                                DGSEM(basis, surface_flux,
                                                      volume_integral_);
                                                boundary_conditions = boundary_condition_periodic)
        end
        function allocated_check_axes(mesh, equations, volume_integral, dg, cache)
            return @allocated Trixi.check_axes_volume_integrals(mesh, equations,
                                                                volume_integral,
                                                                dg, cache)
        end

        indicator_ec = IndicatorEntropyCorrection(equations, basis)
        volume_integral_ec = VolumeIntegralAdaptive(indicator = indicator_ec,
                                                    volume_integral_default = volume_integral_wf,
                                                    volume_integral_stabilized = volume_integral_blend_low_order)
        indicator_combined = IndicatorEntropyCorrectionShockCapturingCombined(indicator_shock_capturing = indicator,
                                                                              indicator_entropy_correction = IndicatorEntropyCorrection(equations,
                                                                                                                                        basis))
        volume_integral_combined = VolumeIntegralAdaptive(indicator = indicator_combined,
                                                          volume_integral_default = volume_integral_wf,
                                                          volume_integral_stabilized = volume_integral_blend_low_order)
        # Each indicator has its own buffers, so entropy correction volume integrals
        # can be nested in each other
        volume_integral_nested_default = VolumeIntegralAdaptive(indicator = IndicatorEntropyCorrection(equations,
                                                                                                       basis),
                                                                volume_integral_default = volume_integral_ec,
                                                                volume_integral_stabilized = volume_integral_blend_low_order)
        volume_integral_nested_stabilized = VolumeIntegralAdaptive(indicator = IndicatorEntropyCorrection(equations,
                                                                                                          basis),
                                                                   volume_integral_default = volume_integral_wf,
                                                                   volume_integral_stabilized = volume_integral_ec)

        for (volume_integral_, indicator_ec_) in ((volume_integral_ec, indicator_ec),
                                                  (volume_integral_combined,
                                                   indicator_combined.indicator_entropy_correction),
                                                  (volume_integral_nested_default,
                                                   volume_integral_nested_default.indicator),
                                                  (volume_integral_nested_stabilized,
                                                   volume_integral_nested_stabilized.indicator))
            semi_ = create_semi(volume_integral_)
            mesh_, equations_, dg_, cache_ = Trixi.mesh_equations_solver_cache(semi_)
            nonconservative_terms = Trixi.have_nonconservative_terms(equations_)
            # `u` does not keep `u_ode` alive
            u_ode = Trixi.compute_coefficients(0.0, semi_)
            u = Trixi.wrap_array(u_ode, semi_)
            GC.@preserve u_ode begin
                du = zero(u)

                (; volume_integral_values_threaded) = indicator_ec_.cache
                @test length(volume_integral_values_threaded) == Threads.maxthreadid()
                @test all(==(size(du)[1:(end - 1)]), size.(volume_integral_values_threaded))
                @test Trixi.check_axes_volume_integrals(mesh_, equations_, volume_integral_,
                                                        dg_, cache_) === nothing
                # Measure inside a function since accessing global variables allocates
                @test allocated_check_axes(mesh_, equations_, volume_integral_,
                                           dg_, cache_) == 0
                @test Trixi.calc_volume_integral!(nothing, du, u, mesh_,
                                                  nonconservative_terms, equations_,
                                                  volume_integral_, dg_, cache_) === nothing

                # Too few thread-local buffers
                values_last = pop!(volume_integral_values_threaded)
                @test_throws DimensionMismatch Trixi.check_axes_volume_integrals(mesh_,
                                                                                 equations_,
                                                                                 volume_integral_,
                                                                                 dg_,
                                                                                 cache_)
                push!(volume_integral_values_threaded, values_last)
            end
        end

        semi_ = create_semi(volume_integral_ec)
        mesh_, equations_, dg_, cache_ = Trixi.mesh_equations_solver_cache(semi_)

        # The storage of an indicator created for equations with another number of
        # spatial dimensions than the mesh is rejected
        equations_3d = CompressibleEulerEquations3D(1.4)
        volume_integral_3d = VolumeIntegralAdaptive(indicator = IndicatorEntropyCorrection(equations_3d,
                                                                                           basis),
                                                    volume_integral_default = volume_integral_wf,
                                                    volume_integral_stabilized = volume_integral_blend_low_order)
        @test_throws "same number of spatial dimensions" Trixi.create_cache_volume_integral(mesh_,
                                                                                            equations_3d,
                                                                                            volume_integral_3d,
                                                                                            dg_,
                                                                                            nothing,
                                                                                            Float64)
        Trixi.resize_cache_all_volume_integrals!(cache_, mesh_, volume_integral_3d, dg_,
                                                 nelements(dg_, cache_))
        @test_throws DimensionMismatch Trixi.check_axes_volume_integrals(mesh_, equations_,
                                                                         volume_integral_3d,
                                                                         dg_, cache_)

        # The blending factors are sized for the elements of the mesh
        @test length(indicator_ec.cache.alpha) == nelements(dg_, cache_)
        resize!(indicator_ec.cache.alpha, nelements(dg_, cache_) - 1)
        @test_throws DimensionMismatch Trixi.check_axes_volume_integrals(mesh_, equations_,
                                                                         volume_integral_ec,
                                                                         dg_, cache_)

        # The blending factors returned by the shock capturing indicator are checked
        indicator_combined_wrong = IndicatorEntropyCorrectionShockCapturingCombined(indicator_shock_capturing = IndicatorWrongSize(),
                                                                                    indicator_entropy_correction = IndicatorEntropyCorrection(equations,
                                                                                                                                              basis))
        volume_integral_combined_wrong = VolumeIntegralAdaptive(indicator = indicator_combined_wrong,
                                                                volume_integral_default = volume_integral_wf,
                                                                volume_integral_stabilized = volume_integral_blend_low_order)
        semi_ = create_semi(volume_integral_combined_wrong)
        mesh_, equations_, dg_, cache_ = Trixi.mesh_equations_solver_cache(semi_)
        # `u` does not keep `u_ode` alive
        u_ode = Trixi.compute_coefficients(0.0, semi_)
        u = Trixi.wrap_array(u_ode, semi_)
        GC.@preserve u_ode begin
            @test_throws DimensionMismatch Trixi.calc_volume_integral!(nothing, zero(u), u,
                                                                       mesh_,
                                                                       Trixi.have_nonconservative_terms(equations_),
                                                                       equations_,
                                                                       volume_integral_combined_wrong,
                                                                       dg_, cache_)
        end
    end

    # `VolumeIntegralFiniteVolume` of `BlockFV` checks its thread-local flux buffers and,
    # on the `P4estMesh`, the face geometry of the FV cells, which is also checked by the
    # interface and boundary fluxes
    function test_check_axes_blockfv(semi)
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        (; volume_integral, surface_integral) = dg
        @test volume_integral isa VolumeIntegralFiniteVolume
        @test Trixi.check_axes_volume_integrals(mesh, equations, volume_integral,
                                                dg, cache) === nothing
        @test (@allocated Trixi.check_axes_volume_integrals(mesh, equations,
                                                            volume_integral,
                                                            dg, cache)) == 0
        nonconservative_terms = Trixi.have_nonconservative_terms(equations)

        # `u` does not keep `u_ode` alive
        u_ode = Trixi.compute_coefficients(0.0, semi)
        u = Trixi.wrap_array(u_ode, semi)
        GC.@preserve u_ode begin
            du = zero(u)
            du_wrong = similar(du, size(du)[1:(end - 1)]..., size(du, ndims(du)) - 1)
            @test Trixi.calc_volume_integral!(nothing, du, u, mesh,
                                              nonconservative_terms, equations,
                                              volume_integral, dg, cache) === nothing
            @test_throws DimensionMismatch Trixi.calc_volume_integral!(nothing,
                                                                       du_wrong, u,
                                                                       mesh,
                                                                       nonconservative_terms,
                                                                       equations,
                                                                       volume_integral,
                                                                       dg, cache)
            @test Trixi.calc_surface_integral!(nothing, du, u, mesh, equations,
                                               surface_integral, dg, cache) === nothing
            @test_throws DimensionMismatch Trixi.calc_surface_integral!(nothing,
                                                                        du_wrong, u,
                                                                        mesh, equations,
                                                                        surface_integral,
                                                                        dg, cache)
        end

        # Too few thread-local buffers
        for name in (:fstar_threaded, :fstar_x_threaded, :fstar_y_threaded)
            haskey(cache, name) || continue
            cache_wrong = merge(cache, (; name => cache[name][1:(end - 1)]))
            @test_throws DimensionMismatch Trixi.check_axes_volume_integrals(mesh,
                                                                             equations,
                                                                             volume_integral,
                                                                             dg,
                                                                             cache_wrong)
        end

        # Face geometry of the FV cells for a wrong number of elements
        if mesh isa P4estMesh
            @test Trixi.nboundaries(dg, cache) > 0
            @test Trixi.check_axes_blockfv_geometry(mesh, dg, cache) === nothing
            (; surface_flux_values) = cache.elements
            for name in (:normal_x, :normal_y, :midpoint_x, :midpoint_y)
                A = cache[name]
                A_wrong = similar(A, size(A)[1:(end - 1)]..., size(A, ndims(A)) - 1)
                cache_wrong = merge(cache, (; name => A_wrong))
                @test_throws DimensionMismatch Trixi.check_axes_volume_integrals(mesh,
                                                                                 equations,
                                                                                 volume_integral,
                                                                                 dg,
                                                                                 cache_wrong)
                @test_throws DimensionMismatch Trixi.calc_interface_flux!(nothing,
                                                                          surface_flux_values,
                                                                          mesh,
                                                                          nonconservative_terms,
                                                                          equations,
                                                                          surface_integral,
                                                                          dg,
                                                                          cache_wrong)
                @test_throws DimensionMismatch Trixi.calc_boundary_flux!(nothing,
                                                                         cache_wrong, 0.0,
                                                                         semi.boundary_conditions,
                                                                         mesh, equations,
                                                                         surface_integral,
                                                                         dg)
            end
        end

        return nothing
    end

    for (mesh_name, elixir) in (("TreeMesh{1}",
                                 joinpath("tree_1d_blockfv", "elixir_advection_basic.jl")),
                                ("TreeMesh{2}",
                                 joinpath("tree_2d_blockfv",
                                          "elixir_euler_vortex_mortar.jl")),
                                ("P4estMesh{2}",
                                 joinpath("p4est_2d_blockfv",
                                          "elixir_euler_source_term_nonperiodic.jl")))
        trixi_include(@__MODULE__, joinpath(examples_dir(), elixir); sol = nothing)
        @testset "BlockFV, $mesh_name" begin
            # The elixir defines new methods, so we need the latest world age
            Base.invokelatest(test_check_axes_blockfv, semi)
        end
    end
end

@testitem "Unit: check_axes of the storage of indicators" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # Check the solution passed to the indicators and their thread-local storage, whose
    # size is determined by the basis passed when constructing them
    function test_check_axes_indicators(semi)
        mesh, equations, dg, cache = Trixi.mesh_equations_solver_cache(semi)
        # `u` does not keep `u_ode` alive
        u_ode = Trixi.compute_coefficients(0.0, semi)
        u = Trixi.wrap_array(u_ode, semi)
        GC.@preserve u_ode begin
            u_wrong = similar(u, size(u)[1:(end - 1)]..., size(u, ndims(u)) - 1)

            # `IndicatorLöhner` checks the axes only in 3D, where it assumes inbounds access
            check_loehner = ndims(mesh) == 3

            indicators = (IndicatorHennemannGassner(semi; variable = density_pressure),
                          IndicatorLöhner(semi; variable = density),
                          IndicatorMax(semi; variable = density),
                          IndicatorNodalFunction((u, x, t) -> u[1], semi))
            for indicator in indicators
                alpha = indicator(u, mesh, equations, dg, cache; t = 0.0)
                @test length(alpha) == nelements(dg, cache)
                if indicator isa IndicatorLöhner && !check_loehner
                    continue
                end
                @test_throws DimensionMismatch indicator(u_wrong, mesh, equations, dg,
                                                         cache;
                                                         t = 0.0)
            end

            # Thread-local storage for a basis different from the one of `dg`
            for polydeg in (Trixi.polydeg(dg) - 1, Trixi.polydeg(dg) + 1)
                basis = LobattoLegendreBasis(polydeg)
                indicators = (IndicatorHennemannGassner(equations, basis;
                                                        variable = density_pressure),
                              IndicatorMax(equations, basis; variable = density))
                if check_loehner
                    indicators = (indicators...,
                                  IndicatorLöhner(equations, basis; variable = density))
                end
                for indicator in indicators
                    @test_throws DimensionMismatch indicator(u, mesh, equations, dg, cache;
                                                             t = 0.0)
                end
            end
        end

        return nothing
    end

    # We only need the semidiscretizations of the elixirs below. Thus, we do not run
    # the simulations by replacing `sol = solve(...)` with `sol = nothing`.
    for (mesh_name, elixir) in (("TreeMesh{1}",
                                 joinpath("tree_1d_dgsem",
                                          "elixir_euler_sedov_blast_wave.jl")),
                                ("TreeMesh{2}",
                                 joinpath("tree_2d_dgsem", "elixir_euler_blast_wave.jl")),
                                ("StructuredMesh{2}",
                                 joinpath("structured_2d_dgsem", "elixir_euler_sedov.jl")),
                                ("TreeMesh{3}",
                                 joinpath("tree_3d_dgsem",
                                          "elixir_euler_sedov_blast_wave.jl")),
                                ("P4estMesh{3}",
                                 joinpath("p4est_3d_dgsem", "elixir_euler_sedov.jl")))
        trixi_include(@__MODULE__, joinpath(examples_dir(), elixir); sol = nothing)
        @testset "$mesh_name" begin
            # The elixir defines new methods, so we need the latest world age
            Base.invokelatest(test_check_axes_indicators, semi)
        end
    end
end

@testitem "Unit: volume terms overwrite du and gradients" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # The right-hand side must not depend on the previous values of `du` and of the
    # gradients of parabolic terms.
    function test_overwrite(semi, rhs!)
        u_ode = Trixi.compute_coefficients(0.0, semi)
        du_reference = zero(u_ode)
        rhs!(du_reference, u_ode, semi, 0.0)
        @test all(isfinite, du_reference)
        @test any(!iszero, du_reference)

        if semi isa SemidiscretizationHyperbolicParabolic
            gradients = semi.cache_parabolic.parabolic_container.gradients
            foreach(g -> fill!(g, NaN),
                    gradients isa AbstractArray ? (gradients,) : gradients)
        end
        du = fill!(similar(u_ode), NaN)
        rhs!(du, u_ode, semi, 0.0)
        @test du == du_reference
    end

    function initial_condition(x, t, equations)
        perturbation = 0.1 * sinpi(sum(x) + 0.1)
        v = ntuple(d -> 0.1 * cospi(x[d]) + 0.05 * d, ndims(equations))
        return prim2cons(SVector(1 + perturbation, v..., 1 + 0.5 * perturbation),
                         equations)
    end

    for NDIMS in 1:3
        equations = (CompressibleEulerEquations1D, CompressibleEulerEquations2D,
                     CompressibleEulerEquations3D)[NDIMS](1.4)
        coordinates_min = ntuple(_ -> -1.0, NDIMS)
        coordinates_max = ntuple(_ -> 1.0, NDIMS)
        boundary_conditions = boundary_condition_periodic

        meshes = Any[TreeMesh(coordinates_min, coordinates_max;
                              initial_refinement_level = 2, periodicity = true),
                     StructuredMesh(ntuple(_ -> 4, NDIMS), coordinates_min,
                                    coordinates_max; periodicity = true)]
        if NDIMS > 1
            push!(meshes,
                  P4estMesh(ntuple(_ -> 2, NDIMS); polydeg = 1, coordinates_min,
                            coordinates_max, initial_refinement_level = 1,
                            periodicity = true))
        end

        # All diagonal entries of the split form derivative matrix are zero. Thus, the
        # flux differencing kernels do not write to `du` at all for `polydeg = 0`.
        for mesh in meshes, polydeg in (0, 3)
            # Curvilinear meshes require at least `polydeg = 1`
            polydeg == 0 && !(mesh isa TreeMesh) && continue

            volume_integrals = Any[VolumeIntegralWeakForm(),
                                   VolumeIntegralFluxDifferencing(flux_ranocha)]
            if polydeg > 0
                basis = LobattoLegendreBasis(polydeg)
                indicator = IndicatorHennemannGassner(equations, basis;
                                                      alpha_max = 0.5,
                                                      alpha_min = 0.001,
                                                      alpha_smooth = true,
                                                      variable = density_pressure)
                push!(volume_integrals,
                      VolumeIntegralShockCapturingHG(indicator;
                                                     volume_flux_dg = flux_ranocha,
                                                     volume_flux_fv = flux_lax_friedrichs))
            end
            for volume_integral in volume_integrals
                solver = DGSEM(; polydeg, surface_flux = flux_lax_friedrichs,
                               volume_integral)
                semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition,
                                                    solver; boundary_conditions)
                test_overwrite(semi, Trixi.rhs_hyperbolic!)
            end
        end

        equations_parabolic = (CompressibleNavierStokesDiffusion1D,
                               CompressibleNavierStokesDiffusion2D,
                               CompressibleNavierStokesDiffusion3D)[NDIMS](equations;
                                                                           mu = 0.01,
                                                                           Prandtl = 0.72)
        solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)
        for mesh in meshes
            mesh isa StructuredMesh && continue # parabolic terms are not supported
            semi = SemidiscretizationHyperbolicParabolic(mesh,
                                                         (equations, equations_parabolic),
                                                         initial_condition, solver;
                                                         boundary_conditions = (boundary_conditions,
                                                                                boundary_conditions))
            test_overwrite(semi, Trixi.rhs_parabolic!)
        end
    end
end

@testitem "Unit: mock @turbo" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    # The fallback `@turbo` used when LoopVectorization.jl is disabled
    # (see `Trixi.set_loop_vectorization!`) must attach `julia.simdloop` loopinfo
    # to every loop level.
    MockTurbo = Module()
    Base.include(MockTurbo, joinpath(pkgdir(Trixi), "src", "auxiliary", "mock_turbo.jl"))
    Core.eval(MockTurbo,
              quote
                  function f!(c, a, b)
                      @turbo for j in axes(c, 2)
                          for i in axes(c, 1)
                              c[i, j] = a[i, j] + b[i, j]
                          end
                      end
                      return c
                  end
              end)

    a = [1.0 2.0; 3.0 4.0]
    b = [5.0 6.0; 7.0 8.0]
    c = zeros(2, 2)
    @test MockTurbo.f!(c, a, b) == [6.0 8.0; 10.0 12.0]

    code = only(code_lowered(MockTurbo.f!,
                             (Matrix{Float64}, Matrix{Float64},
                              Matrix{Float64}))).code
    loopinfos = filter(x -> Meta.isexpr(x, :loopinfo), code)
    @test length(loopinfos) == 2
    @test all(x -> Symbol("julia.simdloop") in x.args, loopinfos)
end

@testitem "Unit: trixi_timeit_ext synchronization" setup=[Setup, UnitTests] tags=[:misc_part1] begin
    using Trixi: TimerOutputs
    # Backend counting the calls to `synchronize`
    struct CountingBackend <: Trixi.KernelAbstractions.Backend end
    const num_synchronize = Ref(0)
    function Trixi.KernelAbstractions.synchronize(::CountingBackend)
        num_synchronize[] += 1
        return nothing
    end

    function timed_sum(backend, timer_output, x)
        return Trixi.@trixi_timeit_ext backend timer_output "sum" begin
            x + 1
        end
    end

    timer_output = TimerOutputs.TimerOutput()

    # Enabled timer: synchronize and record the timings
    @test timed_sum(CountingBackend(), timer_output, 1) == 2
    @test num_synchronize[] == 1
    @test TimerOutputs.ncalls(timer_output["sum"]) == 1

    # No backend: nothing to synchronize
    @test timed_sum(nothing, timer_output, 2) == 3
    @test num_synchronize[] == 1
    @test TimerOutputs.ncalls(timer_output["sum"]) == 2

    # Disabled timer: neither synchronize nor record the timings
    TimerOutputs.disable_timer!(timer_output)
    @test timed_sum(CountingBackend(), timer_output, 3) == 4
    @test num_synchronize[] == 1
    @test TimerOutputs.ncalls(timer_output["sum"]) == 2

    # Enabled again
    TimerOutputs.enable_timer!(timer_output)
    @test timed_sum(CountingBackend(), timer_output, 4) == 5
    @test num_synchronize[] == 2
    @test TimerOutputs.ncalls(timer_output["sum"]) == 3
end

@testitem "Unit: ode_norm and ode_unstable_check" setup=[Setup, UnitTests] tags=[
    :misc_part1,
    :threaded
] begin
    using Trixi: Trixi, ode_norm, ode_unstable_check, SVector, StructArray, VectorOfArray
    using Measurements: Measurements, ±
    DiffEqBase = Trixi.DiffEqBase
    t = 0.5

    @test ode_default_options() == (; save_everystep = false, internalnorm = ode_norm,
           unstable_check = ode_unstable_check)

    # Sizes below and above the minimal chunk size of the multithreaded reduction
    for RealT in (Float64, Float32), n in (1, 7, 2048, 10_001, 100_003)
        u = RealT.(sin.(1:n))
        dt = RealT(0.1)
        @test ode_norm(u, t) ≈ DiffEqBase.ODE_DEFAULT_NORM(u, t)
        @test (@inferred ode_norm(u, t)) isa RealT
        @test !(@inferred ode_unstable_check(dt, u, nothing, t))
        for value in (RealT(NaN), RealT(Inf), RealT(-Inf)),
            i in unique((1, div(n, 2) + 1, n))

            v = copy(u)
            v[i] = value
            @test ode_unstable_check(dt, v, nothing, t)
        end
    end

    # Large finite values are not unstable, but a `NaN` time step is
    @test !ode_unstable_check(0.1, fill(floatmax(Float64), 10_001), nothing, t)
    @test ode_unstable_check(NaN, [1.0, 2.0], nothing, t)

    # Scalars
    @test ode_norm(-2.0, t) == 2.0
    @test !ode_unstable_check(0.1, 1.0, nothing, t)
    @test ode_unstable_check(0.1, Inf, nothing, t)

    # Arrays of `SVector`s and `VectorOfArray`s of `StructArray`s as used by `DGMulti`
    let u = [SVector(1.0, -2.0), SVector(0.5, -0.1)]
        @test ode_norm(u, t) ≈ DiffEqBase.ODE_DEFAULT_NORM(u, t)
        @test !(@inferred ode_unstable_check(0.1, u, nothing, t))
        u[2] = SVector(0.5, NaN)
        @test ode_unstable_check(0.1, u, nothing, t)
    end
    let u = VectorOfArray(StructArray{SVector{3, Float64}}((sin.(reshape(1:20, 4, 5)),
                                                            cos.(reshape(1:20, 4, 5)),
                                                            ones(4, 5))))
        @test ode_norm(u, t) ≈ DiffEqBase.ODE_DEFAULT_NORM(u, t)
        @test !ode_unstable_check(0.1, u, nothing, t)
        parent(u)[2, 3] = SVector(1.0, -Inf, 0.0)
        @test ode_unstable_check(0.1, u, nothing, t)
    end

    # Nested arrays with empty inner arrays and other array types from
    # RecursiveArrayTools.jl
    let u = VectorOfArray([[1.0, -2.0, 3.0], Float64[]])
        @test ode_norm(u, t) ≈ sqrt(14 / 3)
        @test !ode_unstable_check(0.1, u, nothing, t)
        parent(u)[1][2] = NaN
        @test ode_unstable_check(0.1, u, nothing, t)
    end
    let u = [[1.0, -2.0, 3.0], Float64[]]
        @test ode_norm(u, t) ≈ sqrt(14 / 3)
        @test !ode_unstable_check(0.1, u, nothing, t)
    end
    let u = Trixi.ArrayPartition([1.0, -2.0], [0.5])
        @test ode_norm(u, t) ≈ DiffEqBase.ODE_DEFAULT_NORM(u, t)
        @test !ode_unstable_check(0.1, u, nothing, t)
        u.x[2][1] = Inf
        @test ode_unstable_check(0.1, u, nothing, t)
    end
    let u = Trixi.ArrayPartition([1.0, 2.0], [SVector(3.0, 4.0)])
        @test ode_norm(u, t) ≈ sqrt(30 / 4)
        @test !ode_unstable_check(0.1, u, nothing, t)
        u.x[2][1] = SVector(3.0, NaN)
        @test ode_unstable_check(0.1, u, nothing, t)
    end

    # The norm of states without entries is zero as in OrdinaryDiffEq.jl
    for u in (Float64[], VectorOfArray([Float64[], Float64[]]), SVector{3, Float64}[])
        @test ode_norm(u, t) == DiffEqBase.ODE_DEFAULT_NORM(Float64[], t) == 0
        @test !ode_unstable_check(0.1, u, nothing, t)
    end
    let u = SVector(1.0, -2.0)
        @test ode_norm(u, t) ≈ DiffEqBase.ODE_DEFAULT_NORM(u, t)
        @test !ode_unstable_check(0.1, u, nothing, t)
        @test ode_unstable_check(0.1, SVector(1.0, NaN), nothing, t)
    end

    # The partials of dual numbers are included in the norm as in the default
    # of OrdinaryDiffEq.jl
    let ForwardDiff = Trixi.ForwardDiff
        u = [ForwardDiff.Dual(sin(i), cos(i), 2.0 * i) for i in 1:5000]
        @test ode_norm(u, t) ≈ DiffEqBase.ODE_DEFAULT_NORM(u, t)
        @test ode_norm(u, t) isa Float64
        @test ode_norm(u[3], t) ≈ DiffEqBase.ODE_DEFAULT_NORM(u[3], t)
        @test !ode_unstable_check(0.1, u, nothing, t)
        u[2] = ForwardDiff.Dual(NaN, 1.0, 0.0)
        @test ode_unstable_check(0.1, u, nothing, t)
        u_nested = [ForwardDiff.Dual{:outer}(ForwardDiff.Dual{:inner}(sin(i), 1.0),
                                             ForwardDiff.Dual{:inner}(cos(i), 3.0))
                    for i in 1:10]
        @test ode_norm(u_nested, t) ≈ DiffEqBase.ODE_DEFAULT_NORM(u_nested, t)
    end

    # Real types that are not `isbits` such as `BigFloat`, also with sizes that would be
    # reduced with multiple threads
    for n in (7, 10_001)
        u = BigFloat.(sin.(1:n))
        @test ode_norm(u, t) ≈ DiffEqBase.ODE_DEFAULT_NORM(u, t)
        @test ode_norm(u, t) isa BigFloat
        @test !ode_unstable_check(BigFloat(0.1), u, nothing, t)
        u[end] = NaN
        @test ode_unstable_check(BigFloat(0.1), u, nothing, t)
    end

    # As in OrdinaryDiffEq.jl, the norm uses only the nominal values of `Measurement`s.
    # The reference value is the norm of the nominal values since the norm of arrays of
    # `Measurement`s in DiffEqBase.jl versions before v7.22 omits the squares.
    let u = [sin(i) ± 0.1 * i for i in 1:10_001]
        @test ode_norm(u, t) ≈ DiffEqBase.ODE_DEFAULT_NORM(Measurements.value.(u), t)
        @test ode_norm(u, t) isa Float64
        @test ode_norm(u[2], t) == DiffEqBase.ODE_DEFAULT_NORM(u[2], t)
        @test !ode_unstable_check(0.1, u, nothing, t)
        u[end] = NaN ± 0.1
        @test ode_unstable_check(0.1, u, nothing, t)
    end

    # Measure inside a function since top-level code boxes the returned `Float64`.
    # Only the multithreaded CPU reduction is required to be allocation-free;
    # `AcceleratedKernels.mapreduce` used for KernelAbstractions.jl backends allocates.
    allocations_ode_norm(u, t) = @allocated ode_norm(u, t)
    allocations_ode_unstable_check(u, t) = @allocated ode_unstable_check(0.1, u, nothing, t)
    let u = sin.(1:100_003)
        if Trixi.trixi_backend(u) === nothing
            allocations_ode_norm(u, t)
            allocations_ode_unstable_check(u, t)
            @test allocations_ode_norm(u, t) == 0
            @test allocations_ode_unstable_check(u, t) == 0
        else
            @test Trixi._PREFERENCE_THREADING === :kernelabstractions
        end
    end
end
