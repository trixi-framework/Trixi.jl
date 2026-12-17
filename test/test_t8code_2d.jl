@testsnippet T8codeMesh2D begin
    EXAMPLES_DIR = joinpath(examples_dir(), "t8code_2d_dgsem")
end

# Used by the 2D, 3D, and MPI test items of the `T8codeMesh`.
@testsnippet T8codeBoundaryNames begin
    # The test domain is a mesh of the square [-1, 1]^2 or the cube [-1, 1]^3. For each
    # boundary face, find the side of the domain that the face lies on and check that the
    # face has the name of this side. Return the number of faces with a wrong name.
    # `side_names` lists the names of the sides in the order
    # x = -1, x = +1, y = -1, y = +1 (, z = -1, z = +1).
    # With MPI, each rank only checks its own faces.
    function count_wrong_boundary_names(semi, side_names)
        (; boundaries, elements) = semi.cache
        n = Trixi.nnodes(semi.solver)
        nwrong = 0
        for boundary in 1:Trixi.nboundaries(boundaries)
            # The nodes of the element that lie on the boundary face
            node_ranges = map(boundaries.node_indices[boundary]) do index
                index == NodeIndex.Begin ? (1:1) : index == NodeIndex.End ? (n:n) : (1:n)
            end
            element = boundaries.neighbor_ids[boundary]
            face_nodes = view(elements.node_coordinates, :, node_ranges..., element)
            midpoint = (vec(sum(face_nodes; dims = 2:ndims(face_nodes))) ./
                        prod(length, node_ranges))
            # The midpoint of the face is the mean of these nodes. Exactly one of its
            # coordinates is -1 or +1, and this coordinate tells us the side.
            d = argmax(abs.(midpoint))
            expected_name = side_names[2 * d - (midpoint[d] < 0)]
            nwrong += boundaries.name[boundary] != expected_name
        end
        return nwrong
    end
end

@testitem "T8codeMesh2D: test load mesh from path" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    using Trixi: T8codeMesh
    mktempdir() do path
        @test_throws "Unknown file extension: .unknown_ext" begin
            mesh = T8codeMesh(touch(joinpath(path, "dummy.unknown_ext")), 2)
        end
    end
end

@testitem "T8codeMesh2D: test check_for_negative_volumes" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    @test_throws "Discovered negative volumes" begin
        using Trixi: Trixi, T8codeMesh
        # Unstructured mesh with six cells which have left-handed node ordering.
        mesh_file = Trixi.download("https://gist.githubusercontent.com/jmark/bfe0d45f8e369298d6cc637733819013/raw/cecf86edecc736e8b3e06e354c494b2052d41f7a/rectangle_with_negative_volumes.msh",
                                   joinpath(EXAMPLES_DIR,
                                            "rectangle_with_negative_volumes.msh"))

        # This call should throw a warning about negative volumes detected.
        mesh = T8codeMesh(mesh_file, 2)
    end
end

@testitem "T8codeMesh2D: test t8code mesh from Gmsh file with CAD geometry" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    using Trixi: Trixi, T8codeMesh
    using LinearAlgebra: norm

    # Quadrilateral mesh of the square [-1, 1]^2 with a circular hole of radius 0.5 around
    # the origin, created with Gmsh. The `.brep` file contains the CAD geometry and must
    # have the same prefix as the `.msh` file.
    mesh_file = Trixi.download("https://media.githubusercontent.com/media/DLR-AMR/t8data/b2bbd7b2df6458a3bf18845bdc7dc088ea4b1f0b/meshes/trixi/tests/square_with_hole.msh",
                               joinpath(EXAMPLES_DIR, "square_with_hole.msh"))
    Trixi.download("https://media.githubusercontent.com/media/DLR-AMR/t8data/b2bbd7b2df6458a3bf18845bdc7dc088ea4b1f0b/meshes/trixi/tests/square_with_hole.brep",
                   joinpath(EXAMPLES_DIR, "square_with_hole.brep"))

    # Without a `.brep` file next to the `.msh` file, CAD geometry cannot be used.
    mktempdir() do path
        mesh_file_without_cad = cp(mesh_file, joinpath(path, basename(mesh_file)))
        @test_throws AssertionError T8codeMesh(mesh_file_without_cad, 2;
                                               use_cad_geometry = true)
    end

    # Using CAD geometry requires t8code with OpenCASCADE support, which is not available
    # in all builds of t8code. In this case, the constructor throws an error.
    cad_available = try
        T8codeMesh(mesh_file, 2; use_cad_geometry = true)
        true
    catch err
        @test occursin("OpenCASCADE", sprint(showerror, err))
        false
    end

    # Iterate over all mesh nodes and check that no node is closer than the radius
    # of the circle. Curved elements place their nodes on the circles boundary and can
    # therefore not get closer to the center. Linear cells would linearly interpolate
    # and place their nodes in between other nodes. Since the circle is convex, this would
    # place nodes inside the circle.
    if cad_available
        # Smallest distance of all mesh nodes from the center of the hole
        function min_radius(mesh)
            coordinates = mesh.tree_node_coordinates
            # One column per node
            nodes = reshape(coordinates, size(coordinates, 1), :)
            return minimum(norm, eachcol(nodes))
        end

        mesh_cad = T8codeMesh(mesh_file, 2; polydeg = 3, use_cad_geometry = true)
        mesh_linear = T8codeMesh(mesh_file, 2; polydeg = 3, use_cad_geometry = false)

        # With CAD geometry, the boundary of the hole is represented exactly, so no node
        # lies inside the hole.
        @test isapprox(min_radius(mesh_cad), 0.5, atol = 1.0e-10)
        # The straight faces of the linear geometry cut into the hole.
        @test min_radius(mesh_linear) < 0.5 - 1.0e-3
    else
        @test_skip false # t8code without OpenCASCADE support
    end
end

@testitem "T8codeMesh2D: test t8code mesh from p4est connectivity" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    @test begin
        using Trixi: Trixi, T8codeMesh
        # Here we use the connectivity constructor from `P4est.jl` since the
        # method dispatch works only on `Ptr{p4est_connectivity}` which
        # actually is `Ptr{P4est.LibP4est.p4est_connectivity}`.
        conn = Trixi.P4est.LibP4est.p4est_connectivity_new_brick(2, 3, 1, 1)
        mesh = T8codeMesh(conn)
        Trixi.p4est_connectivity_destroy(conn)
        all(size(mesh.tree_node_coordinates) .== (2, 2, 2, 6))
    end
end

@testitem "T8codeMesh2D: test t8code mesh from ABAQUS HOHQMesh file" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    @test begin
        using Trixi: Trixi, T8codeMesh
        # Unstructured ABAQUS mesh file created with HOHQMesh..
        file_path = Trixi.download("https://gist.githubusercontent.com/jmark/9e0da4306e266617eeb19bc56b0e7feb/raw/e6856e1deb648a807f6bb6d6dcacff9e55d94e2a/round_2d_tank.inp",
                                   joinpath(EXAMPLES_DIR, "round_2d_tank.inp"))
        mesh = T8codeMesh(file_path, 2)
        all(size(mesh.tree_node_coordinates) .== (2, 4, 4, 340))
    end
end

@testitem "T8codeMesh2D: coarsen only complete families marked for coarsening" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    using Trixi: Trixi, T8codeMesh

    # A single tree refined once, i.e., one family of four elements.
    # Each element of the family has to be marked for coarsening
    # (indicator value -1), as on the `P4estMesh`.
    function adapt_family(indicators)
        mesh = T8codeMesh((1, 1), polydeg = 1,
                          coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                          initial_refinement_level = 1)
        difference = Trixi.trixi_t8_adapt!(mesh, indicators)
        return Trixi.ncells(mesh), difference
    end

    @test adapt_family([-1, -1, -1, -1]) == (1, [-1, -1, -1, -1])
    @test adapt_family([-1, 0, 0, 0]) == (4, [0, 0, 0, 0])
    @test adapt_family([0, -1, -1, -1]) == (4, [0, 0, 0, 0])
    @test adapt_family([-1, -1, -1, 1]) == (7, [0, 0, 0, 1])
end

@testitem "T8codeMesh2D: elixir_advection_unstructured_flag.jl (Gmsh boundary names)" setup=[
    Setup,
    T8codeMesh2D,
    T8codeBoundaryNames
] tags=[:t8code_part1] begin
    # The square [-1, 1]^2 with 4 x 4 quadrilaterals. Its sides are the physical groups
    # "left", "right", "bottom", and "top" of the Gmsh file. Without the flag mapping, the
    # sides stay at x = -1, x = 1, y = -1, and y = 1. With the advection velocity
    # (0.2, -0.7) of the elixir, the inflow boundaries are "left" and "top".
    # TODO: Insert the reference values after the first run.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_unstructured_flag.jl"),
                        mesh_file=Trixi.download("https://media.githubusercontent.com/media/DLR-AMR/t8data/26728016e4cf414a17c9e2fd43ad2be5e2915c69/meshes/trixi/tests/square_boundary_names.msh",
                                                 joinpath(examples_dir(),
                                                          "t8code_2d_dgsem",
                                                          "square_boundary_names.msh")),
                        mapping_flag=nothing,
                        boundary_conditions=(; left = boundary_condition,
                                             top = boundary_condition,
                                             right = boundary_condition_do_nothing,
                                             bottom = boundary_condition_do_nothing),
                        l2=[NaN],
                        linf=[NaN])
    # The boundary names are read from the physical groups of the Gmsh file.
    @test sort(unique(semi.cache.boundaries.name)) == [:bottom, :left, :right, :top]
    @test count_wrong_boundary_names(semi, (:left, :right, :bottom, :top)) == 0
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_basic.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        # Expected errors are exactly the same as with TreeMesh!
                        l2=[8.311947673061856e-6],
                        linf=[6.627000273229378e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_nonconforming_flag.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_nonconforming_flag.jl"),
                        l2=[3.198940059144588e-5],
                        linf=[0.00030636069494005547])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_unstructured_flag.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_unstructured_flag.jl"),
                        l2=[0.0005379687442422346],
                        linf=[0.007438525029884735])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_amr_unstructured_flag.jl" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_amr_unstructured_flag.jl"),
                        l2=[0.0012808538770534917],
                        linf=[0.017526900166598143])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_amr_solution_independent.jl" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_amr_solution_independent.jl"),
                        # Expected errors are exactly the same as with StructuredMesh!
                        l2=[4.949660644033807e-5],
                        linf=[0.0004867846262313763])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_restart.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_restart.jl"),
                        l2=[4.507575525876275e-6],
                        linf=[6.21489667023134e-5])

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_advection_restart_amr.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_restart_amr.jl"),
                        l2=[2.869137983727866e-6],
                        linf=[3.8353423270964804e-5])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_euler_source_terms_nonconforming_unstructured_flag.jl" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonconforming_unstructured_flag.jl"),
                        l2=[
                            0.0034516244508588046,
                            0.0023420334036925493,
                            0.0024261923964557187,
                            0.004731710454271893
                        ],
                        linf=[
                            0.04155789011775046,
                            0.024772109862748914,
                            0.03759938693042297,
                            0.08039824959535657
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_euler_source_terms_nonconforming_unstructured_flag.jl (O2 inner reconstruction)" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonconforming_unstructured_flag.jl"),
                        solver=DGSEM(polydeg = 3, surface_flux = flux_hll,
                                     volume_integral = VolumeIntegralPureLGLFiniteVolumeO2(LobattoLegendreBasis(3),
                                                                                           volume_flux_fv = flux_hll,
                                                                                           reconstruction_mode = reconstruction_O2_inner,
                                                                                           slope_limiter = vanleer)),
                        l2=[
                            0.01872951597687948,
                            0.01146844899089883,
                            0.014258199256512774,
                            0.031637508582254815
                        ],
                        linf=[
                            0.057283852256227785,
                            0.03992615300124713,
                            0.04871972163845162,
                            0.11212570929707955
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_euler_free_stream.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_free_stream.jl"),
                        l2=[
                            2.063350241405049e-15,
                            1.8571016296925367e-14,
                            3.1769447886391905e-14,
                            1.4104095258528071e-14
                        ],
                        linf=[1.9539925233402755e-14, 2e-12, 4.8e-12, 4e-12],
                        atol=2.0e-12)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_euler_shockcapturing_ec.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_shockcapturing_ec.jl"),
                        l2=[
                            9.53984675e-02,
                            1.05633455e-01,
                            1.05636158e-01,
                            3.50747237e-01
                        ],
                        linf=[
                            2.94357464e-01,
                            4.07893014e-01,
                            3.97334516e-01,
                            1.08142520e+00
                        ],
                        tspan=(0.0, 1.0))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_euler_sedov.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl` besides minor
    # deviations in the expected error norms.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov.jl"),
                        l2=[
                            3.76149952e-01,
                            2.46970327e-01,
                            2.46970327e-01,
                            1.28889042e+00
                        ],
                        linf=[
                            1.22139001e+00,
                            1.17742626e+00,
                            1.17742626e+00,
                            6.20638482e+00
                        ],
                        tspan=(0.0, 0.3))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_mhd_alfven_wave.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_alfven_wave.jl"),
                        l2=[1.135275409344563e-5, 1.1131529892185112e-6,
                            1.1131529891853978e-6, 1.5243969617557254e-6,
                            1.0425407379970379e-6, 7.001768083966741e-7,
                            7.001768084007916e-7, 1.0339820547486087e-6,
                            8.082448662048011e-7],
                        linf=[4.7482150605904216e-5, 1.0143434492182468e-5,
                            1.014343449248778e-5, 1.2038055884802668e-5,
                            4.137108093882347e-6, 5.41892914218689e-6,
                            5.418929141076667e-6, 9.162969510631558e-6,
                            3.68738615623937e-6])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_mhd_rotor.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    # This test is identical to the one in `test_p4est_2d.jl`.
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_rotor.jl"),
                        l2=[0.15077720513548795, 0.40971672165769757, 0.39929779245008895,
                            0.0,
                            0.35419782031671293, 0.060941724778874995, 0.1010717121078255,
                            0.0,
                            0.0007111513401867172],
                        linf=[3.7551368898150956, 8.050018281646318, 4.896322852173753,
                            0.0,
                            8.18212387717509, 1.0737243649810042, 1.9039664986949623,
                            0.0,
                            0.04316282709001302],
                        tspan=(0.0, 0.01))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "T8codeMesh2D: elixir_euler_weak_blast_wave_amr.jl" setup=[Setup, T8codeMesh2D] tags=[:t8code_part1] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weak_blast_wave_amr.jl"),
                        l2=[
                            0.11134260363848145,
                            0.1175235709180422,
                            0.11829112104640771,
                            0.7557891142955037
                        ],
                        linf=[
                            0.5728647031475103,
                            0.835313297767029,
                            0.8266797080712254,
                            3.979250623054833
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    # Check for conservation
    state_integrals = Trixi.integrate(sol.u[2], semi)
    initial_state_integrals = analysis_callback.affect!.initial_state_integrals

    @test isapprox(state_integrals[1], initial_state_integrals[1], atol = 1e-13)
    @test isapprox(state_integrals[2], initial_state_integrals[2], atol = 1e-13)
    @test isapprox(state_integrals[3], initial_state_integrals[3], atol = 1e-13)
    @test isapprox(state_integrals[4], initial_state_integrals[4], atol = 1e-13)
end

@testitem "T8codeMesh2D: Unified mesh constructor signatures (T8codeMesh)" setup=[
    Setup,
    T8codeMesh2D
] tags=[:t8code_part1] begin
    using Trixi: T8codeMesh
    # polydeg = 1 at default for T8codeMesh
    mesh_ref = T8codeMesh((4, 4);
                          coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0))
    mesh_kw = T8codeMesh(; coordinates_min = (-1.0, -1.0), coordinates_max = (1.0, 1.0),
                         refinement_level = 2)
    @test mesh_kw isa T8codeMesh{2}
    @test size(mesh_kw.tree_node_coordinates, ndims(mesh_kw) + 2) == 1
    @test_throws ArgumentError T8codeMesh(; coordinates_min = (-1.0, -1.0),
                                          coordinates_max = (1.0, 1.0, 1.0),
                                          refinement_level = 2)
end
