"""
    T8codeMesh{NDIMS} <: AbstractTensorProductMesh{NDIMS}

An unstructured curved mesh based on trees that uses the C library
['t8code'](https://github.com/DLR-AMR/t8code)
to manage trees and mesh refinement.

!!! note
    Trixi.jl supports for now only the tensor-product elements of t8code, i.e. quadrilaterals and hexahedra.
    As a standalone package, t8code supports also other element types.
"""
mutable struct T8codeMesh{NDIMS, RealT <: Real, IsParallel, NDIMSP2, NNODES} <:
               AbstractTensorProductMesh{NDIMS}
    forest::T8code.ForestWrapper
    const is_parallel::IsParallel

    # This specifies the geometry interpolation for each tree.
    const tree_node_coordinates::Array{RealT, NDIMSP2} # [dimension, i, j, k, tree]

    # Stores the quadrature nodes.
    const nodes::SVector{NNODES, RealT}
    const boundary_names::Array{Symbol, 2} # [face direction, tree]

    current_filename::String

    # These guys are set in `fill_mesh_info`
    ninterfaces :: Int
    nmortars    :: Int
    nboundaries :: Int

    nmpiinterfaces :: Int
    nmpimortars    :: Int

    unsaved_changes::Bool

    # When partitioning the mesh, do not split families of same-level siblings,
    # thus allowing to coarsen again.
    const partition_allow_for_coarsening::Bool

    function T8codeMesh{NDIMS}(forest::Ptr{t8_forest}, tree_node_coordinates, nodes,
                               boundary_names,
                               current_filename,
                               partition_allow_for_coarsening,
                               RealT = Float64) where {NDIMS}
        is_parallel = mpi_isparallel() ? True() : False()
        mesh = new{NDIMS, RealT, typeof(is_parallel), NDIMS + 2, length(nodes)}(T8code.ForestWrapper(forest),
                                                                                is_parallel,
                                                                                tree_node_coordinates,
                                                                                nodes,
                                                                                boundary_names,
                                                                                current_filename,
                                                                                -1, # ninterfaces
                                                                                -1, # nmortars
                                                                                -1, # nboundaries
                                                                                -1, # nmpiinterfaces
                                                                                -1, # nmpimortars
                                                                                true,
                                                                                partition_allow_for_coarsening)

        finalizer(mesh) do mesh
            # In serial mode we can finalize the forest right away. In parallel
            # mode we keep the forest till Trixi shuts down or the user
            # finalizes the forest wrapper explicitly.
            if !mpi_isparallel()
                finalize(mesh.forest)
            end
        end

        return mesh
    end
end

"""
    Trixi.update_forest!(mesh::T8codeMesh, new_forest::Ptr{t8_forest})

Update the `mesh` object with the `new_forest`. Ownership of the old forest
goes to caller.

# Arguments
- `mesh::T8codeMesh`: Initialized mesh.
- `new_forest::Ptr{t8_forest}`: New forest.

Returns `nothing`.
"""
function update_forest!(mesh::T8codeMesh, new_forest::Ptr{t8_forest})
    # `mesh.forest` must not be overwritten. Its lifetime is attached to the
    # `mesh` lifetime. Thus, this setter function.
    mesh.forest.pointer = new_forest
    return nothing
end

const T8codeMeshSerial{NDIMS} = T8codeMesh{NDIMS, <:Real, <:False}
const T8codeMeshParallel{NDIMS} = T8codeMesh{NDIMS, <:Real, <:True}
@inline mpi_parallel(mesh::T8codeMeshParallel) = True()

@inline Base.real(::T8codeMesh{NDIMS, RealT}) where {NDIMS, RealT} = RealT

@inline ntrees(mesh::T8codeMesh) = size(mesh.tree_node_coordinates)[end]
@inline ncells(mesh::T8codeMesh) = Int(t8_forest_get_local_num_leaf_elements(mesh.forest))
@inline ncellsglobal(mesh::T8codeMesh) = Int(t8_forest_get_global_num_leaf_elements(mesh.forest))

function Base.show(io::IO, mesh::T8codeMesh)
    print(io, "T8codeMesh{", ndims(mesh), ", ", real(mesh), "}")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", mesh::T8codeMesh)
    if get(io, :compact, false)
        show(io, mesh)
    else
        setup = [
            "#trees" => ntrees(mesh),
            "current #cells" => ncellsglobal(mesh),
            "polydeg" => length(mesh.nodes) - 1,
            "partition for coarsening" => mesh.partition_allow_for_coarsening ? "yes" : "no"
        ]
        summary_box(io,
                    "T8codeMesh{" * string(ndims(mesh)) * ", " * string(real(mesh)) * "}",
                    setup)
    end
end

"""
    T8codeMesh(ndims, ntrees, nelements, tree_node_coordinates, nodes,
               boundary_names, treeIDs, neighIDs, faces, duals,
               orientations, levels, num_elements_per_tree)

Constructor for the `T8codeMesh`. Typically called by the `load_mesh` routine.

# Arguments
- `ndims`: Dimension of the mesh.
- `ntrees`: Global number of trees.
- `nelements`: Global number of elements.
- `tree_node_coordinates`: Node coordinates for each tree: [dimension, i, j, k, tree]
- `nodes`: Array of interpolation nodes.
- `boundary_names`: List of boundary names.
- `treeIDs`: List of tree IDs. The length is the number of conforming interfaces of the coarse mesh.
- `neighIDs`: List of neighboring tree IDs. Same length as `treeIDs`.
- `faces`: List of face IDs. Same length as `treeIDs`.
- `duals`: List of face IDs of the neighboring tree. Same length as `treeIDs`.
- `orientations`: Orientation number of the interface. Same length as `treeIDs`.
- `levels`: List of levels of each element. Has length `nelements`.
- `num_elements_per_tree`: List of global number of elements per tree. Has length `ntrees`.

Returns a `T8codeMesh` object with a forest reconstructed by the input arguments.
"""
function T8codeMesh(ndims, ntrees, nelements, tree_node_coordinates, nodes,
                    boundary_names, treeIDs, neighIDs, faces, duals,
                    orientations, levels, num_elements_per_tree,
                    partition_allow_for_coarsening)
    # Allocate new cmesh object.
    cmesh = t8_cmesh_new()

    # Use linear geometry for now. There is no real Lagrange geometry
    # implementation (volume nodes) yet in t8code.
    linear_geom = t8_geometry_linear_new()
    t8_cmesh_register_geometry(cmesh, linear_geom)

    # Determine element class.
    eclass = ndims > 2 ? T8_ECLASS_HEX : T8_ECLASS_QUAD

    # Store element vertices inside the cmesh.
    N = length(nodes)
    vertices = zeros(3 * 2^ndims) # quads/hexs only
    for i in 1:ntrees
        t8_cmesh_set_tree_class(cmesh, i - 1, eclass)

        if ndims == 2
            vertices[1] = tree_node_coordinates[1, 1, 1, i]
            vertices[2] = tree_node_coordinates[2, 1, 1, i]

            vertices[4] = tree_node_coordinates[1, N, 1, i]
            vertices[5] = tree_node_coordinates[2, N, 1, i]

            vertices[7] = tree_node_coordinates[1, 1, N, i]
            vertices[8] = tree_node_coordinates[2, 1, N, i]

            vertices[10] = tree_node_coordinates[1, N, N, i]
            vertices[11] = tree_node_coordinates[2, N, N, i]
        else
            vertices[1] = tree_node_coordinates[1, 1, 1, 1, i]
            vertices[2] = tree_node_coordinates[2, 1, 1, 1, i]
            vertices[3] = tree_node_coordinates[3, 1, 1, 1, i]

            vertices[4] = tree_node_coordinates[1, N, 1, 1, i]
            vertices[5] = tree_node_coordinates[2, N, 1, 1, i]
            vertices[6] = tree_node_coordinates[3, N, 1, 1, i]

            vertices[7] = tree_node_coordinates[1, 1, N, 1, i]
            vertices[8] = tree_node_coordinates[2, 1, N, 1, i]
            vertices[9] = tree_node_coordinates[3, 1, N, 1, i]

            vertices[10] = tree_node_coordinates[1, N, N, 1, i]
            vertices[11] = tree_node_coordinates[2, N, N, 1, i]
            vertices[12] = tree_node_coordinates[3, N, N, 1, i]

            vertices[13] = tree_node_coordinates[1, 1, 1, N, i]
            vertices[14] = tree_node_coordinates[2, 1, 1, N, i]
            vertices[15] = tree_node_coordinates[3, 1, 1, N, i]

            vertices[16] = tree_node_coordinates[1, N, 1, N, i]
            vertices[17] = tree_node_coordinates[2, N, 1, N, i]
            vertices[18] = tree_node_coordinates[3, N, 1, N, i]

            vertices[19] = tree_node_coordinates[1, 1, N, N, i]
            vertices[20] = tree_node_coordinates[2, 1, N, N, i]
            vertices[21] = tree_node_coordinates[3, 1, N, N, i]

            vertices[22] = tree_node_coordinates[1, N, N, N, i]
            vertices[23] = tree_node_coordinates[2, N, N, N, i]
            vertices[24] = tree_node_coordinates[3, N, N, N, i]
        end

        t8_cmesh_set_tree_vertices(cmesh, i - 1, vertices, 2^ndims)
    end

    # Connect the coarse mesh elements.
    for i in eachindex(treeIDs)
        t8_cmesh_set_join(cmesh, treeIDs[i], neighIDs[i], faces[i], duals[i],
                          orientations[i])
    end

    t8_cmesh_commit(cmesh, mpi_comm())

    # Init a new forest with just one element per tree.
    do_face_ghost = mpi_isparallel()
    scheme = t8_scheme_new_default()
    initial_refinement_level = 0
    forest = t8_forest_new_uniform(cmesh, scheme, initial_refinement_level, do_face_ghost,
                                   mpi_comm())

    cum_sum_num_elements_per_tree = cumsum(num_elements_per_tree)

    global_element_id = 0 # zero-based index

    # Compute the offset within the to-be-reconstructed forest. Depends on the
    # MPI rank resp. first global tree id.
    if mpi_rank() > 0 && t8_forest_get_local_num_leaf_elements(forest) > 0
        last_global_tree_id_of_preceding_rank = t8_forest_global_tree_id(forest, 0) - 1
        global_element_id += cum_sum_num_elements_per_tree[last_global_tree_id_of_preceding_rank + 1]
    end

    function adapt_callback(forest, local_tree_id, tree_class, local_element_id, scheme,
                            is_family, elements, user_data)

        # Check if we are already in the next tree in terms of the `global_element_id`.
        global_tree_id = t8_forest_global_tree_id(forest, local_tree_id)
        if global_element_id + 1 > cum_sum_num_elements_per_tree[global_tree_id + 1]
            return 0
        end

        # Test if we already reached the targeted level.
        level = t8_element_get_level(scheme, tree_class, elements[1])
        if level < levels[global_element_id + 1]
            return 1 # Go one refinement level deeper.
        end

        # Targeted level is reached.
        global_element_id += 1
        return 0
    end

    # The adapt callback refines the forest according to the `levels` array.
    # For each tree the callback recursively increases the refinement level
    # till it matches with the associated section in `levels.
    forest = adapt_forest(forest, adapt_callback; recursive = true, balance = false,
                          partition = false, ghost = false,
                          partition_allow_for_coarsening = partition_allow_for_coarsening,
                          user_data = C_NULL)

    @assert t8_forest_get_global_num_leaf_elements(forest) == nelements

    if mpi_isparallel()
        forest = partition_forest(forest, partition_allow_for_coarsening)
    end

    return T8codeMesh{ndims}(forest, tree_node_coordinates, nodes, boundary_names, "",
                             partition_allow_for_coarsening)
end

"""
    T8codeMesh{NDIMS, RealT}(forest, boundary_names; polydeg = 1, mapping = nothing,
                             partition_allow_for_coarsening = true)

Main mesh constructor for the `T8codeMesh` wrapping around a given t8code
`forest` object. This constructor is typically called by other `T8codeMesh`
constructors.

# Arguments
- `forest`: Pointer to a t8code forest.
- `boundary_names`: List of boundary names.
- `polydeg::Integer`: Polynomial degree used to store the geometry of the mesh.
                      The mapping will be approximated by an interpolation polynomial
                      of the specified degree for each tree.
- `mapping`: A function of `NDIMS` variables to describe the mapping that transforms
             the imported mesh to the physical domain. Use `nothing` for the identity map.
- `partition_allow_for_coarsening`: When partitioning the mesh, do not split families of
                                    same-level siblings, thus allowing to coarsen again.
"""
function T8codeMesh{NDIMS, RealT}(forest::Ptr{t8_forest}, boundary_names; polydeg = 1,
                                  mapping = nothing,
                                  partition_allow_for_coarsening = true) where {NDIMS, RealT
                                                                                }
    # In t8code reference space is [0,1].
    basis = LobattoLegendreBasis(RealT, polydeg)
    nodes = 0.5f0 .* (basis.nodes .+ 1)

    cmesh = t8_forest_get_cmesh(forest)
    number_of_trees = t8_forest_get_num_global_trees(forest)

    tree_node_coordinates = Array{RealT, NDIMS + 2}(undef, NDIMS,
                                                    ntuple(_ -> length(nodes), NDIMS)...,
                                                    number_of_trees)

    reference_coordinates = Vector{RealT}(undef, 3)

    # Calculate node coordinates of reference mesh.
    if NDIMS == 2
        number_of_corners = 4 # quadrilateral

        # Testing for negative element volumes.
        vertices = zeros(3, number_of_corners)
        for itree in 1:number_of_trees
            vertices_pointer = t8_cmesh_get_tree_vertices(cmesh, itree - 1)

            # Note, `vertices = unsafe_wrap(Array, vertices_pointer, (3, 1 << NDIMS))`
            # sometimes does not work since `vertices_pointer` is not necessarily properly
            # aligned to 8 bytes.
            for icorner in 1:number_of_corners
                vertices[1, icorner] = unsafe_load(vertices_pointer, (icorner - 1) * 3 + 1)
                vertices[2, icorner] = unsafe_load(vertices_pointer, (icorner - 1) * 3 + 2)
            end

            # Check if tree's node ordering is right-handed or print a warning.
            let z = zero(eltype(vertices)), o = one(eltype(vertices))
                u = vertices[:, 2] - vertices[:, 1]
                v = vertices[:, 3] - vertices[:, 1]
                w = [z, z, o]

                # Triple product gives signed volume of spanned parallelepiped.
                vol = dot(cross(u, v), w)

                if vol < z
                    error("Discovered negative volumes in `cmesh`: vol = $vol")
                end
            end

            # Query geometry data from t8code.
            for j in eachindex(nodes), i in eachindex(nodes)
                reference_coordinates[1] = nodes[i]
                reference_coordinates[2] = nodes[j]
                reference_coordinates[3] = 0.0
                t8_geometry_evaluate(cmesh, itree - 1, reference_coordinates, 1,
                                     @view(tree_node_coordinates[:, i, j, itree]))
            end
        end

    elseif NDIMS == 3
        number_of_corners = 8 # hexahedron

        # Testing for negative element volumes.
        vertices = zeros(3, number_of_corners)
        for itree in 1:number_of_trees
            vertices_pointer = t8_cmesh_get_tree_vertices(cmesh, itree - 1)

            # Note, `vertices = unsafe_wrap(Array, vertices_pointer, (3, 1 << NDIMS))`
            # sometimes does not work since `vertices_pointer` is not necessarily properly
            # aligned to 8 bytes.
            for icorner in 1:number_of_corners
                vertices[1, icorner] = unsafe_load(vertices_pointer, (icorner - 1) * 3 + 1)
                vertices[2, icorner] = unsafe_load(vertices_pointer, (icorner - 1) * 3 + 2)
                vertices[3, icorner] = unsafe_load(vertices_pointer, (icorner - 1) * 3 + 3)
            end

            # Check if tree's node ordering is right-handed or print a warning.
            let z = zero(eltype(vertices))
                u = vertices[:, 2] - vertices[:, 1]
                v = vertices[:, 3] - vertices[:, 1]
                w = vertices[:, 5] - vertices[:, 1]

                # Triple product gives signed volume of spanned parallelepiped.
                vol = dot(cross(u, v), w)

                if vol < z
                    error("Discovered negative volumes in `cmesh`: vol = $vol")
                end
            end

            # Query geometry data from t8code.
            for k in eachindex(nodes), j in eachindex(nodes), i in eachindex(nodes)
                reference_coordinates[1] = nodes[i]
                reference_coordinates[2] = nodes[j]
                reference_coordinates[3] = nodes[k]
                t8_geometry_evaluate(cmesh, itree - 1, reference_coordinates, 1,
                                     @view(tree_node_coordinates[:, i, j, k, itree]))
            end
        end
    else
        throw(ArgumentError("$NDIMS dimensions are not supported."))
    end

    # Apply user defined mapping.
    map_node_coordinates!(tree_node_coordinates, mapping)

    return T8codeMesh{NDIMS}(forest, tree_node_coordinates, basis.nodes,
                             boundary_names, "", partition_allow_for_coarsening)
end

"""
    T8codeMesh(trees_per_dimension; polydeg, mapping=identity,
               RealT=Float64, initial_refinement_level=0, periodicity=false,
               partition_allow_for_coarsening=true)

Create a structured potentially curved 'T8codeMesh' of the specified size.

Non-periodic boundaries will be called ':x_neg', ':x_pos', ':y_neg', ':y_pos', ':z_neg', ':z_pos'.

# Arguments
- 'trees_per_dimension::NTupleE{NDIMS, Int}': the number of trees in each dimension.
- 'polydeg::Integer': polynomial degree used to store the geometry of the mesh.
                      The mapping will be approximated by an interpolation polynomial
                      of the specified degree for each tree.
- `mapping`: a function of `NDIMS` variables to describe the mapping that transforms
             the reference mesh (`[-1, 1]^n`) to the physical domain.
             Use only one of `mapping`, `faces` and `coordinates_min`/`coordinates_max`.
- `faces::NTuple{2*NDIMS}`: a tuple of `2 * NDIMS` functions that describe the faces of the domain.
                            Each function must take `NDIMS-1` arguments.
                            `faces[1]` describes the face onto which the face in negative x-direction
                            of the unit hypercube is mapped. The face in positive x-direction of
                            the unit hypercube will be mapped onto the face described by `faces[2]`.
                            `faces[3:4]` describe the faces in positive and negative y-direction respectively
                            (in 2D and 3D).
                            `faces[5:6]` describe the faces in positive and negative z-direction respectively (in 3D).
                            Use only one of `mapping`, `faces` and `coordinates_min`/`coordinates_max`.
- `coordinates_min`: vector or tuple of the coordinates of the corner in the negative direction of each dimension
                     to create a rectangular mesh.
                     Use only one of `mapping`, `faces` and `coordinates_min`/`coordinates_max`.
- `coordinates_max`: vector or tuple of the coordinates of the corner in the positive direction of each dimension
                     to create a rectangular mesh.
                     Use only one of `mapping`, `faces` and `coordinates_min`/`coordinates_max`.
- 'RealT::Type': the type that should be used for coordinates.
- 'initial_refinement_level::Integer': refine the mesh uniformly to this level before the simulation starts.
- 'periodicity': either a `Bool` deciding if all of the boundaries are periodic or an `NTuple{NDIMS, Bool}`
                 deciding for each dimension if the boundaries in this dimension are periodic.
- `partition_allow_for_coarsening`: When partitioning the mesh, do not split families of
                                    same-level siblings, thus allowing to coarsen again.
"""
function T8codeMesh(trees_per_dimension; polydeg = 1,
                    mapping = nothing, faces = nothing, coordinates_min = nothing,
                    coordinates_max = nothing,
                    RealT = Float64, initial_refinement_level = 0,
                    periodicity = false,
                    partition_allow_for_coarsening = true)
    @assert ((coordinates_min === nothing)===(coordinates_max === nothing)) "Either both or none of coordinates_min and coordinates_max must be specified"

    coordinates_min_max_check(coordinates_min, coordinates_max)

    @assert count(i -> i !== nothing,
                  (mapping, faces, coordinates_min))==1 "Exactly one of mapping, faces and coordinates_min/max must be specified"

    # Extract mapping
    if faces !== nothing
        validate_faces(faces)
        mapping = transfinite_mapping(faces)
    elseif coordinates_min !== nothing
        mapping = coordinates2mapping(coordinates_min, coordinates_max)
    end

    NDIMS = length(trees_per_dimension)
    @assert (NDIMS == 2||NDIMS == 3) "NDIMS should be 2 or 3."

    # Convert periodicity to a Tuple of a Bool for every dimension
    if all(periodicity)
        # Also catches case where periodicity = true
        periodicity = ntuple(_ -> true, NDIMS)
    elseif !any(periodicity)
        # Also catches case where periodicity = false
        periodicity = ntuple(_ -> false, NDIMS)
    else
        # Default case if periodicity is an iterable
        periodicity = Tuple(periodicity)
    end

    do_partition = 0
    cmesh = t8_cmesh_new()
    if NDIMS == 2
        t8_cmesh_new_brick_2d(cmesh, trees_per_dimension..., periodicity...,
                              sc_MPI_COMM_WORLD)
    elseif NDIMS == 3
        t8_cmesh_new_brick_3d(cmesh, trees_per_dimension..., periodicity...,
                              sc_MPI_COMM_WORLD)
    end

    do_face_ghost = mpi_isparallel()
    scheme = t8_scheme_new_default()
    forest = t8_forest_new_uniform(cmesh, scheme, initial_refinement_level, do_face_ghost,
                                   mpi_comm())

    # Initialize boundary information matrix with symbol for no boundary / internal connection
    boundary_names = fill(Symbol("---"), 2 * NDIMS, prod(trees_per_dimension))

    # Non-periodic boundaries
    for itree in 1:t8_forest_get_num_global_trees(forest)
        if !periodicity[1]
            boundary_names[1, itree] = :x_neg
            boundary_names[2, itree] = :x_pos
        end

        if !periodicity[2]
            boundary_names[3, itree] = :y_neg
            boundary_names[4, itree] = :y_pos
        end

        if NDIMS > 2
            if !periodicity[3]
                boundary_names[5, itree] = :z_neg
                boundary_names[6, itree] = :z_pos
            end
        end
    end

    # Note, `t8_cmesh_new_brick_*d` converts a domain of `[0,nx] x [0,ny] x ....`.
    # Hence, transform mesh coordinates to reference space [-1,1]^NDIMS before applying user defined mapping.
    mapping_(xyz...) = mapping((x * 2.0 / tpd - 1.0 for (x, tpd) in zip(xyz,
                                                                        trees_per_dimension))...)

    return T8codeMesh{NDIMS, RealT}(forest, boundary_names; polydeg = polydeg,
                                    mapping = mapping_,
                                    partition_allow_for_coarsening = partition_allow_for_coarsening)
end

"""
    T8codeMesh(; coordinates_min, coordinates_max, refinement_level,
                 polydeg = 1, RealT = Float64, periodicity = false)

Create a rectangular `T8codeMesh` using keyword arguments only, for easy mesh-type swapping
with [`TreeMesh`](@ref), [`StructuredMesh`](@ref), and [`P4estMesh`](@ref).

A single tree per dimension is created and uniformly refined `refinement_level` times,
yielding `2^refinement_level` cells per dimension.

# Arguments
- `coordinates_min`: vector or tuple of the coordinates of the corner in the negative direction of each dimension
                     to create a rectangular mesh. Must have the same length as `coordinates_max`.
- `coordinates_max`: vector or tuple of the coordinates of the corner in the positive direction of each dimension
                     to create a rectangular mesh. Must have the same length as `coordinates_min`.
- `refinement_level::Integer`: refine the mesh uniformly to this level before the simulation starts.
- `polydeg::Integer`: polynomial degree used to store the geometry of the mesh. Default: `1`.
- `RealT::Type`: the type that should be used for coordinates. Default: `Float64`.
- `periodicity`: either a `Bool` deciding if all of the boundaries are periodic or an `NTuple{NDIMS, Bool}`
                 deciding for each dimension if the boundaries in this dimension are periodic. Default: `false`.
"""
function T8codeMesh(; coordinates_min,
                    coordinates_max,
                    refinement_level,
                    polydeg = 1,
                    RealT = Float64,
                    periodicity = false)
    if length(coordinates_min) != length(coordinates_max)
        throw(ArgumentError("coordinates_min and coordinates_max must have the same length"))
    end
    NDIMS = length(coordinates_min)
    return T8codeMesh(ntuple(_ -> 1, NDIMS);
                      polydeg = polydeg,
                      coordinates_min = coordinates_min,
                      coordinates_max = coordinates_max,
                      RealT = RealT,
                      initial_refinement_level = refinement_level,
                      periodicity = periodicity)
end

"""
    T8codeMesh(cmesh::Ptr{t8_cmesh},
               mapping=nothing, polydeg=1, RealT=Float64,
               initial_refinement_level=0, partition_allow_for_coarsening=true)

Main mesh constructor for the `T8codeMesh` that imports an unstructured,
conforming mesh from a `t8_cmesh` data structure.

# Arguments
- `cmesh::Ptr{t8_cmesh}`: Pointer to a cmesh object.
- `mapping`: a function of `NDIMS` variables to describe the mapping that transforms
             the imported mesh to the physical domain. Use `nothing` for the identity map.
- `polydeg::Integer`: polynomial degree used to store the geometry of the mesh.
                      The mapping will be approximated by an interpolation polynomial
                      of the specified degree for each tree.
                      The default of `1` creates an uncurved geometry. Use a higher value if the mapping
                      will curve the imported uncurved mesh.
- `RealT::Type`: the type that should be used for coordinates.
- `initial_refinement_level::Integer`: refine the mesh uniformly to this level before the simulation starts.
- `partition_allow_for_coarsening`: When partitioning the mesh, do not split families of
                                    same-level siblings, thus allowing to coarsen again.
"""
function T8codeMesh(cmesh::Ptr{t8_cmesh};
                    mapping = nothing, polydeg = 1, RealT = Float64,
                    initial_refinement_level = 0, partition_allow_for_coarsening = true)
    @assert (t8_cmesh_get_num_trees(cmesh)>0) "Given `cmesh` does not contain any trees."

    # Infer NDIMS from the geometry of the first tree.
    NDIMS = Int(t8_cmesh_get_dimension(cmesh))

    @assert (NDIMS == 2||NDIMS == 3) "NDIMS should be 2 or 3."

    do_face_ghost = mpi_isparallel()
    scheme = t8_scheme_new_default()
    forest = t8_forest_new_uniform(cmesh, scheme, initial_refinement_level, do_face_ghost,
                                   mpi_comm())

    # Use the boundary names stored in the cmesh (e.g., read from a msh file) if available.
    # Faces without a name keep the name `:all`.
    num_trees = t8_cmesh_get_num_trees(cmesh)
    boundary_names = fill(:all, 2 * NDIMS, num_trees)

    if t8_cmesh_has_boundary_conditions(cmesh) != 0
        names_ptr = Vector{Cstring}(undef, T8_ECLASS_MAX_FACES)
        num_names = Ref{Csize_t}()
        for itree in 0:(num_trees - 1)
            t8_cmesh_get_boundary_conditions(cmesh, itree, names_ptr, num_names)
            @assert num_names[] == 2 * NDIMS
            for iface in 1:num_names[]
                Ptr{UInt8}(names_ptr[iface]) == C_NULL && continue
                name = unsafe_string(names_ptr[iface])
                isempty(name) || (boundary_names[iface, itree + 1] = Symbol(name))
            end
        end
    end

    return T8codeMesh{NDIMS, RealT}(forest, boundary_names; polydeg = polydeg,
                                    mapping = mapping,
                                    partition_allow_for_coarsening = partition_allow_for_coarsening)
end

"""
    T8codeMesh(conn::Ptr{p4est_connectivity}; kwargs...)

Main mesh constructor for the `T8codeMesh` that imports an unstructured,
conforming mesh from a `p4est_connectivity` data structure.

# Arguments
- `conn::Ptr{p4est_connectivity}`: Pointer to a P4est connectivity object.
- `mapping`: a function of `NDIMS` variables to describe the mapping that transforms
             the imported mesh to the physical domain. Use `nothing` for the identity map.
- `polydeg::Integer`: polynomial degree used to store the geometry of the mesh.
                      The mapping will be approximated by an interpolation polynomial
                      of the specified degree for each tree.
                      The default of `1` creates an uncurved geometry. Use a higher value if the mapping
                      will curve the imported uncurved mesh.
- `RealT::Type`: the type that should be used for coordinates.
- `initial_refinement_level::Integer`: refine the mesh uniformly to this level before the simulation starts.
- `partition_allow_for_coarsening`: When partitioning the mesh, do not split families of
                                    same-level siblings, thus allowing to coarsen again.
"""
function T8codeMesh(conn::Ptr{p4est_connectivity}; kwargs...)
    cmesh = t8_cmesh_new()
    t8_cmesh_new_from_p4est(cmesh, conn, mpi_comm(), 0)

    return T8codeMesh(cmesh; kwargs...)
end

"""
    T8codeMesh(conn::Ptr{p8est_connectivity}; kwargs...)

Main mesh constructor for the `T8codeMesh` that imports an unstructured,
conforming mesh from a `p4est_connectivity` data structure.

# Arguments
- `conn::Ptr{p4est_connectivity}`: Pointer to a P4est connectivity object.
- `mapping`: a function of `NDIMS` variables to describe the mapping that transforms
             the imported mesh to the physical domain. Use `nothing` for the identity map.
- `polydeg::Integer`: polynomial degree used to store the geometry of the mesh.
                      The mapping will be approximated by an interpolation polynomial
                      of the specified degree for each tree.
                      The default of `1` creates an uncurved geometry. Use a higher value if the mapping
                      will curve the imported uncurved mesh.
- `RealT::Type`: the type that should be used for coordinates.
- `initial_refinement_level::Integer`: refine the mesh uniformly to this level before the simulation starts.
- `partition_allow_for_coarsening`: When partitioning the mesh, do not split families of
                                    same-level siblings, thus allowing to coarsen again.
"""
function T8codeMesh(conn::Ptr{p8est_connectivity}; kwargs...)
    cmesh = t8_cmesh_new()
    t8_cmesh_new_from_p8est(cmesh, conn, mpi_comm(), 0)

    return T8codeMesh(cmesh; kwargs...)
end

# Convenience types for multiple dispatch. Only used in this file.
struct GmshFile{NDIMS}
    path::String
end

struct AbaqusFile{NDIMS}
    path::String
end

"""
    T8codeMesh(filepath::String, NDIMS; kwargs...)

Main mesh constructor for the `T8codeMesh` that imports an unstructured, conforming
mesh from either a Gmsh mesh file (`.msh`) or Abaqus mesh file  (`.inp`) which is determined
by the file extension.

# Arguments
- `filepath::String`: path to a Gmsh or Abaqus mesh file.
- `ndims`: Mesh file dimension: `2` or `3`.

# Optional Keyword Arguments
- `mapping`: A function of `NDIMS` variables to describe the mapping that transforms
             the imported mesh to the physical domain. Use `nothing` for the identity map.
- `polydeg::Integer`: Polynomial degree used to store the geometry of the mesh.
                      The mapping will be approximated by an interpolation polynomial
                      of the specified degree for each tree.
                      The default of `1` creates an uncurved geometry. Use a higher value if the mapping
                      will curve the imported uncurved mesh.
- `RealT::Type`: The type that should be used for coordinates.
- `initial_refinement_level::Integer`: Refine the mesh uniformly to this level before the simulation starts.
- `partition_allow_for_coarsening`: When partitioning the mesh, do not split families of
                                    same-level siblings, thus allowing to coarsen again.
- `use_cad_geometry::Bool`: Gmsh files only. Use the CAD geometry from a `.brep` file with
                            the same prefix as the `.msh` file, see
                            `T8codeMesh(meshfile::GmshFile{NDIMS}; kwargs...)`.
"""
function T8codeMesh(filepath::String, ndims; kwargs...)
    # Prevent `t8code` from crashing Julia if the file doesn't exist.
    @assert isfile(filepath)

    meshfile_prefix, meshfile_suffix = splitext(filepath)

    file_extension = lowercase(meshfile_suffix)

    if file_extension == ".msh"
        return T8codeMesh(GmshFile{ndims}(filepath); kwargs...)
    end

    if file_extension == ".inp"
        return T8codeMesh(AbaqusFile{ndims}(filepath); kwargs...)
    end

    throw(ArgumentError("Unknown file extension: " * file_extension))
end

"""
    T8codeMesh(meshfile::GmshFile{NDIMS}; kwargs...)

Main mesh constructor for the `T8codeMesh` that imports an unstructured, conforming
mesh from a Gmsh mesh file (`.msh`).

# Arguments
- `meshfile::GmshFile{NDIMS}`: Gmsh mesh file object of dimension NDIMS and give `path` to the file.

# Optional Keyword Arguments
- `mapping`: A function of `NDIMS` variables to describe the mapping that transforms
             the imported mesh to the physical domain. Use `nothing` for the identity map.
- `polydeg::Integer`: Polynomial degree used to store the geometry of the mesh.
                      The mapping will be approximated by an interpolation polynomial
                      of the specified degree for each tree.
                      The default of `1` creates an uncurved geometry. Use a higher value if the mapping
                      will curve the imported uncurved mesh.
- `RealT::Type`: The type that should be used for coordinates.
- `initial_refinement_level::Integer`: Refine the mesh uniformly to this level before the simulation starts.
- `partition_allow_for_coarsening`: When partitioning the mesh, do not split families of
                                    same-level siblings, thus allowing to coarsen again.
- `use_cad_geometry::Bool`: Use the CAD geometry from a `.brep` file with the same prefix as
                            the `.msh` file (requires t8code with OpenCASCADE support). The
                            boundary of the mesh is then represented exactly by the CAD
                            geometry; use a `polydeg > 1` to resolve its curvature.
"""
function T8codeMesh(meshfile::GmshFile{NDIMS}; use_cad_geometry = false,
                    kwargs...) where {NDIMS}
    # Prevent `t8code` from crashing Julia if the file doesn't exist.
    @assert isfile(meshfile.path)

    meshfile_prefix, meshfile_suffix = splitext(meshfile.path)

    if use_cad_geometry
        # Prevent `t8code` from crashing Julia if the CAD file doesn't exist.
        @assert isfile(meshfile_prefix * ".brep")
    end

    # On failure (e.g., if `use_cad_geometry` is set but t8code was built without
    # OpenCASCADE support), `t8code` destroys the cmesh and sets the handle to `NULL`.
    # Thus, we need to read the handle back from the reference.
    cmesh_ref = Ref(t8_cmesh_new())
    t8_cmesh_from_msh_file(cmesh_ref, meshfile_prefix, 0, mpi_comm(), NDIMS, 0,
                           use_cad_geometry)
    cmesh = cmesh_ref[]
    if cmesh == C_NULL
        if use_cad_geometry
            error("t8code could not read the mesh file $(meshfile.path) with CAD " *
                  "geometry. Note that `use_cad_geometry = true` requires t8code " *
                  "with OpenCASCADE support.")
        else
            error("t8code could not read the mesh file $(meshfile.path).")
        end
    end

    return T8codeMesh(cmesh; kwargs...)
end

"""
    T8codeMesh(meshfile::AbaqusFile{NDIMS};
               mapping=nothing, polydeg=1, RealT=Float64,
               initial_refinement_level=0, unsaved_changes=true,
               boundary_symbols = nothing, partition_allow_for_coarsening=true)

Main mesh constructor for the `T8codeMesh` that imports an unstructured, conforming
mesh from an Abaqus mesh file (`.inp`).

To create a curved unstructured `T8codeMesh` two strategies are available:

- `HOHQMesh Abaqus`: High-order, curved boundary information created by
                     [`HOHQMesh.jl`](https://github.com/trixi-framework/HOHQMesh.jl) is
                     available in the `meshfile`. The mesh polynomial degree `polydeg`
                     of the boundaries is provided from the `meshfile`. The computation of
                     the mapped tree coordinates is done with transfinite interpolation
                     with linear blending similar to [`UnstructuredMesh2D`](@ref). Boundary name
                     information is also parsed from the `meshfile` such that different boundary
                     conditions can be set at each named boundary on a given tree.

- `Standard Abaqus`: By default, with `mapping=nothing` and `polydeg=1`, this creates a
                     straight-sided mesh from the information parsed from the `meshfile`. If a mapping
                     function is specified then it computes the mapped tree coordinates via polynomial
                     interpolants with degree `polydeg`. The mesh created by this function will only
                     have one boundary `:all` if `boundary_symbols` is not specified.
                     If `boundary_symbols` is specified the mesh file will be parsed for nodesets defining
                     the boundary nodes from which boundary edges (2D) and faces (3D) will be assigned.

Note that the `mapping` and `polydeg` keyword arguments are only used by the `HOHQMesh Abaqus` option.
The `Standard Abaqus` routine obtains the mesh `polydeg` directly from the `meshfile`
and constructs the transfinite mapping internally.

The particular strategy is selected according to the header present in the `meshfile` where
the constructor checks whether or not the `meshfile` was created with
[HOHQMesh.jl](https://github.com/trixi-framework/HOHQMesh.jl).
If the Abaqus file header is not present in the `meshfile` then the `T8codeMesh` is created
by `Standard Abaqus`.

The default keyword argument `initial_refinement_level=0` corresponds to a forest
where the number of trees is the same as the number of elements in the original `meshfile`.
Increasing the `initial_refinement_level` allows one to uniformly refine the base mesh given
in the `meshfile` to create a forest with more trees before the simulation begins.
For example, if a two-dimensional base mesh contains 25 elements then setting
`initial_refinement_level=1` creates an initial forest of `2^2 * 25 = 100` trees.

# Arguments
- `meshfile::AbaqusFile{NDIMS}`: Abaqus mesh file object of dimension NDIMS and given `path` to the file.

# Optional Keyword Arguments
- `mapping`: A function of `NDIMS` variables to describe the mapping that transforms
             the imported mesh to the physical domain. Use `nothing` for the identity map.
- `polydeg::Integer`: Polynomial degree used to store the geometry of the mesh.
                      The mapping will be approximated by an interpolation polynomial
                      of the specified degree for each tree.
                      The default of `1` creates an uncurved geometry. Use a higher value if the mapping
                      will curve the imported uncurved mesh.
- `RealT::Type`: The type that should be used for coordinates.
- `initial_refinement_level::Integer`: Refine the mesh uniformly to this level before the simulation starts.
- `boundary_symbols::Vector{Symbol}`: A vector of symbols that correspond to the boundary names in the `meshfile`.
                                      If `nothing` is passed then all boundaries are named `:all`.
- `partition_allow_for_coarsening`: When partitioning the mesh, do not split families of
                                    same-level siblings, thus allowing to coarsen again.
"""
function T8codeMesh(meshfile::AbaqusFile{NDIMS};
                    mapping = nothing, polydeg = 1, RealT = Float64,
                    initial_refinement_level = 0,
                    boundary_symbols = nothing,
                    partition_allow_for_coarsening = true) where {NDIMS}
    # Prevent `t8code` from crashing Julia if the file doesn't exist.
    @assert isfile(meshfile.path)

    # Read in the Header of the meshfile to determine which constructor is appropriate.
    header = open(meshfile.path, "r") do io
        readline(io) # Header of the Abaqus file; discarded
        return readline(io) # Read in the actual header information
    end

    # Check if the meshfile was generated using HOHQMesh.
    if header == " File created by HOHQMesh"
        # Mesh curvature and boundary naming is handled with additional information available in meshfile
        connectivity, tree_node_coordinates, nodes, boundary_names = p4est_connectivity_from_hohqmesh_abaqus(meshfile.path,
                                                                                                             NDIMS,
                                                                                                             RealT)
        # Apply user defined mapping.
        map_node_coordinates!(tree_node_coordinates, mapping)
    else
        # Mesh curvature is handled directly by applying the mapping keyword argument.
        connectivity, tree_node_coordinates, nodes, boundary_names = p4est_connectivity_from_standard_abaqus(meshfile.path,
                                                                                                             mapping,
                                                                                                             polydeg,
                                                                                                             NDIMS,
                                                                                                             RealT,
                                                                                                             boundary_symbols)
    end

    cmesh = t8_cmesh_new_from_connectivity(connectivity, mpi_comm())
    p4est_connectivity_destroy(connectivity)

    do_face_ghost = mpi_isparallel()
    scheme = t8_scheme_new_default()
    forest = t8_forest_new_uniform(cmesh, scheme, initial_refinement_level, do_face_ghost,
                                   mpi_comm())

    return T8codeMesh{NDIMS}(forest, tree_node_coordinates, nodes,
                             boundary_names, "", partition_allow_for_coarsening)
end

function t8_cmesh_new_from_connectivity(connectivity::Ptr{p4est_connectivity}, comm)
    cmesh = t8_cmesh_new()
    t8_cmesh_new_from_p4est(cmesh, connectivity, comm, 0)
    return cmesh
end

function t8_cmesh_new_from_connectivity(connectivity::Ptr{p8est_connectivity}, comm)
    cmesh = t8_cmesh_new()
    t8_cmesh_new_from_p8est(cmesh, connectivity, comm, 0)
    return cmesh
end

"""
T8codeMeshCubedSphere(trees_per_face_dimension, layers, inner_radius, thickness;
                      polydeg, RealT=Float64, initial_refinement_level=0,
                      partition_allow_for_coarsening=true)

Construct a cubed spherical shell of given inner radius and thickness as `T8codeMesh` with
`6 * trees_per_face_dimension^2 * layers` trees. The mesh will have two boundaries,
`:inside` and `:outside`.

# Arguments
- `trees_per_face_dimension::Integer`: number of trees per patch in longitudinal
                                       and latitudinal direction.
- `layers::Integer`: the number of trees in the third local dimension of each face, i.e.,
                     the number of layers of the shell.
- `inner_radius::RealT`: Radius of the inner side of the shell.
- `thickness::RealT`: Thickness of the spherical shell. The outer radius will be
                        `inner_radius + thickness`.
- `polydeg::Integer`: polynomial degree used to store the geometry of the mesh.
                      The mapping will be approximated by an interpolation polynomial
                      of the specified degree for each tree.
- `RealT::Type`: the type that should be used for coordinates.
- `initial_refinement_level::Integer`: refine the mesh uniformly to this level before the
                                       simulation starts.
- `partition_allow_for_coarsening`: When partitioning the mesh, do not split families of
                                    same-level siblings, thus allowing to coarsen again.
"""
function T8codeMeshCubedSphere(trees_per_face_dimension, layers, inner_radius,
                               thickness;
                               polydeg, RealT = Float64, initial_refinement_level = 0,
                               partition_allow_for_coarsening = true)
    NDIMS = 3
    cmesh = t8_cmesh_new()
    t8_cmesh_new_cubed_spherical_shell(cmesh, inner_radius, thickness,
                                       trees_per_face_dimension,
                                       layers, mpi_comm())
    do_face_ghost = mpi_isparallel()
    scheme = t8_scheme_new_default()
    forest = t8_forest_new_uniform(cmesh, scheme, initial_refinement_level, do_face_ghost,
                                   mpi_comm())

    num_trees = t8_cmesh_get_num_trees(cmesh)

    # Initialize boundary information matrix with symbol for no boundary / internal connection
    boundary_names = fill(Symbol("---"), 2 * NDIMS, num_trees)
    for itree in 1:num_trees
        boundary_names[5, itree] = :inside
        boundary_names[6, itree] = :outside
    end

    return T8codeMesh{NDIMS, RealT}(forest, boundary_names; polydeg = polydeg,
                                    partition_allow_for_coarsening = partition_allow_for_coarsening)
end

struct adapt_callback_passthrough
    adapt_callback::Function
    user_data::Any
end

# Callback function prototype to decide for refining and coarsening.
# If `is_family` equals 1, the first `num_elements` in elements
# form a family and we decide whether this family should be coarsened
# or only the first element should be refined.
# Otherwise `is_family` must equal zero and we consider the first entry
# of the element array for refinement.
# Entries of the element array beyond the first `num_elements` are undefined.
# \param [in] forest       The forest to which the new elements belong.
# \param [in] forest_from  The forest that is adapted.
# \param [in] which_tree   The local tree containing \a elements.
# \param [in] tree_class   The eclass of \a which_tree.
# \param [in] lelement_id  The local element id in \a forest in the tree of the current
#                          element.
# \param [in] scheme       The scheme of the forest.
# \param [in] is_family    If 1, the first \a num_elements entries in \a elements form a family. If 0, they do not.
# \param [in] num_elements The number of entries in \a elements that are defined
# \param [in] elements     Pointers to a family or, if \a is_family is zero,
#                          pointer to one element.
# \return 1 if the first entry in \a elements should be refined,
#        -1 if the family \a elements shall be coarsened,
#        -2 if the first entry in \a elements should be removed,
#         0 else.
function adapt_callback_wrapper(forest,
                                forest_from,
                                which_tree,
                                tree_class,
                                lelement_id,
                                scheme,
                                is_family,
                                num_elements,
                                elements_ptr)::Cint
    passthrough = unsafe_pointer_to_objref(t8_forest_get_user_data(forest))[]

    elements = unsafe_wrap(Array, elements_ptr, num_elements)

    return passthrough.adapt_callback(forest_from, which_tree, tree_class, lelement_id,
                                      scheme, Bool(is_family), elements,
                                      passthrough.user_data)
end

"""
    Trixi.adapt_forest(forest::Union{T8code.ForestWrapper, Ptr{t8_forest}}, adapt_callback; kwargs...)

Adapt a `T8codeMesh` according to a user-defined `adapt_callback`. This
function is primarily for internal use. See `Trixi.adapt!(mesh::T8codeMesh,
adapt_callback; kwargs...)` for a more detailed documentation.

# Arguments
- `forest::Union{T8code.ForestWrapper, Ptr{t8_forest}}`: New forest.
- `adapt_callback`: A user-defined callback which tells the adaption routines
                    if an element should be refined, coarsened or stay unchanged.
- `kwargs`: Refer to `Trixi.adapt!(mesh::T8codeMesh, adapt_callback; kwargs...)`.

Note that the old forest usually gets deallocated within t8code. Call
`t8_forest_ref(Ref(mesh.forest))` beforehand to prevent that.

Returns a `Ptr{t8_forest}` to a new forest.
"""
function adapt_forest(forest::Union{T8code.ForestWrapper, Ptr{t8_forest}}, adapt_callback;
                      recursive = true,
                      balance = true,
                      partition = true,
                      ghost = true,
                      partition_allow_for_coarsening = true,
                      user_data = C_NULL)

    # Check that forest is a committed, that is valid and usable, forest.
    @assert t8_forest_is_committed(forest) != 0

    # Init new forest.
    new_forest_ref = Ref{t8_forest_t}()
    t8_forest_init(new_forest_ref)
    new_forest = new_forest_ref[]

    # Check out `examples/t8_step4_partition_balance_ghost.jl` in
    # https://github.com/DLR-AMR/T8code.jl for detailed explanations.
    let set_from = forest, no_repartition = !partition
        t8_forest_set_user_data(new_forest,
                                pointer_from_objref(Ref(adapt_callback_passthrough(adapt_callback,
                                                                                   user_data))))
        t8_forest_set_adapt(new_forest, set_from,
                            @t8_adapt_callback(adapt_callback_wrapper),
                            recursive)
        if balance
            t8_forest_set_balance(new_forest, set_from, no_repartition)
        end

        if partition
            t8_forest_set_partition(new_forest, set_from, partition_allow_for_coarsening)
        end

        if ghost
            t8_forest_set_ghost(new_forest, ghost, T8_GHOST_FACES)
        end

        # Julias's GC leads to random segfaults here. Temporarily switch it off.
        GC.enable(false)

        # The old forest is destroyed here.
        # Call `t8_forest_ref(Ref(mesh.forest))` to keep it.
        t8_forest_commit(new_forest)

        GC.enable(true)
    end

    return new_forest
end

"""
    Trixi.adapt!(mesh::T8codeMesh, adapt_callback; kwargs...)

Adapt a `T8codeMesh` according to a user-defined `adapt_callback`.

# Arguments
- `mesh::T8codeMesh`: Initialized mesh object.
- `adapt_callback`: A user-defined callback which tells the adaption routines
                    if an element should be refined, coarsened or stay unchanged.

    The expected callback signature is as follows:

      `adapt_callback(forest, ltreeid, tree_class, lelemntid, scheme, is_family, elements, user_data)`
        # Arguments
        - `forest`: Pointer to the analyzed forest.
        - `ltreeid`: Local index of the current tree where the analyzed elements are part of.
        - `tree_class`: Tree class.
        - `lelemntid`: Local index of the first element in `elements`.
        - `scheme`: Forest element scheme.
        - `is_family`: Boolean signifying if `elements` represents a family or not.
        - `elements`: Array of elements. If consecutive elements form a family
                      they are passed together, otherwise `elements` consists of just one element.
        - `user_data`: Void pointer to some arbitrary user data. Default value is `C_NULL`.
        # Returns
          -1 : Coarsen family of elements.
           0 : Stay unchanged.
           1 : Refine element.

- `kwargs`:
    - `recursive = true`: Adapt the forest recursively. If true the caller must ensure that the callback
                          returns 0 for every analyzed element at some point to stop the recursion.
    - `balance = true`: Make sure the adapted forest is 2^(NDIMS-1):1 balanced.
    - `partition = true`: Partition the forest to redistribute elements evenly among MPI ranks.
    - `ghost = true`: Create a ghost layer for MPI data exchange.
    - `user_data = C_NULL`: Pointer to some arbitrary user-defined data.

Returns `nothing`.
"""
function adapt!(mesh::T8codeMesh, adapt_callback; kwargs...)
    # Call `t8_forest_ref(Ref(mesh.forest))` to keep it.
    update_forest!(mesh,
                   adapt_forest(mesh.forest, adapt_callback;
                                partition_allow_for_coarsening = mesh.partition_allow_for_coarsening,
                                kwargs...))
    return nothing
end

function balance_forest(forest::Union{T8code.ForestWrapper, Ptr{t8_forest}})
    new_forest_ref = Ref{t8_forest_t}()
    t8_forest_init(new_forest_ref)
    new_forest = new_forest_ref[]

    let set_from = forest, no_repartition = 1, do_ghost = 1
        t8_forest_set_balance(new_forest, set_from, no_repartition)
        t8_forest_set_ghost(new_forest, do_ghost, T8_GHOST_FACES)
        t8_forest_commit(new_forest)
    end

    return new_forest
end

"""
    Trixi.balance!(mesh::T8codeMesh)

Balance a `T8codeMesh` to ensure 2^(NDIMS-1):1 face neighbors.

# Arguments
- `mesh::T8codeMesh`: Initialized mesh object.

Returns `nothing`.
"""
function balance!(mesh::T8codeMesh)
    update_forest!(mesh, balance_forest(mesh.forest))
    return nothing
end

function partition_forest(forest::Union{T8code.ForestWrapper, Ptr{t8_forest}},
                          partition_allow_for_coarsening)
    new_forest_ref = Ref{t8_forest_t}()
    t8_forest_init(new_forest_ref)
    new_forest = new_forest_ref[]

    let set_from = forest, do_ghost = 1,
        allow_for_coarsening = partition_allow_for_coarsening

        t8_forest_set_partition(new_forest, set_from, allow_for_coarsening)
        t8_forest_set_ghost(new_forest, do_ghost, T8_GHOST_FACES)
        t8_forest_commit(new_forest)
    end

    return new_forest
end

"""
    Trixi.partition!(mesh::T8codeMesh)

Partition a `T8codeMesh` in order to redistribute elements evenly among MPI ranks.

# Arguments
- `mesh::T8codeMesh`: Initialized mesh object.

Returns `nothing`.
"""
function partition!(mesh::T8codeMesh)
    update_forest!(mesh, partition_forest(mesh.forest, mesh.partition_allow_for_coarsening))
    return nothing
end

# Compute the global ids (zero-indexed) of first element in each MPI rank.
function get_global_first_element_ids(mesh::T8codeMesh)
    n_elements_local = Int(t8_forest_get_local_num_leaf_elements(mesh.forest))
    n_elements_by_rank = Vector{Int}(undef, mpi_nranks())
    n_elements_by_rank[mpi_rank() + 1] = n_elements_local
    MPI.Allgather!(MPI.UBuffer(n_elements_by_rank, 1), mpi_comm())
    return [sum(n_elements_by_rank[1:(rank - 1)]) for rank in 1:(mpi_nranks() + 1)]
end

function count_interfaces(mesh::T8codeMesh)
    return count_interfaces(mesh.forest, ndims(mesh))
end

function count_interfaces(forest, ndims)
    @assert t8_forest_is_committed(forest) != 0

    num_local_elements = t8_forest_get_local_num_leaf_elements(forest)
    num_local_trees = t8_forest_get_num_local_trees(forest)

    current_index = t8_locidx_t(0)

    local_num_conform = 0
    local_num_mortars = 0
    local_num_boundary = 0

    local_num_mpi_conform = 0
    local_num_mpi_mortars = 0

    visited_global_mortar_ids = Set{UInt128}([])

    max_level = t8_forest_get_maxlevel(forest)
    max_tree_num_elements = UInt128(2^ndims)^max_level

    if mpi_isparallel()
        ghost_num_trees = t8_forest_ghost_num_trees(forest)

        ghost_tree_element_offsets = [num_local_elements +
                                      t8_forest_ghost_get_tree_element_offset(forest,
                                                                              itree)
                                      for itree in 0:(ghost_num_trees - 1)]
        ghost_global_treeids = [t8_forest_ghost_get_global_treeid(forest, itree)
                                for itree in 0:(ghost_num_trees - 1)]
    end

    scheme = t8_forest_get_scheme(forest)
    for itree in 0:(num_local_trees - 1)
        tree_class = t8_forest_get_tree_class(forest, itree)

        num_elements_in_tree = t8_forest_get_tree_num_leaf_elements(forest, itree)

        global_itree = t8_forest_global_tree_id(forest, itree)

        for ielement in 0:(num_elements_in_tree - 1)
            element = t8_forest_get_leaf_element_in_tree(forest, itree, ielement)

            level = t8_element_get_level(scheme, tree_class, element)

            num_faces = t8_element_get_num_faces(scheme, tree_class, element)

            # Note: This works only for forests of one element class.
            current_linear_id = global_itree * max_tree_num_elements +
                                t8_element_get_linear_id(scheme, tree_class, element,
                                                         max_level)

            for iface in 0:(num_faces - 1)
                pelement_indices_ref = Ref{Ptr{t8_locidx_t}}()
                pneighbor_leaves_ref = Ref{Ptr{Ptr{t8_element_t}}}()
                pneigh_eclass_ref = Ref{t8_eclass_t}()

                dual_faces_ref = Ref{Ptr{Cint}}()
                num_neighbors_ref = Ref{Cint}()

                t8_forest_leaf_face_neighbors(forest, itree, element,
                                              pneighbor_leaves_ref, iface, dual_faces_ref,
                                              num_neighbors_ref,
                                              pelement_indices_ref, pneigh_eclass_ref)

                num_neighbors = num_neighbors_ref[]
                dual_faces = unsafe_wrap(Array, dual_faces_ref[], num_neighbors)
                neighbor_ielements = unsafe_wrap(Array, pelement_indices_ref[],
                                                 num_neighbors)
                neighbor_leaves = unsafe_wrap(Array, pneighbor_leaves_ref[], num_neighbors)
                neighbor_eclass = pneigh_eclass_ref[]

                if num_neighbors == 0
                    local_num_boundary += 1
                else
                    neighbor_level = t8_element_get_level(scheme, neighbor_eclass,
                                                          neighbor_leaves[1])

                    # neighbor indices are < num_local_elements for local leaves
                    # and >= for ghosts
                    if all(neighbor_ielements .< num_local_elements)
                        # Conforming interface: The second condition ensures we
                        # only visit the interface once.
                        if level == neighbor_level && current_index <= neighbor_ielements[1]
                            local_num_conform += 1
                        elseif level < neighbor_level
                            local_num_mortars += 1
                            # `else level > neighbor_level` is ignored since we
                            # only want to count the mortar interface once.
                        end
                    else
                        if level == neighbor_level
                            local_num_mpi_conform += 1
                        elseif level < neighbor_level
                            local_num_mpi_mortars += 1

                            global_mortar_id = 2 * ndims * current_linear_id + iface

                        else # level > neighbor_level
                            neighbor_global_ghost_itree = ghost_global_treeids[findlast(ghost_tree_element_offsets .<=
                                                                                        neighbor_ielements[1])]
                            neighbor_linear_id = neighbor_global_ghost_itree *
                                                 max_tree_num_elements +
                                                 t8_element_get_linear_id(scheme,
                                                                          neighbor_eclass,
                                                                          neighbor_leaves[1],
                                                                          max_level)
                            global_mortar_id = 2 * ndims * neighbor_linear_id +
                                               dual_faces[1]

                            if !(global_mortar_id in visited_global_mortar_ids)
                                push!(visited_global_mortar_ids, global_mortar_id)
                                local_num_mpi_mortars += 1
                            end
                        end
                    end

                    t8_free(dual_faces_ref[])
                    t8_free(pneighbor_leaves_ref[])
                    t8_free(pelement_indices_ref[])
                end
            end # for

            current_index += 1
        end # for
    end # for

    return (interfaces = local_num_conform,
            mortars = local_num_mortars,
            boundaries = local_num_boundary,
            mpi_interfaces = local_num_mpi_conform,
            mpi_mortars = local_num_mpi_mortars)
end

# I know this routine is an unmaintainable behemoth. However, I see no real
# and elegant way to refactor this into, for example, smaller parts. The
# `t8_forest_leaf_face_neighbors` routine is as of now rather costly and it
# makes sense to query it only once per face per element and extract all the
# information needed at once in order to fill the connectivity information.
# Instead, I opted for good documentation.
function fill_mesh_info!(mesh::T8codeMesh, interfaces, mortars, boundaries,
                         boundary_names; mpi_mesh_info = nothing)
    @assert t8_forest_is_committed(mesh.forest) != 0

    num_local_elements = t8_forest_get_local_num_leaf_elements(mesh.forest)
    num_local_trees = t8_forest_get_num_local_trees(mesh.forest)

    if !isnothing(mpi_mesh_info)
        #! format: off
        num_remotes_ref = Ref{Cint}()
        remotes_ptr = t8_forest_ghost_get_remotes(mesh.forest, num_remotes_ref)
        remotes = unsafe_wrap(Array, remotes_ptr, num_remotes_ref[])

        ghost_num_trees = t8_forest_ghost_num_trees(mesh.forest)

        ghost_remote_first_elem = [num_local_elements +
                                   t8_forest_ghost_remote_first_elem(mesh.forest, remote)
                                   for remote in remotes]

        ghost_tree_element_offsets = [num_local_elements +
                                      t8_forest_ghost_get_tree_element_offset(mesh.forest, itree)
                                      for itree in 0:(ghost_num_trees - 1)]

        ghost_global_treeids = [t8_forest_ghost_get_global_treeid(mesh.forest, itree)
                                for itree in 0:(ghost_num_trees - 1)]
        #! format: on
    end

    # Process-local index of the current element in the space-filling curve.
    current_index = t8_locidx_t(0)

    # Increment counters for the different interface/mortar/boundary types.
    local_num_conform = 0
    local_num_mortars = 0
    local_num_boundary = 0

    local_num_mpi_conform = 0
    local_num_mpi_mortars = 0

    # Works for quads and hexs only. This mapping is needed in the MPI mortar
    # sections below.
    map_iface_to_ichild_to_position = [
        # 0  1  2  3  4  5  6  7 ichild/iface
        [1, 0, 2, 0, 3, 0, 4, 0], # 0
        [0, 1, 0, 2, 0, 3, 0, 4], # 1
        [1, 2, 0, 0, 3, 4, 0, 0], # 2
        [0, 0, 1, 2, 0, 0, 3, 4], # 3
        [1, 2, 3, 4, 0, 0, 0, 0], # 4
        [0, 0, 0, 0, 1, 2, 3, 4] # 5
    ]

    # Helper variables to compute unique global MPI interface/mortar ids.
    max_level = t8_forest_get_maxlevel(mesh.forest)
    max_tree_num_elements = UInt128(2^ndims(mesh))^max_level

    # These two variables help to ensure that we count MPI mortars from smaller
    # elements point of view only once.
    visited_global_mortar_ids = Set{UInt128}([])
    global_mortar_id_to_local = Dict{UInt128, Int}([])

    cmesh = t8_forest_get_cmesh(mesh.forest)
    scheme = t8_forest_get_scheme(mesh.forest)

    # Loop over all local trees.
    for itree in 0:(num_local_trees - 1)
        tree_class = t8_forest_get_tree_class(mesh.forest, itree)

        num_elements_in_tree = t8_forest_get_tree_num_leaf_elements(mesh.forest, itree)

        global_itree = t8_forest_global_tree_id(mesh.forest, itree)

        # Loop over all local elements of the current local tree.
        for ielement in 0:(num_elements_in_tree - 1)
            element = t8_forest_get_leaf_element_in_tree(mesh.forest, itree, ielement)

            level = t8_element_get_level(scheme, tree_class, element)

            num_faces = t8_element_get_num_faces(scheme, tree_class, element)

            # Note: This works only for forests of one element class.
            current_linear_id = global_itree * max_tree_num_elements +
                                t8_element_get_linear_id(scheme, tree_class, element,
                                                         max_level)

            # Loop over all faces of the current local element.
            for iface in 0:(num_faces - 1)
                pelement_indices_ref = Ref{Ptr{t8_locidx_t}}()
                pneighbor_leaves_ref = Ref{Ptr{Ptr{t8_element_t}}}()
                pneigh_eclass_ref = Ref{t8_eclass_t}()

                dual_faces_ref = Ref{Ptr{Cint}}()
                num_neighbors_ref = Ref{Cint}()

                # Query neighbor information from t8code.
                t8_forest_leaf_face_neighbors(mesh.forest, itree, element,
                                              pneighbor_leaves_ref, iface, dual_faces_ref,
                                              num_neighbors_ref,
                                              pelement_indices_ref, pneigh_eclass_ref)

                num_neighbors = num_neighbors_ref[]
                dual_faces = unsafe_wrap(Array, dual_faces_ref[], num_neighbors)
                neighbor_ielements = unsafe_wrap(Array, pelement_indices_ref[],
                                                 num_neighbors)
                neighbor_leaves = unsafe_wrap(Array, pneighbor_leaves_ref[], num_neighbors)
                neighbor_eclass = pneigh_eclass_ref[]

                # Now we check for the different cases. The nested if-structure is as follows:
                #
                #   if `boundary`:
                #     <fill boundary info>
                #
                #   else: // It must be an interface or mortar.
                #
                #     if `all neighbors are local elements`:
                #
                #       if `local interface`:
                #         <fill interface info>
                #       elseif `local mortar from larger element point of view`:
                #         <fill mortar info>
                #       else: // `local mortar from smaller elements point of view`
                #         <skip> // We only count local mortars once.
                #
                #     else: // It must be either a MPI interface or a MPI mortar.
                #
                #       if `MPI interface`:
                #         <fill MPI interface info>
                #       elseif `MPI mortar from larger element point of view`:
                #         <fill MPI mortar info>
                #       else: // `MPI mortar from smaller elements point of view`
                #         <fill MPI mortar info>
                #
                #   // end

                # Domain boundary.
                if num_neighbors == 0
                    local_num_boundary += 1
                    boundary_id = local_num_boundary

                    boundaries.neighbor_ids[boundary_id] = current_index + 1

                    init_boundary_node_indices!(boundaries, iface, boundary_id)

                    # One-based indexing. `boundary_names` is indexed by the global tree
                    # id since the local tree ids differ between ranks.
                    boundaries.name[boundary_id] = boundary_names[iface + 1,
                                                                  global_itree + 1]

                    # Interface or mortar.
                else
                    neighbor_level = t8_element_get_level(scheme, neighbor_eclass,
                                                          neighbor_leaves[1])

                    # Compute the `orientation` of the touching faces.
                    if t8_element_is_root_boundary(scheme, tree_class, element, iface) == 1
                        itree_in_cmesh = t8_forest_ltreeid_to_cmesh_ltreeid(mesh.forest,
                                                                            itree)
                        iface_in_tree = t8_element_get_tree_face(scheme, tree_class,
                                                                 element, iface)
                        orientation_ref = Ref{Cint}()

                        t8_cmesh_get_face_neighbor(cmesh, itree_in_cmesh, iface_in_tree,
                                                   C_NULL,
                                                   orientation_ref)
                        orientation = orientation_ref[]
                    else
                        orientation = zero(Cint)
                    end

                    # Local interface or mortar.
                    if all(neighbor_ielements .< num_local_elements)

                        # Local interface: The second condition ensures we only visit the interface once.
                        if level == neighbor_level && current_index <= neighbor_ielements[1]
                            local_num_conform += 1

                            interfaces.neighbor_ids[1, local_num_conform] = current_index +
                                                                            1
                            interfaces.neighbor_ids[2, local_num_conform] = neighbor_ielements[1] +
                                                                            1

                            init_interface_node_indices!(interfaces, (iface, dual_faces[1]),
                                                         orientation,
                                                         local_num_conform)
                            # Local mortar.
                        elseif level < neighbor_level
                            local_num_mortars += 1

                            # Last entry is the large element.
                            mortars.neighbor_ids[end, local_num_mortars] = current_index + 1

                            init_mortar_neighbor_ids!(mortars, iface, dual_faces[1],
                                                      orientation, neighbor_ielements,
                                                      local_num_mortars)

                            init_mortar_node_indices!(mortars, (dual_faces[1], iface),
                                                      orientation, local_num_mortars)

                            # else: `level > neighbor_level` is skipped since we visit the mortar interface only once.
                        end

                        # MPI interface or MPI mortar.
                    else

                        # MPI interface.
                        if level == neighbor_level
                            local_num_mpi_conform += 1

                            neighbor_global_ghost_itree = ghost_global_treeids[findlast(ghost_tree_element_offsets .<=
                                                                                        neighbor_ielements[1])]

                            neighbor_linear_id = neighbor_global_ghost_itree *
                                                 max_tree_num_elements +
                                                 t8_element_get_linear_id(scheme,
                                                                          neighbor_eclass,
                                                                          neighbor_leaves[1],
                                                                          max_level)

                            if current_linear_id < neighbor_linear_id
                                local_side = 1
                                smaller_iface = iface
                                smaller_linear_id = current_linear_id
                                faces = (iface, dual_faces[1])
                            else
                                local_side = 2
                                smaller_iface = dual_faces[1]
                                smaller_linear_id = neighbor_linear_id
                                faces = (dual_faces[1], iface)
                            end

                            global_interface_id = 2 * ndims(mesh) * smaller_linear_id +
                                                  smaller_iface

                            mpi_mesh_info.mpi_interfaces.local_neighbor_ids[local_num_mpi_conform] = current_index +
                                                                                                     1
                            mpi_mesh_info.mpi_interfaces.local_sides[local_num_mpi_conform] = local_side

                            init_mpi_interface_node_indices!(mpi_mesh_info.mpi_interfaces,
                                                             faces, local_side, orientation,
                                                             local_num_mpi_conform)

                            neighbor_rank = remotes[findlast(ghost_remote_first_elem .<=
                                                             neighbor_ielements[1])]
                            mpi_mesh_info.neighbor_ranks_interface[local_num_mpi_conform] = neighbor_rank

                            mpi_mesh_info.global_interface_ids[local_num_mpi_conform] = global_interface_id

                            # MPI Mortar: from larger element point of view
                        elseif level < neighbor_level
                            local_num_mpi_mortars += 1

                            global_mortar_id = 2 * ndims(mesh) * current_linear_id + iface

                            neighbor_ids = neighbor_ielements .+ 1

                            local_neighbor_positions = findall(neighbor_ids .<=
                                                               num_local_elements)
                            local_neighbor_ids = [neighbor_ids[i]
                                                  for i in local_neighbor_positions]
                            local_neighbor_positions = [map_iface_to_ichild_to_position[dual_faces[1] + 1][t8_element_get_child_id(scheme, neighbor_eclass, neighbor_leaves[i]) + 1]
                                                        for i in local_neighbor_positions]

                            # Last entry is the large element.
                            push!(local_neighbor_ids, current_index + 1)
                            push!(local_neighbor_positions, 2^(ndims(mesh) - 1) + 1)

                            mpi_mesh_info.mpi_mortars.local_neighbor_ids[local_num_mpi_mortars] = local_neighbor_ids
                            mpi_mesh_info.mpi_mortars.local_neighbor_positions[local_num_mpi_mortars] = local_neighbor_positions

                            init_mortar_node_indices!(mpi_mesh_info.mpi_mortars,
                                                      (dual_faces[1], iface), orientation,
                                                      local_num_mpi_mortars)

                            neighbor_ranks = [remotes[findlast(ghost_remote_first_elem .<=
                                                               ineighbor_ghost)]
                                              for ineighbor_ghost in filter(x -> x >=
                                                                                 num_local_elements,
                                                                            neighbor_ielements)]
                            mpi_mesh_info.neighbor_ranks_mortar[local_num_mpi_mortars] = neighbor_ranks

                            mpi_mesh_info.global_mortar_ids[local_num_mpi_mortars] = global_mortar_id

                            # MPI Mortar: from smaller elements point of view
                        else
                            neighbor_global_ghost_itree = ghost_global_treeids[findlast(ghost_tree_element_offsets .<=
                                                                                        neighbor_ielements[1])]
                            neighbor_linear_id = neighbor_global_ghost_itree *
                                                 max_tree_num_elements +
                                                 t8_element_get_linear_id(scheme,
                                                                          neighbor_eclass,
                                                                          neighbor_leaves[1],
                                                                          max_level)
                            global_mortar_id = 2 * ndims(mesh) * neighbor_linear_id +
                                               dual_faces[1]

                            if global_mortar_id in visited_global_mortar_ids
                                local_mpi_mortar_id = global_mortar_id_to_local[global_mortar_id]

                                push!(mpi_mesh_info.mpi_mortars.local_neighbor_ids[local_mpi_mortar_id],
                                      current_index + 1)
                                push!(mpi_mesh_info.mpi_mortars.local_neighbor_positions[local_mpi_mortar_id],
                                      map_iface_to_ichild_to_position[iface + 1][t8_element_get_child_id(scheme, tree_class, element) + 1])
                            else
                                local_num_mpi_mortars += 1
                                local_mpi_mortar_id = local_num_mpi_mortars
                                push!(visited_global_mortar_ids, global_mortar_id)
                                global_mortar_id_to_local[global_mortar_id] = local_mpi_mortar_id

                                mpi_mesh_info.mpi_mortars.local_neighbor_ids[local_mpi_mortar_id] = [
                                    current_index + 1
                                ]
                                mpi_mesh_info.mpi_mortars.local_neighbor_positions[local_mpi_mortar_id] = [
                                    map_iface_to_ichild_to_position[iface + 1][t8_element_get_child_id(scheme, tree_class, element) + 1]
                                ]
                                init_mortar_node_indices!(mpi_mesh_info.mpi_mortars,
                                                          (iface, dual_faces[1]),
                                                          orientation, local_mpi_mortar_id)

                                neighbor_ranks = [
                                    remotes[findlast(ghost_remote_first_elem .<=
                                                     neighbor_ielements[1])]
                                ]
                                mpi_mesh_info.neighbor_ranks_mortar[local_mpi_mortar_id] = neighbor_ranks

                                mpi_mesh_info.global_mortar_ids[local_mpi_mortar_id] = global_mortar_id
                            end
                        end
                    end

                    t8_free(dual_faces_ref[])
                    t8_free(pneighbor_leaves_ref[])
                    t8_free(pelement_indices_ref[])
                end # num_neighbors
            end # for iface

            current_index += 1
        end # for ielement
    end # for itree

    return nothing
end

function get_levels(mesh::T8codeMesh)
    return trixi_t8_get_local_element_levels(mesh.forest)
end

function get_cmesh_info(mesh::T8codeMesh)
    @assert t8_forest_is_committed(mesh.forest) == 1
    cmesh = t8_forest_get_cmesh(mesh.forest)
    return get_cmesh_info(cmesh, ndims(mesh))
end

# Note, `cmesh` is not partitioned as of now.
# Every MPI rank has a full copy of the `cmesh`.
function get_cmesh_info(cmesh::Ptr{t8_cmesh}, ndims)
    num_trees = t8_cmesh_get_num_trees(cmesh)
    num_faces = 2 * ndims

    num_interfaces = 0

    dual_face_ref = Ref{Cint}()
    orientation_ref = Ref{Cint}()

    # Count connected faces.
    for itree in 0:(num_trees - 1)
        for iface in 0:(num_faces - 1)
            neigh_itree = t8_cmesh_get_face_neighbor(cmesh, itree, iface, dual_face_ref,
                                                     C_NULL)
            if itree < neigh_itree || itree == neigh_itree && iface < dual_face_ref[]
                num_interfaces += 1
            end
        end
    end

    # Allocate arrays.
    treeIDs = zeros(Int, num_interfaces)
    neighIDs = zeros(Int, num_interfaces)
    orientations = zeros(Int8, num_interfaces)
    faces = zeros(Int8, num_interfaces)
    duals = zeros(Int8, num_interfaces)

    itf_index = 0 # interface index

    for itree in 0:(num_trees - 1)
        for iface in 0:(num_faces - 1)
            neigh_itree = t8_cmesh_get_face_neighbor(cmesh, itree, iface, dual_face_ref,
                                                     orientation_ref)

            if itree < neigh_itree || itree == neigh_itree && iface < dual_face_ref[]
                itf_index += 1
                treeIDs[itf_index] = itree
                neighIDs[itf_index] = neigh_itree
                orientations[itf_index] = orientation_ref[]
                faces[itf_index] = iface
                duals[itf_index] = dual_face_ref[]
            end
        end
    end

    return treeIDs, neighIDs, faces, duals, orientations
end
