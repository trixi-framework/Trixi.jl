# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# Utilities to construct a `DGMultiMesh` from a t8code forest. Only conforming meshes with
# a single element class (no hybrid meshes, no hanging nodes) are supported.

# Corner indices (1-based, t8code ordering) spanning the reference axes from the first corner
# and the pairs of corners to swap in order to mirror an element with negative volume.
# Mirroring always swaps the first two reference axes, see `t8code_reference_coordinates`.
function t8code_orientation_data(element_type)
    if element_type isa Union{Tri, Quad}
        return (2, 3), ((2, 3),)
    elseif element_type isa Tet
        return (2, 3, 4), ((2, 3),)
    elseif element_type isa Wedge
        return (2, 3, 4), ((2, 3), (5, 6))
    elseif element_type isa Hex
        return (2, 3, 5), ((2, 3), (6, 7))
    else
        throw(ArgumentError("unsupported element type $element_type"))
    end
end

# Check the orientation of the element given by its corner coordinates `vertices`
# (size `3 × num_corners`, t8code ordering). If the element has negative volume, mirror it
# in place and return `true`.
function correct_negative_volume!(vertices, element_type, ndims)
    axes_corners, swaps = t8code_orientation_data(element_type)

    if ndims == 2
        u1 = vertices[1, axes_corners[1]] - vertices[1, 1]
        u2 = vertices[2, axes_corners[1]] - vertices[2, 1]
        v1 = vertices[1, axes_corners[2]] - vertices[1, 1]
        v2 = vertices[2, axes_corners[2]] - vertices[2, 1]
        volume = u1 * v2 - u2 * v1
    else
        u = SVector{3}(view(vertices, :, axes_corners[1])) -
            SVector{3}(view(vertices, :, 1))
        v = SVector{3}(view(vertices, :, axes_corners[2])) -
            SVector{3}(view(vertices, :, 1))
        w = SVector{3}(view(vertices, :, axes_corners[3])) -
            SVector{3}(view(vertices, :, 1))
        volume = dot(cross(u, v), w)
    end

    if volume < 0
        for (i, j) in swaps
            for d in axes(vertices, 1)
                vertices[d, i], vertices[d, j] = vertices[d, j], vertices[d, i]
            end
        end
        return true
    end

    return false
end

# Permutation from t8code's corner ordering to StartUpDG's vertex ordering.
# StartUpDG orders the vertices of hexahedra with the second coordinate running fastest,
# t8code with the first one.
function t8code_to_startupdg_corners(element_type)
    if element_type isa Hex
        return (1, 3, 2, 4, 5, 7, 6, 8)
    else
        return ntuple(identity, StartUpDG.num_vertices(element_type))
    end
end

# Reference coordinates (in t8code's reference element of the element class) of the nodes
# of the StartUpDG reference element `rd`, stored as `3 × Np` matrix as expected by
# `t8_forest_element_from_ref_coords`. If `mirrored == true`, the first two reference axes are
# swapped to match an element mirrored by `correct_negative_volume!`.
function t8code_reference_coordinates(rd::RefElemData{NDIMS};
                                      mirrored = false) where {NDIMS}
    # Images of the StartUpDG reference axes in t8code's reference element.
    # t8code's reference triangle has the vertices (0,0), (1,0), (1,1) and its
    # reference tetrahedron the vertices (0,0,0), (1,0,0), (1,0,1), (1,1,1).
    element_type = rd.element_type
    if element_type isa Tri
        e_rst = ((1, 0, 0), (1, 1, 0))
    elseif element_type isa Quad
        e_rst = ((1, 0, 0), (0, 1, 0))
    elseif element_type isa Tet
        e_rst = ((1, 0, 0), (1, 0, 1), (1, 1, 1))
    elseif element_type isa Wedge
        e_rst = ((1, 0, 0), (1, 1, 0), (0, 0, 1))
    elseif element_type isa Hex
        e_rst = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    else
        throw(ArgumentError("unsupported element type $element_type"))
    end

    perm = [i for i in 1:NDIMS]
    if mirrored
        perm[1], perm[2] = perm[2], perm[1]
    end

    ref_coords = zeros(Float64, 3, length(rd.r))
    for i in eachindex(rd.r), iref in 1:NDIMS
        # StartUpDG reference coordinates are in [-1, 1], t8code's in [0, 1]
        rst = 0.5 * (1 + rd.rst[perm[iref]][i])
        for d in 1:3
            ref_coords[d, i] += rst * e_rst[iref][d]
        end
    end

    return ref_coords
end

"""
    t8code_forest_to_vertices_and_nodes(forest, rd::RefElemData)

Extract the vertex coordinates `VXYZ`, the element-to-vertex connectivity `EToV` (in
StartUpDG ordering) and the physical coordinates `xyz` of the nodes of `rd` in each element
from the t8code `forest`. Elements with negative volume are mirrored.
"""
function t8code_forest_to_vertices_and_nodes(forest,
                                             rd::RefElemData{NDIMS}) where {NDIMS}
    element_type = rd.element_type
    num_elements = t8_forest_get_local_num_leaf_elements(forest)
    num_trees = t8_forest_get_num_local_trees(forest)
    num_corners = StartUpDG.num_vertices(element_type)
    num_nodes = length(rd.r)

    ref_coords = t8code_reference_coordinates(rd)
    ref_coords_mirrored = t8code_reference_coordinates(rd; mirrored = true)

    vertices = zeros(Float64, 3, num_corners, num_elements)
    xyz = ntuple(_ -> zeros(Float64, num_nodes, num_elements), NDIMS)
    corner = zeros(Float64, 3)
    nodes_out = zeros(Float64, 3, num_nodes)

    element_index = 0
    for itree in 0:(num_trees - 1)
        num_elements_in_tree = t8_forest_get_tree_num_leaf_elements(forest, itree)
        for ielement in 0:(num_elements_in_tree - 1)
            element_index += 1
            element = t8_forest_get_leaf_element_in_tree(forest, itree, ielement)
            element_vertices = view(vertices, :, :, element_index)
            for icorner in 1:num_corners
                t8_forest_element_coordinate(forest, itree, element, icorner - 1,
                                             corner)
                element_vertices[:, icorner] .= corner
            end

            mirrored = correct_negative_volume!(element_vertices, element_type, NDIMS)

            t8_forest_element_from_ref_coords(forest, itree, element,
                                              mirrored ? ref_coords_mirrored :
                                              ref_coords,
                                              num_nodes, nodes_out)
            for i in 1:num_nodes, d in 1:NDIMS
                xyz[d][i, element_index] = nodes_out[d, i]
            end
        end
    end

    VXYZ, EToV = unique_vertices(vertices, NDIMS,
                                 t8code_to_startupdg_corners(element_type))

    return VXYZ, EToV, xyz
end

# Identify coinciding corners of different elements to construct a global vertex numbering.
# Vertices are matched by binning their coordinates.
function unique_vertices(vertices, ndims, corner_permutation)
    _, num_corners, num_elements = size(vertices)

    min_coordinate, max_coordinate = extrema(view(vertices, 1:ndims, :, :))
    num_bins = 1.0e9
    inverse_bin_size = num_bins / max(max_coordinate - min_coordinate, eps())

    VXYZ = ntuple(_ -> Float64[], ndims)
    EToV = zeros(Int, num_elements, num_corners)
    vertex_indices = Dict{NTuple{ndims, Int}, Int}()

    for element in 1:num_elements, (icorner, t8_corner) in enumerate(corner_permutation)
        key = ntuple(d -> round(Int,
                                (vertices[d, t8_corner, element] - min_coordinate) *
                                inverse_bin_size), ndims)
        index = get!(vertex_indices, key) do
            for d in 1:ndims
                push!(VXYZ[d], vertices[d, t8_corner, element])
            end
            return length(VXYZ[1])
        end
        EToV[element, icorner] = index
    end

    return VXYZ, EToV
end
end # @muladd
