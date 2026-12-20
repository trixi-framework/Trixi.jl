# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

"""
    DGMultiMesh{NDIMS, ...}

`DGMultiMesh` describes a mesh type which wraps `StartUpDG.MeshData` and `boundary_faces` in a
dispatchable type. This is intended to store geometric data and connectivities for any type of
mesh (Cartesian, affine, curved, structured/unstructured).
"""
mutable struct DGMultiMesh{NDIMS, MeshType, MeshDataT <: MeshData{NDIMS},
                           BoundaryFaceT} <:
               AbstractMesh{NDIMS}
    const md::MeshDataT

    const boundary_faces::BoundaryFaceT

    current_filename :: String
    unsaved_changes  :: Bool

    function DGMultiMesh{NDIMS, MeshType, MeshDataT, BoundaryFaceT}(md,
                                                                    bd) where {NDIMS,
                                                                               MeshType,
                                                                               MeshDataT,
                                                                               BoundaryFaceT
                                                                               }
        return new{NDIMS, MeshType, MeshDataT, BoundaryFaceT}(md, bd, "", true)
    end
end

@inline ncells(mesh::DGMultiMesh) = Int(mesh.md.num_elements)

# `mesh.md.wJq` contains the volume quadrature weights multiplied by the Jacobian at the
# volume quadrature nodes, so the cell volume is their sum over the nodes of the element.
# Used by `PositivityPreservingLimiterLiuZhang`.
@inline function get_cell_volume(element, mesh::DGMultiMesh, equations, dg, cache)
    (; wJq) = mesh.md
    cell_volume = zero(eltype(wJq))
    for i in axes(wJq, 1)
        cell_volume += wJq[i, element]
    end
    return cell_volume
end

function get_element_type_from_string(input::String)
    str = lowercase(input)
    if startswith(str, "line")
        return Line
    elseif startswith(str, "tri")
        return Tri
    elseif startswith(str, "tet")
        return Tet
    elseif startswith(str, "quad")
        return Quad
    elseif startswith(str, "hex")
        return Hex
    elseif startswith(str, "wedge")
        return Wedge
    elseif startswith(str, "pyr")
        return Pyr
    else
        @error "Unknown element type: $input"
    end
end

# String representation of the approximation type of a `RefElemData`, which is stored in
# mesh and solution files of a `DGMultiMesh`. This allows to reconstruct the `RefElemData`
# with the correct nodes when loading a mesh file, see `get_approximation_type_from_string`.
# This is required for e.g. visualization with Paraviews arbitrary-order Lagrangian elements.
# All `Polynomial` approximation types except for `GaussSBP` share the same nodes and differ
# only in the quadrature, which is why they are all represented by `Polynomial()`.
get_approximation_type_string(::Polynomial) = "Polynomial"
get_approximation_type_string(::Polynomial{<:Gauss}) = "GaussSBP"

function get_approximation_type_string(::SBP{StartUpDG.TensorProductLobatto})
    return "SBP{TensorProductLobatto}"
end

function get_approximation_type_string(::SBP{StartUpDG.Kubatko{StartUpDG.LobattoFaceNodes}})
    return "SBP{Kubatko{LobattoFaceNodes}}"
end

function get_approximation_type_string(::SBP{StartUpDG.Kubatko{StartUpDG.LegendreFaceNodes}})
    return "SBP{Kubatko{LegendreFaceNodes}}"
end

function get_approximation_type_string(::SBP{StartUpDG.Hicken})
    return "SBP{Hicken}"
end

# For `SummationByPartsDiagE`, the solution nodes are the nodes of a volume quadrature rule.
# The `quadrature_degree` can be chosen independently of the polynomial degree `polydeg` of the solver,
# as long as it is at least `2 * polydeg - 1`, which is the default and required for the SBP property.
# A higher quadrature degree in general requires more nodes, e.g., for `Tet()` and `polydeg = 3`
# there are 44 nodes for degree 5 (default), but 51 nodes for degree 6.
# Thus, `polydeg` and the face node type do not suffice to reconstruct optional higher degree quadrature nodes,
# and we need to store the quadrature degree, too.
# If the user does not specify the quadrature degree, it is `nothing` at first, but StartUpDG.jl
# replaces this by the default value when constructing the `RefElemData`.
# Hence, the quadrature degree is always known for the approximation type of a `RefElemData`,
# i.e., when saving a solution.
function get_approximation_type_string(approximation_type::SBP{<:StartUpDG.SummationByPartsDiagE{FaceNodeType}}) where {FaceNodeType}
    (; quadrature_degree) = approximation_type.data
    str = "SBP{SummationByPartsDiagE{$(nameof(FaceNodeType))}}"
    return quadrature_degree === nothing ? str :
           str * "(quadrature_degree=$quadrature_degree)"
end
get_approximation_type_string(::TensorProductWedge) = "TensorProductWedge"
# Fallback for approximation types which cannot be reconstructed from a string
function get_approximation_type_string(approximation_type)
    return string(typeof(approximation_type))
end

# "Inverse" of `get_approximation_type_string`.
#
# Note that constructing a `RefElemData` from the returned approximation type for
# `SummationByPartsDiagE` nodes (the default of `SBP()` on `Tet()`) requires loading SummationByParts.jl.
# This is not the case for the other SBP nodes (`TensorProductLobatto`, `Kubatko`, `Hicken`).
function get_approximation_type_from_string(input::String)
    # `SummationByPartsDiagE` nodes are stored as, e.g.,
    #   "SBP{SummationByPartsDiagE{LobattoFaceNodes}}(quadrature_degree=5)".
    # Trixi.jl v0.18.14 and earlier had no specialized string for these nodes and stored the
    # printed Julia type instead, e.g.,
    #   "SBP{StartUpDG.SummationByPartsDiagE{StartUpDG.LobattoFaceNodes}}".
    # To still be able to load such files (backward compatible), the regex below treats two parts as optional:
    #   - The prefix `StartUpDG.`, which Julia prints for names not available in `Main`.
    #   - The quadrature degree, which is a field value and thus not part of the printed type.
    #     If it is missing, we pass `nothing`, for which StartUpDG.jl uses its default `2 * polydeg - 1`.
    match_diagE = match(r"^SBP\{(?:StartUpDG\.)?SummationByPartsDiagE\{(?:StartUpDG\.)?(Lobatto|Legendre)FaceNodes\}\}(?:\(quadrature_degree=(\d+)\))?$",
                        input)
    if match_diagE !== nothing
        face_node_type = match_diagE[1] == "Lobatto" ? StartUpDG.LobattoFaceNodes :
                         StartUpDG.LegendreFaceNodes
        quadrature_degree = match_diagE[2] === nothing ? nothing :
                            parse(Int, match_diagE[2])
        return SBP(StartUpDG.SummationByPartsDiagE{face_node_type}(; quadrature_degree))
    end

    # `TensorProductWedge` is not supported here since it is reconstructed from
    # the polynomial degrees of its factors when loading a mesh.
    if input == "Polynomial"
        return Polynomial()
    elseif input == "GaussSBP"
        return Polynomial(Gauss())
    elseif input == "SBP{TensorProductLobatto}"
        return SBP{StartUpDG.TensorProductLobatto}()
    elseif input == "SBP{Kubatko{LobattoFaceNodes}}"
        return SBP{StartUpDG.Kubatko{StartUpDG.LobattoFaceNodes}}()
    elseif input == "SBP{Kubatko{LegendreFaceNodes}}"
        return SBP{StartUpDG.Kubatko{StartUpDG.LegendreFaceNodes}}()
    elseif input == "SBP{Hicken}"
        return SBP{StartUpDG.Hicken}()
    else
        throw(ArgumentError("unsupported approximation type: $input"))
    end
end

const SerialDGMultiMesh{NDIMS} = DGMultiMesh{NDIMS}

# enable use of @set and setproperties(...) for DGMultiMesh
function ConstructionBase.constructorof(::Type{DGMultiMesh{T1, T2, T3, T4}}) where {
                                                                                    T1,
                                                                                    T2,
                                                                                    T3,
                                                                                    T4
                                                                                    }
    return DGMultiMesh{T1, T2, T3, T4}
end

function Base.show(io::IO, mesh::DGMultiMesh{NDIMS, MeshType}) where {NDIMS, MeshType}
    @nospecialize mesh # reduce precompilation time
    print(io, "$MeshType DGMultiMesh with NDIMS = $NDIMS.")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain",
                   mesh::DGMultiMesh{NDIMS, MeshType}) where {NDIMS, MeshType}
    @nospecialize mesh # reduce precompilation time
    if get(io, :compact, false)
        show(io, mesh)
    else
        summary_header(io, "DGMultiMesh{$NDIMS, $MeshType}, ")
        summary_line(io, "number of elements", mesh.md.num_elements)
        summary_line(io, "number of boundaries", length(mesh.boundary_faces))
        for (boundary_name, faces) in pairs(mesh.boundary_faces)
            summary_line(increment_indent(io), "nfaces on $boundary_name",
                         length(faces))
        end
        summary_footer(io)
    end
end

# This constructor is called by load_mesh_serial. Note that constructing the mesh this way
# doesn't specify whether the mesh is affine. We assume the more general case (non-affine).
function DGMultiMesh(md::MeshData{NDIMS}, boundary_names = []) where {NDIMS}
    return DGMultiMesh{NDIMS, NonAffine, typeof(md), typeof(boundary_names)}(md,
                                                                             boundary_names)
end
end # @muladd
