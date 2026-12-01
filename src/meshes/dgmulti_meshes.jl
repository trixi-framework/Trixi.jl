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
mutable struct DGMultiMesh{NDIMS, MeshType, MeshDataT <: MeshData{NDIMS}, BoundaryFaceT}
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

@inline Base.ndims(::DGMultiMesh{NDIMS}) where {NDIMS} = NDIMS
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

get_name(mesh::DGMultiMesh) = mesh |> typeof |> nameof |> string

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
get_approximation_type_string(::SBP{StartUpDG.Hicken}) = "SBP{Hicken}"
get_approximation_type_string(::TensorProductWedge) = "TensorProductWedge"
# Fallback for approximation types which cannot be reconstructed from a string
function get_approximation_type_string(approximation_type)
    return string(typeof(approximation_type))
end

# "Inverse" of `get_approximation_type_string`. `TensorProductWedge` is not supported here
# since it is reconstructed from the polynomial degrees of its factors when loading a mesh.
function get_approximation_type_from_string(input::String)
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
@inline mpi_parallel(mesh::SerialDGMultiMesh) = False()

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
