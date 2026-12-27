# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@inline Base.ndims(::AbstractMesh{NDIMS}) where {NDIMS} = NDIMS
@inline Base.ndims(::Type{<:AbstractMesh{NDIMS}}) where {NDIMS} = NDIMS

# Meshes are serial by default; MPI-parallel mesh types must specialize this to `True()`
@inline mpi_parallel(mesh::AbstractMesh) = False()

get_name(mesh::AbstractMesh) = mesh |> typeof |> nameof |> string

include("tree_mesh.jl")
include("structured_mesh.jl")
include("structured_mesh_view.jl")
include("surface_interpolant.jl")
include("unstructured_mesh.jl")
include("face_interpolant.jl")
include("transfinite_mappings_3d.jl")
include("p4est_mesh.jl")
include("p4est_mesh_view.jl")
include("t8code_mesh.jl")
include("dgmulti_meshes.jl")
include("dgmulti_t8code.jl")
include("mesh_io.jl")
end # @muladd
