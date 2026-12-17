# Note: we define type aliases outside of the @muladd block to avoid Revise breaking when code
# inside the @muladd block is edited. See https://github.com/trixi-framework/Trixi.jl/issues/801
# for more details.

# `DGMulti` refers to both multiple DG types (polynomial/SBP, simplices/quads/hexes) as well as
# the use of multi-dimensional operators in the solver.
const DGMulti{NDIMS, ElemType, ApproxType, SurfaceIntegral, VolumeIntegral} = DG{<:RefElemData{NDIMS,
                                                                                               ElemType,
                                                                                               ApproxType},
                                                                                 Mortar,
                                                                                 SurfaceIntegral,
                                                                                 VolumeIntegral} where {
                                                                                                        Mortar
                                                                                                        }

# Type aliases. The first parameter is `ApproxType` since it is more commonly used for dispatch.
const DGMultiWeakForm{ApproxType, ElemType} = DGMulti{NDIMS, ElemType, ApproxType,
                                                      <:SurfaceIntegralWeakForm,
                                                      <:VolumeIntegralWeakForm} where {NDIMS
                                                                                       }

const DGMultiFluxDiff{ApproxType, ElemType} = DGMulti{NDIMS, ElemType, ApproxType,
                                                      <:SurfaceIntegralWeakForm,
                                                      <:Union{VolumeIntegralFluxDifferencing,
                                                              VolumeIntegralShockCapturingHGType,
                                                              VolumeIntegralAdaptiveEC_WF_DG,
                                                              VolumeIntegralPureLGLFiniteVolume}} where {
                                                                                                         NDIMS
                                                                                                         }

const DGMultiFluxDiffSBP{ApproxType, ElemType} = DGMulti{NDIMS, ElemType, ApproxType,
                                                         <:SurfaceIntegralWeakForm,
                                                         <:Union{VolumeIntegralFluxDifferencing,
                                                                 VolumeIntegralShockCapturingHGType,
                                                                 VolumeIntegralPureLGLFiniteVolume}} where {
                                                                                                            NDIMS,
                                                                                                            ApproxType <:
                                                                                                            Union{SBP,
                                                                                                                  AbstractDerivativeOperator}
                                                                                                            }

const DGMultiSBP{ApproxType, ElemType} = DGMulti{NDIMS, ElemType, ApproxType,
                                                 SurfaceIntegral,
                                                 VolumeIntegral} where {NDIMS, ElemType,
                                                                        ApproxType <:
                                                                        Union{SBP,
                                                                              AbstractDerivativeOperator},
                                                                        SurfaceIntegral,
                                                                        VolumeIntegral}

# `DGMulti` solvers based on 1D SBP derivative operators from
# SummationByPartsOperators.jl, which are used in a tensor product fashion
const DGMultiFDSBP{ApproxType, ElemType} = DGMulti{NDIMS, ElemType, ApproxType,
                                                   SurfaceIntegral,
                                                   VolumeIntegral} where {NDIMS, ElemType,
                                                                          ApproxType <:
                                                                          AbstractDerivativeOperator,
                                                                          SurfaceIntegral,
                                                                          VolumeIntegral}

# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# these are necessary for pretty printing
polydeg(dg::DGMulti) = dg.basis.N
function Base.summary(io::IO, dg::DG) where {DG <: DGMulti}
    print(io, "DGMulti(polydeg=$(polydeg(dg)))")
    return nothing
end

# For SBP operators from SummationByPartsOperators.jl, `polydeg(dg)` is the accuracy
# order of the derivative operator and not the degree of a polynomial ansatz, so
# printing it as `polydeg` is misleading. Instead, we print a summary of the derivative
# operator itself, as done for the `FDSBP` solver on tree-type meshes.
function Base.summary(io::IO, dg::DG) where {DG <: DGMultiFDSBP}
    print(io, "DGMulti(", summary(dg.basis.approximation_type), ")")
    return nothing
end

# real(rd) is the eltype of the nodes `rd.r`.
Base.real(rd::RefElemData) = eltype(rd.r)

"""
    DGMulti(; polydeg::Integer,
              element_type::AbstractElemShape,
              approximation_type=Polynomial(),
              surface_flux=flux_central,
              surface_integral=SurfaceIntegralWeakForm(surface_flux),
              volume_integral=VolumeIntegralWeakForm(),
              RefElemData_kwargs...)

Create a discontinuous Galerkin method which uses
- Approximations of polynomial degree `polydeg`.
- Element type `element_type` (`Tri()`, `Quad()`, `Tet()`, `Hex()`, and `Wedge()` are
  currently supported)

Optional:
- `approximation_type` (default is `Polynomial()`; `SBP()` also supported for `Tri()`,
  `Quad()`, and `Hex()` element types).
- `RefElemData_kwargs` are additional keyword arguments for `RefElemData`, such as
  `quad_rule_vol`.

For more info, see the [StartUpDG.jl docs](https://jlchan.github.io/StartUpDG.jl/dev/).

!!! note "Wedge elements"
    For `Wedge` elements (i.e. triangular prisms), the polynomial degree may optionally be
    specified as a tuple of the form `polydeg = (polydeg_tri, polydeg_line)`.
"""
function DGMulti(; polydeg = nothing,
                 element_type::AbstractElemShape,
                 approximation_type = Polynomial(),
                 surface_flux = flux_central,
                 surface_integral = SurfaceIntegralWeakForm(surface_flux),
                 volume_integral = VolumeIntegralWeakForm(),
                 kwargs...)

    # call dispatchable constructor
    return DGMulti(element_type, approximation_type, volume_integral, surface_integral;
                   polydeg = polydeg, kwargs...)
end

# `Wedge` element types can optionally take `polydeg = (polydeg_tri, polydeg_line)`, which
# constructs a `TensorProductWedge` approximation. Since Julia does not dispatch on keyword
# arguments, we wrap a method which makes `polydeg` a positional argument.
function DGMulti(element_type::Wedge,
                 approximation_type,
                 volume_integral,
                 surface_integral;
                 polydeg,
                 kwargs...)
    return DGMulti(element_type, approximation_type, volume_integral, surface_integral,
                   polydeg; kwargs...)
end

# Constructor with `polydeg::Tuple` as a positional argument to allow dispatch
function DGMulti(element_type::Wedge,
                 approximation_type,
                 volume_integral,
                 surface_integral,
                 polydeg::Tuple,
                 kwargs...)
    factor_a = RefElemData(Tri(), approximation_type, polydeg[1]; kwargs...)
    factor_b = RefElemData(Line(), approximation_type, polydeg[2]; kwargs...)

    tensor = TensorProductWedge(factor_a, factor_b)
    rd = RefElemData(element_type, tensor; kwargs...)
    # `nothing` is passed as `mortar`
    return DG(rd, nothing, surface_integral, volume_integral)
end

# Constructor with `polydeg::Integer` as a positional argument to allow dispatch
function DGMulti(element_type::Wedge,
                 approximation_type,
                 volume_integral,
                 surface_integral,
                 polydeg::Integer,
                 kwargs...)
    rd = RefElemData(element_type, approximation_type, polydeg; kwargs...)
    # `nothing` is passed as `mortar`
    return DG(rd, nothing, surface_integral, volume_integral)
end

# dispatchable constructor for DGMulti to allow for specialization
function DGMulti(element_type::AbstractElemShape,
                 approximation_type,
                 volume_integral,
                 surface_integral;
                 polydeg::Integer,
                 kwargs...)
    rd = RefElemData(element_type, approximation_type, polydeg; kwargs...)
    # `nothing` is passed as `mortar`
    return DG(rd, nothing, surface_integral, volume_integral)
end

function DGMulti(basis::RefElemData; volume_integral, surface_integral)
    # `nothing` is passed as `mortar`
    return DG(basis, nothing, surface_integral, volume_integral)
end

"""
    DGMultiBasis(element_type, polydeg; approximation_type = Polynomial(), kwargs...)

Constructs a basis for DGMulti solvers. Returns a "StartUpDG.RefElemData" object.
  The `kwargs` arguments are additional keyword arguments for `RefElemData`, such as `quad_rule_vol`.
  These are the same as the `RefElemData_kwargs` used in [`DGMulti`](@ref).
  For more info, see the [StartUpDG.jl docs](https://jlchan.github.io/StartUpDG.jl/dev/).

"""
const DGMultiBasis{NDIMS, element_type, approximation_type} = StartUpDG.RefElemData{NDIMS,
                                                                                    element_type,
                                                                                    approximation_type}

function DGMultiBasis(element_type, polydeg; approximation_type = Polynomial(),
                      kwargs...)
    return RefElemData(element_type, approximation_type, polydeg; kwargs...)
end

########################################
#            DGMultiMesh
########################################

# now that `DGMulti` is defined, we can define constructors for `DGMultiMesh` which use `dg::DGMulti`

function DGMultiMesh(dg::DGMulti, geometric_term_type, md::MeshData{NDIMS},
                     boundary_faces) where {NDIMS}
    return DGMultiMesh{NDIMS, typeof(geometric_term_type), typeof(md),
                       typeof(boundary_faces)}(md, boundary_faces)
end

# Mesh types used internally for trait dispatch
struct Cartesian end
struct VertexMapped end # where element geometry is determined by vertices.
struct Curved end

# type parameters for dispatch using `DGMultiMesh`
abstract type GeometricTermsType end
struct Affine <: GeometricTermsType end # mesh produces constant geometric terms
struct NonAffine <: GeometricTermsType end # mesh produces non-constant geometric terms

# choose MeshType based on the constructor and element type
function GeometricTermsType(mesh_type, dg::DGMulti)
    return GeometricTermsType(mesh_type, dg.basis.element_type)
end
GeometricTermsType(mesh_type::Cartesian, element_type::AbstractElemShape) = Affine()
GeometricTermsType(mesh_type::TriangulateIO, element_type::Tri) = Affine()
GeometricTermsType(mesh_type::VertexMapped, element_type::Union{Tri, Tet}) = Affine()
function GeometricTermsType(mesh_type::VertexMapped, element_type::Union{Quad, Hex})
    return NonAffine()
end
GeometricTermsType(mesh_type::Curved, element_type::AbstractElemShape) = NonAffine()

# other potential constructor types to add later: Bilinear, Isoparametric{polydeg_geo}, Rational/Exact?
# other potential mesh types to add later: Polynomial{polydeg_geo}?

"""
    DGMultiMesh(dg::DGMulti{NDIMS}, vertex_coordinates, EToV;
                is_on_boundary=nothing,
                periodicity=ntuple(_->false, NDIMS)) where {NDIMS}

- `dg::DGMulti` contains information associated with to the reference element (e.g., quadrature,
  basis evaluation, differentiation, etc).
- `vertex_coordinates` is a tuple of vectors containing x,y,... components of the vertex coordinates
- `EToV` is a 2D array containing element-to-vertex connectivities for each element
- `is_on_boundary` specifies boundary using a `NamedTuple`
- `periodicity` is a tuple of booleans specifying if the domain is periodic `true`/`false` in the
  (x,y,z) direction.
"""
function DGMultiMesh(dg::DGMulti{NDIMS}, vertex_coordinates, EToV::AbstractArray;
                     is_on_boundary = nothing,
                     periodicity = ntuple(_ -> false, NDIMS), kwargs...) where {NDIMS}
    md = MeshData(vertex_coordinates, EToV, dg.basis)
    if NDIMS == 1
        md = StartUpDG.make_periodic(md, periodicity...)
    else
        md = StartUpDG.make_periodic(md, periodicity)
    end
    boundary_faces = StartUpDG.tag_boundary_faces(md, is_on_boundary)
    return DGMultiMesh(dg, GeometricTermsType(VertexMapped(), dg), md, boundary_faces)
end

"""
    DGMultiMesh(dg::DGMulti{NDIMS}, cmesh::Ptr{t8_cmesh};
                initial_refinement_level = 0,
                is_on_boundary = nothing,
                periodicity = ntuple(_ -> false, NDIMS))

Constructs a [`DGMultiMesh`](@ref) from a t8code coarse mesh `cmesh`, e.g., created by one
of t8code's `t8_cmesh_new_*` functions or read from a Gmsh file via
`t8_cmesh_from_msh_file`. The `cmesh` is uniformly refined `initial_refinement_level`
times. The nodes of `dg.basis` are mapped to physical space using the geometry registered
in the `cmesh`, so curved geometries are represented by the high-order nodes. If the
geometry is linear, vertex-mapped elements are used instead.

- `is_on_boundary` specifies boundary using a `NamedTuple`
- `periodicity` is a tuple of booleans specifying if the domain is periodic `true`/`false` in the
  (x,y,z) direction.

Only conforming meshes consisting of a single element class are supported. Elements with
negative volume (e.g., clockwise triangles) are mirrored automatically.

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
function DGMultiMesh(dg::DGMulti{NDIMS}, cmesh::Ptr{t8_cmesh};
                     initial_refinement_level = 0,
                     is_on_boundary = nothing,
                     periodicity = ntuple(_ -> false, NDIMS)) where {NDIMS}
    if mpi_isparallel()
        throw(ArgumentError("`DGMultiMesh` does not support MPI parallel runs."))
    end

    # If the geometry registered in the `cmesh` is linear, use vertex-mapped (e.g., affine)
    # elements. Otherwise use the node coordinates computed by t8code to account for curved
    # geometries.
    is_linear = all(t8_geometry_get_type(cmesh, itree) in (T8_GEOMETRY_TYPE_LINEAR,
                                                           T8_GEOMETRY_TYPE_LINEAR_AXIS_ALIGNED)
                    for itree in 0:(t8_cmesh_get_num_trees(cmesh) - 1))

    do_face_ghost = 0
    # The forest takes ownership of the cmesh
    forest = t8_forest_new_uniform(cmesh, t8_scheme_new_default(),
                                   initial_refinement_level, do_face_ghost, mpi_comm())

    # The forest is only needed to extract the vertices and nodes. Destroy it afterwards.
    VXYZ, EToV, xyz = t8code_forest_to_vertices_and_nodes(forest, dg.basis)
    t8_forest_unref(Ref(forest))

    md = StartUpDG.make_periodic(MeshData(VXYZ, EToV, dg.basis), periodicity)

    # VertexMapped does not work for wedges yet
    if is_linear && !(dg.basis.element_type isa Wedge)
        mesh_type = VertexMapped()
    else
        mesh_type = Curved()
        md = MeshData(dg.basis, md, xyz...)
    end

    boundary_faces = StartUpDG.tag_boundary_faces(md, is_on_boundary)
    return DGMultiMesh(dg, GeometricTermsType(mesh_type, dg), md, boundary_faces)
end

"""
    DGMultiMesh(dg::DGMulti{2, Tri}, triangulateIO, boundary_dict::Dict{Symbol, Int})

- `dg::DGMulti` contains information associated with to the reference element (e.g., quadrature,
  basis evaluation, differentiation, etc).
- `triangulateIO` is a `TriangulateIO` mesh representation
- `boundary_dict` is a `Dict{Symbol, Int}` which associates each integer `TriangulateIO` boundary
  tag with a `Symbol`.
"""
function DGMultiMesh(dg::DGMulti{2, Tri}, triangulateIO,
                     boundary_dict::Dict{Symbol, Int};
                     periodicity = (false, false))
    vertex_coordinates, EToV = StartUpDG.triangulateIO_to_VXYEToV(triangulateIO)
    md = MeshData(vertex_coordinates, EToV, dg.basis)
    md = StartUpDG.make_periodic(md, periodicity)
    boundary_faces = StartUpDG.tag_boundary_faces(triangulateIO, dg.basis, md,
                                                  boundary_dict)
    return DGMultiMesh(dg, GeometricTermsType(TriangulateIO(), dg), md, boundary_faces)
end

"""
    DGMultiMesh(dg::DGMulti, cells_per_dimension;
                coordinates_min=(-1.0, -1.0), coordinates_max=(1.0, 1.0),
                is_on_boundary=nothing,
                periodicity=ntuple(_ -> false, NDIMS))

Constructs a Cartesian [`DGMultiMesh`](@ref) with element type `dg.basis.element_type`. The domain is
the tensor product of the intervals `[coordinates_min[i], coordinates_max[i]]`.
- `is_on_boundary` specifies boundary using a `NamedTuple`
- `periodicity` is a tuple of `Bool`s specifying periodicity = `true`/`false` in the (x,y,z) direction.
"""
function DGMultiMesh(dg::DGMulti{NDIMS}, cells_per_dimension;
                     coordinates_min = ntuple(_ -> -one(real(dg)), NDIMS),
                     coordinates_max = ntuple(_ -> one(real(dg)), NDIMS),
                     is_on_boundary = nothing,
                     periodicity = ntuple(_ -> false, NDIMS), kwargs...) where {NDIMS}
    vertex_coordinates, EToV = StartUpDG.uniform_mesh(dg.basis.element_type,
                                                      cells_per_dimension...)
    domain_lengths = coordinates_max .- coordinates_min
    for i in 1:NDIMS
        @. vertex_coordinates[i] = 0.5 * (vertex_coordinates[i] + 1) *
                                   domain_lengths[i] + coordinates_min[i]
    end

    md = MeshData(vertex_coordinates, EToV, dg.basis)
    if NDIMS == 1 && first(periodicity) == true
        md = StartUpDG.make_periodic(md)
    end
    if NDIMS > 1
        md = StartUpDG.make_periodic(md, periodicity)
    end
    boundary_faces = StartUpDG.tag_boundary_faces(md, is_on_boundary)
    return DGMultiMesh(dg, GeometricTermsType(Cartesian(), dg), md, boundary_faces)
end

"""
    DGMultiMesh(dg::DGMulti{NDIMS}; coordinates_min, coordinates_max,
                refinement_level,
                is_on_boundary=nothing,
                periodicity=ntuple(_->false, NDIMS))

Create a rectangular `DGMultiMesh` using keyword arguments only, for easy mesh-type swapping
with [`TreeMesh`](@ref), [`StructuredMesh`](@ref), [`P4estMesh`](@ref), and
[`T8codeMesh`](@ref).

The number of cells per dimension is `2^refinement_level`.

- `dg::DGMulti` contains information associated with the reference element (e.g., quadrature,
  basis evaluation, differentiation, etc).
- `coordinates_min` is a vector or tuple of the coordinates of the corner in the negative direction of each dimension.
  Must have the same length as `coordinates_max`.
- `coordinates_max` is a vector or tuple of the coordinates of the corner in the positive direction of each dimension.
  Must have the same length as `coordinates_min`.
- `refinement_level` sets the number of cells per dimension to `2^refinement_level`.
- `is_on_boundary` specifies boundary using a `NamedTuple`. Default: `nothing`.
- `periodicity` is a tuple of booleans specifying if the domain is periodic `true`/`false` in the
  (x,y,z) direction. Default: non-periodic in all dimensions.
"""
function DGMultiMesh(dg::DGMulti{NDIMS};
                     coordinates_min,
                     coordinates_max,
                     refinement_level,
                     is_on_boundary = nothing,
                     periodicity = ntuple(_ -> false, NDIMS)) where {NDIMS}
    if length(coordinates_min) != length(coordinates_max)
        throw(ArgumentError("coordinates_min and coordinates_max must have the same length"))
    end
    cells_per_dimension = ntuple(_ -> 2^refinement_level, NDIMS)
    return DGMultiMesh(dg, cells_per_dimension;
                       coordinates_min = coordinates_min,
                       coordinates_max = coordinates_max,
                       is_on_boundary = is_on_boundary, periodicity = periodicity)
end

"""
    DGMultiMesh(dg::DGMulti{NDIMS}, cells_per_dimension, mapping;
                is_on_boundary=nothing,
                periodicity=ntuple(_ -> false, NDIMS), kwargs...) where {NDIMS}

Constructs a `Curved()` [`DGMultiMesh`](@ref) with element type `dg.basis.element_type`.
- `mapping` is a function which maps from a reference [-1, 1]^NDIMS domain to a mapped domain,
   e.g., `xy = mapping(x, y)` in 2D.
- `is_on_boundary` specifies boundary using a `NamedTuple`
- `periodicity` is a tuple of `Bool`s specifying periodicity = `true`/`false` in the (x,y,z) direction.
"""
function DGMultiMesh(dg::DGMulti{NDIMS}, cells_per_dimension, mapping::Func;
                     is_on_boundary = nothing,
                     periodicity = ntuple(_ -> false, NDIMS),
                     kwargs...) where {NDIMS, Func}
    vertex_coordinates, EToV = StartUpDG.uniform_mesh(dg.basis.element_type,
                                                      cells_per_dimension...)
    md = MeshData(vertex_coordinates, EToV, dg.basis)
    md = NDIMS == 1 ? StartUpDG.make_periodic(md, periodicity...) :
         StartUpDG.make_periodic(md, periodicity)

    @unpack xyz = md
    for i in eachindex(xyz[1])
        new_xyz = mapping(getindex.(xyz, i)...)
        setindex!.(xyz, new_xyz, i)
    end
    md_curved = MeshData(dg.basis, md, xyz...)

    boundary_faces = StartUpDG.tag_boundary_faces(md_curved, is_on_boundary)
    return DGMultiMesh(dg, GeometricTermsType(Curved(), dg), md_curved, boundary_faces)
end

"""
    DGMultiMesh(dg::DGMulti, filename::String)

- `dg::DGMulti` contains information associated with the reference element (e.g., quadrature,
  basis evaluation, differentiation, etc).
- `filename` is a path specifying a `.mesh` file generated by
  [HOHQMesh](https://github.com/trixi-framework/HOHQMesh).
"""
function DGMultiMesh(dg::DGMulti{NDIMS}, filename::String;
                     periodicity = ntuple(_ -> false, NDIMS)) where {NDIMS}
    hohqmesh_data = StartUpDG.read_HOHQMesh(filename)
    md = MeshData(hohqmesh_data, dg.basis)
    md = StartUpDG.make_periodic(md, periodicity)
    boundary_faces = Dict(Pair.(keys(md.mesh_type.boundary_faces),
                                values(md.mesh_type.boundary_faces)))
    return DGMultiMesh(dg, GeometricTermsType(Curved(), dg), md, boundary_faces)
end

# `SimpleKronecker` lazily stores a Kronecker product `kron(ntuple(A, NDIMS)...)`.
# This object also allocates some temporary storage to enable the fast computation
# of matrix-vector products.
struct SimpleKronecker{NDIMS, TA, Ttmp}
    A::TA
    tmp_storage::Ttmp # temporary array used for Kronecker multiplication
end

# constructor for SimpleKronecker which requires specifying only `NDIMS` and
# the 1D matrix `A`.
function SimpleKronecker(NDIMS, A, eltype_A = eltype(A))
    @assert size(A, 1) == size(A, 2) # check if square
    tmp_storage = [zeros(eltype_A, ntuple(_ -> size(A, 2), NDIMS)...)
                   for _ in 1:Threads.maxthreadid()]
    return SimpleKronecker{NDIMS, typeof(A), typeof(tmp_storage)}(A, tmp_storage)
end

# fall back to mul! for a 1D Kronecker product
LinearAlgebra.mul!(b, A_kronecker::SimpleKronecker{1}, x) = mul!(b, A_kronecker.A, x)

# Computes `b = kron(A, A) * x` in an optimized fashion
function LinearAlgebra.mul!(b_in, A_kronecker::SimpleKronecker{2}, x_in)
    @unpack A = A_kronecker
    tmp_storage = A_kronecker.tmp_storage[Threads.threadid()]
    n = size(A, 2)

    # copy `x_in` to `tmp_storage` to avoid mutating the input
    @assert length(tmp_storage) == length(x_in)
    @turbo thread=true for i in eachindex(tmp_storage)
        tmp_storage[i] = x_in[i]
    end
    x = reshape(tmp_storage, n, n)
    # As of Julia 1.9, Base.ReshapedArray does not produce allocations when setting values.
    # Thus, Base.ReshapedArray should be used if you are setting values in the array.
    # `reshape` is fine if you are only accessing values.
    b = Base.ReshapedArray(b_in, (n, n), ())

    @turbo thread=true for j in 1:n, i in 1:n
        tmp = zero(eltype(x))
        for ii in 1:n
            tmp = tmp + A[i, ii] * x[ii, j]
        end
        b[i, j] = tmp
    end

    @turbo thread=true for j in 1:n, i in 1:n
        tmp = zero(eltype(x))
        for jj in 1:n
            tmp = tmp + A[j, jj] * b[i, jj]
        end
        x[i, j] = tmp
    end

    @turbo thread=true for i in eachindex(b_in)
        b_in[i] = x[i]
    end

    return nothing
end

# Computes `b = kron(A, A, A) * x` in an optimized fashion
function LinearAlgebra.mul!(b_in, A_kronecker::SimpleKronecker{3}, x_in)
    @unpack A = A_kronecker
    tmp_storage = A_kronecker.tmp_storage[Threads.threadid()]
    n = size(A, 2)

    # copy `x_in` to `tmp_storage` to avoid mutating the input
    @turbo thread=true for i in eachindex(tmp_storage)
        tmp_storage[i] = x_in[i]
    end
    x = reshape(tmp_storage, n, n, n)
    # As of Julia 1.9, Base.ReshapedArray does not produce allocations when setting values.
    # Thus, Base.ReshapedArray should be used if you are setting values in the array.
    # `reshape` is fine if you are only accessing values.
    b = Base.ReshapedArray(b_in, (n, n, n), ())

    @turbo thread=true for k in 1:n, j in 1:n, i in 1:n
        tmp = zero(eltype(x))
        for ii in 1:n
            tmp = tmp + A[i, ii] * x[ii, j, k]
        end
        b[i, j, k] = tmp
    end

    @turbo thread=true for k in 1:n, j in 1:n, i in 1:n
        tmp = zero(eltype(x))
        for jj in 1:n
            tmp = tmp + A[j, jj] * b[i, jj, k]
        end
        x[i, j, k] = tmp
    end

    @turbo thread=true for k in 1:n, j in 1:n, i in 1:n
        tmp = zero(eltype(x))
        for kk in 1:n
            tmp = tmp + A[k, kk] * x[i, j, kk]
        end
        b[i, j, k] = tmp
    end

    return nothing
end
end # @muladd
