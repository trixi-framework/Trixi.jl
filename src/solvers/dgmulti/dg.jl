# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# The operators below are applied in two different settings.
# - `out` and `x` are matrices storing all elements, one element per column.
#   These calls use multithreading.
# - `out` and `x` are vectors storing a single element. These calls are made from within
#   `@threaded` loops over all elements. Thus, they need to be serial. Otherwise, each call
#   requests threads although all of them are already in use, which scales poorly.
@inline function mul_elements!(out, A, x, scalars::Vararg{Any, N}) where {N}
    return matmul!(out, A, x, scalars...)
end
@inline function mul_elements!(out::AbstractVector, A, x::AbstractVector,
                               scalars::Vararg{Any, N}) where {N}
    return matmul_serial!(out, A, x, scalars...)
end

# `mul!` is always serial for sparse matrices. These functors allow to dispatch on sparse
# matrices in `apply_to_each_field`, which uses multithreading if `out` and `x` store all
# elements. In contrast to closures applied to each field separately, this requires only
# a single threaded loop updating all variables at once, which is faster.
struct MulBySparseMatrix{MatrixType}
    A::MatrixType
end
struct MulByAccumSparseMatrix{MatrixType, ScalarType}
    A::MatrixType
    scalar::ScalarType
end
@inline (f::MulBySparseMatrix)(out, x) = mul!(out, f.A, x)
@inline (f::MulByAccumSparseMatrix)(out, x) = mul!(out, f.A, x, f.scalar, One())

# out <- A*x
mul_by!(A) = @inline (out, x) -> mul_elements!(out, A, x)
mul_by!(A::T) where {T <: SimpleKronecker} = @inline (out, x) -> mul!(out, A, x)
mul_by!(A::AbstractSparseMatrix) = MulBySparseMatrix(A)
function mul_by!(A::LinearAlgebra.AdjOrTrans{T, S}) where {T, S <: AbstractSparseMatrix}
    return MulBySparseMatrix(A)
end

#  out <- out + scalar * A * x
mul_by_accum!(A, scalar) = @inline (out, x) -> mul_elements!(out, A, x, scalar, One())
mul_by_accum!(A::AbstractSparseMatrix, scalar) = MulByAccumSparseMatrix(A, scalar)

# out <- out + A * x
mul_by_accum!(A) = mul_by_accum!(A, One())

# specialize for SBP operators since `matmul!` doesn't work for `UniformScaling` types.
struct MulByUniformScaling end
struct MulByAccumUniformScaling end
mul_by!(A::UniformScaling) = MulByUniformScaling()
mul_by_accum!(A::UniformScaling) = MulByAccumUniformScaling()

# StructArray fallback
@inline function apply_to_each_field(f::F, args::Vararg{Any, N}) where {F, N}
    return StructArrays.foreachfield(f, args...)
end

# Specialize for sparse matrices applied to all elements. Works for either
# StructArray{SVector} or Matrix{SVector} solution storage formats.
@inline function apply_to_each_field(f::MulBySparseMatrix, out::AbstractMatrix,
                                     x::AbstractMatrix)
    (; A) = f
    @threaded for element in axes(out, 2)
        for i in axes(out, 1)
            out[i, element] = zero(eltype(out))
        end
        mul_accum_sparse!(out, A, x, One(), element)
    end
    return out
end
@inline function apply_to_each_field(f::MulByAccumSparseMatrix, out::AbstractMatrix,
                                     x::AbstractMatrix)
    (; A, scalar) = f
    @threaded for element in axes(out, 2)
        mul_accum_sparse!(out, A, x, scalar, element)
    end
    return out
end

# out[:, element] <- out[:, element] + scalar * A * x[:, element]
# We do not use `mul!` since it allocates when it is called with views of a single element.
@inline function mul_accum_sparse!(out, A::AbstractSparseMatrix, x, scalar, element)
    rows, vals = rowvals(A), nonzeros(A)
    for j in axes(A, 2)
        scalar_x_j = scalar * x[j, element]
        @inbounds for id in nzrange(A, j)
            i = rows[id]
            out[i, element] = out[i, element] + vals[id] * scalar_x_j
        end
    end
    return nothing
end
@inline function mul_accum_sparse!(out, A::LinearAlgebra.AdjOrTrans, x, scalar, element)
    # The columns of the (real) sparse matrix `A_base` are the rows of `A`
    A_base = parent(A)
    cols, vals = rowvals(A_base), nonzeros(A_base)
    for i in axes(A, 1)
        out_i = zero(eltype(out))
        @inbounds for id in nzrange(A_base, i)
            out_i = out_i + vals[id] * x[cols[id], element]
        end
        out[i, element] = out[i, element] + scalar * out_i
    end
    return nothing
end

# specialize for UniformScaling types: works for either StructArray{SVector} or Matrix{SVector}
# solution storage formats. As above, the versions for a single element need to be serial.
@inline apply_to_each_field(f::MulByUniformScaling, out, x, args...) = copy!(out, x)
@inline function apply_to_each_field(f::MulByUniformScaling, out::AbstractMatrix,
                                     x::AbstractMatrix, args...)
    @threaded for element in axes(out, 2)
        for i in axes(out, 1)
            out[i, element] = x[i, element]
        end
    end
    return out
end
@inline function apply_to_each_field(f::MulByAccumUniformScaling, out, x, args...)
    for i in eachindex(x)
        out[i] = out[i] + x[i]
    end
    return out
end
@inline function apply_to_each_field(f::MulByAccumUniformScaling, out::AbstractMatrix,
                                     x::AbstractMatrix, args...)
    @threaded for element in axes(out, 2)
        for i in axes(out, 1)
            out[i, element] = out[i, element] + x[i, element]
        end
    end
    return out
end

@inline nelements(dg::DGMulti, cache) = size(cache.solution_container.u_values)[end]

# Returns the components needed to iterate efficiently over the entries of either a
# `SparseMatrixCSC` or `Adjoint{SparseMatrixCSC}`, for example when performing flux
# differencing calculations.
#
# For `Adjoint{SparseMatrixCSC}` (used by `DGMultiFluxDiff`), since `parent(A)` is a
# `SparseMatrixCSC` stored in column-major order, iterating over its columns gives
# row-major access to `A`.
#
# For `SparseMatrixCSC` (used by `DGMultiPeriodicFDSBP`, for example), `parent(A)`
# simply returns `A`.
@inline function sparse_operator_data(A::Union{<:SparseMatrixCSC,
                                               <:Adjoint{<:Any, <:SparseMatrixCSC}})
    A_base = parent(A)
    return A_base, axes(A, 2), rowvals(A_base), nonzeros(A_base)
end

"""
    eachdim(mesh)

Return an iterator over the indices that specify the location in relevant data structures
for the dimensions in `AbstractTree`.
In particular, not the dimensions themselves are returned.
"""
@inline eachdim(mesh) = Base.OneTo(ndims(mesh))

# iteration over all elements in a mesh
@inline function ndofs(mesh::DGMultiMesh, dg::DGMulti, other_args...)
    return dg.basis.Np * mesh.md.num_elements
end
"""
    eachelement(mesh::DGMultiMesh, dg::DGMulti, other_args...)

Return an iterator over the indices that specify the location in relevant data structures
for the elements in `mesh`.
In particular, not the elements themselves are returned.
"""
@inline function eachelement(mesh::DGMultiMesh, dg::DGMulti, other_args...)
    return Base.OneTo(mesh.md.num_elements)
end

# iteration over quantities in a single element
@inline nnodes(basis::RefElemData) = basis.Np

"""
    each_face_node(mesh::DGMultiMesh, dg::DGMulti, other_args...)

Return an iterator over the indices that specify the location in relevant data structures
for the face nodes in `dg`.
In particular, not the face_nodes themselves are returned.
"""
@inline function each_face_node(mesh::DGMultiMesh, dg::DGMulti, other_args...)
    return Base.OneTo(dg.basis.Nfq)
end

"""
    each_quad_node(mesh::DGMultiMesh, dg::DGMulti, other_args...)

Return an iterator over the indices that specify the location in relevant data structures
for the quadrature nodes in `dg`.
In particular, not the quadrature nodes themselves are returned.
"""
@inline function each_quad_node(mesh::DGMultiMesh, dg::DGMulti, other_args...)
    return Base.OneTo(dg.basis.Nq)
end

# iteration over quantities over the entire mesh (dofs, quad nodes, face nodes).
"""
    each_dof_global(mesh::DGMultiMesh, dg::DGMulti, other_args...)

Return an iterator over the indices that specify the location in relevant data structures
for the degrees of freedom (DOF) in `dg`.
In particular, not the DOFs themselves are returned.
"""
@inline function each_dof_global(mesh::DGMultiMesh, dg::DGMulti, other_args...)
    return Base.OneTo(ndofs(mesh, dg, other_args...))
end

"""
    each_quad_node_global(mesh::DGMultiMesh, dg::DGMulti, other_args...)

Return an iterator over the indices that specify the location in relevant data structures
for the global quadrature nodes in `mesh`.
In particular, not the quadrature nodes themselves are returned.
"""
@inline function each_quad_node_global(mesh::DGMultiMesh, dg::DGMulti, other_args...)
    return Base.OneTo(dg.basis.Nq * mesh.md.num_elements)
end

"""
    each_face_node_global(mesh::DGMultiMesh, dg::DGMulti, other_args...)

Return an iterator over the indices that specify the location in relevant data structures
for the face nodes in `mesh`.
In particular, not the face nodes themselves are returned.
"""
@inline function each_face_node_global(mesh::DGMultiMesh, dg::DGMulti, other_args...)
    return Base.OneTo(dg.basis.Nfq * mesh.md.num_elements)
end

# The `nmodes` functions returns the number of polynomial modes for a degree N
# approximation on a specific type of element. For tensor product elements (Quad, Hex),
# this is the total number of modes in all dimensions, i.e., (N+1)^NDIMS.
@inline nmodes(N, ::Line) = N + 1
@inline nmodes(N, ::Quad) = (N + 1)^2
@inline nmodes(N, ::Hex) = (N + 1)^3

# note that this should return an integer if N is an integer; integer division
# is used to avoid floating point errors and truncate directly to `Int`.
@inline function nmodes(N, ::Tri)
    return (N + 1) * (N + 2) ÷ 2
end

# note that this should return an integer if N is an integer; integer division
# is used to avoid floating point errors and truncate directly to `Int`.
@inline function nmodes(N, ::Tet)
    return (N + 1) * (N + 2) * (N + 3) ÷ 6
end

# interface with semidiscretization_hyperbolic
wrap_array(u_ode, mesh::DGMultiMesh, equations, dg::DGMulti, cache) = u_ode
wrap_array_native(u_ode, mesh::DGMultiMesh, equations, dg::DGMulti, cache) = u_ode

# used to initialize `u_ode` in `semidiscretize`
function allocate_coefficients(mesh::DGMultiMesh, equations, dg::DGMulti, cache)
    return VectorOfArray(allocate_nested_array(real(dg), nvariables(equations),
                                               size(mesh.md.x), dg))
end
wrap_array(u_ode::VectorOfArray, mesh::DGMultiMesh, equations, dg::DGMulti, cache) = parent(u_ode)

function digest_boundary_conditions(boundary_conditions::NamedTuple{Keys, ValueTypes},
                                    mesh::DGMultiMesh, dg::DGMulti,
                                    cache) where {Keys, ValueTypes <: NTuple{N, Any}
                                                  } where {N}
    for (boundary_key, boundary_condition) in pairs(boundary_conditions)
        check_periodic_boundary(boundary_condition, boundary_key, mesh)
    end
    return boundary_conditions
end

# Allow passing a single boundary condition, which is then applied to all boundaries
# tagged in the mesh (e.g., `:entire_boundary` if no `is_on_boundary` was specified
# when constructing the `DGMultiMesh`).
function digest_boundary_conditions(boundary_conditions,
                                    mesh::DGMultiMesh, dg::DGMulti, cache)
    boundary_keys = Tuple(keys(mesh.boundary_faces))
    return NamedTuple{boundary_keys}(map(_ -> boundary_conditions, boundary_keys))
end

# Resolve ambiguity with the general fallback for periodic boundary conditions
function digest_boundary_conditions(boundary_conditions::BoundaryConditionPeriodic,
                                    mesh::DGMultiMesh, dg::DGMulti, cache)
    return boundary_conditions
end

# A `BoundaryConditionPeriodic` in a `NamedTuple` of boundary conditions does nothing
# (see `calc_single_boundary_flux!`). This is only correct if the faces with this tag
# are connected periodically by the mesh, i.e., if they are not boundary faces of the
# `DGMultiMesh`. Otherwise, the interface flux would be computed with the solution of the
# element itself as exterior value, which silently results in an outflow condition.
check_periodic_boundary(boundary_condition, boundary_key, mesh::DGMultiMesh) = nothing

function check_periodic_boundary(::BoundaryConditionPeriodic, boundary_key,
                                 mesh::DGMultiMesh)
    if haskey(mesh.boundary_faces, boundary_key) &&
       !isempty(mesh.boundary_faces[boundary_key])
        throw(ArgumentError("`boundary_condition_periodic` was specified for the " *
                            "boundary `$boundary_key`, but the `DGMultiMesh` is not " *
                            "periodic there. Use the keyword argument `periodicity` " *
                            "when constructing the mesh."))
    end
    return nothing
end

# Allocate nested array type for DGMulti solution storage.
function allocate_nested_array(uEltype, nvars, array_dimensions, dg)
    # store components as separate arrays, combine via StructArrays
    return StructArray{SVector{nvars, uEltype}}(ntuple(_ -> zeros(uEltype,
                                                                  array_dimensions...),
                                                       nvars))
end

function set_zero!(du, dg::DGMulti, other_args...)
    @threaded for i in eachindex(du)
        du[i] = zero(eltype(du))
    end

    return nothing
end

# Holds arrays shared across most DGMulti cache types:
# solution values at volume/face quadrature points and thread-local scratch storage.
struct DGMultiSolutionContainer{uType, ufType, ffType, lType}
    u_values::uType
    u_face_values::ufType
    flux_face_values::ffType
    local_values_threaded::lType
end

@inline function solution_eltype(dg::DGMulti, cache)
    return eltype(eltype(cache.solution_container.u_values))
end

# Allocates arrays shared across most DGMulti cache types.
function init_dgmulti_solution_container(mesh::DGMultiMesh, equations,
                                         dg::DGMulti,
                                         uEltype)
    rd = dg.basis
    md = mesh.md
    nvars = nvariables(equations)
    u_values = allocate_nested_array(uEltype, nvars, size(md.xq), dg)
    u_face_values = allocate_nested_array(uEltype, nvars, size(md.xf), dg)
    flux_face_values = allocate_nested_array(uEltype, nvars, size(md.xf), dg)
    local_values_threaded = [allocate_nested_array(uEltype, nvars, (rd.Nq,), dg)
                             for _ in 1:Threads.maxthreadid()]
    return DGMultiSolutionContainer(u_values, u_face_values, flux_face_values,
                                    local_values_threaded)
end

# Constructs cache variables for both affine and non-affine (curved) DGMultiMeshes
function create_cache_hyperbolic(mesh::DGMultiMesh{NDIMS}, equations,
                                 dg::DGMultiWeakForm, RealT, uEltype) where {NDIMS}
    rd = dg.basis
    md = mesh.md

    # volume quadrature weights, volume interpolation matrix, mass matrix, differentiation matrices
    @unpack wq, Vq, M, Drst = rd

    # ∫f(u) * dv/dx_i = ∑_j (Vq*Drst[i])'*diagm(wq)*(rstxyzJ[i,j].*f(Vq*u))
    weak_differentiation_matrices = map(D -> -M \ ((Vq * D)' * Diagonal(wq)), Drst)

    if typeof(rd.approximation_type) <:
       Union{SBP, AbstractNonperiodicDerivativeOperator}
        lift_scalings = rd.wf ./ rd.wq[rd.Fmask] # lift scalings for diag-norm SBP operators
    else
        lift_scalings = nothing
    end

    # For curved meshes, we interpolate geometric terms from nodal points to quadrature points.
    # For affine meshes, we just access one element of this interpolated data.
    dxidxhatj = map(x -> rd.Vq * x, md.rstxyzJ)

    # interpolate J to quadrature points for weight-adjusted DG (WADG)
    invJ = inv.(rd.Vq * md.J)

    # for scaling by curved geometric terms (not used by affine DGMultiMesh)
    nvars = nvariables(equations)
    flux_threaded = [[allocate_nested_array(uEltype, nvars, (rd.Nq,), dg)
                      for _ in 1:NDIMS] for _ in 1:Threads.maxthreadid()]
    rotated_flux_threaded = [allocate_nested_array(uEltype, nvars, (rd.Nq,), dg)
                             for _ in 1:Threads.maxthreadid()]

    solution_container = init_dgmulti_solution_container(mesh, equations, dg,
                                                         uEltype)

    return (; md, weak_differentiation_matrices, lift_scalings, invJ, dxidxhatj,
            solution_container, flux_threaded, rotated_flux_threaded)
end

function compute_coefficients!(::Nothing, u, initial_condition, t,
                               mesh::DGMultiMesh, equations, dg::DGMulti, cache)
    md = mesh.md
    rd = dg.basis
    (; u_values) = cache.solution_container

    # evaluate the initial condition at quadrature points
    @threaded for i in each_quad_node_global(mesh, dg, cache)
        u_values[i] = initial_condition(SVector(getindex.(md.xyzq, i)),
                                        t, equations)
    end

    # multiplying by Pq computes the L2 projection
    apply_to_each_field(mul_by!(rd.Pq), u, u_values)

    return nothing
end

# estimates the timestep based on polynomial degree and mesh. Does not account for physics (e.g.,
# computes an estimate of `dt` based on the advection equation with constant unit advection speed).
function estimate_dt(mesh::DGMultiMesh, dg::DGMulti)
    rd = dg.basis # RefElemData
    return StartUpDG.estimate_h(rd, mesh.md) / StartUpDG.inverse_trace_constant(rd)
end

dt_polydeg_scaling(dg::DGMulti) = inv(dg.basis.N + 1)
function dt_polydeg_scaling(dg::DGMulti{3, <:Wedge, <:TensorProductWedge})
    return inv(maximum(dg.basis.N) + 1)
end

# for the stepsize callback
function max_dt(u, t, mesh::DGMultiMesh,
                constant_diffusivity::False, equations,
                equations_parabolic::AbstractEquationsParabolic,
                dg::DGMulti{NDIMS},
                cache) where {NDIMS}
    @unpack md = mesh
    rd = dg.basis

    dt_min = floatmax(typeof(t))
    @batch reduction=(min, dt_min) for e in eachelement(mesh, dg, cache)
        h_e = StartUpDG.estimate_h(e, rd, md)
        # `NDIMS` is not a compile-time constant inside of `@batch`, but `ndims(mesh)` is
        max_speeds = ntuple(Returns(nextfloat(zero(t))), Val(ndims(mesh)))
        for i in Base.OneTo(rd.Np) # loop over nodes
            lambda_i = max_abs_speeds(u[i, e], equations)

            # estimate diffusive "wavespeed" as diffusivity / h
            # this corresponds to a CFL of h^2 * diffusivity
            diffusivity = max_diffusivity(u[i, e], equations_parabolic)
            max_speeds = max.(max_speeds, lambda_i, diffusivity / h_e)
        end
        dt_min = min(dt_min, h_e / sum(max_speeds))
    end
    # This mimics `max_dt` for `TreeMesh`, except that `nnodes(dg)` is replaced by
    # `polydeg+1`. This is because `nnodes(dg)` returns the total number of
    # multi-dimensional nodes for DGMulti solver types, while `nnodes(dg)` returns
    # the number of 1D nodes for `DGSEM` solvers.
    return 2 * dt_min * dt_polydeg_scaling(dg)
end

function max_dt(u, t, mesh::DGMultiMesh,
                constant_diffusivity::True, equations,
                equations_parabolic::AbstractEquationsParabolic,
                dg::DGMulti{NDIMS},
                cache) where {NDIMS}
    @unpack md = mesh
    rd = dg.basis

    # Compute max_speeds_hyperbolic only once, since it's constant for all nodes/elements
    max_speeds_hyperbolic = max_abs_speeds(equations)

    # estimate diffusive "wavespeed" as diffusivity / h
    # this corresponds to a CFL of h^2 * diffusivity
    diffusivity = max_diffusivity(equations_parabolic)

    dt_min = floatmax(typeof(t))
    @batch reduction=(min, dt_min) for e in eachelement(mesh, dg, cache)
        h_e = StartUpDG.estimate_h(e, rd, md)
        max_speeds = max.(max_speeds_hyperbolic, diffusivity / h_e)
        dt_min = min(dt_min, h_e / sum(max_speeds))
    end
    # This mimics `max_dt` for `TreeMesh`, except that `nnodes(dg)` is replaced by
    # `polydeg+1`. This is because `nnodes(dg)` returns the total number of
    # multi-dimensional nodes for DGMulti solver types, while `nnodes(dg)` returns
    # the number of 1D nodes for `DGSEM` solvers.
    return 2 * dt_min * dt_polydeg_scaling(dg)
end

# for the stepsize callback
function max_dt(u, t, mesh::DGMultiMesh,
                constant_speed::False, equations, dg::DGMulti{NDIMS},
                cache) where {NDIMS}
    @unpack md = mesh
    rd = dg.basis

    dt_min = floatmax(typeof(t))
    @batch reduction=(min, dt_min) for e in eachelement(mesh, dg, cache)
        h_e = StartUpDG.estimate_h(e, rd, md)
        # `NDIMS` is not a compile-time constant inside of `@batch`, but `ndims(mesh)` is
        max_speeds = ntuple(Returns(nextfloat(zero(t))), Val(ndims(mesh)))
        for i in Base.OneTo(rd.Np) # loop over nodes
            lambda_i = max_abs_speeds(u[i, e], equations)
            max_speeds = max.(max_speeds, lambda_i)
        end
        dt_min = min(dt_min, h_e / sum(max_speeds))
    end
    # This mimics `max_dt` for `TreeMesh`, except that `nnodes(dg)` is replaced by
    # `polydeg+1`. This is because `nnodes(dg)` returns the total number of
    # multi-dimensional nodes for DGMulti solver types, while `nnodes(dg)` returns
    # the number of 1D nodes for `DGSEM` solvers.
    return 2 * dt_min * dt_polydeg_scaling(dg)
end

function max_dt(u, t, mesh::DGMultiMesh,
                constant_speed::True, equations, dg::DGMulti{NDIMS},
                cache) where {NDIMS}
    @unpack md = mesh
    rd = dg.basis

    # Compute max_speeds only once, since it's constant for all nodes/elements
    max_speeds = max_abs_speeds(equations)

    dt_min = floatmax(typeof(t))
    @batch reduction=(min, dt_min) for e in eachelement(mesh, dg, cache)
        h_e = StartUpDG.estimate_h(e, rd, md)
        dt_min = min(dt_min, h_e / sum(max_speeds))
    end
    # This mimics `max_dt` for `TreeMesh`, except that `nnodes(dg)` is replaced by
    # `polydeg+1`. This is because `nnodes(dg)` returns the total number of
    # multi-dimensional nodes for DGMulti solver types, while `nnodes(dg)` returns
    # the number of 1D nodes for `DGSEM` solvers.
    return 2 * dt_min * dt_polydeg_scaling(dg)
end

# interpolates from solution coefficients to face quadrature points
function prolong2interfaces!(cache, u,
                             mesh::DGMultiMesh, equations, dg::DGMulti)
    rd = dg.basis
    (; u_face_values) = cache.solution_container
    apply_to_each_field(mul_by!(rd.Vf), u_face_values, u)

    return nothing
end

# CARE: This function requires that interpolation to quadrature points is performed before
# to populate cache.solution_container.u_values, see `calc_volume_integral!` for `VolumeIntegralWeakForm`.
# version for affine meshes
@inline function volume_integral_kernel!(du, u, element, mesh::DGMultiMesh,
                                         have_nonconservative_terms::False, equations,
                                         volume_integral::VolumeIntegralWeakForm,
                                         dg::DGMulti, cache)
    @unpack weak_differentiation_matrices, dxidxhatj = cache
    (; u_values, local_values_threaded) = cache.solution_container

    flux_values = local_values_threaded[Threads.threadid()]
    for i in eachdim(mesh)
        # Here, the broadcasting operation does allocate
        #flux_values .= flux.(view(u_values, :, e), i, equations)
        # Use loop instead
        for j in eachindex(flux_values)
            flux_values[j] = flux(u_values[j, element], i, equations)
        end
        for j in eachdim(mesh)
            apply_to_each_field(mul_by_accum!(weak_differentiation_matrices[j],
                                              dxidxhatj[i, j][1, element]),
                                view(du, :, element), flux_values)
        end
    end

    return nothing
end

# CARE: This function requires that interpolation to quadrature points is performed before
# to populate cache.solution_container.u_values, see `calc_volume_integral!` for `VolumeIntegralWeakForm`.
# version for curved meshes
@inline function volume_integral_kernel!(du, u, element,
                                         mesh::DGMultiMesh{NDIMS, <:NonAffine},
                                         have_nonconservative_terms::False, equations,
                                         volume_integral::VolumeIntegralWeakForm,
                                         dg::DGMulti, cache) where {NDIMS}
    (; weak_differentiation_matrices, dxidxhatj) = cache
    (; u_values) = cache.solution_container

    flux_values = cache.flux_threaded[Threads.threadid()]
    for i in eachdim(mesh)
        # Here, the broadcasting operation does not allocate
        flux_values[i] .= flux.(view(u_values, :, element), i, equations)
    end

    # rotate flux with df_i/dx_i = sum_j d(x_i)/d(x̂_j) * d(f_i)/d(x̂_j).
    # Example: df_x/dx + df_y/dy = dr/dx * df_x/dr + ds/dx * df_x/ds
    #                  + dr/dy * df_y/dr + ds/dy * df_y/ds
    #                  = Dr * (dr/dx * fx + dr/dy * fy) + Ds * (...)
    #                  = Dr * (f_r) + Ds * (f_s)

    rotated_flux_values = cache.rotated_flux_threaded[Threads.threadid()]
    for j in eachdim(mesh)
        fill!(rotated_flux_values, zero(eltype(rotated_flux_values)))

        # compute rotated fluxes
        for i in eachdim(mesh)
            for ii in eachindex(rotated_flux_values)
                flux_i_node = flux_values[i][ii]
                dxidxhatj_node = dxidxhatj[i, j][ii, element]
                rotated_flux_values[ii] = rotated_flux_values[ii] +
                                          dxidxhatj_node * flux_i_node
            end
        end

        # apply weak differentiation matrices to rotated fluxes
        apply_to_each_field(mul_by_accum!(weak_differentiation_matrices[j]),
                            view(du, :, element), rotated_flux_values)
    end

    return nothing
end

function calc_volume_integral!(du, u, mesh::DGMultiMesh,
                               have_nonconservative_terms, equations,
                               volume_integral::VolumeIntegralWeakForm, dg::DGMulti,
                               cache)
    rd = dg.basis
    (; u_values) = cache.solution_container
    # interpolate to quadrature points
    apply_to_each_field(mul_by!(rd.Vq), u_values, u)

    @threaded for e in eachelement(mesh, dg, cache)
        volume_integral_kernel!(du, u, e, mesh,
                                have_nonconservative_terms, equations,
                                volume_integral, dg, cache)
    end

    return nothing
end

function calc_interface_flux!(cache, surface_integral::SurfaceIntegralWeakForm,
                              mesh::DGMultiMesh,
                              have_nonconservative_terms::False, equations,
                              dg::DGMulti{NDIMS}) where {NDIMS}
    @unpack surface_flux = surface_integral
    md = mesh.md
    @unpack mapM, mapP, nxyzJ, Jf = md
    (; u_face_values, flux_face_values) = cache.solution_container

    @threaded for face_node_index in each_face_node_global(mesh, dg, cache)

        # inner (idM -> minus) and outer (idP -> plus) indices
        idM, idP = mapM[face_node_index], mapP[face_node_index]
        uM = u_face_values[idM]
        uP = u_face_values[idP]
        normal = SVector{NDIMS}(getindex.(nxyzJ, idM)) / Jf[idM]
        flux_face_values[idM] = surface_flux(uM, uP, normal, equations) * Jf[idM]
    end

    return nothing
end

function calc_interface_flux!(cache, surface_integral::SurfaceIntegralWeakForm,
                              mesh::DGMultiMesh,
                              have_nonconservative_terms::True, equations,
                              dg::DGMulti{NDIMS}) where {NDIMS}
    flux_conservative, flux_nonconservative = surface_integral.surface_flux
    md = mesh.md
    @unpack mapM, mapP, nxyzJ, Jf = md
    (; u_face_values, flux_face_values) = cache.solution_container

    @threaded for face_node_index in each_face_node_global(mesh, dg, cache)

        # inner (idM -> minus) and outer (idP -> plus) indices
        idM, idP = mapM[face_node_index], mapP[face_node_index]
        uM = u_face_values[idM]

        # compute flux if node is not a boundary node
        if idM != idP
            uP = u_face_values[idP]
            normal = SVector{NDIMS}(getindex.(nxyzJ, idM)) / Jf[idM]
            conservative_part = flux_conservative(uM, uP, normal, equations)

            # Two notes on the use of `flux_nonconservative`:
            # 1. In contrast to other mesh types, only one nonconservative part needs to be
            #    computed since we loop over the elements, not the unique interfaces.
            nonconservative_part = flux_nonconservative(uM, uP, normal, equations)
            # The factor 0.5 is necessary for the nonconservative fluxes based on the
            # interpretation of global SBP operators.
            flux_face_values[idM] = (conservative_part + 0.5 * nonconservative_part) *
                                    Jf[idM]
        end
    end

    return nothing
end

# assumes cache.solution_container.flux_face_values is computed and filled with
# for polynomial discretizations, use dense LIFT matrix for surface contributions.
function calc_surface_integral!(du, u, mesh::DGMultiMesh, equations,
                                surface_integral::SurfaceIntegralWeakForm,
                                dg::DGMulti, cache)
    rd = dg.basis
    apply_to_each_field(mul_by_accum!(rd.LIFT), du,
                        cache.solution_container.flux_face_values)

    return nothing
end

# Specialize for nodal SBP discretizations. Uses that Vf*u = u[Fmask,:]
function prolong2interfaces!(cache, u,
                             mesh::DGMultiMesh, equations, dg::DGMultiSBP)
    rd = dg.basis
    @unpack Fmask = rd
    (; u_face_values) = cache.solution_container
    @threaded for e in eachelement(mesh, dg, cache)
        for (i, fid) in enumerate(Fmask)
            u_face_values[i, e] = u[fid, e]
        end
    end

    return nothing
end

# Specialize for nodal SBP discretizations. Uses that du = LIFT*u is equivalent to
# du[Fmask,:] .= u ./ rd.wq[rd.Fmask]
function calc_surface_integral!(du, u, mesh::DGMultiMesh, equations,
                                surface_integral::SurfaceIntegralWeakForm,
                                dg::DGMultiSBP, cache)
    rd = dg.basis
    (; flux_face_values) = cache.solution_container
    @unpack lift_scalings = cache

    @threaded for e in eachelement(mesh, dg, cache)
        for i in each_face_node(mesh, dg, cache)
            fid = rd.Fmask[i]
            du[fid, e] = du[fid, e] + flux_face_values[i, e] * lift_scalings[i]
        end
    end

    return nothing
end

# do nothing for periodic (default) boundary conditions
function calc_boundary_flux!(cache, t, boundary_conditions::BoundaryConditionPeriodic,
                             mesh, have_nonconservative_terms, equations, dg::DGMulti)
    return nothing
end

function calc_boundary_flux!(cache, t, boundary_conditions, mesh,
                             have_nonconservative_terms, equations, dg::DGMulti)
    for (key, value) in zip(keys(boundary_conditions), boundary_conditions)
        calc_single_boundary_flux!(cache, t, value,
                                   key,
                                   mesh, have_nonconservative_terms, equations, dg)
    end

    return nothing
end

# do nothing for periodic boundary conditions in a `NamedTuple` of boundary conditions,
# e.g., for boundaries connected periodically by the mesh (see `check_periodic_boundary`)
function calc_single_boundary_flux!(cache, t, ::BoundaryConditionPeriodic, boundary_key,
                                    mesh, have_nonconservative_terms::False, equations,
                                    dg::DGMulti)
    return nothing
end

function calc_single_boundary_flux!(cache, t, ::BoundaryConditionPeriodic, boundary_key,
                                    mesh, have_nonconservative_terms::True, equations,
                                    dg::DGMulti)
    return nothing
end

# The type parameter `BC` forces specialization on functions used as `boundary_condition`,
# which are only passed on to the body of the `@threaded` loop
function calc_single_boundary_flux!(cache, t, boundary_condition::BC, boundary_key,
                                    mesh,
                                    have_nonconservative_terms::False, equations,
                                    dg::DGMulti{NDIMS}) where {BC, NDIMS}
    rd = dg.basis
    md = mesh.md
    @unpack surface_flux = dg.surface_integral

    # reshape face/normal arrays to have size = (num_points_on_face, num_faces_total).
    # mesh.boundary_faces indexes into the columns of these face-reshaped arrays.
    num_faces = StartUpDG.num_faces(rd.element_type)
    num_pts_per_face = rd.Nfq ÷ num_faces
    num_faces_total = num_faces * md.num_elements

    # This function was originally defined as
    # `reshape_by_face(u) = reshape(view(u, :), num_pts_per_face, num_faces_total)`.
    # This results in allocations due to https://github.com/JuliaLang/julia/issues/36313.
    # To avoid allocations, we use Tim Holy's suggestion:
    # https://github.com/JuliaLang/julia/issues/36313#issuecomment-782336300.
    reshape_by_face(u) = Base.ReshapedArray(u, (num_pts_per_face, num_faces_total), ())

    # Do not unpack first: reassigned variables can be boxed in `@threaded` (slow)
    u_face_values = reshape_by_face(cache.solution_container.u_face_values)
    flux_face_values = reshape_by_face(cache.solution_container.flux_face_values)
    Jf = reshape_by_face(md.Jf)
    nxyzJ, xyzf = reshape_by_face.(md.nxyzJ), reshape_by_face.(md.xyzf) # broadcast over nxyzJ::NTuple{NDIMS,Matrix}

    # loop through boundary faces, which correspond to columns of reshaped u_face_values, ...
    boundary_faces = mesh.boundary_faces[boundary_key]
    @threaded for boundary_index in eachindex(boundary_faces)
        f = boundary_faces[boundary_index]
        for i in Base.OneTo(num_pts_per_face)
            face_normal = SVector{NDIMS}(getindex.(nxyzJ, i, f)) / Jf[i, f]
            face_coordinates = SVector{NDIMS}(getindex.(xyzf, i, f))
            flux_face_values[i, f] = boundary_condition(u_face_values[i, f],
                                                        face_normal, face_coordinates,
                                                        t,
                                                        surface_flux, equations) *
                                     Jf[i, f]
        end
    end

    # Note: modifying the values of the reshaped array modifies the values of cache.solution_container.flux_face_values.
    # However, we don't have to re-reshape, since cache.solution_container.flux_face_values still retains its original shape.

    return nothing
end

function calc_single_boundary_flux!(cache, t, boundary_condition::BC, boundary_key,
                                    mesh,
                                    have_nonconservative_terms::True, equations,
                                    dg::DGMulti{NDIMS}) where {BC, NDIMS}
    rd = dg.basis
    md = mesh.md

    # reshape face/normal arrays to have size = (num_points_on_face, num_faces_total).
    # mesh.boundary_faces indexes into the columns of these face-reshaped arrays.
    num_pts_per_face = rd.Nfq ÷ StartUpDG.num_faces(rd.element_type)
    num_faces_total = StartUpDG.num_faces(rd.element_type) * md.num_elements

    # This function was originally defined as
    # `reshape_by_face(u) = reshape(view(u, :), num_pts_per_face, num_faces_total)`.
    # This results in allocations due to https://github.com/JuliaLang/julia/issues/36313.
    # To avoid allocations, we use Tim Holy's suggestion:
    # https://github.com/JuliaLang/julia/issues/36313#issuecomment-782336300.
    reshape_by_face(u) = Base.ReshapedArray(u, (num_pts_per_face, num_faces_total), ())

    # Do not unpack first: reassigned variables can be boxed in `@threaded` (slow)
    u_face_values = reshape_by_face(cache.solution_container.u_face_values)
    flux_face_values = reshape_by_face(cache.solution_container.flux_face_values)
    Jf = reshape_by_face(md.Jf)
    nxyzJ, xyzf = reshape_by_face.(md.nxyzJ), reshape_by_face.(md.xyzf) # broadcast over nxyzJ::NTuple{NDIMS,Matrix}

    # loop through boundary faces, which correspond to columns of reshaped u_face_values, ...
    boundary_faces = mesh.boundary_faces[boundary_key]
    @threaded for boundary_index in eachindex(boundary_faces)
        f = boundary_faces[boundary_index]
        for i in Base.OneTo(num_pts_per_face)
            face_normal = SVector{NDIMS}(getindex.(nxyzJ, i, f)) / Jf[i, f]
            face_coordinates = SVector{NDIMS}(getindex.(xyzf, i, f))

            # Compute conservative and non-conservative fluxes separately.
            # This imposes boundary conditions on the conservative part of the flux.
            cons_flux_at_face_node, noncons_flux_at_face_node = boundary_condition(u_face_values[i,
                                                                                                 f],
                                                                                   face_normal,
                                                                                   face_coordinates,
                                                                                   t,
                                                                                   dg.surface_integral.surface_flux,
                                                                                   equations)

            flux_face_values[i, f] = (cons_flux_at_face_node +
                                      0.5f0 * noncons_flux_at_face_node) * Jf[i, f]
        end
    end

    # Note: modifying the values of the reshaped array modifies the values of cache.solution_container.flux_face_values.
    # However, we don't have to re-reshape, since cache.solution_container.flux_face_values still retains its original shape.

    return nothing
end

# inverts Jacobian and scales by -1.0
function invert_jacobian!(du, mesh::DGMultiMesh, equations, dg::DGMulti, cache;
                          scaling = -1)
    @threaded for e in eachelement(mesh, dg, cache)
        invJ = cache.invJ[1, e]
        for i in axes(du, 1)
            du[i, e] *= scaling * invJ
        end
    end

    return nothing
end

# inverts Jacobian using weight-adjusted DG, and scales by -1.0.
# - Chan, Jesse, Russell J. Hewett, and Timothy Warburton.
#   "Weight-adjusted discontinuous Galerkin methods: curvilinear meshes."
#   https://arxiv.org/abs/1608.03836 (DOI: https://doi.org/10.1137/16M1089198)
function invert_jacobian!(du, mesh::DGMultiMesh{NDIMS, <:NonAffine}, equations,
                          dg::DGMulti, cache; scaling = -1) where {NDIMS}
    # Vq = interpolation matrix to quadrature points, Pq = quadrature-based L2 projection matrix
    (; Pq, Vq) = dg.basis
    (; invJ) = cache
    (; local_values_threaded) = cache.solution_container

    @threaded for e in eachelement(mesh, dg, cache)
        du_at_quad_points = local_values_threaded[Threads.threadid()]

        # interpolate solution to quadrature
        apply_to_each_field(mul_by!(Vq), du_at_quad_points, view(du, :, e))

        # scale by quadrature points
        for i in eachindex(du_at_quad_points)
            du_at_quad_points[i] *= scaling * invJ[i, e]
        end

        # project back to polynomials
        apply_to_each_field(mul_by!(Pq), view(du, :, e), du_at_quad_points)
    end

    return nothing
end

# Multiple calc_sources! to resolve method ambiguities
function calc_sources!(du, u, t, source_terms::Nothing,
                       mesh, equations, dg::DGMulti, cache)
    return nothing
end
function calc_sources!(du, u, t, source_terms::Nothing,
                       mesh, equations, dg::DGMultiFluxDiffSBP, cache)
    return nothing
end

# uses quadrature + projection to compute source terms.
function calc_sources!(du, u, t, source_terms,
                       mesh, equations, dg::DGMulti, cache)
    rd = dg.basis
    md = mesh.md
    @unpack Pq = rd
    (; u_values, local_values_threaded) = cache.solution_container
    @threaded for e in eachelement(mesh, dg, cache)
        source_values = local_values_threaded[Threads.threadid()]

        u_e = view(u_values, :, e) # u_values should already be computed from volume integral

        for i in each_quad_node(mesh, dg, cache)
            source_values[i] = source_terms(u_e[i], SVector(getindex.(md.xyzq, i, e)),
                                            t, equations)
        end
        apply_to_each_field(mul_by_accum!(Pq), view(du, :, e), source_values)
    end

    return nothing
end

function rhs_hyperbolic!(backend::Nothing,
                         du, u, t,
                         mesh, equations,
                         boundary_conditions::BC, source_terms::Source,
                         dg::DGMulti, cache) where {BC, Source}
    @trixi_timeit timer() "reset ∂u/∂t" set_zero!(du, dg, cache)

    @trixi_timeit timer() "volume integral" begin
        calc_volume_integral!(du, u, mesh,
                              have_nonconservative_terms(equations), equations,
                              dg.volume_integral, dg, cache)
    end

    @trixi_timeit timer() "prolong2interfaces" begin
        prolong2interfaces!(cache, u, mesh, equations, dg)
    end

    @trixi_timeit timer() "interface flux" begin
        calc_interface_flux!(cache, dg.surface_integral, mesh,
                             have_nonconservative_terms(equations), equations, dg)
    end

    @trixi_timeit timer() "boundary flux" begin
        calc_boundary_flux!(cache, t, boundary_conditions, mesh,
                            have_nonconservative_terms(equations), equations, dg)
    end

    @trixi_timeit timer() "surface integral" begin
        calc_surface_integral!(du, u, mesh, equations, dg.surface_integral, dg, cache)
    end

    @trixi_timeit timer() "Jacobian" invert_jacobian!(du, mesh, equations, dg, cache)

    @trixi_timeit timer() "source terms" begin
        calc_sources!(du, u, t, source_terms, mesh, equations, dg, cache)
    end

    return nothing
end
end # @muladd
