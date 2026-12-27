# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

function create_cache_analysis(analyzer, mesh::TreeMesh{2},
                               equations, dg::DG, cache,
                               RealT, uEltype)

    # pre-allocate buffers
    # We use `StrideArray`s for `isbits` element types here since these buffers are used
    # in performance-critical places and the additional information passed to the
    # compiler makes them faster than native `Array`s (see `stride_array_or_array`).
    u_local = stride_array_or_array(uEltype,
                                    StaticInt(nvariables(equations)),
                                    StaticInt(nnodes(analyzer)),
                                    StaticInt(nnodes(analyzer)))
    u_tmp1 = stride_array_or_array(uEltype,
                                   StaticInt(nvariables(equations)),
                                   StaticInt(nnodes(analyzer)),
                                   StaticInt(nnodes(dg)))
    x_local = stride_array_or_array(RealT,
                                    StaticInt(ndims(equations)),
                                    StaticInt(nnodes(analyzer)),
                                    StaticInt(nnodes(analyzer)))
    x_tmp1 = stride_array_or_array(RealT,
                                   StaticInt(ndims(equations)),
                                   StaticInt(nnodes(analyzer)),
                                   StaticInt(nnodes(dg)))

    return (; u_local, u_tmp1, x_local, x_tmp1)
end

# Specialized cache for P4estMesh to allow for different ambient dimension from mesh dimension
function create_cache_analysis(analyzer,
                               mesh::Union{P4estMesh{2, NDIMS_AMBIENT},
                                           P4estMeshView{2, NDIMS_AMBIENT}},
                               equations, dg::DG, cache,
                               RealT, uEltype) where {NDIMS_AMBIENT}

    # pre-allocate buffers
    # We use `StrideArray`s for `isbits` element types here since these buffers are used
    # in performance-critical places and the additional information passed to the
    # compiler makes them faster than native `Array`s (see `stride_array_or_array`).
    u_local = stride_array_or_array(uEltype,
                                    StaticInt(nvariables(equations)),
                                    StaticInt(nnodes(analyzer)),
                                    StaticInt(nnodes(analyzer)))
    u_tmp1 = stride_array_or_array(uEltype,
                                   StaticInt(nvariables(equations)),
                                   StaticInt(nnodes(analyzer)),
                                   StaticInt(nnodes(dg)))
    x_local = stride_array_or_array(RealT,
                                    StaticInt(NDIMS_AMBIENT),
                                    StaticInt(nnodes(analyzer)),
                                    StaticInt(nnodes(analyzer)))
    x_tmp1 = stride_array_or_array(RealT,
                                   StaticInt(NDIMS_AMBIENT),
                                   StaticInt(nnodes(analyzer)),
                                   StaticInt(nnodes(dg)))
    jacobian_local = stride_array_or_array(RealT,
                                           StaticInt(nnodes(analyzer)),
                                           StaticInt(nnodes(analyzer)))
    jacobian_tmp1 = stride_array_or_array(RealT,
                                          StaticInt(nnodes(analyzer)),
                                          StaticInt(nnodes(dg)))

    aux_local, aux_tmp1 = create_cache_analysis_aux(analyzer, mesh, equations, dg,
                                                    cache)

    return (; u_local, u_tmp1, x_local, x_tmp1, jacobian_local, jacobian_tmp1,
            aux_local, aux_tmp1)
end

function create_cache_analysis(analyzer,
                               mesh::Union{StructuredMesh{2}, StructuredMeshView{2},
                                           UnstructuredMesh2D, T8codeMesh{2}},
                               equations, dg::DG, cache,
                               RealT, uEltype)

    # pre-allocate buffers
    # We use `StrideArray`s for `isbits` element types here since these buffers are used
    # in performance-critical places and the additional information passed to the
    # compiler makes them faster than native `Array`s (see `stride_array_or_array`).
    u_local = stride_array_or_array(uEltype,
                                    StaticInt(nvariables(equations)),
                                    StaticInt(nnodes(analyzer)),
                                    StaticInt(nnodes(analyzer)))
    u_tmp1 = stride_array_or_array(uEltype,
                                   StaticInt(nvariables(equations)),
                                   StaticInt(nnodes(analyzer)),
                                   StaticInt(nnodes(dg)))
    x_local = stride_array_or_array(RealT,
                                    StaticInt(ndims(equations)),
                                    StaticInt(nnodes(analyzer)),
                                    StaticInt(nnodes(analyzer)))
    x_tmp1 = stride_array_or_array(RealT,
                                   StaticInt(ndims(equations)),
                                   StaticInt(nnodes(analyzer)),
                                   StaticInt(nnodes(dg)))
    jacobian_local = stride_array_or_array(RealT,
                                           StaticInt(nnodes(analyzer)),
                                           StaticInt(nnodes(analyzer)))
    jacobian_tmp1 = stride_array_or_array(RealT,
                                          StaticInt(nnodes(analyzer)),
                                          StaticInt(nnodes(dg)))

    aux_local, aux_tmp1 = create_cache_analysis_aux(analyzer, mesh, equations, dg,
                                                    cache)

    return (; u_local, u_tmp1, x_local, x_tmp1, jacobian_local, jacobian_tmp1,
            aux_local, aux_tmp1)
end

# Buffers to interpolate the auxiliary variables to the analysis nodes,
# or `nothing` if the equations do not have auxiliary variables
function create_cache_analysis_aux(analyzer, mesh::AbstractTensorProductMesh{2},
                                   equations, dg::DG,
                                   cache)
    aux = get_aux_vars(cache)
    aux === nothing && return nothing, nothing

    auxEltype = eltype(aux)
    aux_local = stride_array_or_array(auxEltype,
                                      StaticInt(nauxvariables(equations)),
                                      StaticInt(nnodes(analyzer)),
                                      StaticInt(nnodes(analyzer)))
    aux_tmp1 = stride_array_or_array(auxEltype,
                                     StaticInt(nauxvariables(equations)),
                                     StaticInt(nnodes(analyzer)),
                                     StaticInt(nnodes(dg)))

    return aux_local, aux_tmp1
end

function calc_error_norms(func, u, t, analyzer,
                          mesh::TreeMesh{2}, equations, initial_condition,
                          dg::DGSEM, cache, cache_analysis)
    @unpack vandermonde, weights = analyzer
    @unpack node_coordinates = cache.elements
    @unpack u_local, u_tmp1, x_local, x_tmp1 = cache_analysis

    # Set up data structures
    l2_error = zero(func(get_node_vars(u, equations, dg, 1, 1, 1), equations))
    linf_error = copy(l2_error)

    # Iterate over all elements for error calculations
    # Accumulate L2 error on the element first so that the order of summation is the
    # same as in the parallel case to ensure exact equality. This facilitates easier parallel
    # development and debugging (see
    # https://github.com/trixi-framework/Trixi.jl/pull/850#pullrequestreview-757463943 for details).
    for element in eachelement(dg, cache)
        # Set up data structures for local element L2 error
        l2_error_local = zero(l2_error)

        # Interpolate solution and node locations to analysis nodes
        multiply_dimensionwise!(u_local, vandermonde, view(u, :, :, :, element), u_tmp1)
        multiply_dimensionwise!(x_local, vandermonde,
                                view(node_coordinates, :, :, :, element), x_tmp1)

        # Calculate errors at each analysis node
        volume_jacobian_ = volume_jacobian(element, mesh, cache)

        for j in eachnode(analyzer), i in eachnode(analyzer)
            u_exact = initial_condition(get_node_coords(x_local, equations, dg, i, j),
                                        t, equations)
            diff = func(u_exact, equations) -
                   func(get_node_vars(u_local, equations, dg, i, j), equations)
            l2_error_local += diff .^ 2 * (weights[i] * weights[j] * volume_jacobian_)
            linf_error = @. max(linf_error, abs(diff))
        end
        l2_error += l2_error_local
    end

    # For L2 error, divide by total volume
    total_volume_ = total_volume(mesh)
    l2_error = @. sqrt(l2_error / total_volume_)

    return l2_error, linf_error
end

function calc_error_norms(func, u, t, analyzer,
                          mesh::Union{StructuredMesh{2}, StructuredMeshView{2},
                                      UnstructuredMesh2D,
                                      P4estMesh{2}, P4estMeshView{2},
                                      T8codeMesh{2}},
                          equations,
                          initial_condition, dg::DGSEM, cache, cache_analysis)
    return calc_error_norms(func, trixi_backend(u), u, t, analyzer, mesh, equations,
                            initial_condition, dg, cache, cache_analysis)
end

function calc_error_norms(func::Func, ::Nothing, u, t, analyzer,
                          mesh::Union{StructuredMesh{2}, StructuredMeshView{2},
                                      UnstructuredMesh2D,
                                      P4estMesh{2}, P4estMeshView{2},
                                      T8codeMesh{2}},
                          equations,
                          initial_condition, dg::DGSEM, cache,
                          cache_analysis) where {Func}
    @unpack vandermonde, weights = analyzer
    @unpack u_local, u_tmp1, x_local, x_tmp1, jacobian_local, jacobian_tmp1 = cache_analysis
    @unpack aux_local, aux_tmp1 = cache_analysis
    @unpack node_coordinates, inverse_jacobian = cache.elements
    # `nothing` if the equations do not have auxiliary variables
    aux = get_aux_vars(cache)

    # Set up data structures
    aux_node = get_aux_node_vars(aux, equations, dg, 1, 1, 1)
    l2_error = zero(func(get_node_vars(u, equations, dg, 1, 1, 1),
                         aux_node..., equations))
    linf_error = copy(l2_error)
    total_volume = zero(eltype(weights)) * zero(eltype(inverse_jacobian))

    # Iterate over all elements for error calculations
    for element in eachelement(dg, cache)
        # Interpolate solution and node locations to analysis nodes
        multiply_dimensionwise!(u_local, vandermonde, view(u, :, :, :, element), u_tmp1)
        multiply_dimensionwise!(x_local, vandermonde,
                                view(node_coordinates, :, :, :, element), x_tmp1)
        multiply_scalar_dimensionwise!(jacobian_local, vandermonde,
                                       inv.(view(inverse_jacobian, :, :, element)),
                                       jacobian_tmp1)
        if aux !== nothing
            multiply_dimensionwise!(aux_local, vandermonde,
                                    view(aux, :, :, :, element), aux_tmp1)
        end

        # Calculate errors at each analysis node
        for j in eachnode(analyzer), i in eachnode(analyzer)
            u_exact = initial_condition(get_node_coords(x_local, equations, dg, i, j),
                                        t, equations)
            aux_node = get_aux_node_vars(aux_local, equations, dg, i, j)
            diff = func(u_exact, aux_node..., equations) -
                   func(get_node_vars(u_local, equations, dg, i, j),
                        aux_node..., equations)
            # We take absolute value as we need the Jacobian here for the volume calculation
            abs_jacobian_local_ij = abs(jacobian_local[i, j])

            l2_error += diff .^ 2 * (weights[i] * weights[j] * abs_jacobian_local_ij)
            linf_error = @. max(linf_error, abs(diff))
            total_volume += weights[i] * weights[j] * abs_jacobian_local_ij
        end
    end

    # For L2 error, divide by total volume
    l2_error = @. sqrt(l2_error / total_volume)

    return l2_error, linf_error
end

# Since the reduction on the GPU is parallel, the order of summation differs from the
# serial CPU version above. Thus, the L2 errors can differ by round-off.
function calc_error_norms(func, backend::Backend, u, t, analyzer,
                          mesh::Union{StructuredMesh{2}, StructuredMeshView{2},
                                      UnstructuredMesh2D,
                                      P4estMesh{2}, P4estMeshView{2},
                                      T8codeMesh{2}},
                          equations,
                          initial_condition, dg::DGSEM, cache, cache_analysis)
    l2_error, linf_error, total_volume = calc_error_norms_local(func, backend, u, t,
                                                                analyzer, mesh,
                                                                equations,
                                                                initial_condition, dg,
                                                                cache)

    # For L2 error, divide by total volume
    l2_error = @. sqrt(l2_error / total_volume)

    return l2_error, linf_error
end

# Compute the error norms of all elements of this MPI rank in parallel.
# Used by the serial version above and reduced over all MPI ranks in the parallel version.
function calc_error_norms_local(func, backend::Backend, u, t, analyzer,
                                mesh::Union{StructuredMesh{2}, StructuredMeshView{2},
                                            UnstructuredMesh2D,
                                            P4estMesh{2}, P4estMeshView{2},
                                            T8codeMesh{2}},
                                equations, initial_condition, dg::DGSEM, cache)
    @unpack vandermonde, weights = analyzer
    @unpack node_coordinates, inverse_jacobian = cache.elements
    # `nothing` if the equations do not have auxiliary variables
    aux = get_aux_vars(cache)

    n_nodes = nnodes(dg)
    n_nodes_analysis = nnodes(analyzer)
    n_elements = nelements(dg, cache)

    # Set up data structures
    u_node_type = SVector{nvariables(equations), eltype(u)}
    u0 = zero(u_node_type)
    x0 = zero(SVector{ndims(equations), eltype(node_coordinates)})
    aux_types = aux_vars_type(aux, equations)
    aux0 = map(zero, aux_types)
    error0 = zero_return_type(func, u_node_type, aux_types..., typeof(equations))
    volume0 = zero(eltype(weights)) * zero(eltype(inverse_jacobian))
    init = neutral = pack_error_norms(error0, error0, volume0)

    # Parallelize over all analysis nodes of all elements
    n_analysis_nodes = n_nodes_analysis^2 * n_elements
    reduced = mapreduce_accelerated(reduce_error_norms, 1:n_analysis_nodes, backend;
                                    init, neutral) do index
        # Compute i,j,element indices from overall node index
        rest, i = divrem(index - 1, n_nodes_analysis)
        element, j = divrem(rest, n_nodes_analysis)
        i += 1
        j += 1
        element += 1

        u_local = u0
        x_local = x0
        aux_local = aux0
        jacobian_local = zero(eltype(inverse_jacobian))
        for jj in 1:n_nodes, ii in 1:n_nodes
            factor = vandermonde[j, jj] * vandermonde[i, ii]
            u_local += factor * get_node_vars(u, equations, dg, ii, jj, element)
            x_local += factor *
                       get_node_coords(node_coordinates, equations, dg, ii, jj, element)
            if aux !== nothing
                aux_local = aux_local .+
                            factor .* get_aux_node_vars(aux, equations, dg, ii, jj,
                                              element)
            end
            jacobian_local += factor * inv(inverse_jacobian[ii, jj, element])
        end

        # Calculate errors at the analysis node
        u_exact = initial_condition(x_local, t, equations)
        diff = func(u_exact, aux_local..., equations) -
               func(u_local, aux_local..., equations)
        # We take absolute value as we need the Jacobian here for the volume calculation
        volume_node = weights[i] * weights[j] * abs(jacobian_local)

        return pack_error_norms(diff .^ 2 * volume_node, abs.(diff), volume_node)
    end

    return unpack_error_norms(reduced)
end

# Use quadrature to numerically integrate a single element.
# We do not multiply by the Jacobian to stay in reference space.
# This avoids the need to divide the RHS of the DG scheme by the Jacobian when computing
# the time derivative of entropy, see `entropy_change_reference_element`.
Base.@propagate_inbounds function integrate_reference_element(func::Func, u, element,
                                                              ::Type{<:AbstractTensorProductMesh{2}},
                                                              equations, dg::DGSEM,
                                                              cache,
                                                              args...) where {Func}
    @unpack weights = dg.basis

    # Initialize integral with zeros of the right shape
    element_integral = zero(func(u, 1, 1, element, equations, dg, args...))

    for j in eachnode(dg), i in eachnode(dg)
        element_integral += weights[i] * weights[j] *
                            func(u, i, j, element, equations, dg, args...)
    end

    return element_integral
end

# Calculate ∫_e (∂S/∂u ⋅ ∂u/∂t) dΩ_e where the result on element 'e' is kept in reference space
# Note that ∂S/∂u = w(u) with entropy variables w
Base.@propagate_inbounds function entropy_change_reference_element(du, u, element,
                                                                   MeshT::Type{<:AbstractTensorProductMesh{2}},
                                                                   equations, dg::DGSEM,
                                                                   cache, args...)
    # Not a `do` block since `Base.@propagate_inbounds` cannot be applied to it
    Base.@propagate_inbounds function integrand(u, i, j, element, equations, dg, du)
        u_node = get_node_vars(u, equations, dg, i, j, element)
        du_node = get_node_vars(du, equations, dg, i, j, element)

        return dot(cons2entropy(u_node, equations), du_node)
    end

    return integrate_reference_element(integrand, u, element, MeshT, equations, dg,
                                       cache, du)
end

# calculate surface integral of func(u, equations) * normal on the reference element.
Base.@propagate_inbounds function surface_integral_reference_element(func::Func, u,
                                                                     element,
                                                                     ::Type{<:TreeMesh{2}},
                                                                     equations,
                                                                     dg::DGSEM,
                                                                     cache,
                                                                     args...) where {Func}
    @unpack weights = dg.basis

    u_tmp = get_node_vars(u, equations, dg, 1, 1, element)
    surface_integral = zero(func(u_tmp, 1, equations))
    for i in eachnode(dg)
        # integrate along x direction, normal in y (2) direction
        u_bottom = get_node_vars(u, equations, dg, i, 1, element)
        u_top = get_node_vars(u, equations, dg, i, nnodes(dg), element)

        surface_integral += weights[i] *
                            (func(u_top, 2, equations) - func(u_bottom, 2, equations))

        # integrate along y direction, normal in x (1) direction
        u_left = get_node_vars(u, equations, dg, 1, i, element)
        u_right = get_node_vars(u, equations, dg, nnodes(dg), i, element)

        surface_integral += weights[i] *
                            (func(u_right, 1, equations) - func(u_left, 1, equations))
    end

    return surface_integral
end

# calculate surface integral of func(u, normal_direction, equations) * normal on the reference element.
# Note: `get_normal_direction` already returns an outward-pointing normal for all directions,
# thus no +- flips are needed here.
Base.@propagate_inbounds function surface_integral_reference_element(func::Func, u,
                                                                     element,
                                                                     ::Type{<:Union{StructuredMesh{2},
                                                                                    StructuredMeshView{2},
                                                                                    UnstructuredMesh2D,
                                                                                    P4estMesh{2},
                                                                                    T8codeMesh{2}}},
                                                                     equations,
                                                                     dg::DGSEM,
                                                                     cache,
                                                                     args...) where {Func}
    @unpack contravariant_vectors = cache.elements
    @unpack weights = dg.basis

    # Construct zero of right shape:
    # Evaluate `func` at actual quadrature node and normal direction
    u_tmp = get_node_vars(u, equations, dg, 1, 1, element)
    normal_direction = get_normal_direction(1, contravariant_vectors,
                                            1, 1, element)
    surface_integral = zero(func(u_tmp, normal_direction, equations))

    # Direction 1: face at i = 1 (x_min)
    for j in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, 1, j, element)
        normal_direction = get_normal_direction(1, contravariant_vectors,
                                                1, j, element)
        surface_integral += weights[j] * func(u_node, normal_direction, equations)
    end

    # Direction 2: face at i = nnodes(dg) (x_max)
    for j in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, nnodes(dg), j, element)
        normal_direction = get_normal_direction(2, contravariant_vectors,
                                                nnodes(dg), j, element)
        surface_integral += weights[j] * func(u_node, normal_direction, equations)
    end

    # Direction 3: face at j = 1 (y_min)
    for i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, 1, element)
        normal_direction = get_normal_direction(3, contravariant_vectors,
                                                i, 1, element)
        surface_integral += weights[i] * func(u_node, normal_direction, equations)
    end

    # Direction 4: face at j = nnodes(dg) (y_max)
    for i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, nnodes(dg), element)
        normal_direction = get_normal_direction(4, contravariant_vectors,
                                                i, nnodes(dg), element)
        surface_integral += weights[i] * func(u_node, normal_direction, equations)
    end

    return surface_integral
end

function integrate_via_indices(func::Func, u,
                               mesh::TreeMesh{2}, equations, dg::DGSEM, cache,
                               args...; normalize = true) where {Func}
    @unpack weights = dg.basis

    # Initialize integral with zeros of the right shape
    integral = zero(func(u, 1, 1, 1, equations, dg, args...))

    # Use quadrature to numerically integrate over entire domain
    @batch reduction=(+, integral) for element in eachelement(dg, cache)
        volume_jacobian_ = volume_jacobian(element, mesh, cache)
        for j in eachnode(dg), i in eachnode(dg)
            integral += volume_jacobian_ * weights[i] * weights[j] *
                        func(u, i, j, element, equations, dg, args...)
        end
    end

    # Normalize with total volume
    if normalize
        integral = integral / total_volume(mesh)
    end

    return integral
end

function integrate_via_indices(func::Func, u,
                               mesh::Union{StructuredMesh{2}, StructuredMeshView{2},
                                           UnstructuredMesh2D,
                                           P4estMesh{2}, P4estMeshView{2},
                                           T8codeMesh{2}},
                               equations, dg::DGSEM, cache,
                               args...; normalize = true) where {Func}
    return integrate_via_indices(func, trixi_backend(u), u, mesh, equations, dg, cache,
                                 args...; normalize = normalize)
end

function integrate_via_indices(func::Func, ::Nothing, u,
                               mesh::Union{StructuredMesh{2}, StructuredMeshView{2},
                                           UnstructuredMesh2D,
                                           P4estMesh{2}, P4estMeshView{2},
                                           T8codeMesh{2}},
                               equations, dg::DGSEM, cache,
                               args...; normalize = true) where {Func}
    @unpack weights = dg.basis
    @unpack inverse_jacobian = cache.elements

    # Initialize integral with zeros of the right shape
    integral = zero(func(u, 1, 1, 1, equations, dg, args...))
    total_volume = zero(eltype(weights)) * zero(eltype(inverse_jacobian))

    # Use quadrature to numerically integrate over entire domain
    @batch reduction=((+, integral), (+, total_volume)) for element in eachelement(dg,
                                                                                   cache)
        for j in eachnode(dg), i in eachnode(dg)
            volume_jacobian = abs(inv(inverse_jacobian[i, j, element]))
            integral += volume_jacobian * weights[i] * weights[j] *
                        func(u, i, j, element, equations, dg, args...)
            total_volume += volume_jacobian * weights[i] * weights[j]
        end
    end

    # Normalize with total volume
    if normalize
        integral = integral / total_volume
    end

    return integral
end

function integrate_via_indices(func::Func, backend::Backend, u,
                               mesh::Union{StructuredMesh{2}, StructuredMeshView{2},
                                           UnstructuredMesh2D,
                                           P4estMesh{2}, P4estMeshView{2},
                                           T8codeMesh{2}},
                               equations, dg::DGSEM, cache,
                               args...; normalize = true) where {Func}
    @unpack weights = dg.basis
    @unpack inverse_jacobian = cache.elements

    function local_plus((integral, total_volume), (integral_element, volume_element))
        return (integral + integral_element, total_volume + volume_element)
    end

    # `func(u, 1,1,1, equations, dg, args...)` might access GPU memory
    # so we have to rely on the compiler to correctly infer the type of the integral here.
    # TODO: Technically we need device_promote_op here that "infers" the function within the context of the GPU.
    integral0 = zero_return_type(func, typeof(u), Int, Int, Int, typeof(equations),
                                 typeof(dg), map(typeof, args)...)
    volume0 = zero(eltype(weights)) * zero(eltype(inverse_jacobian))
    init = neutral = (integral0, volume0)

    # Use quadrature to numerically integrate over entire domain
    num_elements = nelements(dg, cache)
    integral, total_volume = mapreduce_accelerated(local_plus, 1:num_elements,
                                                   backend; init,
                                                   neutral) do element
        # Initialize integral with zeros of the right shape
        local_integral, local_total_volume = neutral

        for j in eachnode(dg), i in eachnode(dg)
            volume_jacobian = abs(inv(inverse_jacobian[i, j, element]))
            local_integral += volume_jacobian * weights[i] * weights[j] *
                              func(u, i, j, element, equations, dg, args...)
            local_total_volume += volume_jacobian * weights[i] * weights[j]
        end

        return (local_integral, local_total_volume)
    end

    # Normalize with total volume
    if normalize
        integral = integral / total_volume
    end

    return integral
end

function integrate(func::Func, u,
                   mesh::Union{TreeMesh{2}, StructuredMesh{2}, StructuredMeshView{2},
                               UnstructuredMesh2D, P4estMesh{2}, P4estMeshView{2},
                               T8codeMesh{2}},
                   equations, dg::Union{DGSEM, FDSBP}, cache;
                   normalize = true) where {Func}
    # `nothing` if the equations do not have auxiliary variables
    aux = get_aux_vars(cache)
    integrate_via_indices(u, mesh, equations, dg, cache, aux;
                          normalize = normalize) do u, i, j, element,
                                                    equations, dg, aux
        u_local = get_node_vars(u, equations, dg, i, j, element)
        aux_local = get_aux_node_vars(aux, equations, dg, i, j, element)
        return func(u_local, aux_local..., equations)
    end
end

function integrate(func::Func, u,
                   mesh::Union{TreeMesh{2}, P4estMesh{2}},
                   equations, equations_parabolic, dg::DGSEM,
                   cache, cache_parabolic; normalize = true) where {Func}
    gradients_x, gradients_y = cache_parabolic.parabolic_container.gradients
    integrate_via_indices(u, mesh, equations, dg, cache;
                          normalize = normalize) do u, i, j, element, equations, dg
        u_local = get_node_vars(u, equations, dg, i, j, element)
        gradients_1_local = get_node_vars(gradients_x, equations_parabolic, dg, i, j,
                                          element)
        gradients_2_local = get_node_vars(gradients_y, equations_parabolic, dg, i, j,
                                          element)
        return func(u_local, (gradients_1_local, gradients_2_local),
                    equations_parabolic)
    end
end

function analyze(::typeof(entropy_timederivative), du, u, t,
                 mesh::Union{TreeMesh{2}, StructuredMesh{2}, StructuredMeshView{2},
                             UnstructuredMesh2D, P4estMesh{2}, T8codeMesh{2}},
                 equations, dg::Union{DGSEM, FDSBP}, cache)
    # `nothing` if the equations do not have auxiliary variables
    aux = get_aux_vars(cache)
    # Calculate ∫(∂S/∂u ⋅ ∂u/∂t)dΩ
    integrate_via_indices(u, mesh, equations, dg, cache,
                          du, aux) do u, i, j, element, equations, dg, du, aux
        u_node = get_node_vars(u, equations, dg, i, j, element)
        du_node = get_node_vars(du, equations, dg, i, j, element)
        aux_node = get_aux_node_vars(aux, equations, dg, i, j, element)
        return dot(cons2entropy(u_node, aux_node..., equations), du_node)
    end
end

function analyze(::Val{:l2_divb}, du, u, t,
                 mesh::TreeMesh{2},
                 equations, dg::DGSEM, cache)
    integrate_via_indices(u, mesh, equations, dg, cache, cache,
                          dg.basis.derivative_matrix) do u, i, j, element, equations,
                                                         dg, cache, derivative_matrix
        divb = zero(eltype(u))
        for k in eachnode(dg)
            u_kj = get_node_vars(u, equations, dg, k, j, element)
            u_ik = get_node_vars(u, equations, dg, i, k, element)

            B1_kj, _, _ = magnetic_field(u_kj, equations)
            _, B2_ik, _ = magnetic_field(u_ik, equations)

            divb += (derivative_matrix[i, k] * B1_kj +
                     derivative_matrix[j, k] * B2_ik)
        end
        divb *= cache.elements.inverse_jacobian[element]
        return divb^2
    end |> sqrt
end

function analyze(::Val{:l2_divb}, du, u, t,
                 mesh::Union{StructuredMesh{2}, UnstructuredMesh2D, P4estMesh{2},
                             T8codeMesh{2}},
                 equations, dg::DGSEM, cache)
    @unpack contravariant_vectors, inverse_jacobian = cache.elements
    integrate_via_indices(u, mesh, equations, dg, cache, cache,
                          dg.basis.derivative_matrix) do u, i, j, element, equations,
                                                         dg, cache, derivative_matrix
        divb = zero(eltype(u))
        # Get the contravariant vectors Ja^1 and Ja^2
        Ja11, Ja12 = get_contravariant_vector(1, contravariant_vectors, i, j, element)
        Ja21, Ja22 = get_contravariant_vector(2, contravariant_vectors, i, j, element)
        # Compute the transformed divergence
        for k in eachnode(dg)
            u_kj = get_node_vars(u, equations, dg, k, j, element)
            u_ik = get_node_vars(u, equations, dg, i, k, element)

            B1_kj, B2_kj, _ = magnetic_field(u_kj, equations)
            B1_ik, B2_ik, _ = magnetic_field(u_ik, equations)

            divb += (derivative_matrix[i, k] *
                     (Ja11 * B1_kj + Ja12 * B2_kj) +
                     derivative_matrix[j, k] *
                     (Ja21 * B1_ik + Ja22 * B2_ik))
        end
        divb *= inverse_jacobian[i, j, element]
        return divb^2
    end |> sqrt
end

function analyze(::Val{:linf_divb}, du, u, t,
                 mesh::TreeMesh{2},
                 equations, dg::DGSEM, cache)
    @unpack derivative_matrix, weights = dg.basis

    # integrate over all elements to get the divergence-free condition errors
    linf_divb = zero(eltype(u))
    @batch reduction=(max, linf_divb) for element in eachelement(dg, cache)
        for j in eachnode(dg), i in eachnode(dg)
            divb = zero(eltype(u))
            for k in eachnode(dg)
                u_kj = get_node_vars(u, equations, dg, k, j, element)
                u_ik = get_node_vars(u, equations, dg, i, k, element)

                B1_kj, _, _ = magnetic_field(u_kj, equations)
                _, B2_ik, _ = magnetic_field(u_ik, equations)

                divb += (derivative_matrix[i, k] * B1_kj +
                         derivative_matrix[j, k] * B2_ik)
            end
            divb *= cache.elements.inverse_jacobian[element]
            linf_divb = max(linf_divb, abs(divb))
        end
    end
    if mpi_isparallel()
        # Base.max instead of max needed, see comment in src/auxiliary/math.jl
        linf_divb = MPI.Allreduce!(Ref(linf_divb), Base.max, mpi_comm())[]
    end

    return linf_divb
end

function analyze(::Val{:linf_divb}, du, u, t,
                 mesh::Union{StructuredMesh{2}, UnstructuredMesh2D, P4estMesh{2},
                             T8codeMesh{2}},
                 equations, dg::DGSEM, cache)
    @unpack derivative_matrix, weights = dg.basis
    @unpack contravariant_vectors, inverse_jacobian = cache.elements

    # integrate over all elements to get the divergence-free condition errors
    linf_divb = zero(eltype(u))
    @batch reduction=(max, linf_divb) for element in eachelement(dg, cache)
        for j in eachnode(dg), i in eachnode(dg)
            divb = zero(eltype(u))
            # Get the contravariant vectors Ja^1 and Ja^2
            Ja11, Ja12 = get_contravariant_vector(1, contravariant_vectors,
                                                  i, j, element)
            Ja21, Ja22 = get_contravariant_vector(2, contravariant_vectors,
                                                  i, j, element)
            # Compute the transformed divergence
            for k in eachnode(dg)
                u_kj = get_node_vars(u, equations, dg, k, j, element)
                u_ik = get_node_vars(u, equations, dg, i, k, element)

                B1_kj, B2_kj, _ = magnetic_field(u_kj, equations)
                B1_ik, B2_ik, _ = magnetic_field(u_ik, equations)

                divb += (derivative_matrix[i, k] *
                         (Ja11 * B1_kj + Ja12 * B2_kj) +
                         derivative_matrix[j, k] *
                         (Ja21 * B1_ik + Ja22 * B2_ik))
            end
            divb *= inverse_jacobian[i, j, element]
            linf_divb = max(linf_divb, abs(divb))
        end
    end
    if mpi_isparallel()
        # Base.max instead of max needed, see comment in src/auxiliary/math.jl
        linf_divb = MPI.Allreduce!(Ref(linf_divb), Base.max, mpi_comm())[]
    end

    return linf_divb
end
end # @muladd
