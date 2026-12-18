# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

function calc_error_norms(func, u, t, analyzer,
                          mesh::Union{P4estMeshParallel{3}, T8codeMeshParallel{3}},
                          equations,
                          initial_condition, dg::DGSEM, cache, cache_analysis)
    return calc_error_norms(func, trixi_backend(u), u, t, analyzer, mesh, equations,
                            initial_condition, dg, cache, cache_analysis)
end

function calc_error_norms(func::Func, ::Nothing, u, t, analyzer,
                          mesh::Union{P4estMeshParallel{3}, T8codeMeshParallel{3}},
                          equations,
                          initial_condition, dg::DGSEM, cache,
                          cache_analysis) where {Func}
    @unpack vandermonde, weights = analyzer
    @unpack node_coordinates, inverse_jacobian = cache.elements
    @unpack u_local, u_tmp1, u_tmp2, x_local, x_tmp1, x_tmp2, jacobian_local, jacobian_tmp1, jacobian_tmp2 = cache_analysis
    @unpack aux_local, aux_tmp1, aux_tmp2 = cache_analysis
    # `nothing` if the equations do not have auxiliary variables
    aux = get_aux_vars(cache)

    # Set up data structures
    if aux === nothing
        aux_types = ()
    else
        aux_types = (SVector{nauxvariables(equations), eltype(aux)},)
    end
    l2_error = zero_return_type(func, SVector{nvariables(equations), eltype(u)},
                                aux_types..., typeof(equations))
    linf_error = copy(l2_error)
    volume = zero(eltype(weights)) * zero(eltype(inverse_jacobian))

    # Iterate over all elements for error calculations
    for element in eachelement(dg, cache)
        # Interpolate solution and node locations to analysis nodes
        multiply_dimensionwise!(u_local, vandermonde, view(u, :, :, :, :, element),
                                u_tmp1, u_tmp2)
        multiply_dimensionwise!(x_local, vandermonde,
                                view(node_coordinates, :, :, :, :, element), x_tmp1,
                                x_tmp2)
        multiply_scalar_dimensionwise!(jacobian_local, vandermonde,
                                       inv.(view(inverse_jacobian, :, :, :, element)),
                                       jacobian_tmp1, jacobian_tmp2)
        if aux !== nothing
            multiply_dimensionwise!(aux_local, vandermonde,
                                    view(aux, :, :, :, :, element), aux_tmp1, aux_tmp2)
        end

        # Calculate errors at each analysis node
        for k in eachnode(analyzer), j in eachnode(analyzer), i in eachnode(analyzer)
            u_exact = initial_condition(get_node_coords(x_local, equations, dg, i, j,
                                                        k), t, equations)
            aux_node = get_aux_node_vars(aux_local, equations, dg, i, j, k)
            diff = func(u_exact, aux_node..., equations) -
                   func(get_node_vars(u_local, equations, dg, i, j, k),
                        aux_node..., equations)
            # We take absolute value as we need the Jacobian here for the volume calculation
            abs_jacobian_local_ijk = abs(jacobian_local[i, j, k])

            l2_error += diff .^ 2 *
                        (weights[i] * weights[j] * weights[k] * abs_jacobian_local_ijk)
            linf_error = @. max(linf_error, abs(diff))
            volume += weights[i] * weights[j] * weights[k] * abs_jacobian_local_ijk
        end
    end

    return reduce_error_norms_mpi(l2_error, linf_error, volume)
end

# GPU version: first, reduce over the elements of this MPI rank, then over all MPI ranks
function calc_error_norms(func, backend::Backend, u, t, analyzer,
                          mesh::Union{P4estMeshParallel{3}, T8codeMeshParallel{3}},
                          equations,
                          initial_condition, dg::DGSEM, cache, cache_analysis)
    l2_error, linf_error, volume = calc_error_norms_local(func, backend, u, t, analyzer,
                                                          mesh, equations,
                                                          initial_condition, dg, cache)

    return reduce_error_norms_mpi(l2_error, linf_error, volume)
end

function integrate_via_indices(func::Func, backend::Nothing, u,
                               mesh::Union{P4estMeshParallel{3}, T8codeMeshParallel{3}},
                               equations,
                               dg::DGSEM, cache, args...; normalize = true) where {Func}
    @unpack weights = dg.basis
    @unpack inverse_jacobian = cache.elements

    # Initialize integral with zeros of the right shape
    integral = zero_return_type(func, typeof(u), Int, Int, Int, Int,
                                typeof(equations), typeof(dg), map(typeof, args)...)
    volume = zero(eltype(weights)) * zero(eltype(inverse_jacobian))

    # Use quadrature to numerically integrate over entire domain
    @batch reduction=((+, integral), (+, volume)) for element in eachelement(dg, cache)
        for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
            volume_jacobian = abs(inv(inverse_jacobian[i, j, k, element]))
            integral += volume_jacobian * weights[i] * weights[j] * weights[k] *
                        func(u, i, j, k, element, equations, dg, args...)
            volume += volume_jacobian * weights[i] * weights[j] * weights[k]
        end
    end

    return reduce_integral_and_volume_mpi(integral, volume, normalize)
end

function integrate_via_indices(func::Func, backend::Backend, u,
                               mesh::Union{P4estMeshParallel{3}, T8codeMeshParallel{3}},
                               equations,
                               dg::DGSEM, cache, args...; normalize = true) where {Func}
    @unpack weights = dg.basis
    @unpack inverse_jacobian = cache.elements

    function local_plus((integral, total_volume), (integral_element, volume_element))
        return (integral + integral_element, total_volume + volume_element)
    end

    # `func(u, 1,1,1,1, equations, dg, args...)` might access GPU memory
    # so we have to rely on the compiler to correctly infer the type of the integral here.
    # TODO: Technically we need device_promote_op here that "infers" the function within the context of the GPU.
    integral0 = zero_return_type(func, typeof(u), Int, Int, Int, Int,
                                 typeof(equations), typeof(dg),
                                 map(typeof, args)...)
    volume0 = zero(eltype(weights)) * zero(eltype(inverse_jacobian))
    init = neutral = (integral0, volume0)

    # Use quadrature to numerically integrate over entire domain
    num_elements = nelements(dg, cache)
    integral, volume = mapreduce_accelerated(local_plus, 1:num_elements,
                                             backend; init,
                                             neutral) do element
        # Initialize integral with zeros of the right shape
        local_integral, local_total_volume = neutral

        for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
            volume_jacobian = abs(inv(inverse_jacobian[i, j, k, element]))
            local_integral += volume_jacobian * weights[i] * weights[j] * weights[k] *
                              func(u, i, j, k, element, equations, dg, args...)
            local_total_volume += volume_jacobian * weights[i] * weights[j] * weights[k]
        end

        return (local_integral, local_total_volume)
    end

    return reduce_integral_and_volume_mpi(integral, volume, normalize)
end
end # @muladd
