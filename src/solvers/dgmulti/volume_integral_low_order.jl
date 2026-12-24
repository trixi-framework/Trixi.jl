# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# Algebraic low order method on the nodes of diagonal-norm SBP operators (`DGMultiSBP`,
# e.g., traditional SBP operators with LGL-type nodes). It is used as the low order part
# of shock capturing (`VolumeIntegralShockCapturingHG`) and as the entropy stable volume
# integral of entropy correction (`VolumeIntegralAdaptive` with
# `IndicatorEntropyCorrection`).
#
# Unlike the `GaussSBP` version in `shock_capturing.jl`, the solution lives at nodes that
# include the face nodes (at positions `rd.Fmask`), so no entropy projection is needed.
# Only the skew-symmetric parts of the sparse low order operators enter the volume
# integral; the boundary terms are accounted for by the surface integral, as for flux
# differencing with `Qrst_skew`.

# Creates the sparse low order SBP operators and their joint sparsity pattern. The kernel
# below additionally reads `cache.dxidxhatj` and `cache.du_local_threaded`, which the
# caches of flux differencing solvers (`DGMultiFluxDiffSBP`) provide.
function create_cache_volume_integral(mesh::DGMultiMesh{NDIMS}, equations,
                                      volume_integral::Union{VolumeIntegralShockCapturingHGType,
                                                             VolumeIntegralPureLGLFiniteVolume},
                                      dg::DGMultiSBP, cache_containers,
                                      uEltype) where {NDIMS}
    element_to_element_connectivity = build_element_to_element_connectivity(mesh, dg)

    # create skew-symmetric parts of sparse hybridized operators for low order scheme.
    sparse_SBP_operators, _ = StartUpDG.sparse_low_order_SBP_operators(dg.basis)
    sparse_SBP_operators = map(Q -> 0.5f0 * (Q - Q'), sparse_SBP_operators)

    # Find the joint sparsity pattern of the entire matrix. We store the sparsity pattern as
    # an adjoint for faster iteration through the rows.
    sparsity_pattern = sum(map(Q -> abs.(Q)', sparse_SBP_operators)) .> 100 * eps()
    sparse_operator_entries = get_sparse_operator_entries(sparse_SBP_operators,
                                                          sparsity_pattern)

    # inverse quadrature weights, i.e., the inverse of the diagonal mass matrix
    inv_wq = inv.(dg.basis.wq)

    return (; sparse_SBP_operators, sparsity_pattern, sparse_operator_entries,
            element_to_element_connectivity, inv_wq)
end

# Calculates the volume integral corresponding to the algebraic low order method.
function volume_integral_kernel!(du, u, element, mesh::DGMultiMesh,
                                 have_nonconservative_terms::False, equations,
                                 volume_integral::VolumeIntegralPureLGLFiniteVolume,
                                 dg::DGMultiSBP, cache, alpha = true)
    (; volume_flux_fv) = volume_integral

    (; inv_wq) = cache

    du_local = cache.du_local_threaded[Threads.threadid()]
    fill!(du_local, zero(eltype(du_local)))

    u_local = view(u, :, element)
    low_order_flux_differencing!(du_local, u_local, element, mesh, equations,
                                 volume_flux_fv, cache)

    for i in eachindex(du_local)
        du[i, element] = du[i, element] + alpha * du_local[i] * inv_wq[i]
    end

    return nothing
end
end # @muladd
