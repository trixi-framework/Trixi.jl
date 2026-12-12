# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# everything related to a DG semidiscretization in 3D,
# currently limited to Lobatto-Legendre nodes

function create_f_threaded(mesh::AbstractTensorProductMesh{3}, equations,
                           dg::DG, uEltype)
    A4d = Array{uEltype, 4}

    f1_L_threaded = A4d[A4d(undef, nvariables(equations),
                            nnodes(dg) + 1, nnodes(dg), nnodes(dg))
                        for _ in 1:Threads.maxthreadid()]
    f1_R_threaded = A4d[A4d(undef, nvariables(equations),
                            nnodes(dg) + 1, nnodes(dg), nnodes(dg))
                        for _ in 1:Threads.maxthreadid()]
    f2_L_threaded = A4d[A4d(undef, nvariables(equations),
                            nnodes(dg), nnodes(dg) + 1, nnodes(dg))
                        for _ in 1:Threads.maxthreadid()]
    f2_R_threaded = A4d[A4d(undef, nvariables(equations),
                            nnodes(dg), nnodes(dg) + 1, nnodes(dg))
                        for _ in 1:Threads.maxthreadid()]
    f3_L_threaded = A4d[A4d(undef, nvariables(equations),
                            nnodes(dg), nnodes(dg), nnodes(dg) + 1)
                        for _ in 1:Threads.maxthreadid()]
    f3_R_threaded = A4d[A4d(undef, nvariables(equations),
                            nnodes(dg), nnodes(dg), nnodes(dg) + 1)
                        for _ in 1:Threads.maxthreadid()]

    @threaded for t in eachindex(f1_L_threaded)
        f1_L_threaded[t][:, 1, :, :] .= zero(uEltype)
        f1_R_threaded[t][:, 1, :, :] .= zero(uEltype)
        f1_L_threaded[t][:, nnodes(dg) + 1, :, :] .= zero(uEltype)
        f1_R_threaded[t][:, nnodes(dg) + 1, :, :] .= zero(uEltype)

        f2_L_threaded[t][:, :, 1, :] .= zero(uEltype)
        f2_R_threaded[t][:, :, 1, :] .= zero(uEltype)
        f2_L_threaded[t][:, :, nnodes(dg) + 1, :] .= zero(uEltype)
        f2_R_threaded[t][:, :, nnodes(dg) + 1, :] .= zero(uEltype)

        f3_L_threaded[t][:, :, :, 1] .= zero(uEltype)
        f3_R_threaded[t][:, :, :, 1] .= zero(uEltype)
        f3_L_threaded[t][:, :, :, nnodes(dg) + 1] .= zero(uEltype)
        f3_R_threaded[t][:, :, :, nnodes(dg) + 1] .= zero(uEltype)
    end

    return f1_L_threaded, f1_R_threaded,
           f2_L_threaded, f2_R_threaded,
           f3_L_threaded, f3_R_threaded
end

# Check whether the thread-local buffers created by `create_f_threaded` have the axes
# we assume in the inner loops of Trixi.jl.
function check_axes_f_threaded(f1_L_threaded, f1_R_threaded,
                               f2_L_threaded, f2_R_threaded,
                               f3_L_threaded, f3_R_threaded,
                               mesh::AbstractTensorProductMesh{3}, equations, dg::DG)
    f1_axes = (eachvariable(equations),
               Base.OneTo(nnodes(dg) + 1), eachnode(dg), eachnode(dg))
    f2_axes = (eachvariable(equations),
               eachnode(dg), Base.OneTo(nnodes(dg) + 1), eachnode(dg))
    f3_axes = (eachvariable(equations),
               eachnode(dg), eachnode(dg), Base.OneTo(nnodes(dg) + 1))
    check_axes_threaded(f1_L_threaded, f1_axes)
    check_axes_threaded(f1_R_threaded, f1_axes)
    check_axes_threaded(f2_L_threaded, f2_axes)
    check_axes_threaded(f2_R_threaded, f2_axes)
    check_axes_threaded(f3_L_threaded, f3_axes)
    check_axes_threaded(f3_R_threaded, f3_axes)

    return nothing
end

# Preallocated storage for the finite volume fluxes on the subcells, called from
# `create_cache_volume_integral` of subcell-based volume integrals
# (`AbstractVolumeIntegralSubcell`).
function create_cache_subcell_fv(mesh::TreeMesh{3}, equations,
                                 dg::DG, cache_containers, uEltype)
    fstar1_L_threaded, fstar1_R_threaded,
    fstar2_L_threaded, fstar2_R_threaded,
    fstar3_L_threaded, fstar3_R_threaded = create_f_threaded(mesh, equations, dg,
                                                             uEltype)

    return (; fstar1_L_threaded, fstar1_R_threaded,
            fstar2_L_threaded, fstar2_R_threaded,
            fstar3_L_threaded, fstar3_R_threaded)
end

# Check whether the storage created by `create_cache_subcell_fv` has the axes we
# assume in the inner loops of Trixi.jl.
function check_axes_subcell_fv(mesh::TreeMesh{3}, equations, dg::DG, cache)
    check_axes_f_threaded(cache.fstar1_L_threaded, cache.fstar1_R_threaded,
                          cache.fstar2_L_threaded, cache.fstar2_R_threaded,
                          cache.fstar3_L_threaded, cache.fstar3_R_threaded,
                          mesh, equations, dg)

    return nothing
end

# The methods below are specialized on the mortar type
# and called from `create_cache_hyperbolic`.
function create_cache_mortar(mesh::TreeMesh{3}, equations,
                             mortar_l2::LobattoLegendreMortarL2, uEltype)
    A3d = Array{uEltype, 3}
    fstar_primary_upper_left_threaded = A3d[A3d(undef, nvariables(equations),
                                                nnodes(mortar_l2),
                                                nnodes(mortar_l2))
                                            for _ in 1:Threads.maxthreadid()]
    fstar_primary_upper_right_threaded = A3d[A3d(undef, nvariables(equations),
                                                 nnodes(mortar_l2),
                                                 nnodes(mortar_l2))
                                             for _ in 1:Threads.maxthreadid()]
    fstar_primary_lower_left_threaded = A3d[A3d(undef, nvariables(equations),
                                                nnodes(mortar_l2),
                                                nnodes(mortar_l2))
                                            for _ in 1:Threads.maxthreadid()]
    fstar_primary_lower_right_threaded = A3d[A3d(undef, nvariables(equations),
                                                 nnodes(mortar_l2),
                                                 nnodes(mortar_l2))
                                             for _ in 1:Threads.maxthreadid()]
    fstar_secondary_upper_left_threaded = A3d[A3d(undef, nvariables(equations),
                                                  nnodes(mortar_l2),
                                                  nnodes(mortar_l2))
                                              for _ in 1:Threads.maxthreadid()]
    fstar_secondary_upper_right_threaded = A3d[A3d(undef, nvariables(equations),
                                                   nnodes(mortar_l2),
                                                   nnodes(mortar_l2))
                                               for _ in 1:Threads.maxthreadid()]
    fstar_secondary_lower_left_threaded = A3d[A3d(undef, nvariables(equations),
                                                  nnodes(mortar_l2),
                                                  nnodes(mortar_l2))
                                              for _ in 1:Threads.maxthreadid()]
    fstar_secondary_lower_right_threaded = A3d[A3d(undef, nvariables(equations),
                                                   nnodes(mortar_l2),
                                                   nnodes(mortar_l2))
                                               for _ in 1:Threads.maxthreadid()]
    fstar_tmp1_threaded = A3d[A3d(undef, nvariables(equations),
                                  nnodes(mortar_l2),
                                  nnodes(mortar_l2))
                              for _ in 1:Threads.maxthreadid()]

    cache = (; fstar_primary_upper_left_threaded, fstar_primary_upper_right_threaded,
             fstar_primary_lower_left_threaded, fstar_primary_lower_right_threaded,
             fstar_secondary_upper_left_threaded, fstar_secondary_upper_right_threaded,
             fstar_secondary_lower_left_threaded, fstar_secondary_lower_right_threaded,
             fstar_tmp1_threaded)

    return cache
end

#=
`weak_form_kernel!` is only implemented for conserved terms as
non-conservative terms should always be discretized in conjunction with a flux-splitting scheme,
see `flux_differencing_kernel!`.
This treatment is required to achieve, e.g., entropy-stability or well-balancedness.
See also https://github.com/trixi-framework/Trixi.jl/issues/1671#issuecomment-1765644064
=#
Base.@propagate_inbounds function weak_form_kernel!(du, u,
                                                    element, ::Type{<:TreeMesh{3}},
                                                    have_nonconservative_terms::False,
                                                    set_not_add, equations,
                                                    dg::DGSEM, cache, alpha = true)
    # true * [some floating point value] == [exactly the same floating point value]
    # This can (hopefully) be optimized away due to constant propagation.
    @unpack derivative_hat = dg.basis

    # If `set_not_add === True()`, the first contribution to each node overwrites `du`.
    # In this loop order, node `(1, 1, 1)` provides the first contribution to the
    # nodes `(ii, 1, 1)` (x direction), the nodes `(i, 1, 1)` provide the first
    # contributions to the nodes `(i, jj, 1)` with `jj > 1` (y direction), and the
    # nodes `(i, j, 1)` provide the first contributions to the nodes `(i, j, kk)` with
    # `kk > 1` (z direction).
    for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, j, k, element)

        flux1 = flux(u_node, 1, equations)
        set_not_add_x = set_not_add & (i == 1) & (j == 1) & (k == 1)
        for ii in eachnode(dg)
            multiply_set_or_add_to_node_vars!(du, alpha * derivative_hat[ii, i], flux1,
                                              set_not_add_x,
                                              equations, dg, ii, j, k, element)
        end

        flux2 = flux(u_node, 2, equations)
        set_not_add_y = set_not_add & (j == 1) & (k == 1)
        for jj in eachnode(dg)
            multiply_set_or_add_to_node_vars!(du, alpha * derivative_hat[jj, j], flux2,
                                              set_not_add_y & (jj > 1),
                                              equations, dg, i, jj, k, element)
        end

        flux3 = flux(u_node, 3, equations)
        for kk in eachnode(dg)
            multiply_set_or_add_to_node_vars!(du, alpha * derivative_hat[kk, k], flux3,
                                              set_not_add & (k == 1) & (kk > 1),
                                              equations, dg, i, j, kk, element)
        end
    end

    return nothing
end

Base.@propagate_inbounds function flux_differencing_kernel!(du, u, element,
                                                            ::Type{<:TreeMesh{3}},
                                                            have_nonconservative_terms::False,
                                                            set_not_add, equations,
                                                            volume_flux, dg::DGSEM,
                                                            cache, alpha = true)
    # true * [some floating point value] == [exactly the same floating point value]
    # This can (hopefully) be optimized away due to constant propagation.
    @unpack derivative_split = dg.basis

    # Calculate volume integral in one element
    for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, j, k, element)

        # All diagonal entries of `derivative_split` are zero. Thus, we can skip
        # the computation of the diagonal terms. In addition, we use the symmetry
        # of the `volume_flux` to save half of the possible two-point flux
        # computations.
        # If `set_not_add === True()`, the first contribution to each node overwrites
        # `du`. In this loop order, these are the contributions of the pairs
        # `((1, 1, 1), (ii, 1, 1))` to the nodes `(ii, 1, 1)` (x direction; the pair
        # with `ii = 2` for node `(1, 1, 1)`), of the pairs `((i, 1, 1), (i, jj, 1))`
        # to the nodes `(i, jj, 1)` with `jj > 1` (y direction), and of the pairs
        # `((i, j, 1), (i, j, kk))` to the nodes `(i, j, kk)` with `kk > 1`
        # (z direction).

        # x direction
        set_not_add_x = set_not_add & (i == 1) & (j == 1) & (k == 1)
        for ii in (i + 1):nnodes(dg)
            u_node_ii = get_node_vars(u, equations, dg, ii, j, k, element)
            flux1 = volume_flux(u_node, u_node_ii, 1, equations)
            multiply_set_or_add_to_node_vars!(du, alpha * derivative_split[i, ii],
                                              flux1,
                                              set_not_add_x & (ii == 2),
                                              equations, dg, i, j, k, element)
            multiply_set_or_add_to_node_vars!(du, alpha * derivative_split[ii, i],
                                              flux1,
                                              set_not_add_x,
                                              equations, dg, ii, j, k, element)
        end

        # y direction
        set_not_add_y = set_not_add & (j == 1) & (k == 1)
        for jj in (j + 1):nnodes(dg)
            u_node_jj = get_node_vars(u, equations, dg, i, jj, k, element)
            flux2 = volume_flux(u_node, u_node_jj, 2, equations)
            multiply_add_to_node_vars!(du, alpha * derivative_split[j, jj], flux2,
                                       equations, dg, i, j, k, element)
            multiply_set_or_add_to_node_vars!(du, alpha * derivative_split[jj, j],
                                              flux2,
                                              set_not_add_y,
                                              equations, dg, i, jj, k, element)
        end

        # z direction
        for kk in (k + 1):nnodes(dg)
            u_node_kk = get_node_vars(u, equations, dg, i, j, kk, element)
            flux3 = volume_flux(u_node, u_node_kk, 3, equations)
            multiply_add_to_node_vars!(du, alpha * derivative_split[k, kk], flux3,
                                       equations, dg, i, j, k, element)
            multiply_set_or_add_to_node_vars!(du, alpha * derivative_split[kk, k],
                                              flux3,
                                              set_not_add & (k == 1),
                                              equations, dg, i, j, kk, element)
        end
    end

    return nothing
end

Base.@propagate_inbounds function flux_differencing_kernel!(du, u, element,
                                                            MeshT::Type{<:TreeMesh{3}},
                                                            have_nonconservative_terms::True,
                                                            set_not_add, equations,
                                                            volume_flux, dg::DGSEM,
                                                            cache, alpha = true)
    # true * [some floating point value] == [exactly the same floating point value]
    # This can (hopefully) be optimized away due to constant propagation.
    @unpack derivative_split = dg.basis
    symmetric_flux, nonconservative_flux = volume_flux

    # Apply the symmetric flux as usual, overwriting `du` if `set_not_add === True()`
    flux_differencing_kernel!(du, u, element, MeshT, False(), set_not_add, equations,
                              symmetric_flux, dg, cache, alpha)

    # Calculate the remaining volume terms using the nonsymmetric generalized flux
    for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, j, k, element)

        # The diagonal terms are zero since the diagonal of `derivative_split`
        # is zero. We ignore this for now.

        # x direction
        integral_contribution = zero(u_node)
        for ii in eachnode(dg)
            u_node_ii = get_node_vars(u, equations, dg, ii, j, k, element)
            noncons_flux1 = nonconservative_flux(u_node, u_node_ii, 1, equations)
            integral_contribution = integral_contribution +
                                    derivative_split[i, ii] * noncons_flux1
        end

        # y direction
        for jj in eachnode(dg)
            u_node_jj = get_node_vars(u, equations, dg, i, jj, k, element)
            noncons_flux2 = nonconservative_flux(u_node, u_node_jj, 2, equations)
            integral_contribution = integral_contribution +
                                    derivative_split[j, jj] * noncons_flux2
        end

        # z direction
        for kk in eachnode(dg)
            u_node_kk = get_node_vars(u, equations, dg, i, j, kk, element)
            noncons_flux3 = nonconservative_flux(u_node, u_node_kk, 3, equations)
            integral_contribution = integral_contribution +
                                    derivative_split[k, kk] * noncons_flux3
        end

        # The factor 0.5 cancels the factor 2 in the flux differencing form
        multiply_add_to_node_vars!(du, alpha * 0.5f0, integral_contribution, equations,
                                   dg, i, j, k, element)
    end

    return nothing
end

Base.@propagate_inbounds function fv_kernel!(du, u,
                                             MeshT::Type{<:Union{TreeMesh{3},
                                                                 StructuredMesh{3},
                                                                 P4estMesh{3},
                                                                 T8codeMesh{3}}},
                                             have_nonconservative_terms, set_not_add,
                                             equations,
                                             volume_flux_fv, dg::DGSEM, cache,
                                             element, alpha = true)
    @unpack fstar1_L_threaded, fstar1_R_threaded, fstar2_L_threaded, fstar2_R_threaded, fstar3_L_threaded, fstar3_R_threaded = cache
    @unpack inverse_weights = dg.basis # Plays role of inverse DG-subcell sizes

    # Calculate FV two-point fluxes
    fstar1_L = fstar1_L_threaded[Threads.threadid()]
    fstar2_L = fstar2_L_threaded[Threads.threadid()]
    fstar3_L = fstar3_L_threaded[Threads.threadid()]
    fstar1_R = fstar1_R_threaded[Threads.threadid()]
    fstar2_R = fstar2_R_threaded[Threads.threadid()]
    fstar3_R = fstar3_R_threaded[Threads.threadid()]

    calcflux_fv!(fstar1_L, fstar1_R, fstar2_L, fstar2_R, fstar3_L, fstar3_R, u,
                 MeshT, have_nonconservative_terms, equations,
                 volume_flux_fv, dg, element, cache)

    # Calculate FV volume integral contribution
    for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
        for v in eachvariable(equations)
            multiply_set_or_add!(du, alpha,
                                 inverse_weights[i] *
                                 (fstar1_L[v, i + 1, j, k] -
                                  fstar1_R[v, i, j, k]) +
                                 inverse_weights[j] *
                                 (fstar2_L[v, i, j + 1, k] -
                                  fstar2_R[v, i, j, k]) +
                                 inverse_weights[k] *
                                 (fstar3_L[v, i, j, k + 1] -
                                  fstar3_R[v, i, j, k]),
                                 set_not_add, v, i, j, k, element)
        end
    end

    return nothing
end

Base.@propagate_inbounds function fvO2_kernel!(du, u,
                                               MeshT::Type{<:Union{TreeMesh{3},
                                                                   StructuredMesh{3},
                                                                   P4estMesh{3},
                                                                   T8codeMesh{3}}},
                                               have_nonconservative_terms, set_not_add,
                                               equations,
                                               volume_flux_fv, dg::DGSEM, cache,
                                               element,
                                               sc_interface_coords, reconstruction_mode,
                                               slope_limiter, cons2recon, recon2cons,
                                               alpha = true)
    @unpack fstar1_L_threaded, fstar1_R_threaded,
    fstar2_L_threaded, fstar2_R_threaded,
    fstar3_L_threaded, fstar3_R_threaded = cache
    @unpack inverse_weights = dg.basis # Plays role of inverse DG-subcell sizes

    # Calculate FV two-point fluxes
    fstar1_L = fstar1_L_threaded[Threads.threadid()]
    fstar2_L = fstar2_L_threaded[Threads.threadid()]
    fstar3_L = fstar3_L_threaded[Threads.threadid()]
    fstar1_R = fstar1_R_threaded[Threads.threadid()]
    fstar2_R = fstar2_R_threaded[Threads.threadid()]
    fstar3_R = fstar3_R_threaded[Threads.threadid()]

    calcflux_fvO2!(fstar1_L, fstar1_R, fstar2_L, fstar2_R, fstar3_L, fstar3_R, u,
                   MeshT, have_nonconservative_terms, equations,
                   volume_flux_fv, dg, element, cache,
                   sc_interface_coords, reconstruction_mode, slope_limiter,
                   cons2recon, recon2cons)

    # Calculate FV volume integral contribution
    for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
        for v in eachvariable(equations)
            multiply_set_or_add!(du, alpha,
                                 inverse_weights[i] *
                                 (fstar1_L[v, i + 1, j, k] -
                                  fstar1_R[v, i, j, k]) +
                                 inverse_weights[j] *
                                 (fstar2_L[v, i, j + 1, k] -
                                  fstar2_R[v, i, j, k]) +
                                 inverse_weights[k] *
                                 (fstar3_L[v, i, j, k + 1] -
                                  fstar3_R[v, i, j, k]),
                                 set_not_add, v, i, j, k, element)
        end
    end

    return nothing
end

# Compute the normal flux for the FV method on cartesian subcells, see
# Hennemann, Rueda-Ramírez, Hindenlang, Gassner (2021)
# "A provably entropy stable subcell shock capturing approach for high order split form DG for the compressible Euler equations"
# [arXiv: 2008.12044](https://arxiv.org/abs/2008.12044)
# [DOI: 10.1016/j.jcp.2020.109935](https://doi.org/10.1016/j.jcp.2020.109935)
Base.@propagate_inbounds function calcflux_fv!(fstar1_L, fstar1_R, fstar2_L, fstar2_R,
                                               fstar3_L, fstar3_R,
                                               u, ::Type{<:TreeMesh{3}},
                                               have_nonconservative_terms::False,
                                               equations, volume_flux_fv, dg::DGSEM,
                                               element, cache)
    for k in eachnode(dg), j in eachnode(dg), i in 2:nnodes(dg)
        u_ll = get_node_vars(u, equations, dg, i - 1, j, k, element)
        u_rr = get_node_vars(u, equations, dg, i, j, k, element)
        flux = volume_flux_fv(u_ll, u_rr, 1, equations) # orientation 1: x direction
        set_node_vars!(fstar1_L, flux, equations, dg, i, j, k)
        set_node_vars!(fstar1_R, flux, equations, dg, i, j, k)
    end

    for k in eachnode(dg), j in 2:nnodes(dg), i in eachnode(dg)
        u_ll = get_node_vars(u, equations, dg, i, j - 1, k, element)
        u_rr = get_node_vars(u, equations, dg, i, j, k, element)
        flux = volume_flux_fv(u_ll, u_rr, 2, equations) # orientation 2: y direction
        set_node_vars!(fstar2_L, flux, equations, dg, i, j, k)
        set_node_vars!(fstar2_R, flux, equations, dg, i, j, k)
    end

    for k in 2:nnodes(dg), j in eachnode(dg), i in eachnode(dg)
        u_ll = get_node_vars(u, equations, dg, i, j, k - 1, element)
        u_rr = get_node_vars(u, equations, dg, i, j, k, element)
        flux = volume_flux_fv(u_ll, u_rr, 3, equations) # orientation 3: z direction
        set_node_vars!(fstar3_L, flux, equations, dg, i, j, k)
        set_node_vars!(fstar3_R, flux, equations, dg, i, j, k)
    end

    return nothing
end

Base.@propagate_inbounds function calcflux_fv!(fstar1_L, fstar1_R, fstar2_L, fstar2_R,
                                               fstar3_L, fstar3_R,
                                               u, ::Type{<:TreeMesh{3}},
                                               have_nonconservative_terms::True,
                                               equations, volume_flux_fv, dg::DGSEM,
                                               element, cache)
    volume_flux, nonconservative_flux = volume_flux_fv

    for k in eachnode(dg), j in eachnode(dg), i in 2:nnodes(dg)
        u_ll = get_node_vars(u, equations, dg, i - 1, j, k, element)
        u_rr = get_node_vars(u, equations, dg, i, j, k, element)

        # Compute conservative part
        flux = volume_flux(u_ll, u_rr, 1, equations) # orientation 1: x direction

        # Compute nonconservative part
        # Note the factor 0.5 necessary for the nonconservative fluxes based on
        # the interpretation of global SBP operators coupled discontinuously via
        # central fluxes/SATs
        flux_L = flux + 0.5f0 * nonconservative_flux(u_ll, u_rr, 1, equations)
        flux_R = flux + 0.5f0 * nonconservative_flux(u_rr, u_ll, 1, equations)

        set_node_vars!(fstar1_L, flux_L, equations, dg, i, j, k)
        set_node_vars!(fstar1_R, flux_R, equations, dg, i, j, k)
    end

    for k in eachnode(dg), j in 2:nnodes(dg), i in eachnode(dg)
        u_ll = get_node_vars(u, equations, dg, i, j - 1, k, element)
        u_rr = get_node_vars(u, equations, dg, i, j, k, element)

        # Compute conservative part
        flux = volume_flux(u_ll, u_rr, 2, equations) # orientation 2: y direction

        # Compute nonconservative part
        # Note the factor 0.5 necessary for the nonconservative fluxes based on
        # the interpretation of global SBP operators coupled discontinuously via
        # central fluxes/SATs
        flux_L = flux + 0.5f0 * nonconservative_flux(u_ll, u_rr, 2, equations)
        flux_R = flux + 0.5f0 * nonconservative_flux(u_rr, u_ll, 2, equations)

        set_node_vars!(fstar2_L, flux_L, equations, dg, i, j, k)
        set_node_vars!(fstar2_R, flux_R, equations, dg, i, j, k)
    end

    for k in 2:nnodes(dg), j in eachnode(dg), i in eachnode(dg)
        u_ll = get_node_vars(u, equations, dg, i, j, k - 1, element)
        u_rr = get_node_vars(u, equations, dg, i, j, k, element)

        # Compute conservative part
        flux = volume_flux(u_ll, u_rr, 3, equations) # orientation 3: z direction

        # Compute nonconservative part
        # Note the factor 0.5 necessary for the nonconservative fluxes based on
        # the interpretation of global SBP operators coupled discontinuously via
        # central fluxes/SATs
        flux_L = flux + 0.5f0 * nonconservative_flux(u_ll, u_rr, 3, equations)
        flux_R = flux + 0.5f0 * nonconservative_flux(u_rr, u_ll, 3, equations)

        set_node_vars!(fstar3_L, flux_L, equations, dg, i, j, k)
        set_node_vars!(fstar3_R, flux_R, equations, dg, i, j, k)
    end

    return nothing
end

Base.@propagate_inbounds function calcflux_fvO2!(fstar1_L, fstar1_R, fstar2_L, fstar2_R,
                                                 fstar3_L, fstar3_R,
                                                 u, ::Type{<:TreeMesh{3}},
                                                 have_nonconservative_terms::False,
                                                 equations, volume_flux_fv, dg::DGSEM,
                                                 element, cache,
                                                 sc_interface_coords,
                                                 reconstruction_mode,
                                                 slope_limiter, cons2recon, recon2cons)
    for k in eachnode(dg), j in eachnode(dg), i in 2:nnodes(dg)
        u_ll = cons2recon(get_node_vars(u, equations, dg, max(1, i - 2), j, k, element),
                          equations)
        u_lr = cons2recon(get_node_vars(u, equations, dg, i - 1, j, k, element),
                          equations)
        u_rl = cons2recon(get_node_vars(u, equations, dg, i, j, k, element),
                          equations)

        u_rr = cons2recon(get_node_vars(u, equations, dg, min(nnodes(dg), i + 1), j, k,
                                        element), equations)

        u_l, u_r = reconstruction_mode(u_ll, u_lr, u_rl, u_rr,
                                       sc_interface_coords, i,
                                       slope_limiter, dg)

        flux = volume_flux_fv(recon2cons(u_l, equations), recon2cons(u_r, equations),
                              1, equations) # orientation 1: x direction

        set_node_vars!(fstar1_L, flux, equations, dg, i, j, k)
        set_node_vars!(fstar1_R, flux, equations, dg, i, j, k)
    end

    for k in eachnode(dg), j in 2:nnodes(dg), i in eachnode(dg)
        u_ll = cons2recon(get_node_vars(u, equations, dg, i, max(1, j - 2), k, element),
                          equations)
        u_lr = cons2recon(get_node_vars(u, equations, dg, i, j - 1, k, element),
                          equations)
        u_rl = cons2recon(get_node_vars(u, equations, dg, i, j, k, element),
                          equations)
        u_rr = cons2recon(get_node_vars(u, equations, dg, i, min(nnodes(dg), j + 1), k,
                                        element), equations)

        u_l, u_r = reconstruction_mode(u_ll, u_lr, u_rl, u_rr,
                                       sc_interface_coords, j,
                                       slope_limiter, dg)

        flux = volume_flux_fv(recon2cons(u_l, equations), recon2cons(u_r, equations),
                              2, equations) # orientation 2: y direction

        set_node_vars!(fstar2_L, flux, equations, dg, i, j, k)
        set_node_vars!(fstar2_R, flux, equations, dg, i, j, k)
    end

    for k in 2:nnodes(dg), j in eachnode(dg), i in eachnode(dg)
        u_ll = cons2recon(get_node_vars(u, equations, dg, i, j, max(1, k - 2), element),
                          equations)
        u_lr = cons2recon(get_node_vars(u, equations, dg, i, j, k - 1, element),
                          equations)
        u_rl = cons2recon(get_node_vars(u, equations, dg, i, j, k, element),
                          equations)
        u_rr = cons2recon(get_node_vars(u, equations, dg, i, j, min(nnodes(dg), k + 1),
                                        element), equations)

        u_l, u_r = reconstruction_mode(u_ll, u_lr, u_rl, u_rr,
                                       sc_interface_coords, k,
                                       slope_limiter, dg)

        flux = volume_flux_fv(recon2cons(u_l, equations), recon2cons(u_r, equations),
                              3, equations) # orientation 3: z direction

        set_node_vars!(fstar3_L, flux, equations, dg, i, j, k)
        set_node_vars!(fstar3_R, flux, equations, dg, i, j, k)
    end

    return nothing
end

function prolong2interfaces!(backend::Nothing, cache, u, mesh::TreeMesh{3}, equations,
                             dg::DG)
    @unpack interfaces = cache
    @unpack orientations, neighbor_ids = interfaces
    interfaces_u = interfaces.u

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(interfaces, equations, dg, cache)
    end

    @threaded for interface in eachinterface(dg, cache)
        @inbounds begin
            left_element = neighbor_ids[1, interface]
            right_element = neighbor_ids[2, interface]

            if orientations[interface] == 1
                # interface in x-direction
                for k in eachnode(dg), j in eachnode(dg), v in eachvariable(equations)
                    interfaces_u[1, v, j, k, interface] = u[v, nnodes(dg), j, k,
                                                            left_element]
                    interfaces_u[2, v, j, k, interface] = u[v, 1, j, k,
                                                            right_element]
                end
            elseif orientations[interface] == 2
                # interface in y-direction
                for k in eachnode(dg), i in eachnode(dg), v in eachvariable(equations)
                    interfaces_u[1, v, i, k, interface] = u[v, i, nnodes(dg), k,
                                                            left_element]
                    interfaces_u[2, v, i, k, interface] = u[v, i, 1, k,
                                                            right_element]
                end
            else # if orientations[interface] == 3
                # interface in z-direction
                for j in eachnode(dg), i in eachnode(dg), v in eachvariable(equations)
                    interfaces_u[1, v, i, j, interface] = u[v, i, j, nnodes(dg),
                                                            left_element]
                    interfaces_u[2, v, i, j, interface] = u[v, i, j, 1,
                                                            right_element]
                end
            end
        end
    end

    return nothing
end

function calc_interface_flux!(backend::Nothing, surface_flux_values,
                              mesh::TreeMesh{3},
                              have_nonconservative_terms::False, equations,
                              surface_integral, dg::DG, cache)
    @unpack surface_flux = surface_integral
    @unpack u, neighbor_ids, orientations = cache.interfaces

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.interfaces, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
    end

    @threaded for interface in eachinterface(dg, cache)
        @inbounds begin
            # Get neighboring elements
            left_id = neighbor_ids[1, interface]
            right_id = neighbor_ids[2, interface]

            # Determine interface direction with respect to elements:
            # orientation = 1: left -> 2, right -> 1
            # orientation = 2: left -> 4, right -> 3
            # orientation = 3: left -> 6, right -> 5
            left_direction = 2 * orientations[interface]
            right_direction = 2 * orientations[interface] - 1

            for j in eachnode(dg), i in eachnode(dg)
                # Call pointwise Riemann solver
                u_ll, u_rr = get_surface_node_vars(u, equations, dg, i, j, interface)
                flux = surface_flux(u_ll, u_rr, orientations[interface], equations)

                # Copy flux to left and right element storage
                for v in eachvariable(equations)
                    surface_flux_values[v, i, j, left_direction, left_id] = flux[v]
                    surface_flux_values[v, i, j, right_direction, right_id] = flux[v]
                end
            end
        end
    end

    return nothing
end

function calc_interface_flux!(backend::Nothing, surface_flux_values,
                              mesh::TreeMesh{3},
                              have_nonconservative_terms::True, equations,
                              surface_integral, dg::DG, cache)
    surface_flux, nonconservative_flux = surface_integral.surface_flux
    @unpack u, neighbor_ids, orientations = cache.interfaces

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.interfaces, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
    end

    @threaded for interface in eachinterface(dg, cache)
        @inbounds begin
            # Get neighboring elements
            left_id = neighbor_ids[1, interface]
            right_id = neighbor_ids[2, interface]

            # Determine interface direction with respect to elements:
            # orientation = 1: left -> 2, right -> 1
            # orientation = 2: left -> 4, right -> 3
            # orientation = 3: left -> 6, right -> 5
            left_direction = 2 * orientations[interface]
            right_direction = 2 * orientations[interface] - 1

            for j in eachnode(dg), i in eachnode(dg)
                # Call pointwise Riemann solver
                orientation = orientations[interface]
                u_ll, u_rr = get_surface_node_vars(u, equations, dg, i, j, interface)
                flux = surface_flux(u_ll, u_rr, orientation, equations)

                # Compute both nonconservative fluxes
                noncons_left = nonconservative_flux(u_ll, u_rr, orientation, equations)
                noncons_right = nonconservative_flux(u_rr, u_ll, orientation, equations)

                # Copy flux to left and right element storage
                for v in eachvariable(equations)
                    # Note the factor 0.5 necessary for the nonconservative fluxes based on
                    # the interpretation of global SBP operators coupled discontinuously via
                    # central fluxes/SATs
                    surface_flux_values[v, i, j, left_direction, left_id] = flux[v] +
                                                                            0.5f0 *
                                                                            noncons_left[v]
                    surface_flux_values[v, i, j, right_direction, right_id] = flux[v] +
                                                                              0.5f0 *
                                                                              noncons_right[v]
                end
            end
        end
    end

    return nothing
end

function prolong2boundaries!(backend::Nothing, cache, u,
                             mesh::TreeMesh{3}, equations, dg::DG)
    @unpack boundaries = cache
    @unpack orientations, neighbor_sides = boundaries

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(boundaries, equations, dg, cache)
    end

    @threaded for boundary in eachboundary(dg, cache)
        @inbounds begin
            element = boundaries.neighbor_ids[boundary]

            if orientations[boundary] == 1
                # boundary in x-direction
                if neighbor_sides[boundary] == 1
                    # element in -x direction of boundary
                    for k in eachnode(dg), j in eachnode(dg),
                        v in eachvariable(equations)

                        boundaries.u[1, v, j, k, boundary] = u[v, nnodes(dg), j, k,
                                                               element]
                    end
                else # Element in +x direction of boundary
                    for k in eachnode(dg), j in eachnode(dg),
                        v in eachvariable(equations)

                        boundaries.u[2, v, j, k, boundary] = u[v, 1, j, k, element]
                    end
                end
            elseif orientations[boundary] == 2
                # boundary in y-direction
                if neighbor_sides[boundary] == 1
                    # element in -y direction of boundary
                    for k in eachnode(dg), i in eachnode(dg),
                        v in eachvariable(equations)

                        boundaries.u[1, v, i, k, boundary] = u[v, i, nnodes(dg), k,
                                                               element]
                    end
                else
                    # element in +y direction of boundary
                    for k in eachnode(dg), i in eachnode(dg),
                        v in eachvariable(equations)

                        boundaries.u[2, v, i, k, boundary] = u[v, i, 1, k, element]
                    end
                end
            else #if orientations[boundary] == 3
                # boundary in z-direction
                if neighbor_sides[boundary] == 1
                    # element in -z direction of boundary
                    for j in eachnode(dg), i in eachnode(dg),
                        v in eachvariable(equations)

                        boundaries.u[1, v, i, j, boundary] = u[v, i, j, nnodes(dg),
                                                               element]
                    end
                else
                    # element in +z direction of boundary
                    for j in eachnode(dg), i in eachnode(dg),
                        v in eachvariable(equations)

                        boundaries.u[2, v, i, j, boundary] = u[v, i, j, 1, element]
                    end
                end
            end
        end
    end

    return nothing
end

function calc_boundary_flux!(backend::Nothing, cache, t,
                             boundary_conditions::NamedTuple,
                             mesh::TreeMesh{3}, equations, surface_integral, dg::DG)
    @unpack surface_flux_values = cache.elements
    @unpack n_boundaries_per_direction = cache.boundaries

    # Calculate indices
    lasts = accumulate(+, n_boundaries_per_direction)
    firsts = lasts - n_boundaries_per_direction .+ 1

    # Calc boundary fluxes in each direction
    calc_boundary_flux_by_direction!(surface_flux_values, t, boundary_conditions[1],
                                     equations, surface_integral, dg, cache,
                                     1, firsts[1], lasts[1])
    calc_boundary_flux_by_direction!(surface_flux_values, t, boundary_conditions[2],
                                     equations, surface_integral, dg, cache,
                                     2, firsts[2], lasts[2])
    calc_boundary_flux_by_direction!(surface_flux_values, t, boundary_conditions[3],
                                     equations, surface_integral, dg, cache,
                                     3, firsts[3], lasts[3])
    calc_boundary_flux_by_direction!(surface_flux_values, t, boundary_conditions[4],
                                     equations, surface_integral, dg, cache,
                                     4, firsts[4], lasts[4])
    calc_boundary_flux_by_direction!(surface_flux_values, t, boundary_conditions[5],
                                     equations, surface_integral, dg, cache,
                                     5, firsts[5], lasts[5])
    calc_boundary_flux_by_direction!(surface_flux_values, t, boundary_conditions[6],
                                     equations, surface_integral, dg, cache,
                                     6, firsts[6], lasts[6])

    return nothing
end

function calc_boundary_flux_by_direction!(surface_flux_values::AbstractArray{<:Any, 5},
                                          t,
                                          boundary_condition, equations,
                                          surface_integral, dg::DG, cache,
                                          direction, first_boundary, last_boundary)
    @unpack surface_flux = surface_integral
    @unpack u, neighbor_ids, neighbor_sides, node_coordinates, orientations = cache.boundaries

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.boundaries, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, Val(3), equations, dg,
                                       cache)
    end

    @threaded for boundary in first_boundary:last_boundary
        @inbounds begin
            # Get neighboring element
            neighbor = neighbor_ids[boundary]

            for j in eachnode(dg), i in eachnode(dg)
                # Get boundary flux
                u_ll, u_rr = get_surface_node_vars(u, equations, dg, i, j, boundary)
                if neighbor_sides[boundary] == 1 # Element is on the left, boundary on the right
                    u_inner = u_ll
                else # Element is on the right, boundary on the left
                    u_inner = u_rr
                end
                x = get_node_coords(node_coordinates, equations, dg, i, j, boundary)
                flux = boundary_condition(u_inner, orientations[boundary], direction,
                                          x, t,
                                          surface_flux, equations)

                # Copy flux to left and right element storage
                for v in eachvariable(equations)
                    surface_flux_values[v, i, j, direction, neighbor] = flux[v]
                end
            end
        end
    end

    return nothing
end

function prolong2mortars!(cache, u,
                          mesh::TreeMesh{3}, equations,
                          mortar_l2::LobattoLegendreMortarL2,
                          dg::DGSEM)
    # temporary buffer for projections
    @unpack fstar_tmp1_threaded = cache

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(cache.mortars, equations, dg, cache)
    end

    @threaded for mortar in eachmortar(dg, cache)
        @inbounds begin
            fstar_tmp1 = fstar_tmp1_threaded[Threads.threadid()]

            lower_left_element = cache.mortars.neighbor_ids[1, mortar]
            lower_right_element = cache.mortars.neighbor_ids[2, mortar]
            upper_left_element = cache.mortars.neighbor_ids[3, mortar]
            upper_right_element = cache.mortars.neighbor_ids[4, mortar]
            large_element = cache.mortars.neighbor_ids[5, mortar]

            # Copy solution small to small
            if cache.mortars.large_sides[mortar] == 1 # -> small elements on right side
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    for k in eachnode(dg), j in eachnode(dg)
                        for v in eachvariable(equations)
                            cache.mortars.u_upper_left[2, v, j, k, mortar] = u[v,
                                                                               1,
                                                                               j, k,
                                                                               upper_left_element]
                            cache.mortars.u_upper_right[2, v, j, k, mortar] = u[v,
                                                                                1,
                                                                                j, k,
                                                                                upper_right_element]
                            cache.mortars.u_lower_left[2, v, j, k, mortar] = u[v,
                                                                               1,
                                                                               j, k,
                                                                               lower_left_element]
                            cache.mortars.u_lower_right[2, v, j, k, mortar] = u[v,
                                                                                1,
                                                                                j, k,
                                                                                lower_right_element]
                        end
                    end
                elseif cache.mortars.orientations[mortar] == 2
                    # L2 mortars in y-direction
                    for k in eachnode(dg), i in eachnode(dg)
                        for v in eachvariable(equations)
                            cache.mortars.u_upper_left[2, v, i, k, mortar] = u[v, i,
                                                                               1,
                                                                               k,
                                                                               upper_left_element]
                            cache.mortars.u_upper_right[2, v, i, k, mortar] = u[v, i,
                                                                                1,
                                                                                k,
                                                                                upper_right_element]
                            cache.mortars.u_lower_left[2, v, i, k, mortar] = u[v, i,
                                                                               1,
                                                                               k,
                                                                               lower_left_element]
                            cache.mortars.u_lower_right[2, v, i, k, mortar] = u[v, i,
                                                                                1,
                                                                                k,
                                                                                lower_right_element]
                        end
                    end
                else # orientations[mortar] == 3
                    # L2 mortars in z-direction
                    for j in eachnode(dg), i in eachnode(dg)
                        for v in eachvariable(equations)
                            cache.mortars.u_upper_left[2, v, i, j, mortar] = u[v, i, j,
                                                                               1,
                                                                               upper_left_element]
                            cache.mortars.u_upper_right[2, v, i, j, mortar] = u[v, i, j,
                                                                                1,
                                                                                upper_right_element]
                            cache.mortars.u_lower_left[2, v, i, j, mortar] = u[v, i, j,
                                                                               1,
                                                                               lower_left_element]
                            cache.mortars.u_lower_right[2, v, i, j, mortar] = u[v, i, j,
                                                                                1,
                                                                                lower_right_element]
                        end
                    end
                end
            else # large_sides[mortar] == 2 -> small elements on left side
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    for k in eachnode(dg), j in eachnode(dg)
                        for v in eachvariable(equations)
                            cache.mortars.u_upper_left[1, v, j, k, mortar] = u[v,
                                                                               nnodes(dg),
                                                                               j, k,
                                                                               upper_left_element]
                            cache.mortars.u_upper_right[1, v, j, k, mortar] = u[v,
                                                                                nnodes(dg),
                                                                                j, k,
                                                                                upper_right_element]
                            cache.mortars.u_lower_left[1, v, j, k, mortar] = u[v,
                                                                               nnodes(dg),
                                                                               j, k,
                                                                               lower_left_element]
                            cache.mortars.u_lower_right[1, v, j, k, mortar] = u[v,
                                                                                nnodes(dg),
                                                                                j, k,
                                                                                lower_right_element]
                        end
                    end
                elseif cache.mortars.orientations[mortar] == 2
                    # L2 mortars in y-direction
                    for k in eachnode(dg), i in eachnode(dg)
                        for v in eachvariable(equations)
                            cache.mortars.u_upper_left[1, v, i, k, mortar] = u[v, i,
                                                                               nnodes(dg),
                                                                               k,
                                                                               upper_left_element]
                            cache.mortars.u_upper_right[1, v, i, k, mortar] = u[v, i,
                                                                                nnodes(dg),
                                                                                k,
                                                                                upper_right_element]
                            cache.mortars.u_lower_left[1, v, i, k, mortar] = u[v, i,
                                                                               nnodes(dg),
                                                                               k,
                                                                               lower_left_element]
                            cache.mortars.u_lower_right[1, v, i, k, mortar] = u[v, i,
                                                                                nnodes(dg),
                                                                                k,
                                                                                lower_right_element]
                        end
                    end
                else # if cache.mortars.orientations[mortar] == 3
                    # L2 mortars in z-direction
                    for j in eachnode(dg), i in eachnode(dg)
                        for v in eachvariable(equations)
                            cache.mortars.u_upper_left[1, v, i, j, mortar] = u[v, i, j,
                                                                               nnodes(dg),
                                                                               upper_left_element]
                            cache.mortars.u_upper_right[1, v, i, j, mortar] = u[v, i, j,
                                                                                nnodes(dg),
                                                                                upper_right_element]
                            cache.mortars.u_lower_left[1, v, i, j, mortar] = u[v, i, j,
                                                                               nnodes(dg),
                                                                               lower_left_element]
                            cache.mortars.u_lower_right[1, v, i, j, mortar] = u[v, i, j,
                                                                                nnodes(dg),
                                                                                lower_right_element]
                        end
                    end
                end
            end

            # Interpolate large element face data to small interface locations
            if cache.mortars.large_sides[mortar] == 1 # -> large element on left side
                leftright = 1
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    u_large = view(u, :, nnodes(dg), :, :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                elseif cache.mortars.orientations[mortar] == 2
                    # L2 mortars in y-direction
                    u_large = view(u, :, :, nnodes(dg), :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                else # cache.mortars.orientations[mortar] == 3
                    # L2 mortars in z-direction
                    u_large = view(u, :, :, :, nnodes(dg), large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                end
            else # large_sides[mortar] == 2 -> large element on right side
                leftright = 2
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    u_large = view(u, :, 1, :, :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                elseif cache.mortars.orientations[mortar] == 2
                    # L2 mortars in y-direction
                    u_large = view(u, :, :, 1, :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                else # cache.mortars.orientations[mortar] == 3
                    # L2 mortars in z-direction
                    u_large = view(u, :, :, :, 1, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                end
            end
        end
    end

    return nothing
end

Base.@propagate_inbounds function element_solutions_to_mortars!(mortars,
                                                                mortar_l2::LobattoLegendreMortarL2,
                                                                leftright, mortar,
                                                                u_large::AbstractArray{<:Any,
                                                                                       3},
                                                                fstar_tmp1)
    multiply_dimensionwise!(view(mortars.u_upper_left, leftright, :, :, :, mortar),
                            mortar_l2.forward_lower, mortar_l2.forward_upper, u_large,
                            fstar_tmp1)
    multiply_dimensionwise!(view(mortars.u_upper_right, leftright, :, :, :, mortar),
                            mortar_l2.forward_upper, mortar_l2.forward_upper, u_large,
                            fstar_tmp1)
    multiply_dimensionwise!(view(mortars.u_lower_left, leftright, :, :, :, mortar),
                            mortar_l2.forward_lower, mortar_l2.forward_lower, u_large,
                            fstar_tmp1)
    multiply_dimensionwise!(view(mortars.u_lower_right, leftright, :, :, :, mortar),
                            mortar_l2.forward_upper, mortar_l2.forward_lower, u_large,
                            fstar_tmp1)
    return nothing
end

function calc_mortar_flux!(surface_flux_values,
                           mesh::TreeMesh{3},
                           have_nonconservative_terms::False, equations,
                           mortar_l2::LobattoLegendreMortarL2,
                           surface_integral, dg::DG, cache)
    @unpack surface_flux = surface_integral
    @unpack u_lower_left, u_lower_right, u_upper_left, u_upper_right, orientations = cache.mortars
    @unpack (fstar_primary_upper_left_threaded, fstar_primary_upper_right_threaded,
    fstar_primary_lower_left_threaded, fstar_primary_lower_right_threaded,
    fstar_tmp1_threaded) = cache

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.mortars, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
    end

    @threaded for mortar in eachmortar(dg, cache)
        @inbounds begin
            # Choose thread-specific pre-allocated container
            fstar_primary_upper_left = fstar_primary_upper_left_threaded[Threads.threadid()]
            fstar_primary_upper_right = fstar_primary_upper_right_threaded[Threads.threadid()]
            fstar_primary_lower_left = fstar_primary_lower_left_threaded[Threads.threadid()]
            fstar_primary_lower_right = fstar_primary_lower_right_threaded[Threads.threadid()]
            fstar_tmp1 = fstar_tmp1_threaded[Threads.threadid()]

            # Calculate fluxes
            orientation = orientations[mortar]
            calc_fstar!(fstar_primary_upper_left, equations, surface_flux, dg,
                        u_upper_left, mortar, orientation)
            calc_fstar!(fstar_primary_upper_right, equations, surface_flux, dg,
                        u_upper_right, mortar, orientation)
            calc_fstar!(fstar_primary_lower_left, equations, surface_flux, dg,
                        u_lower_left, mortar, orientation)
            calc_fstar!(fstar_primary_lower_right, equations, surface_flux, dg,
                        u_lower_right, mortar, orientation)

            # For non-conservative equations, we need two numerical fluxes
            # (primary and secondary). To use the same implementation of
            # `mortar_fluxes_to_elements!`, we pass the primary fluxes as
            # secondary fluxes as well in the conservative case. This is
            # possible since for conservative equations, numerical fluxes
            # are unique at interfaces (instead of having two different
            # fluxes/fluctuations for non-conservative equations).
            mortar_fluxes_to_elements!(surface_flux_values,
                                       mesh, equations, mortar_l2, dg, cache, mortar,
                                       fstar_primary_upper_left,
                                       fstar_primary_upper_right,
                                       fstar_primary_lower_left,
                                       fstar_primary_lower_right,
                                       fstar_primary_upper_left,
                                       fstar_primary_upper_right,
                                       fstar_primary_lower_left,
                                       fstar_primary_lower_right,
                                       fstar_tmp1)
        end
    end

    return nothing
end

function calc_mortar_flux!(surface_flux_values,
                           mesh::TreeMesh{3},
                           have_nonconservative_terms::True, equations,
                           mortar_l2::LobattoLegendreMortarL2,
                           surface_integral, dg::DG, cache)
    surface_flux, nonconservative_flux = surface_integral.surface_flux
    @unpack u_lower_left, u_lower_right, u_upper_left, u_upper_right, orientations, large_sides = cache.mortars
    @unpack (fstar_primary_upper_left_threaded, fstar_primary_upper_right_threaded,
    fstar_primary_lower_left_threaded, fstar_primary_lower_right_threaded,
    fstar_secondary_upper_left_threaded, fstar_secondary_upper_right_threaded,
    fstar_secondary_lower_left_threaded, fstar_secondary_lower_right_threaded,
    fstar_tmp1_threaded) = cache

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.mortars, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
    end

    @threaded for mortar in eachmortar(dg, cache)
        @inbounds begin
            # Choose thread-specific pre-allocated container
            fstar_primary_upper_left = fstar_primary_upper_left_threaded[Threads.threadid()]
            fstar_primary_upper_right = fstar_primary_upper_right_threaded[Threads.threadid()]
            fstar_primary_lower_left = fstar_primary_lower_left_threaded[Threads.threadid()]
            fstar_primary_lower_right = fstar_primary_lower_right_threaded[Threads.threadid()]
            fstar_secondary_upper_left = fstar_secondary_upper_left_threaded[Threads.threadid()]
            fstar_secondary_upper_right = fstar_secondary_upper_right_threaded[Threads.threadid()]
            fstar_secondary_lower_left = fstar_secondary_lower_left_threaded[Threads.threadid()]
            fstar_secondary_lower_right = fstar_secondary_lower_right_threaded[Threads.threadid()]
            fstar_tmp1 = fstar_tmp1_threaded[Threads.threadid()]

            # Calculate fluxes
            orientation = orientations[mortar]
            calc_fstar!(fstar_primary_upper_left, equations, surface_flux, dg,
                        u_upper_left, mortar, orientation)
            calc_fstar!(fstar_primary_upper_right, equations, surface_flux, dg,
                        u_upper_right, mortar, orientation)
            calc_fstar!(fstar_primary_lower_left, equations, surface_flux, dg,
                        u_lower_left, mortar, orientation)
            calc_fstar!(fstar_primary_lower_right, equations, surface_flux, dg,
                        u_lower_right, mortar, orientation)
            calc_fstar!(fstar_secondary_upper_left, equations, surface_flux, dg,
                        u_upper_left, mortar, orientation)
            calc_fstar!(fstar_secondary_upper_right, equations, surface_flux, dg,
                        u_upper_right, mortar, orientation)
            calc_fstar!(fstar_secondary_lower_left, equations, surface_flux, dg,
                        u_lower_left, mortar, orientation)
            calc_fstar!(fstar_secondary_lower_right, equations, surface_flux, dg,
                        u_lower_right, mortar, orientation)

            # Add nonconservative fluxes.
            # These need to be adapted on the geometry (left/right) since the order of
            # the arguments matters, based on the global SBP operator interpretation.
            # The same interpretation (global SBP operators coupled discontinuously via
            # central fluxes/SATs) explains why we need the factor 0.5.
            # Alternatively, you can also follow the argumentation of Bohm et al. 2018
            # ("nonconservative diamond flux")
            # As for interfaces, the first argument of the nonconservative flux is the
            # state of the element receiving the flux. The primary fluxes are copied to
            # the small elements and the secondary fluxes are projected to the large
            # element, see `mortar_fluxes_to_elements!`.
            if large_sides[mortar] == 1 # -> small elements on right side
                for j in eachnode(dg), i in eachnode(dg)
                    # Pull the left and right solutions
                    u_upper_left_ll, u_upper_left_rr = get_surface_node_vars(u_upper_left,
                                                                             equations,
                                                                             dg,
                                                                             i, j,
                                                                             mortar)
                    u_upper_right_ll, u_upper_right_rr = get_surface_node_vars(u_upper_right,
                                                                               equations,
                                                                               dg,
                                                                               i, j,
                                                                               mortar)
                    u_lower_left_ll, u_lower_left_rr = get_surface_node_vars(u_lower_left,
                                                                             equations,
                                                                             dg,
                                                                             i, j,
                                                                             mortar)
                    u_lower_right_ll, u_lower_right_rr = get_surface_node_vars(u_lower_right,
                                                                               equations,
                                                                               dg,
                                                                               i, j,
                                                                               mortar)
                    # Call pointwise nonconservative term
                    noncons_primary_upper_left = nonconservative_flux(u_upper_left_rr,
                                                                      u_upper_left_ll,
                                                                      orientation,
                                                                      equations)
                    noncons_primary_upper_right = nonconservative_flux(u_upper_right_rr,
                                                                       u_upper_right_ll,
                                                                       orientation,
                                                                       equations)
                    noncons_primary_lower_left = nonconservative_flux(u_lower_left_rr,
                                                                      u_lower_left_ll,
                                                                      orientation,
                                                                      equations)
                    noncons_primary_lower_right = nonconservative_flux(u_lower_right_rr,
                                                                       u_lower_right_ll,
                                                                       orientation,
                                                                       equations)
                    noncons_secondary_upper_left = nonconservative_flux(u_upper_left_ll,
                                                                        u_upper_left_rr,
                                                                        orientation,
                                                                        equations)
                    noncons_secondary_upper_right = nonconservative_flux(u_upper_right_ll,
                                                                         u_upper_right_rr,
                                                                         orientation,
                                                                         equations)
                    noncons_secondary_lower_left = nonconservative_flux(u_lower_left_ll,
                                                                        u_lower_left_rr,
                                                                        orientation,
                                                                        equations)
                    noncons_secondary_lower_right = nonconservative_flux(u_lower_right_ll,
                                                                         u_lower_right_rr,
                                                                         orientation,
                                                                         equations)
                    # Add to primary and secondary temporary storage
                    multiply_add_to_node_vars!(fstar_primary_upper_left, 0.5f0,
                                               noncons_primary_upper_left,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_primary_upper_right, 0.5f0,
                                               noncons_primary_upper_right,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_primary_lower_left, 0.5f0,
                                               noncons_primary_lower_left,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_primary_lower_right, 0.5f0,
                                               noncons_primary_lower_right,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_secondary_upper_left, 0.5f0,
                                               noncons_secondary_upper_left,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_secondary_upper_right, 0.5f0,
                                               noncons_secondary_upper_right,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_secondary_lower_left, 0.5f0,
                                               noncons_secondary_lower_left,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_secondary_lower_right, 0.5f0,
                                               noncons_secondary_lower_right,
                                               equations, dg, i, j)
                end
            else # large_sides[mortar] == 2 -> small elements on the left
                for j in eachnode(dg), i in eachnode(dg)
                    # Pull the left and right solutions
                    u_upper_left_ll, u_upper_left_rr = get_surface_node_vars(u_upper_left,
                                                                             equations,
                                                                             dg,
                                                                             i, j,
                                                                             mortar)
                    u_upper_right_ll, u_upper_right_rr = get_surface_node_vars(u_upper_right,
                                                                               equations,
                                                                               dg,
                                                                               i, j,
                                                                               mortar)
                    u_lower_left_ll, u_lower_left_rr = get_surface_node_vars(u_lower_left,
                                                                             equations,
                                                                             dg,
                                                                             i, j,
                                                                             mortar)
                    u_lower_right_ll, u_lower_right_rr = get_surface_node_vars(u_lower_right,
                                                                               equations,
                                                                               dg,
                                                                               i, j,
                                                                               mortar)
                    # Call pointwise nonconservative term
                    noncons_primary_upper_left = nonconservative_flux(u_upper_left_ll,
                                                                      u_upper_left_rr,
                                                                      orientation,
                                                                      equations)
                    noncons_primary_upper_right = nonconservative_flux(u_upper_right_ll,
                                                                       u_upper_right_rr,
                                                                       orientation,
                                                                       equations)
                    noncons_primary_lower_left = nonconservative_flux(u_lower_left_ll,
                                                                      u_lower_left_rr,
                                                                      orientation,
                                                                      equations)
                    noncons_primary_lower_right = nonconservative_flux(u_lower_right_ll,
                                                                       u_lower_right_rr,
                                                                       orientation,
                                                                       equations)
                    noncons_secondary_upper_left = nonconservative_flux(u_upper_left_rr,
                                                                        u_upper_left_ll,
                                                                        orientation,
                                                                        equations)
                    noncons_secondary_upper_right = nonconservative_flux(u_upper_right_rr,
                                                                         u_upper_right_ll,
                                                                         orientation,
                                                                         equations)
                    noncons_secondary_lower_left = nonconservative_flux(u_lower_left_rr,
                                                                        u_lower_left_ll,
                                                                        orientation,
                                                                        equations)
                    noncons_secondary_lower_right = nonconservative_flux(u_lower_right_rr,
                                                                         u_lower_right_ll,
                                                                         orientation,
                                                                         equations)
                    # Add to primary and secondary temporary storage
                    multiply_add_to_node_vars!(fstar_primary_upper_left, 0.5f0,
                                               noncons_primary_upper_left,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_primary_upper_right, 0.5f0,
                                               noncons_primary_upper_right,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_primary_lower_left, 0.5f0,
                                               noncons_primary_lower_left,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_primary_lower_right, 0.5f0,
                                               noncons_primary_lower_right,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_secondary_upper_left, 0.5f0,
                                               noncons_secondary_upper_left,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_secondary_upper_right, 0.5f0,
                                               noncons_secondary_upper_right,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_secondary_lower_left, 0.5f0,
                                               noncons_secondary_lower_left,
                                               equations, dg, i, j)
                    multiply_add_to_node_vars!(fstar_secondary_lower_right, 0.5f0,
                                               noncons_secondary_lower_right,
                                               equations, dg, i, j)
                end
            end

            mortar_fluxes_to_elements!(surface_flux_values,
                                       mesh, equations, mortar_l2, dg, cache, mortar,
                                       fstar_primary_upper_left,
                                       fstar_primary_upper_right,
                                       fstar_primary_lower_left,
                                       fstar_primary_lower_right,
                                       fstar_secondary_upper_left,
                                       fstar_secondary_upper_right,
                                       fstar_secondary_lower_left,
                                       fstar_secondary_lower_right,
                                       fstar_tmp1)
        end
    end

    return nothing
end

Base.@propagate_inbounds function calc_fstar!(destination::AbstractArray{<:Any, 3},
                                              equations,
                                              surface_flux, dg::DGSEM,
                                              u_interfaces, interface, orientation)
    for j in eachnode(dg), i in eachnode(dg)
        # Call pointwise two-point numerical flux function
        u_ll, u_rr = get_surface_node_vars(u_interfaces, equations, dg, i, j, interface)
        flux = surface_flux(u_ll, u_rr, orientation, equations)

        # Copy flux to left and right element storage
        set_node_vars!(destination, flux, equations, dg, i, j)
    end

    return nothing
end

Base.@propagate_inbounds function mortar_fluxes_to_elements!(surface_flux_values,
                                                             mesh::TreeMesh{3},
                                                             equations,
                                                             mortar_l2::LobattoLegendreMortarL2,
                                                             dg::DGSEM, cache,
                                                             mortar,
                                                             fstar_primary_upper_left,
                                                             fstar_primary_upper_right,
                                                             fstar_primary_lower_left,
                                                             fstar_primary_lower_right,
                                                             fstar_secondary_upper_left,
                                                             fstar_secondary_upper_right,
                                                             fstar_secondary_lower_left,
                                                             fstar_secondary_lower_right,
                                                             fstar_tmp1)
    lower_left_element = cache.mortars.neighbor_ids[1, mortar]
    lower_right_element = cache.mortars.neighbor_ids[2, mortar]
    upper_left_element = cache.mortars.neighbor_ids[3, mortar]
    upper_right_element = cache.mortars.neighbor_ids[4, mortar]
    large_element = cache.mortars.neighbor_ids[5, mortar]

    # Copy flux small to small
    if cache.mortars.large_sides[mortar] == 1 # -> small elements on right side
        if cache.mortars.orientations[mortar] == 1
            # L2 mortars in x-direction
            direction = 1
        elseif cache.mortars.orientations[mortar] == 2
            # L2 mortars in y-direction
            direction = 3
        else # if cache.mortars.orientations[mortar] == 3
            # L2 mortars in z-direction
            direction = 5
        end
    else # large_sides[mortar] == 2 -> small elements on left side
        if cache.mortars.orientations[mortar] == 1
            # L2 mortars in x-direction
            direction = 2
        elseif cache.mortars.orientations[mortar] == 2
            # L2 mortars in y-direction
            direction = 4
        else # if cache.mortars.orientations[mortar] == 3
            # L2 mortars in z-direction
            direction = 6
        end
    end
    surface_flux_values[:, :, :, direction, upper_left_element] .= fstar_primary_upper_left
    surface_flux_values[:, :, :, direction, upper_right_element] .= fstar_primary_upper_right
    surface_flux_values[:, :, :, direction, lower_left_element] .= fstar_primary_lower_left
    surface_flux_values[:, :, :, direction, lower_right_element] .= fstar_primary_lower_right

    # Project small fluxes to large element
    if cache.mortars.large_sides[mortar] == 1 # -> small elements on right side
        if cache.mortars.orientations[mortar] == 1
            # L2 mortars in x-direction
            direction = 2
        elseif cache.mortars.orientations[mortar] == 2
            # L2 mortars in y-direction
            direction = 4
        else # if cache.mortars.orientations[mortar] == 3
            # L2 mortars in z-direction
            direction = 6
        end
    else # large_sides[mortar] == 2 -> small elements on left side
        if cache.mortars.orientations[mortar] == 1
            # L2 mortars in x-direction
            direction = 1
        elseif cache.mortars.orientations[mortar] == 2
            # L2 mortars in y-direction
            direction = 3
        else # if cache.mortars.orientations[mortar] == 3
            # L2 mortars in z-direction
            direction = 5
        end
    end

    multiply_dimensionwise!(view(surface_flux_values, :, :, :, direction,
                                 large_element),
                            mortar_l2.reverse_lower, mortar_l2.reverse_upper,
                            fstar_secondary_upper_left, fstar_tmp1)
    add_multiply_dimensionwise!(view(surface_flux_values, :, :, :, direction,
                                     large_element),
                                mortar_l2.reverse_upper, mortar_l2.reverse_upper,
                                fstar_secondary_upper_right, fstar_tmp1)
    add_multiply_dimensionwise!(view(surface_flux_values, :, :, :, direction,
                                     large_element),
                                mortar_l2.reverse_lower, mortar_l2.reverse_lower,
                                fstar_secondary_lower_left, fstar_tmp1)
    add_multiply_dimensionwise!(view(surface_flux_values, :, :, :, direction,
                                     large_element),
                                mortar_l2.reverse_upper, mortar_l2.reverse_lower,
                                fstar_secondary_lower_right, fstar_tmp1)

    return nothing
end

function calc_surface_integral!(backend::Nothing, du, u,
                                mesh::Union{TreeMesh{3}, StructuredMesh{3}},
                                equations, surface_integral::SurfaceIntegralWeakForm,
                                dg::DGSEM, cache)
    @unpack inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements

    # This computes the **negative** surface integral contribution,
    # i.e., M^{-1} * boundary_interpolation^T (which is for Gauss-Lobatto DGSEM just M^{-1} * B)
    # and the missing "-" is taken care of by `apply_jacobian!`.
    #
    # We also use explicit assignments instead of `+=` and `-=` to let `@muladd`
    # turn these into FMAs (see comment at the top of the file).
    factor = inverse_weights[1] # For LGL basis: Identical to weighted boundary interpolation at x = ±1

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(du, mesh, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for m in eachnode(dg), l in eachnode(dg)
                for v in eachvariable(equations)
                    # surface at -x
                    du[v, 1, l, m, element] = (du[v, 1, l, m, element] -
                                               surface_flux_values[v, l, m, 1,
                                                                   element] *
                                               factor)

                    # surface at +x
                    du[v, nnodes(dg), l, m, element] = (du[v, nnodes(dg), l, m,
                                                           element] +
                                                        surface_flux_values[v, l, m, 2,
                                                                            element] *
                                                        factor)

                    # surface at -y
                    du[v, l, 1, m, element] = (du[v, l, 1, m, element] -
                                               surface_flux_values[v, l, m, 3,
                                                                   element] *
                                               factor)

                    # surface at +y
                    du[v, l, nnodes(dg), m, element] = (du[v, l, nnodes(dg), m,
                                                           element] +
                                                        surface_flux_values[v, l, m, 4,
                                                                            element] *
                                                        factor)

                    # surface at -z
                    du[v, l, m, 1, element] = (du[v, l, m, 1, element] -
                                               surface_flux_values[v, l, m, 5,
                                                                   element] *
                                               factor)

                    # surface at +z
                    du[v, l, m, nnodes(dg), element] = (du[v, l, m, nnodes(dg),
                                                           element] +
                                                        surface_flux_values[v, l, m, 6,
                                                                            element] *
                                                        factor)
                end
            end
        end
    end

    return nothing
end

function apply_jacobian!(backend::Nothing, du, mesh::TreeMesh{3},
                         equations, dg::DG, cache)
    @unpack inverse_jacobian = cache.elements

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(du, mesh, equations, dg, cache)
        check_axes(cache.elements, equations, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            # Negative sign included to account for the negated surface and volume terms,
            # see e.g. the computation of `derivative_hat` in the basis setup and
            # the comment in `calc_surface_integral!`.
            factor = -inverse_jacobian[element]

            for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
                for v in eachvariable(equations)
                    du[v, i, j, k, element] *= factor
                end
            end
        end
    end

    return nothing
end

# Need dimension specific version to avoid error at dispatching
function calc_sources!(backend::Nothing, du, u, t, source_terms::Nothing,
                       equations::AbstractEquations{3}, dg::DG, cache)
    return nothing
end

# The type parameter `Source` forces Julia to specialize on `source_terms`. Otherwise,
# Julia v1.10 and v1.11 cannot infer the call of `source_terms` with the splatted auxiliary
# variables below, which allocates (see JuliaLang/julia#58070).
function calc_sources!(backend::Nothing, du, u, t, source_terms::Source,
                       equations::AbstractEquations{3}, dg::DG, cache) where {Source}
    @unpack node_coordinates = cache.elements

    # `nothing` if the equations do not have auxiliary variables
    aux = get_aux_vars(cache)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, Val(3), equations, dg, cache)
        check_axes(du, Val(3), equations, dg, cache)
        check_axes(cache.elements, equations, dg, cache)
        check_axes_aux(aux, equations, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
                u_local = get_node_vars(u, equations, dg, i, j, k, element)
                aux_local = get_aux_node_vars(aux, equations, dg,
                                              i, j, k, element)
                x_local = get_node_coords(node_coordinates, equations, dg,
                                          i, j, k, element)
                du_local = source_terms(u_local, aux_local..., x_local, t, equations)
                add_to_node_vars!(du, du_local, equations, dg, i, j, k, element)
            end
        end
    end

    return nothing
end
end # @muladd
