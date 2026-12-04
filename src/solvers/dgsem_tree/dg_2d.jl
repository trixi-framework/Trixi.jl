# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# everything related to a DG semidiscretization in 2D,
# currently limited to Lobatto-Legendre nodes

# This method is called when a SemidiscretizationHyperbolic is constructed.
# It constructs the basic `cache` used throughout the simulation to compute
# the RHS etc.
function create_cache_hyperbolic(mesh::Union{TreeMesh{2}, TreeMesh{3}}, equations,
                                 dg::DG, RealT, uEltype)
    # Get cells for which an element needs to be created (i.e. all leaf cells)
    leaf_cell_ids = local_leaf_cells(mesh.tree)

    elements = init_elements(leaf_cell_ids, mesh, equations, dg.basis, RealT, uEltype)

    interfaces = init_interfaces(leaf_cell_ids, mesh, elements)

    boundaries = init_boundaries(leaf_cell_ids, mesh, elements, dg.basis)

    mortars = init_mortars(leaf_cell_ids, mesh, elements, dg.mortar)

    # Container cache
    cache = (; elements, interfaces, boundaries, mortars)

    # Add Volume-Integral cache
    cache = (; cache...,
             create_cache_all_volume_integrals(mesh, equations, dg.volume_integral,
                                               dg, cache, uEltype)...)
    # Add Mortar cache
    cache = (; cache..., create_cache_mortar(mesh, equations, dg.mortar, uEltype)...)

    return cache
end

function create_f_threaded(mesh::AbstractTensorProductMesh{2}, equations,
                           dg::DG, uEltype)
    A3d = Array{uEltype, 3}

    f1_L_threaded = A3d[A3d(undef, nvariables(equations),
                            nnodes(dg) + 1, nnodes(dg))
                        for _ in 1:Threads.maxthreadid()]
    f1_R_threaded = A3d[A3d(undef, nvariables(equations),
                            nnodes(dg) + 1, nnodes(dg))
                        for _ in 1:Threads.maxthreadid()]
    f2_L_threaded = A3d[A3d(undef, nvariables(equations),
                            nnodes(dg), nnodes(dg) + 1)
                        for _ in 1:Threads.maxthreadid()]
    f2_R_threaded = A3d[A3d(undef, nvariables(equations),
                            nnodes(dg), nnodes(dg) + 1)
                        for _ in 1:Threads.maxthreadid()]

    @threaded for t in eachindex(f1_L_threaded)
        f1_L_threaded[t][:, 1, :] .= zero(uEltype)
        f1_R_threaded[t][:, 1, :] .= zero(uEltype)
        f1_L_threaded[t][:, nnodes(dg) + 1, :] .= zero(uEltype)
        f1_R_threaded[t][:, nnodes(dg) + 1, :] .= zero(uEltype)

        f2_L_threaded[t][:, :, 1] .= zero(uEltype)
        f2_R_threaded[t][:, :, 1] .= zero(uEltype)
        f2_L_threaded[t][:, :, nnodes(dg) + 1] .= zero(uEltype)
        f2_R_threaded[t][:, :, nnodes(dg) + 1] .= zero(uEltype)
    end

    return f1_L_threaded, f1_R_threaded,
           f2_L_threaded, f2_R_threaded
end

# Check whether the thread-local buffers created by `create_f_threaded` have the axes
# we assume in the inner loops of Trixi.jl.
function check_axes_f_threaded(f1_L_threaded, f1_R_threaded,
                               f2_L_threaded, f2_R_threaded,
                               mesh::AbstractTensorProductMesh{2}, equations, dg::DG)
    f1_axes = (eachvariable(equations), Base.OneTo(nnodes(dg) + 1), eachnode(dg))
    f2_axes = (eachvariable(equations), eachnode(dg), Base.OneTo(nnodes(dg) + 1))
    check_axes_threaded(f1_L_threaded, f1_axes)
    check_axes_threaded(f1_R_threaded, f1_axes)
    check_axes_threaded(f2_L_threaded, f2_axes)
    check_axes_threaded(f2_R_threaded, f2_axes)

    return nothing
end

# Preallocated storage for the finite volume fluxes on the subcells, called from
# `create_cache_volume_integral` of subcell-based volume integrals
# (`AbstractVolumeIntegralSubcell`).
function create_cache_subcell_fv(mesh::TreeMesh{2}, equations,
                                 dg::DG, cache_containers, uEltype)
    fstar1_L_threaded, fstar1_R_threaded,
    fstar2_L_threaded, fstar2_R_threaded = create_f_threaded(mesh, equations, dg,
                                                             uEltype)

    return (; fstar1_L_threaded, fstar1_R_threaded,
            fstar2_L_threaded, fstar2_R_threaded)
end

# Check whether the storage created by `create_cache_subcell_fv` has the axes we
# assume in the inner loops of Trixi.jl.
function check_axes_subcell_fv(mesh::TreeMesh{2}, equations, dg::DG, cache)
    check_axes_f_threaded(cache.fstar1_L_threaded, cache.fstar1_R_threaded,
                          cache.fstar2_L_threaded, cache.fstar2_R_threaded,
                          mesh, equations, dg)

    return nothing
end

# The methods below are specialized on the mortar type
# and called from `create_cache_hyperbolic`.
function create_cache_mortar(mesh::TreeMesh{2}, equations,
                             mortar_l2::Union{LobattoLegendreMortarL2,
                                              UniformFiniteVolumeBasis}, uEltype)
    MA2d = MArray{Tuple{nvariables(equations), nnodes(mortar_l2)},
                  uEltype, 2,
                  nvariables(equations) * nnodes(mortar_l2)}
    fstar_primary_upper_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    fstar_primary_lower_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    fstar_secondary_upper_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    fstar_secondary_lower_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]

    cache = (; fstar_primary_upper_threaded, fstar_primary_lower_threaded,
             fstar_secondary_upper_threaded, fstar_secondary_lower_threaded)

    return cache
end

function create_cache_mortar(mesh::TreeMesh{2}, equations,
                             mortar_ec::LobattoLegendreMortarEC, uEltype)
    # Thread-local storage for the standard mortar fluxes as for `MortarL2`.
    # Only the primary fluxes are used since only conservative equations
    # are supported.
    MA2d = MArray{Tuple{nvariables(equations), nnodes(mortar_ec)},
                  uEltype, 2,
                  nvariables(equations) * nnodes(mortar_ec)}
    fstar_primary_upper_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    fstar_primary_lower_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    fstar_secondary_upper_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    fstar_secondary_lower_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]

    # Two-point fluxes between all large face nodes and all mortar nodes
    # required for the entropy correction terms
    MA3d = MArray{Tuple{nvariables(equations), nnodes(mortar_ec), nnodes(mortar_ec)},
                  uEltype, 3,
                  nvariables(equations) * nnodes(mortar_ec) * nnodes(mortar_ec)}
    fstar_upper_correction_threaded = MA3d[MA3d(undef) for _ in 1:Threads.maxthreadid()]
    fstar_lower_correction_threaded = MA3d[MA3d(undef) for _ in 1:Threads.maxthreadid()]

    cache = (; fstar_primary_upper_threaded, fstar_primary_lower_threaded,
             fstar_secondary_upper_threaded, fstar_secondary_lower_threaded,
             fstar_upper_correction_threaded, fstar_lower_correction_threaded)

    return cache
end

# TODO: Taal discuss/refactor timer, allowing users to pass a custom timer?

# This function is valid for all non-conforming mesh types, i.e.,
# all meshes that do involve mortar operations.
# Thus, we can use it for the serial (i.e., non-distributed memory parallelized)
# 2D/3D `TreeMesh`es, `P4estMesh`es, and `T8codeMesh`es.
function rhs_hyperbolic!(backend::Nothing,
                         du, u, t,
                         mesh::Union{TreeMesh{2}, P4estMesh{2}, P4estMeshView{2},
                                     T8codeMesh{2},
                                     TreeMesh{3}, P4estMesh{3}, T8codeMesh{3}},
                         equations,
                         boundary_conditions, source_terms::Source,
                         dg::DG, cache) where {Source}
    # Reset du
    @trixi_timeit timer() "reset ∂u/∂t" begin
        set_zero!(du, dg, cache)
    end

    # Calculate volume integral
    @trixi_timeit timer() "volume integral" begin
        calc_volume_integral!(backend, du, u, mesh,
                              have_nonconservative_terms(equations), equations,
                              dg.volume_integral, dg, cache)
    end

    # Prolong solution to interfaces
    @trixi_timeit timer() "prolong2interfaces" begin
        prolong2interfaces!(backend, cache, u, mesh, equations, dg)
    end

    # Calculate interface fluxes
    @trixi_timeit timer() "interface flux" begin
        calc_interface_flux!(backend, cache.elements.surface_flux_values, mesh,
                             have_nonconservative_terms(equations), equations,
                             dg.surface_integral, dg, cache)
    end

    # Prolong solution to boundaries
    @trixi_timeit timer() "prolong2boundaries" begin
        prolong2boundaries!(backend, cache, u, mesh, equations, dg)
    end

    # Calculate boundary fluxes
    @trixi_timeit timer() "boundary flux" begin
        calc_boundary_flux!(backend, cache, t, boundary_conditions, mesh, equations,
                            dg.surface_integral, dg)
    end

    # Prolong solution to mortars
    @trixi_timeit timer() "prolong2mortars" begin
        prolong2mortars!(cache, u, mesh, equations,
                         dg.mortar, dg)
    end

    # Calculate mortar fluxes
    @trixi_timeit timer() "mortar flux" begin
        calc_mortar_flux!(cache.elements.surface_flux_values, u,
                          mesh, have_nonconservative_terms(equations), equations,
                          dg.mortar, dg.surface_integral, dg, cache)
    end

    # Calculate surface integrals
    @trixi_timeit timer() "surface integral" begin
        calc_surface_integral!(backend, du, u, mesh, equations,
                               dg.surface_integral, dg, cache)
    end

    # Apply Jacobian from mapping to reference element
    @trixi_timeit timer() "Jacobian" begin
        apply_jacobian!(backend, du, mesh, equations, dg, cache)
    end

    # Calculate source terms
    @trixi_timeit timer() "source terms" begin
        calc_sources!(backend, du, u, t, source_terms, equations, dg, cache)
    end

    return nothing
end

#=
`weak_form_kernel!` is only implemented for conserved terms as
non-conservative terms should always be discretized in conjunction with a flux-splitting scheme,
see `flux_differencing_kernel!`.
This treatment is required to achieve, e.g., entropy-stability or well-balancedness.
See also https://github.com/trixi-framework/Trixi.jl/issues/1671#issuecomment-1765644064
=#
Base.@propagate_inbounds function weak_form_kernel!(du, u,
                                                    element,
                                                    ::Type{<:TreeMesh{2}},
                                                    have_nonconservative_terms::False,
                                                    equations,
                                                    dg::DGSEM,
                                                    cache, alpha = true)
    # true * [some floating point value] == [exactly the same floating point value]
    # This can (hopefully) be optimized away due to constant propagation.
    @unpack derivative_hat = dg.basis

    # Calculate volume terms in one element
    for j in eachnode(dg), i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, j, element)

        flux1 = flux(u_node, 1, equations)
        for ii in eachnode(dg)
            multiply_add_to_node_vars!(du, alpha * derivative_hat[ii, i], flux1,
                                       equations, dg, ii, j, element)
        end

        flux2 = flux(u_node, 2, equations)
        for jj in eachnode(dg)
            multiply_add_to_node_vars!(du, alpha * derivative_hat[jj, j], flux2,
                                       equations, dg, i, jj, element)
        end
    end

    return nothing
end

Base.@propagate_inbounds function flux_differencing_kernel!(du, u,
                                                            element,
                                                            ::Type{<:TreeMesh{2}},
                                                            have_nonconservative_terms::False,
                                                            equations,
                                                            volume_flux, dg::DGSEM,
                                                            cache, alpha = true)
    # true * [some floating point value] == [exactly the same floating point value]
    # This can (hopefully) be optimized away due to constant propagation.
    @unpack derivative_split = dg.basis

    # Calculate volume integral in one element
    for j in eachnode(dg), i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, j, element)

        # All diagonal entries of `derivative_split` are zero. Thus, we can skip
        # the computation of the diagonal terms. In addition, we use the symmetry
        # of the `volume_flux` to save half of the possible two-point flux
        # computations.

        # x direction
        for ii in (i + 1):nnodes(dg)
            u_node_ii = get_node_vars(u, equations, dg, ii, j, element)
            flux1 = volume_flux(u_node, u_node_ii, 1, equations)
            multiply_add_to_node_vars!(du, alpha * derivative_split[i, ii], flux1,
                                       equations, dg, i, j, element)
            multiply_add_to_node_vars!(du, alpha * derivative_split[ii, i], flux1,
                                       equations, dg, ii, j, element)
        end

        # y direction
        for jj in (j + 1):nnodes(dg)
            u_node_jj = get_node_vars(u, equations, dg, i, jj, element)
            flux2 = volume_flux(u_node, u_node_jj, 2, equations)
            multiply_add_to_node_vars!(du, alpha * derivative_split[j, jj], flux2,
                                       equations, dg, i, j, element)
            multiply_add_to_node_vars!(du, alpha * derivative_split[jj, j], flux2,
                                       equations, dg, i, jj, element)
        end
    end
end

Base.@propagate_inbounds function flux_differencing_kernel!(du, u,
                                                            element,
                                                            MeshT::Type{<:TreeMesh{2}},
                                                            have_nonconservative_terms::True,
                                                            equations,
                                                            volume_flux, dg::DGSEM,
                                                            cache, alpha = true)
    # true * [some floating point value] == [exactly the same floating point value]
    # This can (hopefully) be optimized away due to constant propagation.
    @unpack derivative_split = dg.basis
    symmetric_flux, nonconservative_flux = volume_flux

    # Apply the symmetric flux as usual
    flux_differencing_kernel!(du, u, element, MeshT, False(), equations, symmetric_flux,
                              dg, cache, alpha)

    # Calculate the remaining volume terms using the nonsymmetric generalized flux
    for j in eachnode(dg), i in eachnode(dg)
        u_node = get_node_vars(u, equations, dg, i, j, element)

        # The diagonal terms are zero since the diagonal of `derivative_split`
        # is zero. We ignore this for now.

        # x direction
        integral_contribution = zero(u_node)
        for ii in eachnode(dg)
            u_node_ii = get_node_vars(u, equations, dg, ii, j, element)
            noncons_flux1 = nonconservative_flux(u_node, u_node_ii, 1, equations)
            integral_contribution = integral_contribution +
                                    derivative_split[i, ii] * noncons_flux1
        end

        # y direction
        for jj in eachnode(dg)
            u_node_jj = get_node_vars(u, equations, dg, i, jj, element)
            noncons_flux2 = nonconservative_flux(u_node, u_node_jj, 2, equations)
            integral_contribution = integral_contribution +
                                    derivative_split[j, jj] * noncons_flux2
        end

        # The factor 0.5 cancels the factor 2 in the flux differencing form
        multiply_add_to_node_vars!(du, alpha * 0.5f0, integral_contribution, equations,
                                   dg, i, j, element)
    end
end

Base.@propagate_inbounds function fvO2_kernel!(du, u,
                                               MeshT::Type{<:Union{TreeMesh{2},
                                                                   StructuredMesh{2},
                                                                   UnstructuredMesh2D,
                                                                   P4estMesh{2},
                                                                   T8codeMesh{2}}},
                                               have_nonconservative_terms, equations,
                                               volume_flux_fv, dg::DGSEM, cache,
                                               element,
                                               sc_interface_coords, reconstruction_mode,
                                               slope_limiter, cons2recon, recon2cons,
                                               alpha = true)
    @unpack fstar1_L_threaded, fstar1_R_threaded, fstar2_L_threaded, fstar2_R_threaded = cache
    @unpack inverse_weights = dg.basis # Plays role of inverse DG-subcell sizes

    # Calculate FV two-point fluxes
    fstar1_L = fstar1_L_threaded[Threads.threadid()]
    fstar2_L = fstar2_L_threaded[Threads.threadid()]
    fstar1_R = fstar1_R_threaded[Threads.threadid()]
    fstar2_R = fstar2_R_threaded[Threads.threadid()]
    calcflux_fvO2!(fstar1_L, fstar1_R, fstar2_L, fstar2_R, u, MeshT,
                   have_nonconservative_terms, equations,
                   volume_flux_fv, dg, element, cache,
                   sc_interface_coords, reconstruction_mode, slope_limiter,
                   cons2recon, recon2cons)

    # Calculate FV volume integral contribution
    for j in eachnode(dg), i in eachnode(dg)
        for v in eachvariable(equations)
            du[v, i, j, element] += (alpha *
                                     (inverse_weights[i] *
                                      (fstar1_L[v, i + 1, j] - fstar1_R[v, i, j]) +
                                      inverse_weights[j] *
                                      (fstar2_L[v, i, j + 1] - fstar2_R[v, i, j])))
        end
    end

    return nothing
end

Base.@propagate_inbounds function calcflux_fvO2!(fstar1_L, fstar1_R, fstar2_L, fstar2_R,
                                                 u, ::Type{<:TreeMesh{2}},
                                                 have_nonconservative_terms::False,
                                                 equations, volume_flux_fv, dg::DGSEM,
                                                 element, cache,
                                                 sc_interface_coords,
                                                 reconstruction_mode,
                                                 slope_limiter, cons2recon, recon2cons)
    for j in eachnode(dg), i in 2:nnodes(dg)
        # We compute FV02 fluxes at the (nnodes(dg) - 1) subcell boundaries
        # See `calcflux_fvO2!` in dg_1d.jl for a schematic of how it works

        # The left subcell node values are labelled `_ll` (left-left) and `_lr` (left-right), while
        # the right subcell node values are labelled `_rl` (right-left) and `_rr` (right-right).

        ## Obtain unlimited values in reconstruction variables ##

        # Note: If i - 2 = 0 we do not go to neighbor element, as one would do in a finite volume scheme.
        # Here, we keep it purely cell-local, thus overshoots between elements are not strictly ruled out,
        # **unless** `reconstruction_mode` is set to `reconstruction_O2_inner`
        u_ll = cons2recon(get_node_vars(u, equations, dg, max(1, i - 2), j, element),
                          equations)
        u_lr = cons2recon(get_node_vars(u, equations, dg, i - 1, j, element),
                          equations)
        u_rl = cons2recon(get_node_vars(u, equations, dg, i, j, element),
                          equations)
        # Note: If i + 1 > nnodes(dg) we do not go to neighbor element, as one would do in a finite volume scheme.
        # Here, we keep it purely cell-local, thus overshoots between elements are not strictly ruled out,
        # **unless** `reconstruction_mode` is set to `reconstruction_O2_inner`
        u_rr = cons2recon(get_node_vars(u, equations, dg, min(nnodes(dg), i + 1), j,
                                        element), equations)

        ## Reconstruct values at interfaces with limiting ##
        u_l, u_r = reconstruction_mode(u_ll, u_lr, u_rl, u_rr,
                                       sc_interface_coords, i,
                                       slope_limiter, dg)

        ## Convert reconstruction variables back to conservative variables ##
        flux = volume_flux_fv(recon2cons(u_l, equations), recon2cons(u_r, equations),
                              1, equations) # orientation 1: x direction

        set_node_vars!(fstar1_L, flux, equations, dg, i, j)
        set_node_vars!(fstar1_R, flux, equations, dg, i, j)
    end

    for j in 2:nnodes(dg), i in eachnode(dg)
        u_ll = cons2recon(get_node_vars(u, equations, dg, i, max(1, j - 2), element),
                          equations)
        u_lr = cons2recon(get_node_vars(u, equations, dg, i, j - 1, element),
                          equations)
        u_rl = cons2recon(get_node_vars(u, equations, dg, i, j, element),
                          equations)
        u_rr = cons2recon(get_node_vars(u, equations, dg, i, min(nnodes(dg), j + 1),
                                        element), equations)

        u_l, u_r = reconstruction_mode(u_ll, u_lr, u_rl, u_rr,
                                       sc_interface_coords, j,
                                       slope_limiter, dg)

        flux = volume_flux_fv(recon2cons(u_l, equations), recon2cons(u_r, equations),
                              2, equations) # orientation 2: y direction

        set_node_vars!(fstar2_L, flux, equations, dg, i, j)
        set_node_vars!(fstar2_R, flux, equations, dg, i, j)
    end

    return nothing
end

Base.@propagate_inbounds function fv_kernel!(du, u,
                                             MeshT::Type{<:Union{TreeMesh{2},
                                                                 StructuredMesh{2},
                                                                 UnstructuredMesh2D,
                                                                 P4estMesh{2},
                                                                 T8codeMesh{2}}},
                                             have_nonconservative_terms, equations,
                                             volume_flux_fv, dg::DGSEM, cache,
                                             element, alpha = true)
    @unpack fstar1_L_threaded, fstar1_R_threaded, fstar2_L_threaded, fstar2_R_threaded = cache
    @unpack inverse_weights = dg.basis # Plays role of inverse DG-subcell sizes

    # Calculate FV two-point fluxes
    fstar1_L = fstar1_L_threaded[Threads.threadid()]
    fstar2_L = fstar2_L_threaded[Threads.threadid()]
    fstar1_R = fstar1_R_threaded[Threads.threadid()]
    fstar2_R = fstar2_R_threaded[Threads.threadid()]
    calcflux_fv!(fstar1_L, fstar1_R, fstar2_L, fstar2_R, u, MeshT,
                 have_nonconservative_terms, equations, volume_flux_fv, dg, element,
                 cache)

    # Calculate FV volume integral contribution
    for j in eachnode(dg), i in eachnode(dg)
        for v in eachvariable(equations)
            du[v, i, j, element] += (alpha *
                                     (inverse_weights[i] *
                                      (fstar1_L[v, i + 1, j] - fstar1_R[v, i, j]) +
                                      inverse_weights[j] *
                                      (fstar2_L[v, i, j + 1] - fstar2_R[v, i, j])))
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
                                               u, ::Type{<:TreeMesh{2}},
                                               have_nonconservative_terms::False,
                                               equations, volume_flux_fv, dg::DGSEM,
                                               element, cache)
    for j in eachnode(dg), i in 2:nnodes(dg)
        u_ll = get_node_vars(u, equations, dg, i - 1, j, element)
        u_rr = get_node_vars(u, equations, dg, i, j, element)
        flux = volume_flux_fv(u_ll, u_rr, 1, equations) # orientation 1: x direction
        set_node_vars!(fstar1_L, flux, equations, dg, i, j)
        set_node_vars!(fstar1_R, flux, equations, dg, i, j)
    end

    for j in 2:nnodes(dg), i in eachnode(dg)
        u_ll = get_node_vars(u, equations, dg, i, j - 1, element)
        u_rr = get_node_vars(u, equations, dg, i, j, element)
        flux = volume_flux_fv(u_ll, u_rr, 2, equations) # orientation 2: y direction
        set_node_vars!(fstar2_L, flux, equations, dg, i, j)
        set_node_vars!(fstar2_R, flux, equations, dg, i, j)
    end

    return nothing
end

Base.@propagate_inbounds function calcflux_fv!(fstar1_L, fstar1_R, fstar2_L, fstar2_R,
                                               u, ::Type{<:TreeMesh{2}},
                                               have_nonconservative_terms::True,
                                               equations, volume_flux_fv, dg::DGSEM,
                                               element, cache)
    volume_flux, nonconservative_flux = volume_flux_fv

    # Fluxes in x-direction
    for j in eachnode(dg), i in 2:nnodes(dg)
        u_ll = get_node_vars(u, equations, dg, i - 1, j, element)
        u_rr = get_node_vars(u, equations, dg, i, j, element)

        # Compute conservative part
        f1 = volume_flux(u_ll, u_rr, 1, equations) # orientation 1: x direction

        # Compute nonconservative part
        # Note the factor 0.5 necessary for the nonconservative fluxes based on
        # the interpretation of global SBP operators coupled discontinuously via
        # central fluxes/SATs
        f1_L = f1 + 0.5f0 * nonconservative_flux(u_ll, u_rr, 1, equations)
        f1_R = f1 + 0.5f0 * nonconservative_flux(u_rr, u_ll, 1, equations)

        # Copy to temporary storage
        set_node_vars!(fstar1_L, f1_L, equations, dg, i, j)
        set_node_vars!(fstar1_R, f1_R, equations, dg, i, j)
    end

    # Fluxes in y-direction
    for j in 2:nnodes(dg), i in eachnode(dg)
        u_ll = get_node_vars(u, equations, dg, i, j - 1, element)
        u_rr = get_node_vars(u, equations, dg, i, j, element)

        # Compute conservative part
        f2 = volume_flux(u_ll, u_rr, 2, equations) # orientation 2: y direction

        # Compute nonconservative part
        # Note the factor 0.5 necessary for the nonconservative fluxes based on
        # the interpretation of global SBP operators coupled discontinuously via
        # central fluxes/SATs
        f2_L = f2 + 0.5f0 * nonconservative_flux(u_ll, u_rr, 2, equations)
        f2_R = f2 + 0.5f0 * nonconservative_flux(u_rr, u_ll, 2, equations)

        # Copy to temporary storage
        set_node_vars!(fstar2_L, f2_L, equations, dg, i, j)
        set_node_vars!(fstar2_R, f2_R, equations, dg, i, j)
    end

    return nothing
end

function prolong2interfaces!(backend::Nothing, cache, u, mesh::TreeMesh{2}, equations,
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
                for j in eachnode(dg), v in eachvariable(equations)
                    interfaces_u[1, v, j, interface] = u[v, nnodes(dg), j, left_element]
                    interfaces_u[2, v, j, interface] = u[v, 1, j, right_element]
                end
            else # if orientations[interface] == 2
                # interface in y-direction
                for i in eachnode(dg), v in eachvariable(equations)
                    interfaces_u[1, v, i, interface] = u[v, i, nnodes(dg), left_element]
                    interfaces_u[2, v, i, interface] = u[v, i, 1, right_element]
                end
            end
        end
    end

    return nothing
end

function prolong2interfaces!(backend::Nothing, cache, u, mesh::TreeMesh{2}, equations,
                             dg::DGSEM{<:GaussLegendreBasis})
    @unpack interfaces = cache
    @unpack orientations, neighbor_ids = interfaces
    @unpack boundary_interpolation = dg.basis
    interfaces_u = interfaces.u

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(interfaces, equations, dg, cache)
        check_axes(boundary_interpolation, (eachnode(dg), Base.OneTo(2)))
    end

    @threaded for interface in eachinterface(dg, cache)
        @inbounds begin
            left_element = neighbor_ids[1, interface]
            right_element = neighbor_ids[2, interface]

            if orientations[interface] == 1
                # interface in x-direction
                for j in eachnode(dg)
                    for v in eachvariable(equations)
                        # Interpolate to the interfaces using a local variable for
                        # the accumulation of values (to reduce global memory operations).
                        interface_u_1 = zero(eltype(interfaces_u))
                        interface_u_2 = zero(eltype(interfaces_u))
                        for ii in eachnode(dg)
                            # Not += to allow `@muladd` to turn these into FMAs
                            # (see comment at the top of the file)
                            interface_u_1 = (interface_u_1 +
                                             u[v, ii, j, left_element] *
                                             boundary_interpolation[ii, 2])
                            interface_u_2 = (interface_u_2 +
                                             u[v, ii, j, right_element] *
                                             boundary_interpolation[ii, 1])
                        end
                        interfaces_u[1, v, j, interface] = interface_u_1
                        interfaces_u[2, v, j, interface] = interface_u_2
                    end
                end
            else # if orientations[interface] == 2
                # interface in y-direction
                for i in eachnode(dg)
                    for v in eachvariable(equations)
                        interface_u_1 = zero(eltype(interfaces_u))
                        interface_u_2 = zero(eltype(interfaces_u))
                        for jj in eachnode(dg)
                            interface_u_1 = (interface_u_1 +
                                             u[v, i, jj, left_element] *
                                             boundary_interpolation[jj, 2])
                            interface_u_2 = (interface_u_2 +
                                             u[v, i, jj, right_element] *
                                             boundary_interpolation[jj, 1])
                        end
                        interfaces_u[1, v, i, interface] = interface_u_1
                        interfaces_u[2, v, i, interface] = interface_u_2
                    end
                end
            end
        end
    end

    return nothing
end

function calc_interface_flux!(backend::Nothing, surface_flux_values,
                              mesh::TreeMesh{2},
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
            left_direction = 2 * orientations[interface]
            right_direction = 2 * orientations[interface] - 1

            for i in eachnode(dg)
                # Call pointwise Riemann solver
                u_ll, u_rr = get_surface_node_vars(u, equations, dg, i, interface)
                flux = surface_flux(u_ll, u_rr, orientations[interface], equations)

                # Copy flux to left and right element storage
                for v in eachvariable(equations)
                    surface_flux_values[v, i, left_direction, left_id] = flux[v]
                    surface_flux_values[v, i, right_direction, right_id] = flux[v]
                end
            end
        end
    end

    return nothing
end

function calc_interface_flux!(backend::Nothing, surface_flux_values,
                              mesh::TreeMesh{2},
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
            left_direction = 2 * orientations[interface]
            right_direction = 2 * orientations[interface] - 1

            for i in eachnode(dg)
                # Call pointwise Riemann solver
                orientation = orientations[interface]
                u_ll, u_rr = get_surface_node_vars(u, equations, dg, i, interface)
                flux = surface_flux(u_ll, u_rr, orientation, equations)

                # Compute both nonconservative fluxes
                noncons_left = nonconservative_flux(u_ll, u_rr, orientation, equations)
                noncons_right = nonconservative_flux(u_rr, u_ll, orientation, equations)

                # Copy flux to left and right element storage
                for v in eachvariable(equations)
                    # Note the factor 0.5 necessary for the nonconservative fluxes based on
                    # the interpretation of global SBP operators coupled discontinuously via
                    # central fluxes/SATs
                    surface_flux_values[v, i, left_direction, left_id] = flux[v] +
                                                                         0.5f0 *
                                                                         noncons_left[v]
                    surface_flux_values[v, i, right_direction, right_id] = flux[v] +
                                                                           0.5f0 *
                                                                           noncons_right[v]
                end
            end
        end
    end

    return nothing
end

function prolong2boundaries!(backend::Nothing, cache, u,
                             mesh::TreeMesh{2}, equations, dg::DG)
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
                    for l in eachnode(dg), v in eachvariable(equations)
                        boundaries.u[1, v, l, boundary] = u[v, nnodes(dg), l, element]
                    end
                else # Element in +x direction of boundary
                    for l in eachnode(dg), v in eachvariable(equations)
                        boundaries.u[2, v, l, boundary] = u[v, 1, l, element]
                    end
                end
            else # if orientations[boundary] == 2
                # boundary in y-direction
                if neighbor_sides[boundary] == 1
                    # element in -y direction of boundary
                    for l in eachnode(dg), v in eachvariable(equations)
                        boundaries.u[1, v, l, boundary] = u[v, l, nnodes(dg), element]
                    end
                else
                    # element in +y direction of boundary
                    for l in eachnode(dg), v in eachvariable(equations)
                        boundaries.u[2, v, l, boundary] = u[v, l, 1, element]
                    end
                end
            end
        end
    end

    return nothing
end

function prolong2boundaries!(backend::Nothing, cache, u,
                             mesh::TreeMesh{2}, equations,
                             dg::DGSEM{<:GaussLegendreBasis})
    @unpack boundaries = cache
    @unpack orientations, neighbor_sides = boundaries
    @unpack boundary_interpolation = dg.basis

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(boundaries, equations, dg, cache)
        check_axes(boundary_interpolation, (eachnode(dg), Base.OneTo(2)))
    end

    @threaded for boundary in eachboundary(dg, cache)
        @inbounds begin
            element = boundaries.neighbor_ids[boundary]

            if orientations[boundary] == 1
                # boundary in x-direction
                if neighbor_sides[boundary] == 1
                    # element in -x direction of boundary => interpolate to right boundary node (+1)
                    for l in eachnode(dg)
                        for v in eachvariable(equations)
                            # Interpolate to the boundaries using a local variable for
                            # the accumulation of values (to reduce global memory operations).
                            boundary_u = zero(eltype(boundaries.u))
                            for ii in eachnode(dg)
                                # Not += to allow `@muladd` to turn these into FMAs
                                # (see comment at the top of the file)
                                boundary_u = (boundary_u +
                                              u[v, ii, l, element] *
                                              boundary_interpolation[ii, 2])
                            end
                            boundaries.u[1, v, l, boundary] = boundary_u
                        end
                    end
                else # element in +x direction of boundary => interpolate to left boundary node (-1)
                    for l in eachnode(dg)
                        for v in eachvariable(equations)
                            boundary_u = zero(eltype(boundaries.u))
                            for ii in eachnode(dg)
                                boundary_u = (boundary_u +
                                              u[v, ii, l, element] *
                                              boundary_interpolation[ii, 1])
                            end
                            boundaries.u[2, v, l, boundary] = boundary_u
                        end
                    end
                end
            else # if orientations[boundary] == 2
                # boundary in y-direction
                if neighbor_sides[boundary] == 1
                    # element in -y direction of boundary => interpolate to right boundary node (+1)
                    for l in eachnode(dg)
                        for v in eachvariable(equations)
                            boundary_u = zero(eltype(boundaries.u))
                            for jj in eachnode(dg)
                                boundary_u = (boundary_u +
                                              u[v, l, jj, element] *
                                              boundary_interpolation[jj, 2])
                            end
                            boundaries.u[1, v, l, boundary] = boundary_u
                        end
                    end
                else # element in +y direction of boundary => interpolate to left boundary node (-1)
                    for l in eachnode(dg)
                        for v in eachvariable(equations)
                            boundary_u = zero(eltype(boundaries.u))
                            for jj in eachnode(dg)
                                boundary_u = (boundary_u +
                                              u[v, l, jj, element] *
                                              boundary_interpolation[jj, 1])
                            end
                            boundaries.u[2, v, l, boundary] = boundary_u
                        end
                    end
                end
            end
        end
    end

    return nothing
end

function calc_boundary_flux!(backend::Nothing, cache, t,
                             boundary_conditions::NamedTuple,
                             mesh::TreeMesh{2}, equations, surface_integral, dg::DG)
    @unpack surface_flux_values = cache.elements
    @unpack n_boundaries_per_direction = cache.boundaries

    # Calculate indices
    lasts = accumulate(+, n_boundaries_per_direction)
    firsts = lasts - n_boundaries_per_direction .+ 1

    # Calc boundary fluxes in each direction
    calc_boundary_flux_by_direction!(surface_flux_values, t, boundary_conditions[1],
                                     have_nonconservative_terms(equations),
                                     equations, surface_integral, dg, cache,
                                     1, firsts[1], lasts[1])
    calc_boundary_flux_by_direction!(surface_flux_values, t, boundary_conditions[2],
                                     have_nonconservative_terms(equations),
                                     equations, surface_integral, dg, cache,
                                     2, firsts[2], lasts[2])
    calc_boundary_flux_by_direction!(surface_flux_values, t, boundary_conditions[3],
                                     have_nonconservative_terms(equations),
                                     equations, surface_integral, dg, cache,
                                     3, firsts[3], lasts[3])
    calc_boundary_flux_by_direction!(surface_flux_values, t, boundary_conditions[4],
                                     have_nonconservative_terms(equations),
                                     equations, surface_integral, dg, cache,
                                     4, firsts[4], lasts[4])

    return nothing
end

function calc_boundary_flux_by_direction!(surface_flux_values::AbstractArray{<:Any, 4},
                                          t,
                                          boundary_condition,
                                          have_nonconservative_terms::False, equations,
                                          surface_integral, dg::DG, cache,
                                          direction, first_boundary, last_boundary)
    @unpack surface_flux = surface_integral
    @unpack u, neighbor_ids, neighbor_sides, node_coordinates, orientations = cache.boundaries

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.boundaries, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, Val(2), equations, dg,
                                       cache)
    end

    @threaded for boundary in first_boundary:last_boundary
        @inbounds begin
            # Get neighboring element
            neighbor = neighbor_ids[boundary]

            for i in eachnode(dg)
                # Get boundary flux
                u_ll, u_rr = get_surface_node_vars(u, equations, dg, i, boundary)
                if neighbor_sides[boundary] == 1 # Element is on the left, boundary on the right
                    u_inner = u_ll
                else # Element is on the right, boundary on the left
                    u_inner = u_rr
                end
                x = get_node_coords(node_coordinates, equations, dg, i, boundary)
                flux = boundary_condition(u_inner, orientations[boundary], direction,
                                          x, t,
                                          surface_flux, equations)

                # Copy flux to left and right element storage
                for v in eachvariable(equations)
                    surface_flux_values[v, i, direction, neighbor] = flux[v]
                end
            end
        end
    end

    return nothing
end

function calc_boundary_flux_by_direction!(surface_flux_values::AbstractArray{<:Any, 4},
                                          t,
                                          boundary_condition,
                                          have_nonconservative_terms::True, equations,
                                          surface_integral, dg::DG, cache,
                                          direction, first_boundary, last_boundary)
    @unpack u, neighbor_ids, neighbor_sides, node_coordinates, orientations = cache.boundaries

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.boundaries, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, Val(2), equations, dg,
                                       cache)
    end

    @threaded for boundary in first_boundary:last_boundary
        @inbounds begin
            # Get neighboring element
            neighbor = neighbor_ids[boundary]

            for i in eachnode(dg)
                # Get boundary flux
                u_ll, u_rr = get_surface_node_vars(u, equations, dg, i, boundary)
                if neighbor_sides[boundary] == 1 # Element is on the left, boundary on the right
                    u_inner = u_ll
                else # Element is on the right, boundary on the left
                    u_inner = u_rr
                end
                x = get_node_coords(node_coordinates, equations, dg, i, boundary)
                flux, noncons_flux = boundary_condition(u_inner, orientations[boundary],
                                                        direction, x, t,
                                                        surface_integral.surface_flux,
                                                        equations)

                # Copy flux to left and right element storage
                for v in eachvariable(equations)
                    surface_flux_values[v, i, direction, neighbor] = flux[v] +
                                                                     0.5f0 *
                                                                     noncons_flux[v]
                end
            end
        end
    end

    return nothing
end

function prolong2mortars!(cache, u,
                          mesh::TreeMesh{2}, equations,
                          mortar_l2::Union{LobattoLegendreMortar,
                                           UniformFiniteVolumeBasis},
                          dg::Union{DGSEM, BlockFV})
    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(cache.mortars, equations, dg, cache)
    end

    @threaded for mortar in eachmortar(dg, cache)
        @inbounds begin
            large_element = cache.mortars.neighbor_ids[3, mortar]
            upper_element = cache.mortars.neighbor_ids[2, mortar]
            lower_element = cache.mortars.neighbor_ids[1, mortar]

            # Copy solution small to small
            if cache.mortars.large_sides[mortar] == 1 # -> small elements on right side
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    for l in eachnode(dg)
                        for v in eachvariable(equations)
                            cache.mortars.u_upper[2, v, l, mortar] = u[v, 1, l,
                                                                       upper_element]
                            cache.mortars.u_lower[2, v, l, mortar] = u[v, 1, l,
                                                                       lower_element]
                        end
                    end
                else
                    # L2 mortars in y-direction
                    for l in eachnode(dg)
                        for v in eachvariable(equations)
                            cache.mortars.u_upper[2, v, l, mortar] = u[v, l, 1,
                                                                       upper_element]
                            cache.mortars.u_lower[2, v, l, mortar] = u[v, l, 1,
                                                                       lower_element]
                        end
                    end
                end
            else # large_sides[mortar] == 2 -> small elements on left side
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    for l in eachnode(dg)
                        for v in eachvariable(equations)
                            cache.mortars.u_upper[1, v, l, mortar] = u[v, nnodes(dg), l,
                                                                       upper_element]
                            cache.mortars.u_lower[1, v, l, mortar] = u[v, nnodes(dg), l,
                                                                       lower_element]
                        end
                    end
                else
                    # L2 mortars in y-direction
                    for l in eachnode(dg)
                        for v in eachvariable(equations)
                            cache.mortars.u_upper[1, v, l, mortar] = u[v, l, nnodes(dg),
                                                                       upper_element]
                            cache.mortars.u_lower[1, v, l, mortar] = u[v, l, nnodes(dg),
                                                                       lower_element]
                        end
                    end
                end
            end

            # Interpolate large element face data to small interface locations
            if cache.mortars.large_sides[mortar] == 1 # -> large element on left side
                leftright = 1
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    u_large = view(u, :, nnodes(dg), :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, equations, dg)
                else
                    # L2 mortars in y-direction
                    u_large = view(u, :, :, nnodes(dg), large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, equations, dg)
                end
            else # large_sides[mortar] == 2 -> large element on right side
                leftright = 2
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    u_large = view(u, :, 1, :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, equations, dg)
                else
                    # L2 mortars in y-direction
                    u_large = view(u, :, :, 1, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, equations, dg)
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
                                                                                       2})
    multiply_dimensionwise!(view(mortars.u_upper, leftright, :, :, mortar),
                            mortar_l2.forward_upper, u_large)
    multiply_dimensionwise!(view(mortars.u_lower, leftright, :, :, mortar),
                            mortar_l2.forward_lower, u_large)
    return nothing
end

# Fallback for mortar types which do not need `equations` and `dg`
# to transfer the solution of the large element to the mortars
@inline function element_solutions_to_mortars!(mortars, mortar_type, leftright, mortar,
                                               u_large, equations, dg)
    return element_solutions_to_mortars!(mortars, mortar_type, leftright, mortar,
                                         u_large)
end

# For the entropy-conservative mortar the solution of the large element is interpolated
# to the mortars in entropy variables.
Base.@propagate_inbounds function element_solutions_to_mortars!(mortars,
                                                                mortar_ec::LobattoLegendreMortarEC,
                                                                leftright, mortar,
                                                                u_large::AbstractArray{<:Any,
                                                                                       2},
                                                                equations, dg)
    u_upper = view(mortars.u_upper, leftright, :, :, mortar)
    u_lower = view(mortars.u_lower, leftright, :, :, mortar)

    # Use the mortar storage to accumulate the interpolated entropy variables
    fill!(u_upper, zero(eltype(u_upper)))
    fill!(u_lower, zero(eltype(u_lower)))

    # Convert conservative variables to entropy variables and interpolate to mortars,
    # where `j` runs over the nodes of the large face and
    # `i` over the mortar nodes, i.e., the nodes of the small faces.
    for j in eachnode(dg)
        u_nodal_j = get_node_vars(u_large, equations, dg, j)
        w_nodal_j = cons2entropy(u_nodal_j, equations)
        for i in eachnode(dg)
            add_to_node_vars!(u_upper, mortar_ec.forward_upper[i, j] * w_nodal_j,
                              equations, dg, i)
            add_to_node_vars!(u_lower, mortar_ec.forward_lower[i, j] * w_nodal_j,
                              equations, dg, i)
        end
    end

    # Convert entropy variables back to conservative variables
    for i in eachnode(dg)
        # Upper mortar
        w_nodal_upper_i = get_node_vars(u_upper, equations, dg, i)
        u_nodal_upper_i = entropy2cons(w_nodal_upper_i, equations)
        set_node_vars!(u_upper, u_nodal_upper_i, equations, dg, i)

        # Lower mortar
        w_nodal_lower_i = get_node_vars(u_lower, equations, dg, i)
        u_nodal_lower_i = entropy2cons(w_nodal_lower_i, equations)
        set_node_vars!(u_lower, u_nodal_lower_i, equations, dg, i)
    end

    return nothing
end

function calc_mortar_flux!(surface_flux_values, u,
                           mesh::TreeMesh{2},
                           have_nonconservative_terms::False, equations,
                           mortar_l2::Union{LobattoLegendreMortarL2,
                                            UniformFiniteVolumeBasis},
                           surface_integral, dg::DG, cache)
    @unpack surface_flux = surface_integral
    @unpack u_lower, u_upper, orientations = cache.mortars
    @unpack fstar_primary_upper_threaded, fstar_primary_lower_threaded = cache

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.mortars, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
    end

    @threaded for mortar in eachmortar(dg, cache)
        @inbounds begin
            # Choose thread-specific pre-allocated container
            fstar_primary_upper = fstar_primary_upper_threaded[Threads.threadid()]
            fstar_primary_lower = fstar_primary_lower_threaded[Threads.threadid()]

            # Calculate fluxes
            orientation = orientations[mortar]
            calc_fstar!(fstar_primary_upper, equations, surface_flux, dg,
                        u_upper, mortar, orientation)
            calc_fstar!(fstar_primary_lower, equations, surface_flux, dg,
                        u_lower, mortar, orientation)

            # For non-conservative equations, we need two numerical fluxes
            # (primary and secondary). To use the same implementation of
            # `mortar_fluxes_to_elements!`, we pass the primary fluxes as
            # secondary fluxes as well in the conservative case. This is
            # possible since for conservative equations, numerical fluxes
            # are unique at interfaces (instead of having two different
            # fluxes/fluctuations for non-conservative equations).
            mortar_fluxes_to_elements!(surface_flux_values,
                                       mesh, equations, mortar_l2, dg, cache, mortar,
                                       fstar_primary_upper, fstar_primary_lower,
                                       fstar_primary_upper, fstar_primary_lower)
        end
    end

    return nothing
end

function calc_mortar_flux!(surface_flux_values, u,
                           mesh::TreeMesh{2},
                           have_nonconservative_terms::True, equations,
                           mortar_l2::LobattoLegendreMortarL2,
                           surface_integral, dg::DG, cache)
    surface_flux, nonconservative_flux = surface_integral.surface_flux
    @unpack u_lower, u_upper, orientations, large_sides = cache.mortars
    @unpack (fstar_primary_upper_threaded, fstar_primary_lower_threaded,
    fstar_secondary_upper_threaded, fstar_secondary_lower_threaded) = cache

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.mortars, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
    end

    @threaded for mortar in eachmortar(dg, cache)
        @inbounds begin
            # Choose thread-specific pre-allocated container
            fstar_primary_upper = fstar_primary_upper_threaded[Threads.threadid()]
            fstar_primary_lower = fstar_primary_lower_threaded[Threads.threadid()]
            fstar_secondary_upper = fstar_secondary_upper_threaded[Threads.threadid()]
            fstar_secondary_lower = fstar_secondary_lower_threaded[Threads.threadid()]

            # Calculate fluxes
            orientation = orientations[mortar]
            calc_fstar!(fstar_primary_upper, equations, surface_flux, dg,
                        u_upper, mortar, orientation)
            calc_fstar!(fstar_primary_lower, equations, surface_flux, dg,
                        u_lower, mortar, orientation)
            calc_fstar!(fstar_secondary_upper, equations, surface_flux, dg,
                        u_upper, mortar, orientation)
            calc_fstar!(fstar_secondary_lower, equations, surface_flux, dg,
                        u_lower, mortar, orientation)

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
                for i in eachnode(dg)
                    # Pull the left and right solutions
                    u_upper_ll, u_upper_rr = get_surface_node_vars(u_upper,
                                                                   equations, dg,
                                                                   i, mortar)
                    u_lower_ll, u_lower_rr = get_surface_node_vars(u_lower,
                                                                   equations, dg,
                                                                   i, mortar)
                    # Call pointwise nonconservative term
                    noncons_primary_upper = nonconservative_flux(u_upper_rr, u_upper_ll,
                                                                 orientation, equations)
                    noncons_primary_lower = nonconservative_flux(u_lower_rr, u_lower_ll,
                                                                 orientation, equations)
                    noncons_secondary_upper = nonconservative_flux(u_upper_ll,
                                                                   u_upper_rr,
                                                                   orientation,
                                                                   equations)
                    noncons_secondary_lower = nonconservative_flux(u_lower_ll,
                                                                   u_lower_rr,
                                                                   orientation,
                                                                   equations)
                    # Add to primary and secondary temporary storage
                    multiply_add_to_node_vars!(fstar_primary_upper, 0.5f0,
                                               noncons_primary_upper,
                                               equations, dg, i)
                    multiply_add_to_node_vars!(fstar_primary_lower, 0.5f0,
                                               noncons_primary_lower,
                                               equations, dg, i)
                    multiply_add_to_node_vars!(fstar_secondary_upper, 0.5f0,
                                               noncons_secondary_upper,
                                               equations, dg, i)
                    multiply_add_to_node_vars!(fstar_secondary_lower, 0.5f0,
                                               noncons_secondary_lower,
                                               equations, dg, i)
                end
            else # large_sides[mortar] == 2 -> small elements on the left
                for i in eachnode(dg)
                    # Pull the left and right solutions
                    u_upper_ll, u_upper_rr = get_surface_node_vars(u_upper,
                                                                   equations, dg,
                                                                   i, mortar)
                    u_lower_ll, u_lower_rr = get_surface_node_vars(u_lower,
                                                                   equations, dg,
                                                                   i, mortar)
                    # Call pointwise nonconservative term
                    noncons_primary_upper = nonconservative_flux(u_upper_ll, u_upper_rr,
                                                                 orientation, equations)
                    noncons_primary_lower = nonconservative_flux(u_lower_ll, u_lower_rr,
                                                                 orientation, equations)
                    noncons_secondary_upper = nonconservative_flux(u_upper_rr,
                                                                   u_upper_ll,
                                                                   orientation,
                                                                   equations)
                    noncons_secondary_lower = nonconservative_flux(u_lower_rr,
                                                                   u_lower_ll,
                                                                   orientation,
                                                                   equations)
                    # Add to primary and secondary temporary storage
                    multiply_add_to_node_vars!(fstar_primary_upper, 0.5f0,
                                               noncons_primary_upper,
                                               equations, dg, i)
                    multiply_add_to_node_vars!(fstar_primary_lower, 0.5f0,
                                               noncons_primary_lower,
                                               equations, dg, i)
                    multiply_add_to_node_vars!(fstar_secondary_upper, 0.5f0,
                                               noncons_secondary_upper,
                                               equations, dg, i)
                    multiply_add_to_node_vars!(fstar_secondary_lower, 0.5f0,
                                               noncons_secondary_lower,
                                               equations, dg, i)
                end
            end

            mortar_fluxes_to_elements!(surface_flux_values,
                                       mesh, equations, mortar_l2, dg, cache, mortar,
                                       fstar_primary_upper, fstar_primary_lower,
                                       fstar_secondary_upper, fstar_secondary_lower)
        end
    end

    return nothing
end

# For Gauss-Legendre DGSEM mortars are not yet implemented
function calc_mortar_flux!(surface_flux_values, u,
                           mesh::TreeMesh{2},
                           have_nonconservative_terms, equations,
                           mortar::Nothing, surface_integral,
                           dg::DGSEM{<:GaussLegendreBasis}, cache)
    @assert isempty(eachmortar(dg, cache))
    return nothing
end

function calc_mortar_flux!(surface_flux_values, u,
                           mesh::TreeMesh{2},
                           have_nonconservative_terms::False, equations,
                           mortar_ec::LobattoLegendreMortarEC,
                           surface_integral, dg::DGSEM, cache)
    @unpack surface_flux = surface_integral
    @unpack u_lower, u_upper, orientations, large_sides, neighbor_ids = cache.mortars
    @unpack fstar_primary_upper_threaded, fstar_primary_lower_threaded = cache
    @unpack fstar_upper_correction_threaded, fstar_lower_correction_threaded = cache

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(cache.mortars, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
    end

    @threaded for mortar in eachmortar(dg, cache)
        @inbounds begin
            # Choose thread-specific pre-allocated container
            fstar_upper = fstar_primary_upper_threaded[Threads.threadid()]
            fstar_lower = fstar_primary_lower_threaded[Threads.threadid()]

            # Calculate fluxes. The large-side mortar states are computed in
            # `prolong2mortars!` by interpolating the entropy variables of the large
            # element to the mortar nodes and converting back to conservative variables.
            orientation = orientations[mortar]
            calc_fstar!(fstar_upper, equations, surface_flux, dg,
                        u_upper, mortar, orientation)
            calc_fstar!(fstar_lower, equations, surface_flux, dg,
                        u_lower, mortar, orientation)

            # Conservative equations: primary and secondary fluxes coincide
            mortar_fluxes_to_elements!(surface_flux_values,
                                       mesh, equations, mortar_ec, dg, cache, mortar,
                                       fstar_upper, fstar_lower,
                                       fstar_upper, fstar_lower)

            ### Entropy correction procedure ###
            # Choose thread-specific pre-allocated container
            fstar_upper_correction = fstar_upper_correction_threaded[Threads.threadid()]
            fstar_lower_correction = fstar_lower_correction_threaded[Threads.threadid()]

            # Get large element data
            large_element = neighbor_ids[3, mortar]
            if large_sides[mortar] == 1 # -> large element on left side
                leftright = 1
                if orientation == 1
                    # Mortars in x-direction
                    direction = 2
                    u_large = view(u, :, nnodes(dg), :, large_element)
                else
                    # Mortars in y-direction
                    direction = 4
                    u_large = view(u, :, :, nnodes(dg), large_element)
                end
            else # large_sides[mortar] == 2 -> large element on right side
                leftright = 2
                if orientation == 1
                    # Mortars in x-direction
                    direction = 1
                    u_large = view(u, :, 1, :, large_element)
                else
                    # Mortars in y-direction
                    direction = 3
                    u_large = view(u, :, :, 1, large_element)
                end
            end
            u_large_upper = view(u_upper, leftright, :, :, mortar)
            u_large_lower = view(u_lower, leftright, :, :, mortar)

            # Perform flux correction to achieve entropy conservation/stability
            calc_flux_correction!(surface_flux_values, mortar_ec, dg, equations,
                                  u_large, u_large_upper, u_large_lower,
                                  orientation, direction, large_element,
                                  fstar_upper_correction, fstar_lower_correction)
        end
    end

    return nothing
end

# Entropy correction term of the large element, which is added after the standard
# mortar fluxes have been projected to the large element.
# With the two-point fluxes `F[i, j] = volume_flux(u_large[i], u_mortar[j])`
# between the large face nodes `i` and the mortar nodes `j`, where `u_mortar[j]` are the
# large-side mortar states obtained by interpolating the entropy variables of the large
# element to the mortar nodes (see `element_solutions_to_mortars!`), the correction reads
# `corr[i] = sum_j R[i, j] * (F[i, j] - sum_k P[j, k] * F[k, j])`,
# where `P` and `R` are the forward and reverse mortar operators.
# The correction is conservative, vanishes for constant states, and recovers
# entropy conservation for a symmetric, entropy-conservative `volume_flux`
# if `w_large[i] * R[i, j] == w_small[j] * P[j, i]` (LGL reverse operators).
Base.@propagate_inbounds function calc_flux_correction!(surface_flux_values,
                                                        mortar_ec::LobattoLegendreMortarEC,
                                                        dg::DGSEM, equations,
                                                        u_large, u_large_upper,
                                                        u_large_lower,
                                                        orientation, direction,
                                                        large_element,
                                                        fstar_upper_correction,
                                                        fstar_lower_correction)
    @unpack volume_flux, forward_upper, forward_lower, reverse_upper, reverse_lower = mortar_ec

    # Call pointwise two-point numerical flux function between all nodes `i` of the
    # large face and all nodes `j` of the upper/lower mortar.
    # Note: Due to symmetric fluxes, "left" and "right" is meaningless here
    for j in eachnode(dg)
        # Extract states of the mortars
        u_upper_j = get_node_vars(u_large_upper, equations, dg, j)
        u_lower_j = get_node_vars(u_large_lower, equations, dg, j)
        for i in eachnode(dg)
            # Extract state of the large element
            u_large_i = get_node_vars(u_large, equations, dg, i)

            # Calculate flux
            flux_upper = volume_flux(u_large_i, u_upper_j, orientation, equations)
            flux_lower = volume_flux(u_large_i, u_lower_j, orientation, equations)

            # Copy flux back to actual flux array
            set_node_vars!(fstar_upper_correction, flux_upper, equations, dg, i, j)
            set_node_vars!(fstar_lower_correction, flux_lower, equations, dg, i, j)
        end
    end

    for v in eachvariable(equations)
        # Loop over all nodes on the large face
        for i in eachnode(dg)
            # Calculate flux correction for node i
            flux_correction = zero(eltype(surface_flux_values))

            # Inner loop over mortar nodes
            for j in eachnode(dg)
                # j-local "forward" flux: flux between large node i and mortar node j
                f_j_upper = fstar_upper_correction[v, i, j]
                f_j_lower = fstar_lower_correction[v, i, j]

                # Subtract the interpolated flux, i.e., the fluxes between all large nodes k
                # and mortar node j, interpolated to mortar node j with the forward operator.
                # For constant states this cancels the "forward" flux exactly.
                for k in eachnode(dg)
                    f_j_upper -= forward_upper[j, k] * fstar_upper_correction[v, k, j]
                    f_j_lower -= forward_lower[j, k] * fstar_lower_correction[v, k, j]
                end

                # Project back to large node i with the reverse operators
                # and add to the flux correction
                flux_correction += (reverse_upper[i, j] * f_j_upper +
                                    reverse_lower[i, j] * f_j_lower)
            end

            # Finally add to surface flux values of the large element
            surface_flux_values[v, i, direction, large_element] += flux_correction
        end
    end

    return nothing
end

Base.@propagate_inbounds function calc_fstar!(destination::AbstractArray{<:Any, 2},
                                              equations,
                                              surface_flux, dg::Union{DGSEM, BlockFV},
                                              u_interfaces, interface, orientation)
    for i in eachnode(dg)
        # Call pointwise two-point numerical flux function
        u_ll, u_rr = get_surface_node_vars(u_interfaces, equations, dg, i, interface)
        flux = surface_flux(u_ll, u_rr, orientation, equations)

        # Copy flux to left and right element storage
        set_node_vars!(destination, flux, equations, dg, i)
    end

    return nothing
end

Base.@propagate_inbounds function mortar_fluxes_to_elements!(surface_flux_values,
                                                             mesh::TreeMesh{2},
                                                             equations,
                                                             mortar_l2::LobattoLegendreMortar,
                                                             dg::DGSEM, cache,
                                                             mortar,
                                                             fstar_primary_upper,
                                                             fstar_primary_lower,
                                                             fstar_secondary_upper,
                                                             fstar_secondary_lower)
    large_element = cache.mortars.neighbor_ids[3, mortar]
    upper_element = cache.mortars.neighbor_ids[2, mortar]
    lower_element = cache.mortars.neighbor_ids[1, mortar]

    # Copy flux small to small
    if cache.mortars.large_sides[mortar] == 1 # -> small elements on right side
        if cache.mortars.orientations[mortar] == 1
            # L2 mortars in x-direction
            direction = 1
        else
            # L2 mortars in y-direction
            direction = 3
        end
    else # large_sides[mortar] == 2 -> small elements on left side
        if cache.mortars.orientations[mortar] == 1
            # L2 mortars in x-direction
            direction = 2
        else
            # L2 mortars in y-direction
            direction = 4
        end
    end
    surface_flux_values[:, :, direction, upper_element] .= fstar_primary_upper
    surface_flux_values[:, :, direction, lower_element] .= fstar_primary_lower

    # Project small fluxes to large element
    if cache.mortars.large_sides[mortar] == 1 # -> large element on left side
        if cache.mortars.orientations[mortar] == 1
            # L2 mortars in x-direction
            direction = 2
        else
            # L2 mortars in y-direction
            direction = 4
        end
    else # large_sides[mortar] == 2 -> large element on right side
        if cache.mortars.orientations[mortar] == 1
            # L2 mortars in x-direction
            direction = 1
        else
            # L2 mortars in y-direction
            direction = 3
        end
    end

    # TODO: Taal performance
    # for v in eachvariable(equations)
    #   # The code below is semantically equivalent to
    #   # surface_flux_values[v, :, direction, large_element] .=
    #   #   (mortar_l2.reverse_upper * fstar_upper[v, :] + mortar_l2.reverse_lower * fstar_lower[v, :])
    #   # but faster and does not allocate.
    #   # Note that `true * some_float == some_float` in Julia, i.e. `true` acts as
    #   # a universal `one`. Hence, the second `mul!` means "add the matrix-vector
    #   # product to the current value of the destination".
    #   @views mul!(surface_flux_values[v, :, direction, large_element],
    #               mortar_l2.reverse_upper, fstar_upper[v, :])
    #   @views mul!(surface_flux_values[v, :, direction, large_element],
    #               mortar_l2.reverse_lower, fstar_lower[v, :], true, true)
    # end
    # The code above could be replaced by the following code. However, the relative efficiency
    # depends on the types of fstar_upper/fstar_lower and dg.l2mortar_reverse_upper.
    # Using StaticArrays for both makes the code above faster for common test cases.
    multiply_dimensionwise!(view(surface_flux_values, :, :, direction, large_element),
                            mortar_l2.reverse_upper, fstar_secondary_upper,
                            mortar_l2.reverse_lower, fstar_secondary_lower)

    return nothing
end

function calc_surface_integral!(backend::Nothing, du, u,
                                mesh::Union{TreeMesh{2}, StructuredMesh{2},
                                            StructuredMeshView{2}},
                                equations, surface_integral::SurfaceIntegralWeakForm,
                                dg::DG, cache)
    @unpack inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements

    # This computes the **negative** surface integral contribution,
    # i.e., M^{-1} * boundary_interpolation^T (which is for Gauss-Lobatto DGSEM just M^{-1} * B)
    # and the missing "-" is taken care of by `apply_jacobian!`.
    #
    # We also use explicit assignments instead of `+=` to let `@muladd` turn these
    # into FMAs (see comment at the top of the file).
    factor = inverse_weights[1] # For LGL basis: Identical to weighted boundary interpolation at x = ±1
    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(du, mesh, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for l in eachnode(dg)
                for v in eachvariable(equations)
                    # surface at -x
                    du[v, 1, l, element] = (du[v, 1, l, element] -
                                            surface_flux_values[v, l, 1, element] *
                                            factor)

                    # surface at +x
                    du[v, nnodes(dg), l, element] = (du[v, nnodes(dg), l, element] +
                                                     surface_flux_values[v, l, 2,
                                                                         element] *
                                                     factor)

                    # surface at -y
                    du[v, l, 1, element] = (du[v, l, 1, element] -
                                            surface_flux_values[v, l, 3, element] *
                                            factor)

                    # surface at +y
                    du[v, l, nnodes(dg), element] = (du[v, l, nnodes(dg), element] +
                                                     surface_flux_values[v, l, 4,
                                                                         element] *
                                                     factor)
                end
            end
        end
    end

    return nothing
end

function calc_surface_integral!(backend::Nothing, du, u,
                                mesh::Union{TreeMesh{2},
                                            StructuredMesh{2}, StructuredMeshView{2}},
                                equations, surface_integral::SurfaceIntegralWeakForm,
                                dg::DGSEM{<:GaussLegendreBasis}, cache)
    @unpack boundary_interpolation_inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements

    # This computes the **negative** surface integral contribution,
    # i.e., M^{-1} * boundary_interpolation^T (which is for Gauss-Legendre DGSEM M^{-1} * L)
    # and the missing "-" is taken care of by `apply_jacobian!`.
    #
    # We also use explicit assignments instead of `+=` to let `@muladd` turn these
    # into FMAs (see comment at the top of the file).

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(du, mesh, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
        check_axes(boundary_interpolation_inverse_weights,
                   (eachnode(dg), Base.OneTo(2)))
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for l in eachnode(dg)
                for v in eachvariable(equations)
                    # Aliases for repeatedly accessed variables
                    surface_flux_minus = surface_flux_values[v, l, 1, element]
                    surface_flux_plus = surface_flux_values[v, l, 2, element]
                    for ii in eachnode(dg)
                        factor_minus = boundary_interpolation_inverse_weights[ii, 1]
                        factor_plus = boundary_interpolation_inverse_weights[ii, 2]

                        # surface at -x
                        du[v, ii, l, element] = (du[v, ii, l, element] -
                                                 surface_flux_minus * factor_minus)

                        # surface at +x
                        du[v, ii, l, element] = (du[v, ii, l, element] +
                                                 surface_flux_plus * factor_plus)
                    end

                    surface_flux_minus = surface_flux_values[v, l, 3, element]
                    surface_flux_plus = surface_flux_values[v, l, 4, element]
                    for jj in eachnode(dg)
                        factor_minus = boundary_interpolation_inverse_weights[jj, 1]
                        factor_plus = boundary_interpolation_inverse_weights[jj, 2]

                        # surface at -y
                        du[v, l, jj, element] = (du[v, l, jj, element] -
                                                 surface_flux_minus * factor_minus)

                        # surface at +y
                        du[v, l, jj, element] = (du[v, l, jj, element] +
                                                 surface_flux_plus * factor_plus)
                    end
                end
            end
        end
    end

    return nothing
end

function apply_jacobian!(backend::Nothing, du, mesh::TreeMesh{2},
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

            for j in eachnode(dg), i in eachnode(dg)
                for v in eachvariable(equations)
                    du[v, i, j, element] *= factor
                end
            end
        end
    end

    return nothing
end

# Need dimension specific version to avoid error at dispatching
function calc_sources!(backend::Nothing, du, u, t, source_terms::Nothing,
                       equations::AbstractEquations{2}, dg::DG, cache)
    return nothing
end

# The type parameter `Source` forces Julia to specialize on `source_terms`. Otherwise,
# Julia v1.10 and v1.11 cannot infer the call of `source_terms` with the splatted auxiliary
# variables below, which allocates (see JuliaLang/julia#58070).
function calc_sources!(backend::Nothing, du, u, t, source_terms::Source,
                       equations::AbstractEquations{2}, dg::DG, cache) where {Source}
    @unpack node_coordinates = cache.elements

    # `nothing` if the equations do not have auxiliary variables
    aux = get_aux_vars(cache)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, Val(2), equations, dg, cache)
        check_axes(du, Val(2), equations, dg, cache)
        check_axes(cache.elements, equations, dg, cache)
        check_axes_aux(aux, equations, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for j in eachnode(dg), i in eachnode(dg)
                u_local = get_node_vars(u, equations, dg, i, j, element)
                aux_local = get_aux_node_vars(aux, equations, dg, i, j, element)
                x_local = get_node_coords(node_coordinates, equations, dg,
                                          i, j, element)
                du_local = source_terms(u_local, aux_local..., x_local, t, equations)
                add_to_node_vars!(du, du_local, equations, dg, i, j, element)
            end
        end
    end

    return nothing
end
end # @muladd
