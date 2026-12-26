# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# this method is directly used when the indicator is constructed as for shock-capturing volume integrals
# and by the dimension-independent method called for AMR
function create_cache_indicator(::Type{IndicatorHennemannGassner},
                                equations::AbstractEquations{1},
                                basis::LobattoLegendreBasis)
    uEltype = real(basis)
    alpha = Vector{uEltype}()
    alpha_tmp = similar(alpha)

    MVec = MVector{nnodes(basis), uEltype}

    indicator_threaded = MVec[MVec(undef) for _ in 1:Threads.maxthreadid()]
    modal_threaded = MVec[MVec(undef) for _ in 1:Threads.maxthreadid()]

    return (; alpha, alpha_tmp, indicator_threaded, modal_threaded)
end

# Check whether the thread-local storage of `indicator_hg` has the axes we assume in
# `calc_indicator_hennemann_gassner!`. The size of this storage is determined by the
# basis passed when constructing the indicator, which may differ from the one of `dg`.
function check_axes_indicator_hennemann_gassner(indicator_hg,
                                                mesh::AbstractTensorProductMesh{1},
                                                dg)
    @unpack indicator_threaded, modal_threaded = indicator_hg.cache
    expected_axes = (eachnode(dg),)
    check_axes_threaded(indicator_threaded, expected_axes)
    check_axes_threaded(modal_threaded, expected_axes)
    return nothing
end

# Evaluate `variable` at the nodes of `element` and return its modal Legendre coefficients.
# They are stored in the thread-local storage of `indicator_cache`, see
# `create_cache_indicator` for `IndicatorHennemannGassner`.
#
# The caller checks the axes of `u` and of the thread-local storage. Thus, `u` is accessed
# with `@inbounds`. The thread-local storage has a static size, so the compiler proves that
# the accesses to it are in bounds. Annotating these accesses with `@inbounds` as well,
# e.g., via `Base.@propagate_inbounds`, can make the threaded loop calling this function
# slower.
@inline function calc_modal_coefficients!(indicator_cache, variable, u, element,
                                          mesh::AbstractTensorProductMesh{1},
                                          equations, dg)
    @unpack indicator_threaded, modal_threaded = indicator_cache

    indicator = indicator_threaded[Threads.threadid()]
    modal = modal_threaded[Threads.threadid()]

    # Calculate indicator variables at Gauss-Lobatto nodes
    for i in eachnode(dg)
        u_local = @inbounds get_node_vars(u, equations, dg, i, element)
        indicator[i] = variable(u_local, equations)
    end

    # Convert to modal representation
    multiply_scalar_dimensionwise!(modal, dg.basis.inverse_vandermonde_legendre,
                                   indicator)

    return modal
end

# Use this function barrier and unpack inside to avoid passing closures to Polyester.jl
# with @batch (@threaded).
# Otherwise, @threaded does not work here with Julia ARM on macOS.
# See https://github.com/JuliaSIMD/Polyester.jl/issues/88.
#
# The caller checks the axes of `u` and of the thread-local storage and resizes `alpha`
# to the number of elements. Thus, this kernel accesses `u` and `alpha` with
# `@inbounds`. The thread-local storage has a static size, so the compiler proves that
# the accesses to it are in bounds. Annotating these accesses with `@inbounds` as well,
# e.g., via `Base.@propagate_inbounds`, can make the threaded loop calling this kernel
# slower.
@inline function calc_indicator_hennemann_gassner!(indicator_hg, threshold, parameter_s,
                                                   u, element,
                                                   mesh::AbstractTensorProductMesh{1},
                                                   equations, dg, cache)
    @unpack alpha_max, alpha_min, alpha_smooth, variable = indicator_hg
    @unpack alpha = indicator_hg.cache

    # Convert to modal representation
    modal = calc_modal_coefficients!(indicator_hg.cache, variable, u, element, mesh,
                                     equations, dg)

    # Calculate total energies without two highest, without highest, and for all modes
    total_energy_clip2 = zero(eltype(modal))
    for i in 1:(nnodes(dg) - 2)
        total_energy_clip2 += modal[i]^2
    end
    total_energy_clip1 = total_energy_clip2 + modal[nnodes(dg) - 1]^2
    total_energy = total_energy_clip1 + modal[nnodes(dg)]^2

    # Calculate energy in higher modes
    if !(iszero(total_energy))
        energy_frac_1 = (total_energy - total_energy_clip1) / total_energy
    else
        energy_frac_1 = zero(total_energy)
    end
    if !(iszero(total_energy_clip1))
        energy_frac_2 = (total_energy_clip1 - total_energy_clip2) / total_energy_clip1
    else
        energy_frac_2 = zero(total_energy_clip1)
    end
    energy = max(energy_frac_1, energy_frac_2)

    alpha_element = 1 / (1 + exp(-parameter_s / threshold * (energy - threshold)))

    # Take care of the case close to pure DG
    if alpha_element < alpha_min
        alpha_element = zero(alpha_element)
    end

    # Take care of the case close to pure FV
    if alpha_element > 1 - alpha_min
        alpha_element = one(alpha_element)
    end

    # Clip the maximum amount of FV allowed
    @inbounds alpha[element] = min(alpha_max, alpha_element)
    return nothing
end

# Diffuse alpha values by setting each alpha to at least 50% of neighboring elements' alpha
function apply_smoothing!(mesh::TreeMesh{1}, alpha, alpha_tmp, dg, cache)
    # Copy alpha values such that smoothing is independent of the element access order
    alpha_tmp .= alpha

    @unpack neighbor_ids = cache.interfaces
    # Explicit bounds check, which allows us to assume inbounds access below.
    # The neighbor ids are element ids taken from the mesh connectivity.
    @boundscheck begin
        check_axes(alpha, (eachelement(dg, cache),))
        check_axes(alpha_tmp, (eachelement(dg, cache),))
        check_axes(neighbor_ids, (Base.OneTo(2), eachinterface(dg, cache)))
    end

    # Loop over interfaces
    @inbounds for interface in eachinterface(dg, cache)
        # Get neighboring element ids
        left = neighbor_ids[1, interface]
        right = neighbor_ids[2, interface]

        # Apply smoothing
        alpha[left] = max(alpha_tmp[left], 0.5f0 * alpha_tmp[right], alpha[left])
        alpha[right] = max(alpha_tmp[right], 0.5f0 * alpha_tmp[left], alpha[right])
    end

    return nothing
end

# this method is directly used when the indicator is constructed as for shock-capturing volume integrals
# and by the dimension-independent method called for AMR
function create_cache_indicator(::Union{Type{IndicatorLöhner}, Type{IndicatorMax}},
                                equations::AbstractEquations{1},
                                basis::LobattoLegendreBasis)
    uEltype = real(basis)
    alpha = Vector{uEltype}()

    MVec = MVector{nnodes(basis), uEltype}

    indicator_threaded = MVec[MVec(undef) for _ in 1:Threads.maxthreadid()]

    return (; alpha, indicator_threaded)
end

function (löhner::IndicatorLöhner)(u::AbstractArray{<:Any, 3},
                                   mesh, equations, dg::DGSEM, cache;
                                   kwargs...)
    @assert nnodes(dg)>=3 "IndicatorLöhner only works for nnodes >= 3 (polydeg > 1)"
    @unpack alpha, indicator_threaded = löhner.cache
    @unpack variable = löhner
    resize!(alpha, nelements(dg, cache))

    @threaded for element in eachelement(dg, cache)
        indicator = indicator_threaded[Threads.threadid()]

        # Calculate indicator variables at Gauss-Lobatto nodes
        for i in eachnode(dg)
            u_local = get_node_vars(u, equations, dg, i, element)
            indicator[i] = variable(u_local, equations)
        end

        estimate = zero(real(dg))
        for i in 2:(nnodes(dg) - 1)
            # x direction
            u0 = indicator[i]
            up = indicator[i + 1]
            um = indicator[i - 1]
            estimate = max(estimate, local_löhner_estimate(um, u0, up, löhner))
        end

        # use the maximum as DG element indicator
        alpha[element] = estimate
    end

    return alpha
end

function (indicator_max::IndicatorMax)(u::AbstractArray{<:Any, 3},
                                       mesh, equations, dg::DGSEM, cache;
                                       kwargs...)
    @unpack alpha, indicator_threaded = indicator_max.cache
    resize!(alpha, nelements(dg, cache))
    indicator_variable = indicator_max.variable

    # Explicit bounds check, which allows us to assume inbounds access to `u` below.
    # `maximum(indicator)` reads all entries of the thread-local storage, so its axes
    # must match the nodes of `dg`.
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes_threaded(indicator_threaded, (eachnode(dg),))
    end

    # The thread-local storage has a static size, so the compiler proves that the
    # accesses to it are in bounds. Thus, only the accesses to `u` and `alpha` use
    # `@inbounds`.
    @threaded for element in eachelement(dg, cache)
        indicator = indicator_threaded[Threads.threadid()]

        # Calculate indicator variables at Gauss-Lobatto nodes
        for i in eachnode(dg)
            u_local = @inbounds get_node_vars(u, equations, dg, i, element)
            indicator[i] = indicator_variable(u_local, equations)
        end

        @inbounds alpha[element] = maximum(indicator)
    end

    return alpha
end

function (indicator::IndicatorNodalFunction)(u::AbstractArray{<:Any, 3},
                                             mesh, equations, dg::DGSEM, cache;
                                             t, kwargs...)
    node_coordinates = cache.elements.node_coordinates
    @unpack alpha = indicator.cache
    resize!(alpha, nelements(dg, cache))
    # Extract function to local variable to avoid capturing `indicator` in the threaded loop
    indicator_function = indicator.indicator_function

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(cache.elements, equations, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            estimate = typemin(eltype(alpha))
            for i in eachnode(dg)
                u_nodal = get_node_vars(u, equations, dg, i, element)
                x_nodal = get_node_coords(node_coordinates, equations, dg,
                                          i, element)
                estimate = max(estimate, indicator_function(u_nodal, x_nodal, t))
            end
            alpha[element] = estimate
        end
    end

    return alpha
end
end # @muladd
