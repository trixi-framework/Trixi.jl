# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# The methods below are specialized on the mortar type
# and called from `create_cache_hyperbolic`.
function create_cache_mortar(mesh::Union{P4estMesh{2}, P4estMeshView{2}, T8codeMesh{2}},
                             equations, mortar_l2::LobattoLegendreMortarL2, uEltype)
    MA2d = MArray{Tuple{nvariables(equations), nnodes(mortar_l2)},
                  uEltype, 2,
                  nvariables(equations) * nnodes(mortar_l2)}
    fstar_primary_upper_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    fstar_primary_lower_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    fstar_secondary_upper_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    fstar_secondary_lower_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]
    u_threaded = MA2d[MA2d(undef) for _ in 1:Threads.maxthreadid()]

    cache = (; fstar_primary_upper_threaded, fstar_primary_lower_threaded,
             fstar_secondary_upper_threaded, fstar_secondary_lower_threaded,
             u_threaded)

    return cache
end

#     index_to_start_step_2d(index::NodeIndex.T, index_range)
#
# Given an `index::NodeIndex.T` and an `index_range` (usually `eachnode(dg)`),
# return `index_start, index_step`, i.e., a tuple containing
# - `index_start`, an index value to begin a loop
# - `index_step`,  an index step to update during a loop
# The resulting indices translate surface indices to volume indices.
#
# !!! warning
#     This assumes that loops using the return values are written as
#
#     i_volume_start, i_volume_step = index_to_start_step_2d(node_index_i, index_range)
#     j_volume_start, j_volume_step = index_to_start_step_2d(node_index_j, index_range)
#
#     i_volume, j_volume = i_volume_start, j_volume_start
#     for i_surface in index_range
#       # do stuff with `i_surface` and `(i_volume, j_volume)`
#
#       i_volume += i_volume_step
#       j_volume += j_volume_step
#     end
@inline function index_to_start_step_2d(index::NodeIndex.T, index_range)
    index_begin = first(index_range)
    index_end = last(index_range)

    if index === NodeIndex.Begin
        return index_begin, 0
    elseif index === NodeIndex.End
        return index_end, 0
    elseif index === NodeIndex.IForward
        return index_begin, 1
    else # if index === NodeIndex.IBackward
        return index_end, -1
    end
end

# Infer interpolation side, i.e., left (1) or right (2) for an element.
# Required for boundary interpolation with Gauss-Legendre nodes.
@inline function interpolation_side(index)
    return (index === NodeIndex.Begin) ? 1 : 2
end

function prolong2interfaces!(backend::Nothing, cache, u,
                             mesh::Union{P4estMesh{2}, P4estMeshView{2},
                                         T8codeMesh{2}},
                             equations, dg::DGSEM{<:LobattoLegendreBasis})
    @unpack interfaces = cache
    @unpack neighbor_ids, node_indices = cache.interfaces
    interfaces_u = interfaces.u
    index_range = eachnode(dg)
    MeshT = typeof(mesh)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(interfaces, equations, dg, cache)
    end

    @threaded for interface in eachinterface(dg, cache)
        @inbounds prolong2interfaces_per_interface!(interfaces_u, u, interface,
                                                    MeshT, equations,
                                                    neighbor_ids, node_indices,
                                                    index_range)
    end
    return nothing
end

# Version for Gauss-Lobatto-Legendre
Base.@propagate_inbounds function prolong2interfaces_per_interface!(interfaces_u, u,
                                                                    interface,
                                                                    ::Type{<:Union{P4estMesh{2},
                                                                                   P4estMeshView{2},
                                                                                   T8codeMesh{2}}},
                                                                    equations,
                                                                    neighbor_ids,
                                                                    node_indices,
                                                                    index_range)
    primary_element = neighbor_ids[1, interface]
    primary_indices = node_indices[1, interface]

    i_primary_start, i_primary_step = index_to_start_step_2d(primary_indices[1],
                                                             index_range)
    j_primary_start, j_primary_step = index_to_start_step_2d(primary_indices[2],
                                                             index_range)

    i_primary = i_primary_start
    j_primary = j_primary_start
    for i in index_range
        for v in eachvariable(equations)
            interfaces_u[1, v, i, interface] = u[v,
                                                 i_primary,
                                                 j_primary,
                                                 primary_element]
        end
        i_primary += i_primary_step
        j_primary += j_primary_step
    end

    # Copy solution data from the secondary element using "delayed indexing" with
    # a start value and a step size to get the correct face and orientation.
    secondary_element = neighbor_ids[2, interface]
    secondary_indices = node_indices[2, interface]

    i_secondary_start, i_secondary_step = index_to_start_step_2d(secondary_indices[1],
                                                                 index_range)
    j_secondary_start, j_secondary_step = index_to_start_step_2d(secondary_indices[2],
                                                                 index_range)

    i_secondary = i_secondary_start
    j_secondary = j_secondary_start
    for i in index_range
        for v in eachvariable(equations)
            interfaces_u[2, v, i, interface] = u[v,
                                                 i_secondary,
                                                 j_secondary,
                                                 secondary_element]
        end
        i_secondary += i_secondary_step
        j_secondary += j_secondary_step
    end

    return nothing
end

function prolong2interfaces!(backend::Nothing, cache, u,
                             mesh::P4estMesh{2},
                             equations, dg::DGSEM{<:GaussLegendreBasis})
    @unpack interfaces = cache
    @unpack neighbor_ids, node_indices = cache.interfaces
    interfaces_u = interfaces.u
    @unpack boundary_interpolation = dg.basis
    index_range = eachnode(dg)
    MeshT = typeof(mesh)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(interfaces, equations, dg, cache)
        check_axes(boundary_interpolation, (eachnode(dg), Base.OneTo(2)))
    end

    @threaded for interface in eachinterface(dg, cache)
        @inbounds prolong2interfaces_per_interface!(interfaces_u, u, interface,
                                                    MeshT, equations,
                                                    neighbor_ids, node_indices,
                                                    index_range,
                                                    boundary_interpolation)
    end

    return nothing
end

# Version for Gauss-Legendre, which requires passing in the boundary interpolation matrix
Base.@propagate_inbounds function prolong2interfaces_per_interface!(interfaces_u, u,
                                                                    interface,
                                                                    ::Type{<:P4estMesh{2}},
                                                                    equations,
                                                                    neighbor_ids,
                                                                    node_indices,
                                                                    index_range,
                                                                    boundary_interpolation)
    # Interpolate solution data from the primary element to the interface.
    primary_element = neighbor_ids[1, interface]
    primary_indices = node_indices[1, interface]

    i_primary_start, i_primary_step = index_to_start_step_2d(primary_indices[1],
                                                             index_range)
    j_primary_start, j_primary_step = index_to_start_step_2d(primary_indices[2],
                                                             index_range)
    # The index direction is identified based on `{i,j}_{primary, secondary}_step`.
    # For step = 0, the direction identified by this index is normal to the face.
    # For step != 0 (1 or -1), the direction identified by this index is tangential to the face.

    # Note that in the current implementation, the interface will be
    # "aligned at the primary element", i.e., the index of the primary side
    # will always run forwards.

    i_primary = i_primary_start
    j_primary = j_primary_start

    if i_primary_step == 0
        # i is the normal direction (constant), j varies along the surface
        # => Interpolate in first/normal direction
        # Interpolation side is governed by element orientation
        side = interpolation_side(primary_indices[1])
        for i in index_range
            for v in eachvariable(equations)
                u_primary = zero(eltype(interfaces_u))
                for ii in index_range
                    u_primary = (u_primary +
                                 u[v, ii, j_primary, primary_element] *
                                 boundary_interpolation[ii, side])
                end
                interfaces_u[1, v, i, interface] = u_primary
            end
            j_primary += j_primary_step # incrementing j_primary suffices
        end
    else # j_primary_step == 0
        # j is the normal direction (constant), i varies along the surface
        # => Interpolate in second/normal direction
        # Interpolation side is governed by element orientation
        side = interpolation_side(primary_indices[2])
        for i in index_range
            for v in eachvariable(equations)
                u_primary = zero(eltype(interfaces_u))
                for jj in index_range
                    u_primary = (u_primary +
                                 u[v, i_primary, jj, primary_element] *
                                 boundary_interpolation[jj, side])
                end
                interfaces_u[1, v, i, interface] = u_primary
            end
            i_primary += i_primary_step # incrementing i_primary suffices
        end
    end

    # Interpolate solution data from the secondary element to the interface.
    secondary_element = neighbor_ids[2, interface]
    secondary_indices = node_indices[2, interface]

    i_secondary_start, i_secondary_step = index_to_start_step_2d(secondary_indices[1],
                                                                 index_range)
    j_secondary_start, j_secondary_step = index_to_start_step_2d(secondary_indices[2],
                                                                 index_range)

    i_secondary = i_secondary_start
    j_secondary = j_secondary_start
    if i_secondary_step == 0
        side = interpolation_side(secondary_indices[1])
        for i in index_range
            for v in eachvariable(equations)
                u_secondary = zero(eltype(interfaces_u))
                for ii in index_range
                    u_secondary = (u_secondary +
                                   u[v, ii, j_secondary, secondary_element] *
                                   boundary_interpolation[ii, side])
                end
                interfaces_u[2, v, i, interface] = u_secondary
            end
            j_secondary += j_secondary_step # incrementing j_secondary suffices
        end
    else # j_secondary_step == 0
        side = interpolation_side(secondary_indices[2])
        for i in index_range
            for v in eachvariable(equations)
                u_secondary = zero(eltype(interfaces_u))
                for jj in index_range
                    u_secondary = (u_secondary +
                                   u[v, i_secondary, jj, secondary_element] *
                                   boundary_interpolation[jj, side])
                end
                interfaces_u[2, v, i, interface] = u_secondary
            end
            i_secondary += i_secondary_step # incrementing i_secondary suffices
        end
    end

    return nothing
end

function calc_interface_flux!(backend::Nothing, surface_flux_values,
                              mesh::Union{P4estMesh{2}, P4estMeshView{2},
                                          T8codeMesh{2}},
                              have_nonconservative_terms,
                              equations, surface_integral,
                              dg::DGSEM{<:LobattoLegendreBasis}, cache)
    @unpack neighbor_ids, node_indices = cache.interfaces
    # Take for Lobatto-Gauss-Legendre (LGL) the interface normals from the outer volume nodes, i.e.,
    # element data.
    @unpack contravariant_vectors = cache.elements
    index_range = eachnode(dg)
    MeshT = typeof(mesh)
    SolverT = typeof(dg)
    # `nothing` if the equations do not have auxiliary variables
    aux_interface = get_aux_interface_vars(cache)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.interfaces, equations, dg, cache)
        check_axes(cache.elements, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
        check_axes_aux_interface(aux_interface, equations, dg, cache)
    end

    @threaded for interface in eachinterface(dg, cache)
        @inbounds calc_interface_flux_per_interface!(surface_flux_values, MeshT,
                                                     have_nonconservative_terms,
                                                     equations, surface_integral,
                                                     SolverT,
                                                     cache.interfaces.u, aux_interface,
                                                     interface,
                                                     neighbor_ids, node_indices,
                                                     contravariant_vectors,
                                                     index_range)
    end

    return nothing
end

Base.@propagate_inbounds function calc_interface_flux_per_interface!(surface_flux_values,
                                                                     MeshT::Type{<:Union{P4estMesh{2},
                                                                                         P4estMeshView{2},
                                                                                         T8codeMesh{2}}},
                                                                     have_nonconservative_terms,
                                                                     equations,
                                                                     surface_integral,
                                                                     SolverT::Type{<:DGSEM{<:LobattoLegendreBasis}},
                                                                     u_interface,
                                                                     aux_interface,
                                                                     interface,
                                                                     neighbor_ids,
                                                                     node_indices,
                                                                     contravariant_vectors,
                                                                     index_range)
    index_end = last(index_range)

    # Get element and side index information on the primary element
    primary_element = neighbor_ids[1, interface]
    primary_indices = node_indices[1, interface]
    primary_direction = indices2direction(primary_indices)

    # Create the local i,j indexing on the primary element used to pull normal direction information
    i_primary_start, i_primary_step = index_to_start_step_2d(primary_indices[1],
                                                             index_range)
    j_primary_start, j_primary_step = index_to_start_step_2d(primary_indices[2],
                                                             index_range)

    i_primary = i_primary_start
    j_primary = j_primary_start

    # Get element and side index information on the secondary element
    secondary_element = neighbor_ids[2, interface]
    secondary_indices = node_indices[2, interface]
    secondary_direction = indices2direction(secondary_indices)

    # Initiate the secondary index to be used in the surface for loop.
    # This index on the primary side will always run forward but
    # the secondary index might need to run backwards for flipped sides.
    if NodeIndex.IBackward in secondary_indices
        node_secondary = index_end
        node_secondary_step = -1
    else
        node_secondary = 1
        node_secondary_step = 1
    end

    for node in index_range
        # Get the normal direction on the primary element.
        # Contravariant vectors at interfaces in negative coordinate direction
        # are pointing inwards. This is handled by `get_normal_direction`.
        normal_direction = get_normal_direction(primary_direction,
                                                contravariant_vectors,
                                                i_primary, j_primary,
                                                primary_element)

        calc_interface_flux!(surface_flux_values, MeshT, have_nonconservative_terms,
                             equations, surface_integral, SolverT,
                             u_interface, aux_interface,
                             interface, normal_direction, node,
                             primary_direction, primary_element,
                             node_secondary,
                             secondary_direction, secondary_element)

        # Increment primary element indices to pull the normal direction
        i_primary += i_primary_step
        j_primary += j_primary_step
        # Increment the surface node index along the secondary element
        node_secondary += node_secondary_step
    end

    return nothing
end

function calc_interface_flux!(backend::Nothing, surface_flux_values,
                              mesh::P4estMesh{2},
                              have_nonconservative_terms,
                              equations, surface_integral,
                              dg::DGSEM{<:GaussLegendreBasis}, cache)
    @unpack neighbor_ids, node_indices = cache.interfaces
    # Take for Gauss-Legendre (GL) the interface normals from the interfaces, i.e.,
    # interface data.
    @unpack normal_directions = cache.interfaces
    index_range = eachnode(dg)
    MeshT = typeof(mesh)
    SolverT = typeof(dg)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.interfaces, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
    end

    @threaded for interface in eachinterface(dg, cache)
        @inbounds calc_interface_flux_per_interface!(surface_flux_values, MeshT,
                                                     have_nonconservative_terms,
                                                     equations, surface_integral,
                                                     SolverT,
                                                     cache.interfaces.u, interface,
                                                     neighbor_ids, node_indices,
                                                     normal_directions, index_range)
    end

    return nothing
end

Base.@propagate_inbounds function calc_interface_flux_per_interface!(surface_flux_values,
                                                                     MeshT::Type{<:P4estMesh{2}},
                                                                     have_nonconservative_terms,
                                                                     equations,
                                                                     surface_integral,
                                                                     SolverT::Type{<:DGSEM{<:GaussLegendreBasis}},
                                                                     u_interface,
                                                                     interface,
                                                                     neighbor_ids,
                                                                     node_indices,
                                                                     normal_directions,
                                                                     index_range)
    index_end = last(index_range)

    # Get element and side index information on the primary element
    primary_element = neighbor_ids[1, interface]
    primary_indices = node_indices[1, interface]
    primary_direction = indices2direction(primary_indices)

    # Get element and side index information on the secondary element
    secondary_element = neighbor_ids[2, interface]
    secondary_indices = node_indices[2, interface]
    secondary_direction = indices2direction(secondary_indices)

    # Initiate the secondary index to be used in the surface for loop.
    # This index on the primary side will always run forward but
    # the secondary index might need to run backwards for flipped sides.
    if NodeIndex.IBackward in secondary_indices
        node_secondary = index_end
        node_secondary_step = -1
    else
        node_secondary = 1
        node_secondary_step = 1
    end

    for node in index_range
        # This seems to be faster than `@views normal_direction = normal_directions[:, node, interface]`
        normal_direction = SVector(normal_directions[1, node, interface],
                                   normal_directions[2, node, interface])

        # Auxiliary variables are only supported for Gauss-Lobatto-Legendre nodes
        calc_interface_flux!(surface_flux_values, MeshT, have_nonconservative_terms,
                             equations, surface_integral, SolverT,
                             u_interface, nothing,
                             interface, normal_direction, node,
                             primary_direction, primary_element,
                             node_secondary,
                             secondary_direction, secondary_element)

        # Increment the surface node index along the secondary element
        node_secondary += node_secondary_step
    end

    return nothing
end

# Inlined version of the interface flux computation for conservation laws
Base.@propagate_inbounds function calc_interface_flux!(surface_flux_values,
                                                       ::Type{<:Union{P4estMesh{2},
                                                                      P4estMeshView{2},
                                                                      T8codeMesh{2}}},
                                                       have_nonconservative_terms::False,
                                                       equations,
                                                       surface_integral,
                                                       SolverT::Type{<:DG},
                                                       u_interface,
                                                       aux_interface,
                                                       interface_index,
                                                       normal_direction,
                                                       primary_node_index,
                                                       primary_direction_index,
                                                       primary_element_index,
                                                       secondary_node_index,
                                                       secondary_direction_index,
                                                       secondary_element_index)
    @unpack surface_flux = surface_integral

    u_ll, u_rr = get_surface_node_vars(u_interface, equations, SolverT,
                                       primary_node_index, interface_index)
    aux_node = get_aux_surface_node_vars(aux_interface, equations, SolverT,
                                         primary_node_index, interface_index)

    flux_ = surface_flux(u_ll, u_rr, aux_node..., normal_direction, equations)

    for v in eachvariable(equations)
        surface_flux_values[v, primary_node_index,
        primary_direction_index, primary_element_index] = flux_[v]
        surface_flux_values[v, secondary_node_index,
        secondary_direction_index, secondary_element_index] = -flux_[v]
    end

    return nothing
end

# Inlined version of the interface flux computation for equations with conservative and nonconservative terms
Base.@propagate_inbounds function calc_interface_flux!(surface_flux_values,
                                                       MeshT::Type{<:Union{P4estMesh{2},
                                                                           T8codeMesh{2}}},
                                                       have_nonconservative_terms::True,
                                                       equations,
                                                       surface_integral,
                                                       SolverT::Type{<:DG},
                                                       u_interface,
                                                       aux_interface,
                                                       interface_index,
                                                       normal_direction,
                                                       primary_node_index,
                                                       primary_direction_index,
                                                       primary_element_index,
                                                       secondary_node_index,
                                                       secondary_direction_index,
                                                       secondary_element_index)
    @unpack surface_flux = surface_integral
    calc_interface_flux!(surface_flux_values, MeshT, have_nonconservative_terms,
                         combine_conservative_and_nonconservative_fluxes(surface_flux,
                                                                         equations),
                         equations, surface_integral, SolverT,
                         u_interface, aux_interface,
                         interface_index, normal_direction,
                         primary_node_index,
                         primary_direction_index, primary_element_index,
                         secondary_node_index,
                         secondary_direction_index, secondary_element_index)
    return nothing
end

Base.@propagate_inbounds function calc_interface_flux!(surface_flux_values,
                                                       ::Type{<:Union{P4estMesh{2},
                                                                      T8codeMesh{2}}},
                                                       have_nonconservative_terms::True,
                                                       combine_conservative_and_nonconservative_fluxes::False,
                                                       equations,
                                                       surface_integral,
                                                       SolverT::Type{<:DG},
                                                       u_interface,
                                                       aux_interface,
                                                       interface_index,
                                                       normal_direction,
                                                       primary_node_index,
                                                       primary_direction_index,
                                                       primary_element_index,
                                                       secondary_node_index,
                                                       secondary_direction_index,
                                                       secondary_element_index)
    surface_flux, nonconservative_flux = surface_integral.surface_flux

    u_ll, u_rr = get_surface_node_vars(u_interface, equations, SolverT,
                                       primary_node_index, interface_index)
    aux_node = get_aux_surface_node_vars(aux_interface, equations, SolverT,
                                         primary_node_index, interface_index)

    flux_ = surface_flux(u_ll, u_rr, aux_node..., normal_direction, equations)

    # Compute both nonconservative fluxes
    noncons_primary = nonconservative_flux(u_ll, u_rr, aux_node...,
                                           normal_direction, equations)
    noncons_secondary = nonconservative_flux(u_rr, u_ll, reverse(aux_node)...,
                                             normal_direction, equations)

    # Store the flux with nonconservative terms on the primary and secondary elements
    for v in eachvariable(equations)
        # Note the factor 0.5 necessary for the nonconservative fluxes based on
        # the interpretation of global SBP operators coupled discontinuously via
        # central fluxes/SATs
        surface_flux_values[v, primary_node_index,
        primary_direction_index, primary_element_index] = flux_[v] +
                                                          0.5f0 * noncons_primary[v]
        surface_flux_values[v, secondary_node_index,
        secondary_direction_index, secondary_element_index] = -(flux_[v] +
                                                                0.5f0 *
                                                                noncons_secondary[v])
    end

    return nothing
end

Base.@propagate_inbounds function calc_interface_flux!(surface_flux_values,
                                                       ::Type{<:Union{P4estMesh{2},
                                                                      T8codeMesh{2}}},
                                                       have_nonconservative_terms::True,
                                                       combine_conservative_and_nonconservative_fluxes::True,
                                                       equations,
                                                       surface_integral,
                                                       SolverT::Type{<:DG},
                                                       u_interface,
                                                       aux_interface,
                                                       interface_index,
                                                       normal_direction,
                                                       primary_node_index,
                                                       primary_direction_index,
                                                       primary_element_index,
                                                       secondary_node_index,
                                                       secondary_direction_index,
                                                       secondary_element_index)
    @unpack surface_flux = surface_integral

    u_ll, u_rr = get_surface_node_vars(u_interface, equations, SolverT,
                                       primary_node_index, interface_index)
    aux_node = get_aux_surface_node_vars(aux_interface, equations, SolverT,
                                         primary_node_index, interface_index)

    flux_left, flux_right = surface_flux(u_ll, u_rr, aux_node...,
                                         normal_direction, equations)

    for v in eachvariable(equations)
        surface_flux_values[v, primary_node_index,
        primary_direction_index, primary_element_index] = flux_left[v]
        surface_flux_values[v, secondary_node_index,
        secondary_direction_index, secondary_element_index] = -flux_right[v]
    end

    return nothing
end

function prolong2boundaries!(backend::Nothing, cache, u,
                             mesh::Union{P4estMesh{2}, P4estMeshView{2}, T8codeMesh{2}},
                             equations, dg::DG)
    @unpack boundaries = cache
    index_range = eachnode(dg)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(boundaries, equations, dg, cache)
    end

    @threaded for boundary in eachboundary(dg, cache)
        @inbounds begin
            # Copy solution data from the element using "delayed indexing" with
            # a start value and a step size to get the correct face and orientation.
            element = boundaries.neighbor_ids[boundary]
            node_indices = boundaries.node_indices[boundary]

            i_node_start, i_node_step = index_to_start_step_2d(node_indices[1],
                                                               index_range)
            j_node_start, j_node_step = index_to_start_step_2d(node_indices[2],
                                                               index_range)

            i_node = i_node_start
            j_node = j_node_start
            for i in eachnode(dg)
                for v in eachvariable(equations)
                    boundaries.u[v, i, boundary] = u[v, i_node, j_node, element]
                end
                i_node += i_node_step
                j_node += j_node_step
            end
        end
    end

    return nothing
end

function prolong2boundaries!(backend::Nothing, cache, u,
                             mesh::P4estMesh{2},
                             equations, dg::DGSEM{<:GaussLegendreBasis})
    @unpack boundaries = cache
    @unpack boundary_interpolation = dg.basis
    index_range = eachnode(dg)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(boundaries, equations, dg, cache)
        check_axes(boundary_interpolation, (eachnode(dg), Base.OneTo(2)))
    end

    @threaded for boundary in eachboundary(dg, cache)
        @inbounds begin
            # Interpolate solution data from the element to the boundary.
            element = boundaries.neighbor_ids[boundary]
            node_indices = boundaries.node_indices[boundary]

            i_node_start, i_node_step = index_to_start_step_2d(node_indices[1],
                                                               index_range)
            j_node_start, j_node_step = index_to_start_step_2d(node_indices[2],
                                                               index_range)
            # The index direction is identified based on `{i,j}_node_step`.
            # For step = 0, the direction identified by this index is normal to the face.
            # For step != 0 (1 or -1), the direction identified by this index is tangential to the face.

            i_node = i_node_start
            j_node = j_node_start
            if i_node_step == 0
                # i is the normal direction (constant), j varies along the surface
                # => Interpolate in first/normal direction
                # Interpolation side is governed by element orientation
                side = interpolation_side(node_indices[1])
                for i in index_range
                    for v in eachvariable(equations)
                        boundary_u = zero(eltype(boundaries.u))
                        for ii in index_range
                            boundary_u = (boundary_u +
                                          u[v, ii, j_node, element] *
                                          boundary_interpolation[ii, side])
                        end
                        boundaries.u[v, i, boundary] = boundary_u
                    end
                    j_node += j_node_step # incrementing j_node suffices
                end
            else # j_node_step == 0
                # j is the normal direction (constant), i varies along the surface
                # => Interpolate in second/normal direction
                # Interpolation side is governed by element orientation
                side = interpolation_side(node_indices[2])
                for i in index_range
                    for v in eachvariable(equations)
                        boundary_u = zero(eltype(boundaries.u))
                        for jj in index_range
                            boundary_u = (boundary_u +
                                          u[v, i_node, jj, element] *
                                          boundary_interpolation[jj, side])
                        end
                        boundaries.u[v, i, boundary] = boundary_u
                    end
                    i_node += i_node_step # incrementing i_node suffices
                end
            end
        end
    end

    return nothing
end

# We require this function definition, as the function calls for the
# coupled simulations pass the u_parent variable
# Note: Since the implementation is identical, we forward to the original function
function prolong2boundaries!(cache, u, u_parent, semis,
                             mesh::P4estMeshView{2},
                             equations, surface_integral, dg::DG)
    backend = trixi_backend(u)
    return prolong2boundaries!(backend, cache, u, mesh, equations, dg)
end

function calc_boundary_flux!(backend::Nothing, cache, t, boundary_condition::BC,
                             boundary_indexing,
                             mesh::Union{P4estMesh{2}, T8codeMesh{2}},
                             equations, surface_integral, dg::DG) where {BC}
    @unpack boundaries = cache
    @unpack surface_flux_values = cache.elements
    index_range = eachnode(dg)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(boundaries, equations, dg, cache)
        check_axes(cache.elements, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
        check_axes_aux(get_aux_vars(cache), equations, dg, cache)
    end

    @threaded for local_index in eachindex(boundary_indexing)
        @inbounds begin
            # Use the local index to get the global boundary index from the
            # pre-sorted list
            boundary = boundary_indexing[local_index]

            # Get information on the adjacent element, compute the surface fluxes,
            # and store them
            element = boundaries.neighbor_ids[boundary]
            node_indices = boundaries.node_indices[boundary]
            direction = indices2direction(node_indices)

            i_node_start, i_node_step = index_to_start_step_2d(node_indices[1],
                                                               index_range)
            j_node_start, j_node_step = index_to_start_step_2d(node_indices[2],
                                                               index_range)

            i_node = i_node_start
            j_node = j_node_start
            for node in eachnode(dg)
                calc_boundary_flux!(surface_flux_values, t, boundary_condition,
                                    mesh, have_nonconservative_terms(equations),
                                    equations, surface_integral, dg, cache,
                                    i_node, j_node,
                                    node, direction, element, boundary)

                i_node += i_node_step
                j_node += j_node_step
            end
        end
    end

    return nothing
end

# inlined version of the boundary flux calculation along a physical interface
Base.@propagate_inbounds function calc_boundary_flux!(surface_flux_values, t,
                                                      boundary_condition,
                                                      mesh::Union{P4estMesh{2},
                                                                  T8codeMesh{2}},
                                                      have_nonconservative_terms::False,
                                                      equations,
                                                      surface_integral,
                                                      dg::DGSEM{<:LobattoLegendreBasis},
                                                      cache,
                                                      i_index, j_index,
                                                      node_index,
                                                      direction_index,
                                                      element_index,
                                                      boundary_index)
    @unpack boundaries = cache
    @unpack node_coordinates, contravariant_vectors = cache.elements
    @unpack surface_flux = surface_integral

    # Extract solution data from boundary container
    u_inner = get_node_vars(boundaries.u, equations, dg, node_index, boundary_index)

    # Outward-pointing normal direction (not normalized)
    normal_direction = get_normal_direction(direction_index, contravariant_vectors,
                                            i_index, j_index, element_index)

    # Coordinates at boundary node
    x = get_node_coords(node_coordinates, equations, dg,
                        i_index, j_index, element_index)

    # Auxiliary variables inside the domain. There are no separate auxiliary variables
    # on the outside of the boundary.
    aux_inner = get_aux_node_vars(get_aux_vars(cache), equations, dg,
                                  i_index, j_index, element_index)

    flux_ = boundary_condition(u_inner, aux_inner...,
                               normal_direction, x, t,
                               surface_flux, equations)

    # Copy flux to element storage in the correct orientation
    for v in eachvariable(equations)
        surface_flux_values[v, node_index,
        direction_index, element_index] = flux_[v]
    end

    return nothing
end

# inlined version of the boundary flux calculation along a physical interface
Base.@propagate_inbounds function calc_boundary_flux!(surface_flux_values, t,
                                                      boundary_condition,
                                                      mesh::P4estMesh{2},
                                                      have_nonconservative_terms::False,
                                                      equations,
                                                      surface_integral,
                                                      dg::DGSEM{<:GaussLegendreBasis},
                                                      cache,
                                                      i_index, j_index,
                                                      node_index,
                                                      direction_index,
                                                      element_index,
                                                      boundary_index)
    @unpack elements, boundaries = cache
    @unpack node_coordinates = boundaries
    @unpack contravariant_vectors = elements
    @unpack surface_flux = surface_integral

    # Extract solution data from boundary container
    u_inner = get_node_vars(boundaries.u, equations, dg, node_index, boundary_index)

    # Outward-pointing normal direction (not normalized)
    normal_direction = get_normal_direction(direction_index, contravariant_vectors,
                                            i_index, j_index, element_index)

    # Coordinates at boundary node
    x = get_node_coords(node_coordinates, equations, dg,
                        node_index, boundary_index)

    flux_ = boundary_condition(u_inner, normal_direction, x, t, surface_flux, equations)

    # Copy flux to element storage in the correct orientation
    for v in eachvariable(equations)
        surface_flux_values[v, node_index, direction_index, element_index] = flux_[v]
    end

    return nothing
end

# inlined version of the boundary flux calculation along a physical interface
Base.@propagate_inbounds function calc_boundary_flux!(surface_flux_values, t,
                                                      boundary_condition,
                                                      mesh::P4estMeshView{2},
                                                      nonconservative_terms::False,
                                                      equations,
                                                      surface_integral, dg::DG, cache,
                                                      i_index, j_index,
                                                      node_index,
                                                      direction_index,
                                                      element_index,
                                                      boundary_index, u_parent)
    @unpack boundaries = cache
    @unpack contravariant_vectors = cache.elements
    @unpack surface_flux = surface_integral

    # Extract solution data from boundary container
    u_inner = get_node_vars(boundaries.u, equations, dg, node_index, boundary_index)

    # Outward-pointing normal direction (not normalized)
    normal_direction = get_normal_direction(direction_index, contravariant_vectors,
                                            i_index, j_index, element_index)

    flux_ = boundary_condition(u_inner, mesh, equations, cache, i_index, j_index,
                               element_index, normal_direction, surface_flux,
                               normal_direction, u_parent)

    # Copy flux to element storage in the correct orientation
    for v in eachvariable(equations)
        surface_flux_values[v, node_index,
        direction_index, element_index] = flux_[v]
    end
    return nothing
end

# inlined version of the boundary flux with nonconservative terms calculation along a physical interface
Base.@propagate_inbounds function calc_boundary_flux!(surface_flux_values, t,
                                                      boundary_condition,
                                                      mesh::Union{P4estMesh{2},
                                                                  T8codeMesh{2}},
                                                      have_nonconservative_terms::True,
                                                      equations,
                                                      surface_integral, dg::DG, cache,
                                                      i_index, j_index,
                                                      node_index,
                                                      direction_index,
                                                      element_index,
                                                      boundary_index)
    @unpack surface_flux = surface_integral
    calc_boundary_flux!(surface_flux_values, t, boundary_condition,
                        mesh, have_nonconservative_terms,
                        combine_conservative_and_nonconservative_fluxes(surface_flux,
                                                                        equations),
                        equations, surface_integral, dg, cache,
                        i_index, j_index,
                        node_index,
                        direction_index, element_index, boundary_index)
    return nothing
end

Base.@propagate_inbounds function calc_boundary_flux!(surface_flux_values, t,
                                                      boundary_condition,
                                                      mesh::Union{P4estMesh{2},
                                                                  T8codeMesh{2}},
                                                      have_nonconservative_terms::True,
                                                      combine_conservative_and_nonconservative_fluxes::False,
                                                      equations,
                                                      surface_integral,
                                                      dg::DGSEM{<:LobattoLegendreBasis},
                                                      cache,
                                                      i_index, j_index,
                                                      node_index,
                                                      direction_index,
                                                      element_index,
                                                      boundary_index)
    @unpack boundaries = cache
    @unpack node_coordinates, contravariant_vectors = cache.elements

    # Extract solution data from boundary container
    u_inner = get_node_vars(boundaries.u, equations, dg, node_index, boundary_index)

    # Outward-pointing normal direction (not normalized)
    normal_direction = get_normal_direction(direction_index, contravariant_vectors,
                                            i_index, j_index, element_index)

    # Coordinates at boundary node
    x = get_node_coords(node_coordinates, equations, dg,
                        i_index, j_index, element_index)

    # Auxiliary variables inside the domain. There are no separate auxiliary variables
    # on the outside of the boundary.
    aux_inner = get_aux_node_vars(get_aux_vars(cache), equations, dg,
                                  i_index, j_index, element_index)

    # Call pointwise numerical flux functions for the conservative and nonconservative part
    # in the normal direction on the boundary
    flux, noncons_flux = boundary_condition(u_inner, aux_inner...,
                                            normal_direction, x, t,
                                            surface_integral.surface_flux, equations)

    # Copy flux to element storage in the correct orientation
    for v in eachvariable(equations)
        # Note the factor 0.5 necessary for the nonconservative fluxes based on
        # the interpretation of global SBP operators coupled discontinuously via
        # central fluxes/SATs
        surface_flux_values[v, node_index,
        direction_index, element_index] = flux[v] +
                                          0.5f0 * noncons_flux[v]
    end

    return nothing
end

Base.@propagate_inbounds function calc_boundary_flux!(surface_flux_values, t,
                                                      boundary_condition,
                                                      mesh::Union{P4estMesh{2},
                                                                  T8codeMesh{2}},
                                                      have_nonconservative_terms::True,
                                                      combine_conservative_and_nonconservative_fluxes::True,
                                                      equations,
                                                      surface_integral,
                                                      dg::DGSEM{<:LobattoLegendreBasis},
                                                      cache,
                                                      i_index, j_index,
                                                      node_index,
                                                      direction_index,
                                                      element_index,
                                                      boundary_index)
    @unpack boundaries = cache
    @unpack node_coordinates, contravariant_vectors = cache.elements

    # Extract solution data from boundary container
    u_inner = get_node_vars(boundaries.u, equations, dg, node_index, boundary_index)

    # Outward-pointing normal direction (not normalized)
    normal_direction = get_normal_direction(direction_index, contravariant_vectors,
                                            i_index, j_index, element_index)

    # Coordinates at boundary node
    x = get_node_coords(node_coordinates, equations, dg,
                        i_index, j_index, element_index)

    # Auxiliary variables inside the domain. There are no separate auxiliary variables
    # on the outside of the boundary.
    aux_inner = get_aux_node_vars(get_aux_vars(cache), equations, dg,
                                  i_index, j_index, element_index)

    # Call pointwise numerical flux functions for the conservative and nonconservative part
    # in the normal direction on the boundary
    flux = boundary_condition(u_inner, aux_inner...,
                              normal_direction, x, t,
                              surface_integral.surface_flux, equations)

    # Copy flux to element storage in the correct orientation
    for v in eachvariable(equations)
        surface_flux_values[v, node_index,
        direction_index, element_index] = flux[v]
    end

    return nothing
end

# Function barrier for type stability
function calc_boundary_flux!(cache, t, boundary_conditions,
                             mesh::P4estMeshView,
                             equations, surface_integral, dg::DG, u_parent)
    @unpack boundary_condition_types, boundary_indices = boundary_conditions

    calc_boundary_flux_by_type!(cache, t, boundary_condition_types, boundary_indices,
                                mesh, equations, surface_integral, dg, u_parent)
    return nothing
end

function prolong2mortars!(cache, u,
                          mesh::Union{P4estMesh{2}, P4estMeshView{2}, T8codeMesh{2}},
                          equations,
                          mortar_l2::LobattoLegendreMortarL2,
                          dg::DGSEM)
    @unpack neighbor_ids, node_indices = cache.mortars
    index_range = eachnode(dg)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations, dg, cache)
        check_axes(cache.mortars, equations, dg, cache)
    end

    @threaded for mortar in eachmortar(dg, cache)
        @inbounds begin
            # Copy solution data from the small elements using "delayed indexing" with
            # a start value and a step size to get the correct face and orientation.
            small_indices = node_indices[1, mortar]

            i_small_start, i_small_step = index_to_start_step_2d(small_indices[1],
                                                                 index_range)
            j_small_start, j_small_step = index_to_start_step_2d(small_indices[2],
                                                                 index_range)

            for position in 1:2
                i_small = i_small_start
                j_small = j_small_start
                element = neighbor_ids[position, mortar]
                for i in eachnode(dg)
                    for v in eachvariable(equations)
                        cache.mortars.u[1, v, position, i, mortar] = u[v,
                                                                       i_small,
                                                                       j_small,
                                                                       element]
                    end
                    i_small += i_small_step
                    j_small += j_small_step
                end
            end

            # Buffer to copy solution values of the large element in the correct orientation
            # before interpolating
            u_buffer = cache.u_threaded[Threads.threadid()]

            # Copy solution of large element face to buffer in the
            # correct orientation
            large_indices = node_indices[2, mortar]

            i_large_start, i_large_step = index_to_start_step_2d(large_indices[1],
                                                                 index_range)
            j_large_start, j_large_step = index_to_start_step_2d(large_indices[2],
                                                                 index_range)

            i_large = i_large_start
            j_large = j_large_start
            element = neighbor_ids[3, mortar]
            for i in eachnode(dg)
                for v in eachvariable(equations)
                    u_buffer[v, i] = u[v, i_large, j_large, element]
                end
                i_large += i_large_step
                j_large += j_large_step
            end

            # Interpolate large element face data from buffer to small face locations
            multiply_dimensionwise!(view(cache.mortars.u, 2, :, 1, :, mortar),
                                    mortar_l2.forward_lower,
                                    u_buffer)
            multiply_dimensionwise!(view(cache.mortars.u, 2, :, 2, :, mortar),
                                    mortar_l2.forward_upper,
                                    u_buffer)
        end
    end

    return nothing
end

function calc_mortar_flux!(surface_flux_values,
                           mesh::Union{P4estMesh{2}, P4estMeshView{2}, T8codeMesh{2}},
                           have_nonconservative_terms, equations,
                           mortar_l2::LobattoLegendreMortarL2,
                           surface_integral, dg::DG, cache)
    @unpack neighbor_ids, node_indices = cache.mortars
    @unpack contravariant_vectors = cache.elements
    @unpack (fstar_primary_upper_threaded, fstar_primary_lower_threaded,
    fstar_secondary_upper_threaded, fstar_secondary_lower_threaded) = cache
    index_range = eachnode(dg)
    # `nothing` if the equations do not have auxiliary variables
    aux_mortar = get_aux_mortar_vars(cache)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.mortars, equations, dg, cache)
        check_axes(cache.elements, equations, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh, equations, dg, cache)
        check_axes_aux_mortar(aux_mortar, equations, dg, cache)
    end

    @threaded for mortar in eachmortar(dg, cache)
        @inbounds begin
            # Choose thread-specific pre-allocated container
            fstar_primary = (fstar_primary_lower_threaded[Threads.threadid()],
                             fstar_primary_upper_threaded[Threads.threadid()])

            fstar_secondary = (fstar_secondary_lower_threaded[Threads.threadid()],
                               fstar_secondary_upper_threaded[Threads.threadid()])

            # Get index information on the small elements
            small_indices = node_indices[1, mortar]
            small_direction = indices2direction(small_indices)

            i_small_start, i_small_step = index_to_start_step_2d(small_indices[1],
                                                                 index_range)
            j_small_start, j_small_step = index_to_start_step_2d(small_indices[2],
                                                                 index_range)

            for position in 1:2
                i_small = i_small_start
                j_small = j_small_start
                element = neighbor_ids[position, mortar]
                for node in eachnode(dg)
                    # Get the normal direction on the small element.
                    # Note, contravariant vectors at interfaces in negative coordinate direction
                    # are pointing inwards. This is handled by `get_normal_direction`.
                    normal_direction = get_normal_direction(small_direction,
                                                            contravariant_vectors,
                                                            i_small, j_small, element)

                    # Auxiliary variables on the small (primary) and the large
                    # (secondary) side, cf. `init_aux_mortar_node_vars!`
                    aux_node = get_aux_surface_node_vars(aux_mortar, equations,
                                                         typeof(dg),
                                                         position, node, mortar)

                    calc_mortar_flux!(fstar_primary, fstar_secondary,
                                      mesh, have_nonconservative_terms, equations,
                                      surface_integral, dg, cache,
                                      mortar, position, normal_direction, aux_node,
                                      node)

                    i_small += i_small_step
                    j_small += j_small_step
                end
            end

            # Buffer to interpolate flux values of the large element to before
            # copying in the correct orientation
            u_buffer = cache.u_threaded[Threads.threadid()]

            # in calc_interface_flux!, the interface flux is computed once over each
            # interface using the normal from the "primary" element. The result is then
            # passed back to the "secondary" element, flipping the sign to account for the
            # change in the normal direction. For mortars, this sign flip occurs in
            # "mortar_fluxes_to_elements!" instead.
            mortar_fluxes_to_elements!(surface_flux_values,
                                       mesh, equations, mortar_l2, dg, cache,
                                       mortar, fstar_primary, fstar_secondary,
                                       u_buffer)
        end
    end

    return nothing
end

# Inlined version of the mortar flux computation on small elements for conservation laws
Base.@propagate_inbounds function calc_mortar_flux!(fstar_primary, fstar_secondary,
                                                    mesh::Union{P4estMesh{2},
                                                                T8codeMesh{2}},
                                                    have_nonconservative_terms::False,
                                                    equations,
                                                    surface_integral, dg::DG, cache,
                                                    mortar_index, position_index,
                                                    normal_direction, aux_node,
                                                    node_index)
    @unpack u = cache.mortars
    @unpack surface_flux = surface_integral

    u_ll, u_rr = get_surface_node_vars(u, equations, dg,
                                       position_index, node_index, mortar_index)

    flux = surface_flux(u_ll, u_rr, aux_node..., normal_direction, equations)

    # Copy flux to buffer
    set_node_vars!(fstar_primary[position_index], flux, equations, dg, node_index)
    set_node_vars!(fstar_secondary[position_index], flux, equations, dg, node_index)

    return nothing
end

# Inlined version of the mortar flux computation on small elements for equations with conservative and
# nonconservative terms
Base.@propagate_inbounds function calc_mortar_flux!(fstar_primary, fstar_secondary,
                                                    mesh::Union{P4estMesh{2},
                                                                T8codeMesh{2}},
                                                    have_nonconservative_terms::True,
                                                    equations,
                                                    surface_integral, dg::DG, cache,
                                                    mortar_index, position_index,
                                                    normal_direction, aux_node,
                                                    node_index)
    calc_mortar_flux!(fstar_primary, fstar_secondary, mesh,
                      have_nonconservative_terms,
                      combine_conservative_and_nonconservative_fluxes(surface_integral.surface_flux,
                                                                      equations),
                      equations, surface_integral, dg, cache,
                      mortar_index, position_index, normal_direction, aux_node,
                      node_index)
    return nothing
end

Base.@propagate_inbounds function calc_mortar_flux!(fstar_primary, fstar_secondary,
                                                    mesh::Union{P4estMesh{2},
                                                                T8codeMesh{2}},
                                                    have_nonconservative_terms::True,
                                                    combine_conservative_and_nonconservative_fluxes::False,
                                                    equations,
                                                    surface_integral, dg::DG, cache,
                                                    mortar_index, position_index,
                                                    normal_direction, aux_node,
                                                    node_index)
    @unpack u = cache.mortars
    surface_flux, nonconservative_flux = surface_integral.surface_flux

    u_ll, u_rr = get_surface_node_vars(u, equations, dg,
                                       position_index, node_index, mortar_index)

    # Compute conservative flux
    flux = surface_flux(u_ll, u_rr, aux_node..., normal_direction, equations)

    # Compute nonconservative flux and add it to the conservative flux.
    # The nonconservative flux is scaled by a factor of 0.5 based on
    # the interpretation of global SBP operators coupled discontinuously via
    # central fluxes/SATs
    noncons_primary = nonconservative_flux(u_ll, u_rr, aux_node...,
                                           normal_direction, equations)
    noncons_secondary = nonconservative_flux(u_rr, u_ll, reverse(aux_node)...,
                                             normal_direction, equations)

    flux_plus_noncons_primary = flux + 0.5f0 * noncons_primary
    flux_plus_noncons_secondary = flux + 0.5f0 * noncons_secondary

    # Copy to buffer
    set_node_vars!(fstar_primary[position_index], flux_plus_noncons_primary,
                   equations, dg, node_index)
    set_node_vars!(fstar_secondary[position_index], flux_plus_noncons_secondary,
                   equations, dg, node_index)

    return nothing
end

Base.@propagate_inbounds function calc_mortar_flux!(fstar_primary, fstar_secondary,
                                                    mesh::Union{P4estMesh{2},
                                                                T8codeMesh{2}},
                                                    have_nonconservative_terms::True,
                                                    combine_conservative_and_nonconservative_fluxes::True,
                                                    equations,
                                                    surface_integral, dg::DG, cache,
                                                    mortar_index, position_index,
                                                    normal_direction, aux_node,
                                                    node_index)
    @unpack u = cache.mortars
    @unpack surface_flux = surface_integral

    u_ll, u_rr = get_surface_node_vars(u, equations, dg,
                                       position_index, node_index, mortar_index)

    # The combined flux returns the conservative flux plus 0.5 times the
    # nonconservative flux for the small (primary) and large (secondary) side
    flux_plus_noncons_primary, flux_plus_noncons_secondary = surface_flux(u_ll, u_rr,
                                                                          aux_node...,
                                                                          normal_direction,
                                                                          equations)

    # Copy to buffer
    set_node_vars!(fstar_primary[position_index], flux_plus_noncons_primary,
                   equations, dg, node_index)
    set_node_vars!(fstar_secondary[position_index], flux_plus_noncons_secondary,
                   equations, dg, node_index)

    return nothing
end

Base.@propagate_inbounds function mortar_fluxes_to_elements!(surface_flux_values,
                                                             mesh::Union{P4estMesh{2},
                                                                         T8codeMesh{2}},
                                                             equations,
                                                             mortar_l2::LobattoLegendreMortarL2,
                                                             dg::DGSEM, cache,
                                                             mortar,
                                                             fstar_primary,
                                                             fstar_secondary,
                                                             u_buffer)
    @unpack neighbor_ids, node_indices = cache.mortars

    # Copy solution small to small
    small_indices = node_indices[1, mortar]
    small_direction = indices2direction(small_indices)

    for position in 1:2
        element = neighbor_ids[position, mortar]
        for i in eachnode(dg)
            for v in eachvariable(equations)
                surface_flux_values[v, i,
                small_direction, element] = fstar_primary[position][v, i]
            end
        end
    end

    # Project small fluxes to large element.
    multiply_dimensionwise!(u_buffer,
                            mortar_l2.reverse_upper, fstar_secondary[2],
                            mortar_l2.reverse_lower, fstar_secondary[1])

    # The flux is calculated in the outward direction of the small elements,
    # so the sign must be switched to get the flux in outward direction
    # of the large element.
    # The contravariant vectors of the large element (and therefore the normal
    # vectors of the large element as well) are twice as large as the
    # contravariant vectors of the small elements. Therefore, the flux needs
    # to be scaled by a factor of 2 to obtain the flux of the large element.
    u_buffer .*= -2

    # Copy interpolated flux values from buffer to large element face in the
    # correct orientation.
    # Note that the index of the small sides will always run forward but
    # the index of the large side might need to run backwards for flipped sides.
    large_element = neighbor_ids[3, mortar]
    large_indices = node_indices[2, mortar]
    large_direction = indices2direction(large_indices)

    if NodeIndex.IBackward in large_indices
        for i in eachnode(dg)
            for v in eachvariable(equations)
                surface_flux_values[v, end + 1 - i,
                large_direction, large_element] = u_buffer[v, i]
            end
        end
    else
        for i in eachnode(dg)
            for v in eachvariable(equations)
                surface_flux_values[v, i,
                large_direction, large_element] = u_buffer[v, i]
            end
        end
    end

    return nothing
end

function calc_surface_integral!(backend::Nothing, du, u,
                                mesh::Union{P4estMesh{2}, P4estMeshView{2},
                                            T8codeMesh{2}},
                                equations, surface_integral::SurfaceIntegralWeakForm,
                                dg::DGSEM{<:LobattoLegendreBasis}, cache)
    @unpack inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements

    # Note that all fluxes have been computed with outward-pointing normal vectors.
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
                    du[v, 1, l, element] = (du[v, 1, l, element] +
                                            surface_flux_values[v, l, 1,
                                                                element] *
                                            factor)

                    # surface at +x
                    du[v, nnodes(dg), l, element] = (du[v, nnodes(dg), l, element] +
                                                     surface_flux_values[v, l, 2,
                                                                         element] *
                                                     factor)

                    # surface at -y
                    du[v, l, 1, element] = (du[v, l, 1, element] +
                                            surface_flux_values[v, l, 3,
                                                                element] *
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
                                mesh::P4estMesh{2},
                                equations, surface_integral::SurfaceIntegralWeakForm,
                                dg::DGSEM{<:GaussLegendreBasis}, cache)
    @unpack boundary_interpolation_inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements

    # Note that all fluxes have been computed with outward-pointing normal vectors.
    # This computes the **negative** surface integral contribution,
    # i.e., M^{-1} * boundary_interpolation^T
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
                    surface_flux_minus_x = surface_flux_values[v, l, 1, element]
                    surface_flux_plus_x = surface_flux_values[v, l, 2, element]
                    for ii in eachnode(dg)
                        factor_minus = boundary_interpolation_inverse_weights[ii, 1]
                        factor_plus = boundary_interpolation_inverse_weights[ii, 2]

                        # surface at -x
                        du[v, ii, l, element] = (du[v, ii, l, element] +
                                                 surface_flux_minus_x * factor_minus)
                        # surface at +x
                        du[v, ii, l, element] = (du[v, ii, l, element] +
                                                 surface_flux_plus_x * factor_plus)
                    end

                    surface_flux_minus_y = surface_flux_values[v, l, 3, element]
                    surface_flux_plus_y = surface_flux_values[v, l, 4, element]
                    for jj in eachnode(dg)
                        factor_minus = boundary_interpolation_inverse_weights[jj, 1]
                        factor_plus = boundary_interpolation_inverse_weights[jj, 2]

                        # surface at -y
                        du[v, l, jj, element] = (du[v, l, jj, element] +
                                                 surface_flux_minus_y * factor_minus)
                        # surface at +y
                        du[v, l, jj, element] = (du[v, l, jj, element] +
                                                 surface_flux_plus_y * factor_plus)
                    end
                end
            end
        end
    end

    return nothing
end

# Call this for coupled P4estMeshView simulations.
# The coupling calculations (especially boundary conditions) require data from the parent mesh, which is why
# the additional variable u_parent is needed, compared to non-coupled systems.
function rhs_hyperbolic!(backend::Nothing,
                         du, u, t,
                         u_parent, semis,
                         mesh::P4estMeshView{2}, equations,
                         boundary_conditions, source_terms::Source,
                         dg::DG, cache) where {Source}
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
        prolong2boundaries!(cache, u, u_parent, semis, mesh, equations,
                            dg.surface_integral, dg)
    end

    # Calculate boundary fluxes
    @trixi_timeit timer() "boundary flux" begin
        calc_boundary_flux!(cache, t, boundary_conditions, mesh, equations,
                            dg.surface_integral, dg, u_parent)
    end

    # Prolong solution to mortars
    @trixi_timeit timer() "prolong2mortars" begin
        prolong2mortars!(cache, u, mesh, equations,
                         dg.mortar, dg)
    end

    # Calculate mortar fluxes
    @trixi_timeit timer() "mortar flux" begin
        calc_mortar_flux!(cache.elements.surface_flux_values, mesh,
                          have_nonconservative_terms(equations), equations,
                          dg.mortar, dg.surface_integral, dg, cache)
    end

    # Calculate surface integrals
    @trixi_timeit timer() "surface integral" begin
        calc_surface_integral!(backend, du, u, mesh, equations,
                               dg.surface_integral, dg, cache)
    end

    # Apply Jacobian from mapping to reference element
    @trixi_timeit timer() "Jacobian" apply_jacobian!(backend, du, mesh, equations, dg,
                                                     cache)

    # Calculate source terms
    @trixi_timeit timer() "source terms" begin
        calc_sources!(backend, du, u, t, source_terms, equations, dg, cache)
    end

    return nothing
end
end # @muladd
