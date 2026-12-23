# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# Container data structure (structure-of-arrays style) for DG elements on curved unstructured mesh
struct UnstructuredElementContainer2D{RealT <: Real, uEltype <: Real} <:
       AbstractElementContainer
    node_coordinates::Array{RealT, 4}      # [ndims, nnodes, nnodes, nelement]
    jacobian_matrix::Array{RealT, 5}       # [ndims, ndims, nnodes, nnodes, nelement]
    inverse_jacobian::Array{RealT, 3}      # [nnodes, nnodes, nelement]
    contravariant_vectors::Array{RealT, 5} # [ndims, ndims, nnodes, nnodes, nelement]
    normal_directions::Array{RealT, 4}     # [ndims, nnodes, local sides, nelement]
    surface_flux_values::Array{uEltype, 4} # [variables, nnodes, local sides, elements]
end

# construct an empty curved element container to be filled later with geometries in the
# unstructured mesh constructor
function UnstructuredElementContainer2D{RealT, uEltype}(capacity::Integer, n_variables,
                                                        n_nodes) where {RealT <: Real,
                                                                        uEltype <: Real}
    nan_RealT = convert(RealT, NaN)
    nan_uEltype = convert(uEltype, NaN)

    node_coordinates = fill(nan_RealT, (2, n_nodes, n_nodes, capacity))
    jacobian_matrix = fill(nan_RealT, (2, 2, n_nodes, n_nodes, capacity))
    inverse_jacobian = fill(nan_RealT, (n_nodes, n_nodes, capacity))
    contravariant_vectors = fill(nan_RealT, (2, 2, n_nodes, n_nodes, capacity))
    normal_directions = fill(nan_RealT, (2, n_nodes, 4, capacity))
    surface_flux_values = fill(nan_uEltype, (n_variables, n_nodes, 4, capacity))

    return UnstructuredElementContainer2D{RealT, uEltype}(node_coordinates,
                                                          jacobian_matrix,
                                                          inverse_jacobian,
                                                          contravariant_vectors,
                                                          normal_directions,
                                                          surface_flux_values)
end

@inline function nelements(elements::UnstructuredElementContainer2D)
    return size(elements.surface_flux_values, 4)
end
"""
    eachelement(elements::UnstructuredElementContainer2D)

Return an iterator over the indices that specify the location in relevant data structures
for the elements in `elements`.
In particular, not the elements themselves are returned.
"""
@inline function eachelement(elements::UnstructuredElementContainer2D)
    return Base.OneTo(nelements(elements))
end

@inline function nvariables(elements::UnstructuredElementContainer2D)
    return size(elements.surface_flux_values, 1)
end
@inline function nnodes(elements::UnstructuredElementContainer2D)
    return size(elements.surface_flux_values, 2)
end

Base.real(elements::UnstructuredElementContainer2D) = eltype(elements.node_coordinates)
function Base.eltype(elements::UnstructuredElementContainer2D)
    return eltype(elements.surface_flux_values)
end

# Check whether the arrays in `elements` have the axes we assume it must have in the inner loops
# of Trixi.jl.
function check_axes(elements::UnstructuredElementContainer2D, equations,
                    solver::DG, cache)
    check_axes(elements.node_coordinates,
               (Base.OneTo(2),
                eachnode(solver), eachnode(solver),
                eachelement(solver, cache)))
    check_axes(elements.jacobian_matrix,
               (Base.OneTo(2), Base.OneTo(2),
                eachnode(solver), eachnode(solver),
                eachelement(solver, cache)))
    check_axes(elements.inverse_jacobian,
               (eachnode(solver), eachnode(solver),
                eachelement(solver, cache)))
    check_axes(elements.contravariant_vectors,
               (Base.OneTo(2), Base.OneTo(2),
                eachnode(solver), eachnode(solver),
                eachelement(solver, cache)))
    check_axes(elements.normal_directions,
               (Base.OneTo(2),
                eachnode(solver),
                Base.OneTo(4),
                eachelement(solver, cache)))
    check_axes(elements.surface_flux_values,
               (eachvariable(equations),
                eachnode(solver),
                Base.OneTo(4),
                eachelement(solver, cache)))
    return nothing
end

Base.@propagate_inbounds function get_surface_normal(vec, indices...)
    # Explicit bounds check, which can be removed by calling this function with `@inbounds`
    @boundscheck checkbounds(vec, 1:2, indices...)
    # Assume inbounds access now
    # way to extract the normal vector at the surfaces without allocating
    surface_vector = SVector(ntuple(@inline(j->@inbounds vec[j, indices...]), 2))
    return surface_vector
end

# Create element container and initialize element data
function init_elements(mesh::UnstructuredMesh2D{RealT}, equations, basis,
                       ::Type{uEltype}) where {RealT <: Real, uEltype <: Real}
    elements = UnstructuredElementContainer2D{RealT, uEltype}(mesh.n_elements,
                                                              nvariables(equations),
                                                              nnodes(basis))
    init_elements!(elements, mesh, basis)
    return elements
end

function init_elements!(elements::UnstructuredElementContainer2D, mesh, basis)
    four_corners = zeros(eltype(mesh.corners), 4, 2)

    # loop through elements and call the correct constructor based on whether the element is curved
    for element in eachelement(elements)
        if mesh.element_is_curved[element]
            init_element!(elements, element, basis,
                          view(mesh.surface_curves, :, element))
        else # straight sided element
            for i in 1:4, j in 1:2
                # pull the (x,y) values of these corners out of the global corners array
                four_corners[i, j] = mesh.corners[j, mesh.element_node_ids[i, element]]
            end
            init_element!(elements, element, basis, four_corners)
        end
    end
end

# initialize all the values in the container of a general element (either straight sided or curved)
function init_element!(elements, element, basis::LobattoLegendreBasis,
                       corners_or_surface_curves)
    calc_node_coordinates!(elements.node_coordinates, element, get_nodes(basis),
                           corners_or_surface_curves)

    calc_metric_terms!(elements.jacobian_matrix, element, get_nodes(basis),
                       corners_or_surface_curves)

    calc_inverse_jacobian!(elements.inverse_jacobian, element, elements.jacobian_matrix)

    calc_contravariant_vectors!(elements.contravariant_vectors, element,
                                elements.jacobian_matrix)

    calc_normal_directions!(elements.normal_directions, element, get_nodes(basis),
                            corners_or_surface_curves)

    return elements
end

# generic container for the interior interfaces of an unstructured mesh
struct UnstructuredInterfaceContainer2D{uEltype <: Real} <:
       AbstractInterfaceContainer
    u::Array{uEltype, 4}            # [primary/secondary, variables, i, interfaces]
    start_index::Vector{Int}        # [interfaces]
    index_increment::Vector{Int}    # [interfaces]
    element_ids::Array{Int, 2}      # [primary/secondary, interfaces]
    element_side_ids::Array{Int, 2} # [primary/secondary, interfaces]
end

# Construct an empty curved interface container to be filled later with neighbour
# information in the unstructured mesh constructor
function UnstructuredInterfaceContainer2D{uEltype}(capacity::Integer, n_variables,
                                                   n_nodes) where {uEltype <: Real}
    nan_uEltype = convert(uEltype, NaN)

    u = fill(nan_uEltype, (2, n_variables, n_nodes, capacity))
    start_index = fill(typemin(Int), capacity)
    index_increment = fill(typemin(Int), capacity)
    element_ids = fill(typemin(Int), (2, capacity))
    element_side_ids = fill(typemin(Int), (2, capacity))

    return UnstructuredInterfaceContainer2D{uEltype}(u, start_index, index_increment,
                                                     element_ids, element_side_ids)
end

@inline function ninterfaces(interfaces::UnstructuredInterfaceContainer2D)
    return length(interfaces.start_index)
end
@inline nnodes(interfaces::UnstructuredInterfaceContainer2D) = size(interfaces.u, 3)

# Check whether the arrays in `interfaces` have the axes we assume it must have in the inner loops
# of Trixi.jl.
function check_axes(interfaces::UnstructuredInterfaceContainer2D, equations,
                    solver::DG, cache)
    check_axes(interfaces.u,
               (Base.OneTo(2), eachvariable(equations),
                eachnode(solver),
                eachinterface(solver, cache)))
    check_axes(interfaces.start_index, (eachinterface(solver, cache),))
    check_axes(interfaces.index_increment, (eachinterface(solver, cache),))
    check_axes(interfaces.element_ids, (Base.OneTo(2), eachinterface(solver, cache)))
    check_axes(interfaces.element_side_ids,
               (Base.OneTo(2), eachinterface(solver, cache)))
    return nothing
end

function init_interfaces(mesh::UnstructuredMesh2D,
                         elements::UnstructuredElementContainer2D)
    interfaces = UnstructuredInterfaceContainer2D{eltype(elements)}(mesh.n_interfaces,
                                                                    nvariables(elements),
                                                                    nnodes(elements))

    # extract and save the appropriate neighbour information from the mesh skeleton
    if isperiodic(mesh)
        init_interfaces!(interfaces, mesh.neighbour_information, mesh.boundary_names,
                         mesh.n_elements, True())
    else
        init_interfaces!(interfaces, mesh.neighbour_information, mesh.boundary_names,
                         mesh.n_elements, False())
    end

    return interfaces
end

function init_interfaces!(interfaces, edge_information, boundary_names, n_elements,
                          periodic::False)
    n_nodes = nnodes(interfaces)
    n_surfaces = size(edge_information, 2)
    intr_count = 1
    for j in 1:n_surfaces
        if edge_information[4, j] > 0
            # get the primary/secondary element information and coupling for an interior interface
            interfaces.element_ids[1, intr_count] = edge_information[3, j]      # primary element id
            interfaces.element_ids[2, intr_count] = edge_information[4, j]      # secondary element id
            interfaces.element_side_ids[1, intr_count] = edge_information[5, j]      # primary side id
            interfaces.element_side_ids[2, intr_count] = abs(edge_information[6, j]) # secondary side id
            # default the start and increment indexing
            interfaces.start_index[intr_count] = 1
            interfaces.index_increment[intr_count] = 1
            if edge_information[6, j] < 0
                # coordinate system in the secondary element is "flipped" compared to the primary element.
                # Adjust the start and increment indexes such that the secondary element coordinate system
                # can match the primary neighbour when surface coupling is computed
                interfaces.start_index[intr_count] = n_nodes
                interfaces.index_increment[intr_count] = -1
            end
            intr_count += 1
        end
    end

    return nothing
end

function init_interfaces!(interfaces, edge_information, boundary_names, n_elements,
                          periodic::True)
    n_nodes = nnodes(interfaces)
    n_surfaces = size(edge_information, 2)
    # for now this set a fully periodic domain
    #   TODO: possibly adjust to be able to set periodic in only the x or y direction
    n_interfaces_required = count(1:n_surfaces) do j
        boundary_name = boundary_names[edge_information[5, j], edge_information[3, j]]
        return edge_information[4, j] > 0 || boundary_name in (:Top, :Right)
    end
    if n_interfaces_required != ninterfaces(interfaces)
        throw(ArgumentError("a periodic `UnstructuredMesh2D` requires as many :Top as " *
                            ":Bottom and as many :Right as :Left boundary surfaces"))
    end

    intr_count = 1
    for j in 1:n_surfaces
        if edge_information[4, j] > 0
            # get the primary/secondary element information and coupling for an interior interface
            interfaces.element_ids[1, intr_count] = edge_information[3, j]      # primary element id
            interfaces.element_ids[2, intr_count] = edge_information[4, j]      # secondary element id
            interfaces.element_side_ids[1, intr_count] = edge_information[5, j]      # primary side id
            interfaces.element_side_ids[2, intr_count] = abs(edge_information[6, j]) # secondary side id
            # default the start and increment indexing
            interfaces.start_index[intr_count] = 1
            interfaces.index_increment[intr_count] = 1
            if edge_information[6, j] < 0
                # coordinate system in the secondary element is "flipped" compared to the primary element.
                # Adjust the start and increment indexes such that the secondary element coordinate system
                # can match the primary neighbour when surface coupling is computed
                interfaces.start_index[intr_count] = n_nodes
                interfaces.index_increment[intr_count] = -1
            end
            intr_count += 1
        else
            # way to set periodic BCs where we are assuming to have a structured mesh with internal curves
            primary_side = edge_information[5, j]
            primary_element = edge_information[3, j]
            # Note: This is a way to get the neighbour element number and local side from a square
            #       structured mesh where the element local surface numbering is right-handed.
            # Each periodic connection pairs a :Top with a :Bottom or a :Right with a :Left
            # surface. Only the :Top and :Right surfaces create an interface; the matching
            # :Bottom and :Left surfaces are the secondary sides of these interfaces.
            # Creating an interface for both surfaces of a pair would let two interfaces
            # write the surface fluxes of the same element sides, which is a race
            # condition with multiple threads.
            boundary_name = boundary_names[primary_side, primary_element]
            if boundary_name === :Top
                secondary_element = primary_element -
                                    (n_elements - convert(Int, sqrt(n_elements)))
                secondary_side = 1
            elseif boundary_name === :Right
                secondary_element = primary_element -
                                    (convert(Int, sqrt(n_elements)) - 1)
                secondary_side = 4
            elseif boundary_name === :Bottom || boundary_name === :Left
                continue
            else
                throw(ArgumentError("a periodic `UnstructuredMesh2D` requires the " *
                                    "boundary names :Bottom, :Top, :Left, and :Right, " *
                                    "but got :$boundary_name"))
            end
            interfaces.element_ids[1, intr_count] = primary_element
            interfaces.element_ids[2, intr_count] = secondary_element
            interfaces.element_side_ids[1, intr_count] = primary_side
            interfaces.element_side_ids[2, intr_count] = secondary_side
            # set the start and increment indexing
            #  Note! We assume that the periodic mesh has no flipped element coordinate systems
            interfaces.start_index[intr_count] = 1
            interfaces.index_increment[intr_count] = 1
            intr_count += 1
        end
    end

    # Every element side must belong to exactly one interface. Otherwise, the periodic
    # boundary surfaces do not form matching pairs.
    n_interfaces_per_side = zeros(Int, 4, n_elements)
    for interface in 1:ninterfaces(interfaces), k in 1:2
        side = interfaces.element_side_ids[k, interface]
        element = interfaces.element_ids[k, interface]
        if checkbounds(Bool, n_interfaces_per_side, side, element)
            n_interfaces_per_side[side, element] += 1
        end
    end
    if !all(isone, n_interfaces_per_side)
        throw(ArgumentError("a periodic `UnstructuredMesh2D` requires that each :Top " *
                            "surface matches exactly one :Bottom surface and each " *
                            ":Right surface matches exactly one :Left surface of a " *
                            "square structured mesh"))
    end

    return nothing
end

# TODO: Clean-up meshes. Find a better name since it's also used for other meshes
# generic container for the boundary interfaces of an unstructured mesh
struct UnstructuredBoundaryContainer2D{RealT <: Real, uEltype <: Real} <:
       AbstractBoundaryContainer
    u::Array{uEltype, 3}              # [variables, i, boundaries]
    element_id::Vector{Int}           # [boundaries]
    element_side_id::Vector{Int}      # [boundaries]
    node_coordinates::Array{RealT, 3} # [ndims, nnodes, boundaries]
    name::Vector{Symbol}              # [boundaries]
end

# construct an empty curved boundary container to be filled later with neighbour
# information in the unstructured mesh constructor
function UnstructuredBoundaryContainer2D{RealT, uEltype}(capacity::Integer, n_variables,
                                                         n_nodes) where {RealT <: Real,
                                                                         uEltype <:
                                                                         Real}
    nan_RealT = convert(RealT, NaN)
    nan_uEltype = convert(uEltype, NaN)

    u = fill(nan_uEltype, (n_variables, n_nodes, capacity))
    element_id = fill(typemin(Int), capacity)
    element_side_id = fill(typemin(Int), capacity)
    node_coordinates = fill(nan_RealT, (2, n_nodes, capacity))
    name = fill(:empty, capacity)

    return UnstructuredBoundaryContainer2D{RealT, uEltype}(u, element_id,
                                                           element_side_id,
                                                           node_coordinates, name)
end

@inline function nboundaries(boundaries::UnstructuredBoundaryContainer2D)
    return length(boundaries.name)
end

# Check whether the arrays in `boundaries` have the axes we assume it must have in the inner loops
# of Trixi.jl.
function check_axes(boundaries::UnstructuredBoundaryContainer2D, equations,
                    solver::DG, cache)
    check_axes(boundaries.u,
               (eachvariable(equations),
                eachnode(solver),
                eachboundary(solver, cache)))
    check_axes(boundaries.element_id, (eachboundary(solver, cache),))
    check_axes(boundaries.element_side_id, (eachboundary(solver, cache),))
    check_axes(boundaries.node_coordinates,
               (Base.OneTo(2),
                eachnode(solver),
                eachboundary(solver, cache)))
    check_axes(boundaries.name, (eachboundary(solver, cache),))
    return nothing
end

function init_boundaries(mesh::UnstructuredMesh2D,
                         elements::UnstructuredElementContainer2D)
    boundaries = UnstructuredBoundaryContainer2D{real(elements), eltype(elements)}(mesh.n_boundaries,
                                                                                   nvariables(elements),
                                                                                   nnodes(elements))

    # extract and save the appropriate boundary information provided any physical boundaries exist
    if mesh.n_boundaries > 0
        init_boundaries!(boundaries, mesh.neighbour_information, mesh.boundary_names,
                         elements)
    end
    return boundaries
end

function init_boundaries!(boundaries::UnstructuredBoundaryContainer2D, edge_information,
                          boundary_names, elements)
    n_surfaces = size(edge_information, 2)
    bndy_count = 1
    for j in 1:n_surfaces
        if edge_information[4, j] == 0
            # get the primary element information at a boundary interface
            primary_element = edge_information[3, j]
            primary_side = edge_information[5, j]
            boundaries.element_id[bndy_count] = primary_element
            boundaries.element_side_id[bndy_count] = primary_side

            # extract the physical boundary's name from the global list
            boundaries.name[bndy_count] = boundary_names[primary_side, primary_element]

            # Store copy of the (x,y) node coordinates on the physical boundary
            enc = elements.node_coordinates
            if primary_side == 1
                boundaries.node_coordinates[:, :, bndy_count] .= enc[:, :, 1,
                                                                     primary_element]
            elseif primary_side == 2
                boundaries.node_coordinates[:, :, bndy_count] .= enc[:, end, :,
                                                                     primary_element]
            elseif primary_side == 3
                boundaries.node_coordinates[:, :, bndy_count] .= enc[:, :, end,
                                                                     primary_element]
            else # primary_side == 4
                boundaries.node_coordinates[:, :, bndy_count] .= enc[:, 1, :,
                                                                     primary_element]
            end
            bndy_count += 1
        end
    end

    return nothing
end

# Currently only used for debugging/providing info in error/warning messages
@inline get_boundary_element(boundaries::UnstructuredBoundaryContainer2D, boundary_index) = boundaries.element_id[boundary_index]
end # @muladd
