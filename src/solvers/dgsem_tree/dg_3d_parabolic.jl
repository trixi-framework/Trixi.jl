# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# This method is called when a `SemidiscretizationHyperbolicParabolic` is constructed.
# It constructs the basic `cache` used throughout the simulation to compute
# the RHS etc.
function create_cache_parabolic(mesh::Union{TreeMesh{3}, P4estMesh{3}},
                                equations_hyperbolic::AbstractEquations,
                                dg::DG, n_elements, uEltype)
    parabolic_container = init_parabolic_container_3d(nvariables(equations_hyperbolic),
                                                      nnodes(dg), n_elements,
                                                      uEltype)

    cache_parabolic = (; parabolic_container)

    return cache_parabolic
end

# Transform solution variables prior to taking the gradient
# (e.g., conservative to primitive variables). Defaults to doing nothing.
# TODO: can we avoid copying data?
function transform_variables!(u_transformed, u, mesh::Union{TreeMesh{3}, P4estMesh{3}},
                              equations_parabolic::AbstractEquationsParabolic,
                              dg::DG, cache)
    transformation = gradient_variable_transformation(equations_parabolic)

    # `nothing` if the equations do not have auxiliary variables
    aux = get_aux_vars(cache)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations_parabolic, dg, cache)
        check_axes(u_transformed, mesh, equations_parabolic, dg, cache)
        check_axes_aux(aux, equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            # Calculate volume terms in one element
            for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
                u_node = get_node_vars(u, equations_parabolic, dg, i, j, k, element)
                aux_node = get_aux_node_vars(aux, equations_parabolic, dg,
                                             i, j, k, element)
                u_transformed_node = transformation(u_node, aux_node...,
                                                    equations_parabolic)
                set_node_vars!(u_transformed, u_transformed_node,
                               equations_parabolic, dg,
                               i, j, k, element)
            end
        end
    end

    return nothing
end

# This is the version used when calculating the divergence of the parabolic fluxes.
# Identical to weak-form volume integral/kernel for the purely hyperbolic case,
# except that the fluxes are here already precomputed in `calc_parabolic_fluxes!`
function calc_volume_integral!(du, flux_parabolic, mesh::TreeMesh{3},
                               equations_parabolic::AbstractEquationsParabolic,
                               dg::DGSEM, cache)
    @unpack derivative_hat = dg.basis
    flux_parabolic_x, flux_parabolic_y, flux_parabolic_z = flux_parabolic

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(du, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_z, mesh, equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            set_zero_element!(du, element)

            # Calculate volume terms in one element
            for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
                flux_1_node = get_node_vars(flux_parabolic_x, equations_parabolic, dg,
                                            i, j, k, element)
                flux_2_node = get_node_vars(flux_parabolic_y, equations_parabolic, dg,
                                            i, j, k, element)
                flux_3_node = get_node_vars(flux_parabolic_z, equations_parabolic, dg,
                                            i, j, k, element)

                for ii in eachnode(dg)
                    multiply_add_to_node_vars!(du, derivative_hat[ii, i], flux_1_node,
                                               equations_parabolic, dg,
                                               ii, j, k, element)
                end

                for jj in eachnode(dg)
                    multiply_add_to_node_vars!(du, derivative_hat[jj, j], flux_2_node,
                                               equations_parabolic, dg,
                                               i, jj, k, element)
                end

                for kk in eachnode(dg)
                    multiply_add_to_node_vars!(du, derivative_hat[kk, k], flux_3_node,
                                               equations_parabolic, dg,
                                               i, j, kk, element)
                end
            end
        end
    end

    return nothing
end

# This is the version used when calculating the divergence of the parabolic fluxes.
# Specialization `flux_parabolic::Tuple` needed to
# avoid ambiguity with the hyperbolic version of `prolong2interfaces!` in dg_3d.jl
# which is for the variables itself, i.e., `u::Array{uEltype, 5}`.
function prolong2interfaces!(cache, flux_parabolic::Tuple,
                             mesh::TreeMesh{3},
                             equations_parabolic::AbstractEquationsParabolic,
                             dg::DG)
    @unpack interfaces = cache
    @unpack orientations, neighbor_ids = interfaces

    # Note: `interfaces_u` stores the interpolated *fluxes* and *not the solution*!
    interfaces_u = interfaces.u

    flux_parabolic_x, flux_parabolic_y, flux_parabolic_z = flux_parabolic

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_z, mesh, equations_parabolic, dg, cache)
        check_axes(interfaces, equations_parabolic, dg, cache)
    end

    @threaded for interface in eachinterface(dg, cache)
        @inbounds begin
            left_element = neighbor_ids[1, interface]
            right_element = neighbor_ids[2, interface]

            if orientations[interface] == 1
                # interface in x-direction
                for k in eachnode(dg), j in eachnode(dg),
                    v in eachvariable(equations_parabolic)

                    interfaces_u[1, v, j, k, interface] = flux_parabolic_x[v,
                                                                           nnodes(dg),
                                                                           j, k,
                                                                           left_element]
                    interfaces_u[2, v, j, k, interface] = flux_parabolic_x[v,
                                                                           1,
                                                                           j, k,
                                                                           right_element]
                end
            elseif orientations[interface] == 2
                # interface in y-direction
                for k in eachnode(dg), i in eachnode(dg),
                    v in eachvariable(equations_parabolic)

                    interfaces_u[1, v, i, k, interface] = flux_parabolic_y[v, i,
                                                                           nnodes(dg),
                                                                           k,
                                                                           left_element]
                    interfaces_u[2, v, i, k, interface] = flux_parabolic_y[v, i,
                                                                           1,
                                                                           k,
                                                                           right_element]
                end
            else # if orientations[interface] == 3
                # interface in z-direction
                for j in eachnode(dg), i in eachnode(dg),
                    v in eachvariable(equations_parabolic)

                    interfaces_u[1, v, i, j, interface] = flux_parabolic_z[v, i, j,
                                                                           nnodes(dg),
                                                                           left_element]
                    interfaces_u[2, v, i, j, interface] = flux_parabolic_z[v, i, j,
                                                                           1,
                                                                           right_element]
                end
            end
        end
    end

    return nothing
end

# This is the version used when calculating the divergence of the parabolic fluxes
function calc_interface_flux!(surface_flux_values, mesh::TreeMesh{3},
                              equations_parabolic, dg::DG, parabolic_scheme,
                              cache)
    @unpack neighbor_ids, orientations = cache.interfaces

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.interfaces, equations_parabolic, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh,
                                       equations_parabolic, dg, cache)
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
                # Get precomputed fluxes at interfaces
                flux_ll, flux_rr = get_surface_node_vars(cache.interfaces.u,
                                                         equations_parabolic, dg,
                                                         i, j, interface)

                flux = flux_parabolic(flux_ll, flux_rr, Divergence(),
                                      equations_parabolic, parabolic_scheme)

                # Copy flux to left and right element storage
                for v in eachvariable(equations_parabolic)
                    surface_flux_values[v, i, j, left_direction, left_id] = flux[v]
                    surface_flux_values[v, i, j, right_direction, right_id] = flux[v]
                end
            end
        end
    end

    return nothing
end

# This is the version used when calculating the divergence of the parabolic fluxes.
# Specialization `flux_parabolic::Tuple` needed to
# avoid ambiguity with the hyperbolic version of `prolong2boundaries!` in dg_3d.jl
# which is for the variables itself, i.e., `u::Array{uEltype, 5}`.
function prolong2boundaries!(cache, flux_parabolic::Tuple,
                             mesh::TreeMesh{3},
                             equations_parabolic::AbstractEquationsParabolic,
                             dg::DG)
    @unpack boundaries = cache
    @unpack orientations, neighbor_sides, neighbor_ids = boundaries

    # Note: `boundaries_u` stores the "interpolated" *fluxes* and *not the solution*!
    boundaries_u = boundaries.u
    flux_parabolic_x, flux_parabolic_y, flux_parabolic_z = flux_parabolic

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_z, mesh, equations_parabolic, dg, cache)
        check_axes(boundaries, equations_parabolic, dg, cache)
    end

    @threaded for boundary in eachboundary(dg, cache)
        @inbounds begin
            element = neighbor_ids[boundary]

            if orientations[boundary] == 1
                # boundary in x-direction
                if neighbor_sides[boundary] == 1
                    # element in -x direction of boundary
                    for k in eachnode(dg), j in eachnode(dg),
                        v in eachvariable(equations_parabolic)

                        boundaries_u[1, v, j, k, boundary] = flux_parabolic_x[v,
                                                                              nnodes(dg),
                                                                              j, k,
                                                                              element]
                    end
                else # Element in +x direction of boundary
                    for k in eachnode(dg), j in eachnode(dg),
                        v in eachvariable(equations_parabolic)

                        boundaries_u[2, v, j, k, boundary] = flux_parabolic_x[v,
                                                                              1,
                                                                              j, k,
                                                                              element]
                    end
                end
            elseif orientations[boundary] == 2
                # boundary in y-direction
                if neighbor_sides[boundary] == 1
                    # element in -y direction of boundary
                    for k in eachnode(dg), i in eachnode(dg),
                        v in eachvariable(equations_parabolic)

                        boundaries_u[1, v, i, k, boundary] = flux_parabolic_y[v, i,
                                                                              nnodes(dg),
                                                                              k,
                                                                              element]
                    end
                else
                    # element in +y direction of boundary
                    for k in eachnode(dg), i in eachnode(dg),
                        v in eachvariable(equations_parabolic)

                        boundaries_u[2, v, i, k, boundary] = flux_parabolic_y[v, i,
                                                                              1,
                                                                              k,
                                                                              element]
                    end
                end
            else # if orientations[boundary] == 3
                # boundary in z-direction
                if neighbor_sides[boundary] == 1
                    # element in -z direction of boundary
                    for j in eachnode(dg), i in eachnode(dg),
                        v in eachvariable(equations_parabolic)

                        boundaries_u[1, v, i, j, boundary] = flux_parabolic_z[v, i, j,
                                                                              nnodes(dg),
                                                                              element]
                    end
                else
                    # element in +z direction of boundary
                    for j in eachnode(dg), i in eachnode(dg),
                        v in eachvariable(equations_parabolic)

                        boundaries_u[2, v, i, j, boundary] = flux_parabolic_z[v, i, j,
                                                                              1,
                                                                              element]
                    end
                end
            end
        end
    end

    return nothing
end

function calc_parabolic_fluxes!(flux_parabolic,
                                gradients, u_transformed,
                                mesh::Union{TreeMesh{3}, P4estMesh{3}},
                                equations_parabolic::AbstractEquationsParabolic,
                                dg::DG, cache)
    gradients_x, gradients_y, gradients_z = gradients
    flux_parabolic_x, flux_parabolic_y, flux_parabolic_z = flux_parabolic # output arrays

    # `nothing` if the equations do not have auxiliary variables
    aux = get_aux_vars(cache)
    # Variables of diffusion models, `nothing` for all other parabolic equations
    model_vars = get_model_vars(cache)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u_transformed, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_x, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_y, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_z, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_z, mesh, equations_parabolic, dg, cache)
        check_axes_aux(aux, equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
                # Get solution and gradients
                u_node = get_node_vars(u_transformed, equations_parabolic, dg,
                                       i, j, k, element)
                aux_node = get_aux_node_vars(aux, equations_parabolic, dg,
                                             i, j, k, element)
                gradients_1_node = get_node_vars(gradients_x, equations_parabolic, dg,
                                                 i, j, k, element)
                gradients_2_node = get_node_vars(gradients_y, equations_parabolic, dg,
                                                 i, j, k, element)
                gradients_3_node = get_node_vars(gradients_z, equations_parabolic, dg,
                                                 i, j, k, element)
                model_vars_node = get_model_node_vars(model_vars, equations_parabolic,
                                                      dg, i, j, k, element)

                # Calculate parabolic flux and store each component for later use
                flux_parabolic_node_x = flux(u_node, aux_node...,
                                             (gradients_1_node, gradients_2_node,
                                              gradients_3_node),
                                             model_vars_node..., 1, equations_parabolic)
                flux_parabolic_node_y = flux(u_node, aux_node...,
                                             (gradients_1_node, gradients_2_node,
                                              gradients_3_node),
                                             model_vars_node..., 2, equations_parabolic)
                flux_parabolic_node_z = flux(u_node, aux_node...,
                                             (gradients_1_node, gradients_2_node,
                                              gradients_3_node),
                                             model_vars_node..., 3, equations_parabolic)
                set_node_vars!(flux_parabolic_x, flux_parabolic_node_x,
                               equations_parabolic, dg,
                               i, j, k, element)
                set_node_vars!(flux_parabolic_y, flux_parabolic_node_y,
                               equations_parabolic, dg,
                               i, j, k, element)
                set_node_vars!(flux_parabolic_z, flux_parabolic_node_z,
                               equations_parabolic, dg,
                               i, j, k, element)
            end
        end
    end

    return nothing
end

# Unit normal vector pointing out of the domain at a boundary in the given `direction`,
# i.e., 1 => -x, 2 => +x, 3 => -y, 4 => +y, 5 => -z, 6 => +z
@inline function get_outward_normal_vector_3d(direction, ::Type{RealT}) where {RealT}
    if direction > 6 || direction < 1
        error("Direction = $direction; in 3D, direction should be 1, 2, 3, 4, 5, or 6.")
    end
    sign_normal = isodd(direction) ? -one(RealT) : one(RealT)
    if direction == 1 || direction == 2
        return SVector(sign_normal, zero(RealT), zero(RealT))
    elseif direction == 3 || direction == 4
        return SVector(zero(RealT), sign_normal, zero(RealT))
    else
        return SVector(zero(RealT), zero(RealT), sign_normal)
    end
end

function calc_boundary_flux_gradient!(cache, u_transformed, t,
                                      boundary_conditions_parabolic::NamedTuple,
                                      mesh::TreeMesh{3}, # for dispatch only
                                      equations_parabolic::AbstractEquationsParabolic,
                                      surface_integral, dg::DG)
    @unpack surface_flux_values = cache.elements
    @unpack n_boundaries_per_direction = cache.boundaries

    # Calculate indices
    lasts = accumulate(+, n_boundaries_per_direction)
    firsts = lasts - n_boundaries_per_direction .+ 1

    # Calc boundary fluxes in each direction
    calc_boundary_flux_by_direction_gradient!(surface_flux_values, t,
                                              boundary_conditions_parabolic[1],
                                              equations_parabolic, surface_integral,
                                              dg, cache,
                                              1, firsts[1], lasts[1])
    calc_boundary_flux_by_direction_gradient!(surface_flux_values, t,
                                              boundary_conditions_parabolic[2],
                                              equations_parabolic, surface_integral,
                                              dg, cache,
                                              2, firsts[2], lasts[2])
    calc_boundary_flux_by_direction_gradient!(surface_flux_values, t,
                                              boundary_conditions_parabolic[3],
                                              equations_parabolic, surface_integral,
                                              dg, cache,
                                              3, firsts[3], lasts[3])
    calc_boundary_flux_by_direction_gradient!(surface_flux_values, t,
                                              boundary_conditions_parabolic[4],
                                              equations_parabolic, surface_integral,
                                              dg, cache,
                                              4, firsts[4], lasts[4])
    calc_boundary_flux_by_direction_gradient!(surface_flux_values, t,
                                              boundary_conditions_parabolic[5],
                                              equations_parabolic, surface_integral,
                                              dg, cache,
                                              5, firsts[5], lasts[5])
    calc_boundary_flux_by_direction_gradient!(surface_flux_values, t,
                                              boundary_conditions_parabolic[6],
                                              equations_parabolic, surface_integral,
                                              dg, cache,
                                              6, firsts[6], lasts[6])

    return nothing
end

function calc_boundary_flux_by_direction_gradient!(surface_flux_values::AbstractArray{<:Any,
                                                                                      5},
                                                   t, boundary_condition,
                                                   equations_parabolic::AbstractEquationsParabolic,
                                                   surface_integral, dg::DG, cache,
                                                   direction, first_boundary,
                                                   last_boundary)
    @unpack surface_flux = surface_integral
    @unpack u, neighbor_ids, neighbor_sides, node_coordinates, orientations = cache.boundaries

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.boundaries, equations_parabolic, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, Val(3),
                                       equations_parabolic, dg, cache)
    end

    normal_direction = get_outward_normal_vector_3d(direction,
                                                    eltype(node_coordinates))

    @threaded for boundary in first_boundary:last_boundary
        @inbounds begin
            # Get neighboring element
            neighbor = neighbor_ids[boundary]

            for j in eachnode(dg), i in eachnode(dg)
                # Get boundary flux
                u_ll, u_rr = get_surface_node_vars(u, equations_parabolic, dg,
                                                   i, j, boundary)
                if neighbor_sides[boundary] == 1 # Element is on the left, boundary on the right
                    u_inner = u_ll
                else # Element is on the right, boundary on the left
                    u_inner = u_rr
                end

                # This assumes the gradient numerical flux at the boundary is the gradient variable,
                # which is consistent with BR1, LDG.
                flux_inner = u_inner

                x = get_node_coords(node_coordinates, equations_parabolic, dg,
                                    i, j, boundary)
                flux = boundary_condition(flux_inner, u_inner,
                                          normal_direction,
                                          x, t, Gradient(), equations_parabolic)

                # Copy flux to left and right element storage
                for v in eachvariable(equations_parabolic)
                    surface_flux_values[v, i, j, direction, neighbor] = flux[v]
                end
            end
        end
    end

    return nothing
end

function calc_boundary_flux_divergence!(cache, u_transformed, t,
                                        boundary_conditions_parabolic::NamedTuple,
                                        mesh::TreeMesh{3},
                                        equations_parabolic::AbstractEquationsParabolic,
                                        surface_integral, dg::DG)
    @unpack surface_flux_values = cache.elements
    @unpack n_boundaries_per_direction = cache.boundaries

    # Calculate indices
    lasts = accumulate(+, n_boundaries_per_direction)
    firsts = lasts - n_boundaries_per_direction .+ 1

    # Calc boundary fluxes in each direction
    calc_boundary_flux_by_direction_divergence!(surface_flux_values,
                                                u_transformed, t,
                                                boundary_conditions_parabolic[1],
                                                equations_parabolic, surface_integral,
                                                dg, cache,
                                                1, firsts[1], lasts[1])
    calc_boundary_flux_by_direction_divergence!(surface_flux_values,
                                                u_transformed, t,
                                                boundary_conditions_parabolic[2],
                                                equations_parabolic, surface_integral,
                                                dg, cache,
                                                2, firsts[2], lasts[2])
    calc_boundary_flux_by_direction_divergence!(surface_flux_values,
                                                u_transformed, t,
                                                boundary_conditions_parabolic[3],
                                                equations_parabolic, surface_integral,
                                                dg, cache,
                                                3, firsts[3], lasts[3])
    calc_boundary_flux_by_direction_divergence!(surface_flux_values,
                                                u_transformed, t,
                                                boundary_conditions_parabolic[4],
                                                equations_parabolic, surface_integral,
                                                dg, cache,
                                                4, firsts[4], lasts[4])
    calc_boundary_flux_by_direction_divergence!(surface_flux_values,
                                                u_transformed, t,
                                                boundary_conditions_parabolic[5],
                                                equations_parabolic, surface_integral,
                                                dg, cache,
                                                5, firsts[5], lasts[5])
    calc_boundary_flux_by_direction_divergence!(surface_flux_values,
                                                u_transformed, t,
                                                boundary_conditions_parabolic[6],
                                                equations_parabolic, surface_integral,
                                                dg, cache,
                                                6, firsts[6], lasts[6])

    return nothing
end

function calc_boundary_flux_by_direction_divergence!(surface_flux_values::AbstractArray{<:Any,
                                                                                        5},
                                                     u_transformed, t,
                                                     boundary_condition,
                                                     equations_parabolic::AbstractEquationsParabolic,
                                                     surface_integral, dg::DG, cache,
                                                     direction, first_boundary,
                                                     last_boundary)
    @unpack surface_flux = surface_integral

    # Note: cache.boundaries.u contains the unsigned normal component (using "orientation", not "direction")
    # of the parabolic flux, as computed in `prolong2boundaries!`
    @unpack u, neighbor_ids, neighbor_sides, node_coordinates, orientations = cache.boundaries

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.boundaries, equations_parabolic, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, Val(3),
                                       equations_parabolic, dg, cache)
        check_axes(u_transformed, Val(3), equations_parabolic, dg, cache)
    end

    normal_direction = get_outward_normal_vector_3d(direction,
                                                    eltype(node_coordinates))
    # `cache.boundaries.u` and `surface_flux_values` contain fluxes in positive
    # coordinate direction. Boundary conditions receive and return fluxes in outward
    # normal direction, as for the other mesh types (see, e.g., `prolong2boundaries!`
    # for the `P4estMesh`). Both differ by a sign at boundaries in negative coordinate
    # directions.
    sign_normal = isodd(direction) ? -1 : 1

    @threaded for boundary in first_boundary:last_boundary
        @inbounds begin
            # Get neighboring element
            neighbor = neighbor_ids[boundary]

            for j in eachnode(dg), i in eachnode(dg)
                # Get parabolic boundary fluxes
                flux_ll, flux_rr = get_surface_node_vars(u, equations_parabolic, dg,
                                                         i, j, boundary)
                if neighbor_sides[boundary] == 1 # Element is on the left, boundary on the right
                    flux_inner = flux_ll
                else # Element is on the right, boundary on the left
                    flux_inner = flux_rr
                end

                x = get_node_coords(node_coordinates, equations_parabolic, dg,
                                    i, j, boundary)

                # The transformed solution at the boundary node is passed as `u_inner`,
                # e.g., for boundary conditions prescribing a state-dependent normal flux
                u_inner = get_boundary_node_vars_parabolic(u_transformed,
                                                           equations_parabolic, dg,
                                                           i, j, orientations[boundary],
                                                           neighbor_sides[boundary],
                                                           neighbor)

                flux = boundary_condition(sign_normal * flux_inner, u_inner,
                                          normal_direction,
                                          x, t, Divergence(), equations_parabolic)

                # Convert back to the flux in positive coordinate direction and copy it to
                # the element storage
                for v in eachvariable(equations_parabolic)
                    surface_flux_values[v, i, j, direction, neighbor] = sign_normal *
                                                                        flux[v]
                end
            end
        end
    end

    return nothing
end

# Transformed solution `u_transformed` at the boundary node `(i, j)` of `element`, which is
# on side `neighbor_side` of a boundary with orientation `orientation`, passed as `u_inner`
# to the parabolic boundary conditions in the `Divergence` stage, see the 1D version
Base.@propagate_inbounds function get_boundary_node_vars_parabolic(u_transformed,
                                                                   equations_parabolic,
                                                                   dg::DG, i, j,
                                                                   orientation,
                                                                   neighbor_side,
                                                                   element)
    # Element on the left of the boundary => right/upper/front node, otherwise
    # left/lower/back node. The node indices `(i, j)` along the boundary are ordered
    # as in `prolong2boundaries!`.
    i_boundary = neighbor_side == 1 ? nnodes(dg) : 1
    if orientation == 1
        return get_node_vars(u_transformed, equations_parabolic, dg, i_boundary, i, j,
                             element)
    elseif orientation == 2
        return get_node_vars(u_transformed, equations_parabolic, dg, i, i_boundary, j,
                             element)
    else # orientation == 3
        return get_node_vars(u_transformed, equations_parabolic, dg, i, j, i_boundary,
                             element)
    end
end

# Specialization `flux_parabolic::Tuple` needed to
# avoid ambiguity with the hyperbolic version of `prolong2mortars!` in dg_3d.jl
# which is for the variables itself, i.e., `u::Array{uEltype, 5}`.
function prolong2mortars!(cache, flux_parabolic::Tuple,
                          mesh::TreeMesh{3},
                          equations_parabolic::AbstractEquationsParabolic,
                          mortar_l2::LobattoLegendreMortarL2, dg::DGSEM)
    # temporary buffer for projections
    @unpack fstar_tmp1_threaded = cache

    flux_parabolic_x, flux_parabolic_y, flux_parabolic_z = flux_parabolic

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_z, mesh, equations_parabolic, dg, cache)
        check_axes(cache.mortars, equations_parabolic, dg, cache)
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
                        for v in eachvariable(equations_parabolic)
                            cache.mortars.u_upper_left[2, v, j, k, mortar] = flux_parabolic_x[v,
                                                                                              1,
                                                                                              j,
                                                                                              k,
                                                                                              upper_left_element]
                            cache.mortars.u_upper_right[2, v, j, k, mortar] = flux_parabolic_x[v,
                                                                                               1,
                                                                                               j,
                                                                                               k,
                                                                                               upper_right_element]
                            cache.mortars.u_lower_left[2, v, j, k, mortar] = flux_parabolic_x[v,
                                                                                              1,
                                                                                              j,
                                                                                              k,
                                                                                              lower_left_element]
                            cache.mortars.u_lower_right[2, v, j, k, mortar] = flux_parabolic_x[v,
                                                                                               1,
                                                                                               j,
                                                                                               k,
                                                                                               lower_right_element]
                        end
                    end
                elseif cache.mortars.orientations[mortar] == 2
                    # L2 mortars in y-direction
                    for k in eachnode(dg), i in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            cache.mortars.u_upper_left[2, v, i, k, mortar] = flux_parabolic_y[v,
                                                                                              i,
                                                                                              1,
                                                                                              k,
                                                                                              upper_left_element]
                            cache.mortars.u_upper_right[2, v, i, k, mortar] = flux_parabolic_y[v,
                                                                                               i,
                                                                                               1,
                                                                                               k,
                                                                                               upper_right_element]
                            cache.mortars.u_lower_left[2, v, i, k, mortar] = flux_parabolic_y[v,
                                                                                              i,
                                                                                              1,
                                                                                              k,
                                                                                              lower_left_element]
                            cache.mortars.u_lower_right[2, v, i, k, mortar] = flux_parabolic_y[v,
                                                                                               i,
                                                                                               1,
                                                                                               k,
                                                                                               lower_right_element]
                        end
                    end
                else # orientations[mortar] == 3
                    # L2 mortars in z-direction
                    for j in eachnode(dg), i in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            cache.mortars.u_upper_left[2, v, i, j, mortar] = flux_parabolic_z[v,
                                                                                              i,
                                                                                              j,
                                                                                              1,
                                                                                              upper_left_element]
                            cache.mortars.u_upper_right[2, v, i, j, mortar] = flux_parabolic_z[v,
                                                                                               i,
                                                                                               j,
                                                                                               1,
                                                                                               upper_right_element]
                            cache.mortars.u_lower_left[2, v, i, j, mortar] = flux_parabolic_z[v,
                                                                                              i,
                                                                                              j,
                                                                                              1,
                                                                                              lower_left_element]
                            cache.mortars.u_lower_right[2, v, i, j, mortar] = flux_parabolic_z[v,
                                                                                               i,
                                                                                               j,
                                                                                               1,
                                                                                               lower_right_element]
                        end
                    end
                end
            else # large_sides[mortar] == 2 -> small elements on left side
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    for k in eachnode(dg), j in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            cache.mortars.u_upper_left[1, v, j, k, mortar] = flux_parabolic_x[v,
                                                                                              nnodes(dg),
                                                                                              j,
                                                                                              k,
                                                                                              upper_left_element]
                            cache.mortars.u_upper_right[1, v, j, k, mortar] = flux_parabolic_x[v,
                                                                                               nnodes(dg),
                                                                                               j,
                                                                                               k,
                                                                                               upper_right_element]
                            cache.mortars.u_lower_left[1, v, j, k, mortar] = flux_parabolic_x[v,
                                                                                              nnodes(dg),
                                                                                              j,
                                                                                              k,
                                                                                              lower_left_element]
                            cache.mortars.u_lower_right[1, v, j, k, mortar] = flux_parabolic_x[v,
                                                                                               nnodes(dg),
                                                                                               j,
                                                                                               k,
                                                                                               lower_right_element]
                        end
                    end
                elseif cache.mortars.orientations[mortar] == 2
                    # L2 mortars in y-direction
                    for k in eachnode(dg), i in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            cache.mortars.u_upper_left[1, v, i, k, mortar] = flux_parabolic_y[v,
                                                                                              i,
                                                                                              nnodes(dg),
                                                                                              k,
                                                                                              upper_left_element]
                            cache.mortars.u_upper_right[1, v, i, k, mortar] = flux_parabolic_y[v,
                                                                                               i,
                                                                                               nnodes(dg),
                                                                                               k,
                                                                                               upper_right_element]
                            cache.mortars.u_lower_left[1, v, i, k, mortar] = flux_parabolic_y[v,
                                                                                              i,
                                                                                              nnodes(dg),
                                                                                              k,
                                                                                              lower_left_element]
                            cache.mortars.u_lower_right[1, v, i, k, mortar] = flux_parabolic_y[v,
                                                                                               i,
                                                                                               nnodes(dg),
                                                                                               k,
                                                                                               lower_right_element]
                        end
                    end
                else # if cache.mortars.orientations[mortar] == 3
                    # L2 mortars in z-direction
                    for j in eachnode(dg), i in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            cache.mortars.u_upper_left[1, v, i, j, mortar] = flux_parabolic_z[v,
                                                                                              i,
                                                                                              j,
                                                                                              nnodes(dg),
                                                                                              upper_left_element]
                            cache.mortars.u_upper_right[1, v, i, j, mortar] = flux_parabolic_z[v,
                                                                                               i,
                                                                                               j,
                                                                                               nnodes(dg),
                                                                                               upper_right_element]
                            cache.mortars.u_lower_left[1, v, i, j, mortar] = flux_parabolic_z[v,
                                                                                              i,
                                                                                              j,
                                                                                              nnodes(dg),
                                                                                              lower_left_element]
                            cache.mortars.u_lower_right[1, v, i, j, mortar] = flux_parabolic_z[v,
                                                                                               i,
                                                                                               j,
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
                    u_large = view(flux_parabolic_x, :, nnodes(dg), :, :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                elseif cache.mortars.orientations[mortar] == 2
                    # L2 mortars in y-direction
                    u_large = view(flux_parabolic_y, :, :, nnodes(dg), :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                else # cache.mortars.orientations[mortar] == 3
                    # L2 mortars in z-direction
                    u_large = view(flux_parabolic_z, :, :, :, nnodes(dg), large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                end
            else # large_sides[mortar] == 2 -> large element on right side
                leftright = 2
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    u_large = view(flux_parabolic_x, :, 1, :, :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                elseif cache.mortars.orientations[mortar] == 2
                    # L2 mortars in y-direction
                    u_large = view(flux_parabolic_y, :, :, 1, :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                else # cache.mortars.orientations[mortar] == 3
                    # L2 mortars in z-direction
                    u_large = view(flux_parabolic_z, :, :, :, 1, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large, fstar_tmp1)
                end
            end
        end
    end

    return nothing
end

# NOTE: Use analogy to "calc_mortar_flux!" for hyperbolic eqs with no nonconservative terms.
# Reasoning: "calc_interface_flux!" for parabolic part is implemented as the version for
# hyperbolic terms with conserved terms only, i.e., no nonconservative terms.
function calc_mortar_flux!(surface_flux_values, mesh::TreeMesh{3},
                           equations_parabolic::AbstractEquationsParabolic,
                           mortar_l2::LobattoLegendreMortarL2, surface_integral,
                           dg::DG, parabolic_scheme, gradient_or_divergence, cache)
    @unpack surface_flux = surface_integral
    @unpack u_lower_left, u_lower_right, u_upper_left, u_upper_right, orientations = cache.mortars
    @unpack (fstar_primary_upper_left_threaded, fstar_primary_upper_right_threaded,
    fstar_primary_lower_left_threaded, fstar_primary_lower_right_threaded,
    fstar_tmp1_threaded) = cache

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.mortars, equations_parabolic, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh,
                                       equations_parabolic, dg, cache)
    end

    @threaded for mortar in eachmortar(dg, cache)
        @inbounds begin
            # Choose thread-specific pre-allocated container
            fstar_upper_left = fstar_primary_upper_left_threaded[Threads.threadid()]
            fstar_upper_right = fstar_primary_upper_right_threaded[Threads.threadid()]
            fstar_lower_left = fstar_primary_lower_left_threaded[Threads.threadid()]
            fstar_lower_right = fstar_primary_lower_right_threaded[Threads.threadid()]
            fstar_tmp1 = fstar_tmp1_threaded[Threads.threadid()]

            # Calculate fluxes
            orientation = orientations[mortar]
            calc_fstar!(fstar_upper_left, mesh, equations_parabolic,
                        surface_flux, dg,
                        parabolic_scheme, gradient_or_divergence,
                        u_upper_left, mortar, orientation)
            calc_fstar!(fstar_upper_right, mesh, equations_parabolic,
                        surface_flux, dg,
                        parabolic_scheme, gradient_or_divergence,
                        u_upper_right, mortar, orientation)
            calc_fstar!(fstar_lower_left, mesh, equations_parabolic,
                        surface_flux, dg,
                        parabolic_scheme, gradient_or_divergence,
                        u_lower_left, mortar, orientation)
            calc_fstar!(fstar_lower_right, mesh, equations_parabolic,
                        surface_flux, dg,
                        parabolic_scheme, gradient_or_divergence,
                        u_lower_right, mortar, orientation)

            mortar_fluxes_to_elements!(surface_flux_values,
                                       mesh, equations_parabolic, mortar_l2, dg, cache,
                                       mortar, fstar_upper_left, fstar_upper_right,
                                       fstar_lower_left, fstar_lower_right,
                                       fstar_tmp1)
        end
    end

    return nothing
end

Base.@propagate_inbounds function calc_fstar!(destination::AbstractArray{<:Any, 3},
                                              mesh,
                                              equations_parabolic::AbstractEquationsParabolic,
                                              surface_flux, dg::DGSEM,
                                              parabolic_scheme, gradient_or_divergence,
                                              u_interfaces, interface, orientation)
    for j in eachnode(dg), i in eachnode(dg)
        # Call pointwise two-point numerical flux function
        u_ll, u_rr = get_surface_node_vars(u_interfaces, equations_parabolic, dg,
                                           i, j, interface)

        flux = flux_parabolic(u_ll, u_rr, gradient_or_divergence,
                              equations_parabolic, parabolic_scheme)

        # Copy flux to left and right element storage
        set_node_vars!(destination, flux, equations_parabolic, dg, i, j)
    end

    return nothing
end

Base.@propagate_inbounds function mortar_fluxes_to_elements!(surface_flux_values,
                                                             mesh::TreeMesh{3},
                                                             equations_parabolic::AbstractEquationsParabolic,
                                                             mortar_l2::LobattoLegendreMortarL2,
                                                             dg::DGSEM, cache,
                                                             mortar,
                                                             fstar_upper_left,
                                                             fstar_upper_right,
                                                             fstar_lower_left,
                                                             fstar_lower_right,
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
    surface_flux_values[:, :, :, direction, upper_left_element] .= fstar_upper_left
    surface_flux_values[:, :, :, direction, upper_right_element] .= fstar_upper_right
    surface_flux_values[:, :, :, direction, lower_left_element] .= fstar_lower_left
    surface_flux_values[:, :, :, direction, lower_right_element] .= fstar_lower_right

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
                            fstar_upper_left, fstar_tmp1)
    add_multiply_dimensionwise!(view(surface_flux_values, :, :, :, direction,
                                     large_element),
                                mortar_l2.reverse_upper, mortar_l2.reverse_upper,
                                fstar_upper_right, fstar_tmp1)
    add_multiply_dimensionwise!(view(surface_flux_values, :, :, :, direction,
                                     large_element),
                                mortar_l2.reverse_lower, mortar_l2.reverse_lower,
                                fstar_lower_left, fstar_tmp1)
    add_multiply_dimensionwise!(view(surface_flux_values, :, :, :, direction,
                                     large_element),
                                mortar_l2.reverse_upper, mortar_l2.reverse_lower,
                                fstar_lower_right, fstar_tmp1)

    return nothing
end

function calc_volume_integral_gradient!(gradients, u_transformed,
                                        mesh::TreeMesh{3}, # for dispatch only
                                        equations_parabolic::AbstractEquationsParabolic,
                                        dg::DGSEM, cache)
    @unpack derivative_hat = dg.basis
    gradients_x, gradients_y, gradients_z = gradients

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u_transformed, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_x, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_y, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_z, mesh, equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            set_zero_element!(gradients_x, element)
            set_zero_element!(gradients_y, element)
            set_zero_element!(gradients_z, element)

            # Calculate volume terms in one element,
            # corresponds to `kernel` functions for the hyperbolic part of the flux
            for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
                u_node = get_node_vars(u_transformed, equations_parabolic, dg,
                                       i, j, k, element)

                for ii in eachnode(dg)
                    multiply_add_to_node_vars!(gradients_x, derivative_hat[ii, i],
                                               u_node, equations_parabolic, dg,
                                               ii, j, k, element)
                end

                for jj in eachnode(dg)
                    multiply_add_to_node_vars!(gradients_y, derivative_hat[jj, j],
                                               u_node, equations_parabolic, dg,
                                               i, jj, k, element)
                end

                for kk in eachnode(dg)
                    multiply_add_to_node_vars!(gradients_z, derivative_hat[kk, k],
                                               u_node, equations_parabolic, dg,
                                               i, j, kk, element)
                end
            end
        end
    end

    return nothing
end

function calc_interface_flux_gradient!(surface_flux_values,
                                       mesh::TreeMesh{3},
                                       equations_parabolic,
                                       dg::DG, parabolic_scheme, cache)
    @unpack neighbor_ids, orientations = cache.interfaces

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.interfaces, equations_parabolic, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh,
                                       equations_parabolic, dg, cache)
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
                u_ll, u_rr = get_surface_node_vars(cache.interfaces.u,
                                                   equations_parabolic, dg,
                                                   i, j, interface)

                flux = flux_parabolic(u_ll, u_rr, Gradient(),
                                      equations_parabolic, parabolic_scheme)

                # Copy flux to left and right element storage
                for v in eachvariable(equations_parabolic)
                    surface_flux_values[v, i, j, left_direction, left_id] = flux[v]
                    surface_flux_values[v, i, j, right_direction, right_id] = flux[v]
                end
            end
        end
    end

    return nothing
end

function calc_surface_integral_gradient!(gradients,
                                         mesh::TreeMesh{3}, # for dispatch only
                                         equations_parabolic::AbstractEquationsParabolic,
                                         dg::DGSEM, cache)
    @unpack inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements

    gradients_x, gradients_y, gradients_z = gradients

    # Note that the numerical traces do not include the sign of the outward normal vector,
    # which is applied below.
    # We also use explicit assignments instead of `+=` to let `@muladd` turn these
    # into FMAs (see comment at the top of the file).
    factor = inverse_weights[1] # For LGL basis: Identical to weighted boundary interpolation at x = ±1

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(gradients_x, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_y, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_z, mesh, equations_parabolic, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh,
                                       equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for m in eachnode(dg), l in eachnode(dg)
                for v in eachvariable(equations_parabolic)
                    # surface at -x
                    gradients_x[v, 1, l, m, element] = (gradients_x[v,
                                                                    1,
                                                                    l, m,
                                                                    element] -
                                                        surface_flux_values[v, l, m,
                                                                            1,
                                                                            element] *
                                                        factor)

                    # surface at +x
                    gradients_x[v, nnodes(dg), l, m, element] = (gradients_x[v,
                                                                             nnodes(dg),
                                                                             l, m,
                                                                             element] +
                                                                 surface_flux_values[v,
                                                                                     l,
                                                                                     m,
                                                                                     2,
                                                                                     element] *
                                                                 factor)

                    # surface at -y
                    gradients_y[v, l, 1, m, element] = (gradients_y[v, l,
                                                                    1,
                                                                    m,
                                                                    element] -
                                                        surface_flux_values[v, l, m,
                                                                            3,
                                                                            element] *
                                                        factor)

                    # surface at +y
                    gradients_y[v, l, nnodes(dg), m, element] = (gradients_y[v, l,
                                                                             nnodes(dg),
                                                                             m,
                                                                             element] +
                                                                 surface_flux_values[v,
                                                                                     l,
                                                                                     m,
                                                                                     4,
                                                                                     element] *
                                                                 factor)

                    # surface at -z
                    gradients_z[v, l, m, 1, element] = (gradients_z[v, l, m,
                                                                    1,
                                                                    element] -
                                                        surface_flux_values[v, l, m,
                                                                            5,
                                                                            element] *
                                                        factor)

                    # surface at +z
                    gradients_z[v, l, m, nnodes(dg), element] = (gradients_z[v, l, m,
                                                                             nnodes(dg),
                                                                             element] +
                                                                 surface_flux_values[v,
                                                                                     l,
                                                                                     m,
                                                                                     6,
                                                                                     element] *
                                                                 factor)
                end
            end
        end
    end

    return nothing
end

function apply_jacobian_parabolic!(gradients::NTuple{3},
                                   mesh::AbstractTensorProductMesh{3},
                                   equations_parabolic::AbstractEquationsParabolic,
                                   dg::DG, cache)
    gradients_x, gradients_y, gradients_z = gradients

    apply_jacobian_parabolic!(gradients_x, mesh, equations_parabolic, dg,
                              cache)
    apply_jacobian_parabolic!(gradients_y, mesh, equations_parabolic, dg,
                              cache)
    apply_jacobian_parabolic!(gradients_z, mesh, equations_parabolic, dg,
                              cache)

    return nothing
end

# Needed to *not* flip the sign of the inverse Jacobian.
# This is because the parabolic fluxes are assumed to be of the form
#   `du/dt + df/dx = dg/dx + source(x,t)`,
# where f(u) is the inviscid flux and g(u) is the parabolic flux.
function apply_jacobian_parabolic!(du::AbstractArray, mesh::TreeMesh{3},
                                   equations_parabolic::AbstractEquationsParabolic,
                                   dg::DG, cache)
    @unpack inverse_jacobian = cache.elements

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(du, mesh, equations_parabolic, dg, cache)
        check_axes(cache.elements, equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            factor = inverse_jacobian[element]

            for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
                for v in eachvariable(equations_parabolic)
                    du[v, i, j, k, element] *= factor
                end
            end
        end
    end

    return nothing
end

# Need dimension specific version to avoid error at dispatching
function calc_sources_parabolic!(du, u, gradients, t, source_terms_parabolic::Nothing,
                                 equations_parabolic::AbstractEquations{3}, dg::DG,
                                 cache)
    return nothing
end

# The type parameter `Source` forces Julia to specialize on `source_terms_parabolic`.
# Otherwise, Julia v1.10 and v1.11 cannot infer the call of `source_terms_parabolic` with
# the splatted auxiliary variables below, which allocates (see JuliaLang/julia#58070).
function calc_sources_parabolic!(du, u, gradients, t, source_terms_parabolic::Source,
                                 equations_parabolic::AbstractEquations{3}, dg::DG,
                                 cache) where {Source}
    @unpack node_coordinates = cache.elements
    gradients_x, gradients_y, gradients_z = gradients

    # `nothing` if the equations do not have auxiliary variables
    aux = get_aux_vars(cache)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, Val(3), equations_parabolic, dg, cache)
        check_axes(du, Val(3), equations_parabolic, dg, cache)
        check_axes(gradients_x, Val(3), equations_parabolic, dg, cache)
        check_axes(gradients_y, Val(3), equations_parabolic, dg, cache)
        check_axes(gradients_z, Val(3), equations_parabolic, dg, cache)
        check_axes(cache.elements, equations_parabolic, dg, cache)
        check_axes_aux(aux, equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for k in eachnode(dg), j in eachnode(dg), i in eachnode(dg)
                u_local = get_node_vars(u, equations_parabolic, dg, i, j, k, element)
                aux_local = get_aux_node_vars(aux, equations_parabolic, dg,
                                              i, j, k, element)
                gradients_x_local = get_node_vars(gradients_x, equations_parabolic, dg,
                                                  i, j, k, element)
                gradients_y_local = get_node_vars(gradients_y, equations_parabolic, dg,
                                                  i, j, k, element)
                gradients_z_local = get_node_vars(gradients_z, equations_parabolic, dg,
                                                  i, j, k, element)
                gradients_local = (gradients_x_local, gradients_y_local,
                                   gradients_z_local)
                x_local = get_node_coords(node_coordinates, equations_parabolic, dg,
                                          i, j, k, element)
                du_local = source_terms_parabolic(u_local, aux_local...,
                                                  gradients_local,
                                                  x_local, t, equations_parabolic)
                add_to_node_vars!(du, du_local, equations_parabolic, dg,
                                  i, j, k, element)
            end
        end
    end

    return nothing
end
end # @muladd
