# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# This method is called when a `SemidiscretizationHyperbolicParabolic` is constructed.
# It constructs the basic `cache` used throughout the simulation to compute
# the RHS etc.
function create_cache_parabolic(mesh::Union{TreeMesh{2}, P4estMesh{2}},
                                equations_hyperbolic::AbstractEquations,
                                dg::DG, n_elements, uEltype)
    parabolic_container = init_parabolic_container_2d(nvariables(equations_hyperbolic),
                                                      nnodes(dg), n_elements,
                                                      uEltype)

    cache_parabolic = (; parabolic_container)

    return cache_parabolic
end

# This file collects all methods that have been updated to work with parabolic systems of equations
#
# assumptions: parabolic terms are of the form div(f(u, grad(u))) and
# will be discretized first order form as follows:
#               1. compute grad(u)
#               2. compute f(u, grad(u))
#               3. compute div(f(u, grad(u))) (i.e., the "regular" RHS call)
# boundary conditions will be applied to both grad(u) and div(f(u, grad(u))).
function rhs_parabolic!(backend::Nothing, du, u, t,
                        mesh::Union{TreeMesh{2}, TreeMesh{3}},
                        equations_model::AbstractEquationsParabolic,
                        boundary_conditions_parabolic, source_terms_parabolic,
                        dg::DG, parabolic_scheme, cache, cache_parabolic)
    # Diffusion models only enter the computation of their model variables and of the
    # parabolic fluxes. Everything else (e.g., the variable transformation and the
    # boundary conditions) uses the equations they wrap. For all other parabolic
    # equations, `equations_parabolic` and `equations_model` are the same.
    equations_parabolic = base_equations(equations_model)

    @unpack parabolic_container = cache_parabolic
    @unpack u_transformed, gradients, flux_parabolic = parabolic_container

    # Convert conservative variables to a form more suitable for parabolic flux calculations
    @trixi_timeit timer() "transform variables" begin
        transform_variables!(u_transformed, u, mesh, equations_parabolic,
                             dg, cache)
    end

    # Compute the gradients of the transformed variables
    @trixi_timeit timer() "calculate gradient" begin
        calc_gradient!(backend, gradients, u_transformed, t, mesh,
                       equations_parabolic, boundary_conditions_parabolic,
                       dg, parabolic_scheme, cache)
    end

    # Compute the variables of diffusion models (e.g., artificial viscosities), if any
    calc_model_vars!(cache, u, u_transformed, gradients, t, mesh, equations_model, dg)

    # Compute and store the parabolic fluxes
    @trixi_timeit timer() "calculate parabolic fluxes" begin
        calc_parabolic_fluxes!(flux_parabolic, gradients, u_transformed, mesh,
                               equations_model, dg, cache)
    end

    # The remainder of this function is essentially a regular RHS evaluation for parabolic
    # equations (i.e., it computes the divergence of the parabolic fluxes)
    #
    # Note: In `calc_parabolic_fluxes!`, the parabolic flux values at the volume nodes of each element have
    # been computed and stored in `flux_parabolic`. In the following, we *reuse* (abuse) the
    # `interfaces` and `boundaries` containers in `cache` to interpolate and store the
    # *fluxes* at the element surfaces, as opposed to interpolating and storing the *solution* (as it
    # is done in the hyperbolic operator). That is, `interfaces.u`/`boundaries.u` store *parabolic flux values*
    # and *not the solution*.  The advantage is that a) we do not need to allocate more storage, b) we
    # do not need to recreate the existing data structure only with a different name, and c) we do not
    # need to interpolate solutions *and* gradients to the surfaces.

    # Calculate volume integral.
    # This calls the specialized version for the parabolic fluxes from
    # `dg_2d_parabolic.jl` or `dg_3d_parabolic.jl`.
    @trixi_timeit timer() "volume integral" begin
        calc_volume_integral!(du, flux_parabolic, mesh, equations_parabolic, dg, cache)
    end

    # Prolong solution to interfaces.
    # This calls the specialized version for the parabolic fluxes from
    # `dg_2d_parabolic.jl` or `dg_3d_parabolic.jl`.
    @trixi_timeit timer() "prolong2interfaces" begin
        prolong2interfaces!(cache, flux_parabolic, mesh, equations_parabolic, dg)
    end

    # Calculate interface fluxes
    # This calls the specialized version for the parabolic fluxes from
    # `dg_2d_parabolic.jl` or `dg_3d_parabolic.jl`.
    @trixi_timeit timer() "interface flux" begin
        calc_interface_flux!(cache.elements.surface_flux_values,
                             mesh, equations_parabolic, dg,
                             parabolic_scheme, cache)
    end

    # Prolong parabolic fluxes to boundaries.
    # This calls the specialized version for the parabolic fluxes from
    # `dg_2d_parabolic.jl` or `dg_3d_parabolic.jl`.
    @trixi_timeit timer() "prolong2boundaries" begin
        prolong2boundaries!(cache, flux_parabolic, mesh, equations_parabolic, dg)
    end

    # Calculate boundary fluxes.
    # This calls the specialized version for parabolic equations.
    @trixi_timeit timer() "boundary flux" begin
        calc_boundary_flux_divergence!(cache, u_transformed, t,
                                       boundary_conditions_parabolic, mesh,
                                       equations_parabolic,
                                       dg.surface_integral, dg)
    end

    # Prolong parabolic fluxes to mortars.
    # This calls the specialized version for the parabolic fluxes from
    # `dg_2d_parabolic.jl` or `dg_3d_parabolic.jl`.
    @trixi_timeit timer() "prolong2mortars" begin
        prolong2mortars!(cache, flux_parabolic, mesh, equations_parabolic,
                         dg.mortar, dg)
    end

    # Calculate mortar fluxes.
    # This calls the specialized version from
    # `dg_2d_parabolic.jl` or `dg_3d_parabolic.jl`.
    @trixi_timeit timer() "mortar flux" begin
        calc_mortar_flux!(cache.elements.surface_flux_values,
                          mesh, equations_parabolic, dg.mortar, dg.surface_integral,
                          dg, parabolic_scheme, Divergence(), cache)
    end

    # Calculate surface integrals.
    # This reuses `calc_surface_integral!` for the purely hyperbolic case.
    @trixi_timeit timer() "surface integral" begin
        calc_surface_integral!(nothing, du, u, mesh, equations_parabolic,
                               dg.surface_integral, dg, cache)
    end

    # Apply Jacobian from mapping to reference element
    @trixi_timeit timer() "Jacobian" begin
        apply_jacobian_parabolic!(du, mesh, equations_parabolic, dg, cache)
    end

    @trixi_timeit timer() "source terms parabolic" begin
        calc_sources_parabolic!(du, u, gradients, t, source_terms_parabolic,
                                equations_parabolic, dg, cache)
    end

    return nothing
end

# Transform solution variables prior to taking the gradient
# (e.g., conservative to primitive variables). Defaults to doing nothing.
# TODO: can we avoid copying data?
function transform_variables!(u_transformed, u, mesh::Union{TreeMesh{2}, P4estMesh{2}},
                              equations_parabolic::AbstractEquationsParabolic,
                              dg::DG, cache)
    transformation = gradient_variable_transformation(equations_parabolic)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, mesh, equations_parabolic, dg, cache)
        check_axes(u_transformed, mesh, equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            # Calculate volume terms in one element
            for j in eachnode(dg), i in eachnode(dg)
                u_node = get_node_vars(u, equations_parabolic, dg, i, j, element)
                u_transformed_node = transformation(u_node, equations_parabolic)
                set_node_vars!(u_transformed, u_transformed_node,
                               equations_parabolic, dg,
                               i, j, element)
            end
        end
    end

    return nothing
end

# This is the version used when calculating the divergence of the parabolic fluxes.
# Identical to weak-form volume integral/kernel for the purely hyperbolic case,
# except that the fluxes are here already precomputed in `calc_parabolic_fluxes!`
function calc_volume_integral!(du, flux_parabolic, mesh::TreeMesh{2},
                               equations_parabolic::AbstractEquationsParabolic,
                               dg::DGSEM, cache)
    @unpack derivative_hat = dg.basis
    flux_parabolic_x, flux_parabolic_y = flux_parabolic

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(du, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            set_zero_element!(du, element)

            # Calculate volume terms in one element
            for j in eachnode(dg), i in eachnode(dg)
                flux_1_node = get_node_vars(flux_parabolic_x, equations_parabolic, dg,
                                            i, j, element)
                flux_2_node = get_node_vars(flux_parabolic_y, equations_parabolic, dg,
                                            i, j, element)

                for ii in eachnode(dg)
                    multiply_add_to_node_vars!(du, derivative_hat[ii, i], flux_1_node,
                                               equations_parabolic, dg,
                                               ii, j, element)
                end

                for jj in eachnode(dg)
                    multiply_add_to_node_vars!(du, derivative_hat[jj, j], flux_2_node,
                                               equations_parabolic, dg,
                                               i, jj, element)
                end
            end
        end
    end

    return nothing
end

# This is the version used when calculating the divergence of the parabolic fluxes.
# Specialization `flux_parabolic::Tuple` needed to
# avoid ambiguity with the hyperbolic version of `prolong2interfaces!` in dg_2d.jl
# which is for the variables itself, i.e., `u::Array{uEltype, 4}`.
function prolong2interfaces!(cache, flux_parabolic::Tuple,
                             mesh::TreeMesh{2},
                             equations_parabolic::AbstractEquationsParabolic,
                             dg::DG)
    @unpack interfaces = cache
    @unpack orientations, neighbor_ids = interfaces

    # Note: `interfaces_u` stores the interpolated *fluxes* and *not the solution*!
    interfaces_u = interfaces.u

    flux_parabolic_x, flux_parabolic_y = flux_parabolic

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
        check_axes(interfaces, equations_parabolic, dg, cache)
    end

    @threaded for interface in eachinterface(dg, cache)
        @inbounds begin
            left_element = neighbor_ids[1, interface]
            right_element = neighbor_ids[2, interface]

            if orientations[interface] == 1
                # interface in x-direction
                for j in eachnode(dg), v in eachvariable(equations_parabolic)
                    interfaces_u[1, v, j, interface] = flux_parabolic_x[v, nnodes(dg),
                                                                        j,
                                                                        left_element]
                    interfaces_u[2, v, j, interface] = flux_parabolic_x[v, 1, j,
                                                                        right_element]
                end
            else # if orientations[interface] == 2
                # interface in y-direction
                for i in eachnode(dg), v in eachvariable(equations_parabolic)
                    interfaces_u[1, v, i, interface] = flux_parabolic_y[v, i,
                                                                        nnodes(dg),
                                                                        left_element]
                    interfaces_u[2, v, i, interface] = flux_parabolic_y[v, i, 1,
                                                                        right_element]
                end
            end
        end
    end

    return nothing
end

# This is the version used when calculating the divergence of the parabolic fluxes.
# Specialization `flux_parabolic::Tuple` needed to
# avoid ambiguity with the hyperbolic version of `prolong2interfaces!` in dg_2d.jl
# which is for the variables itself, i.e., `u::Array{uEltype, 4}`.
function prolong2interfaces!(cache, flux_parabolic::Tuple,
                             mesh::TreeMesh{2},
                             equations_parabolic::AbstractEquationsParabolic,
                             dg::DGSEM{<:GaussLegendreBasis})
    @unpack interfaces = cache
    @unpack orientations, neighbor_ids = interfaces
    @unpack boundary_interpolation = dg.basis

    # Note: `interfaces_u` stores the interpolated *fluxes* and *not the solution*!
    interfaces_u = interfaces.u

    flux_parabolic_x, flux_parabolic_y = flux_parabolic

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
        check_axes(interfaces, equations_parabolic, dg, cache)
        check_axes(boundary_interpolation, (eachnode(dg), Base.OneTo(2)))
    end

    @threaded for interface in eachinterface(dg, cache)
        @inbounds begin
            left_element = neighbor_ids[1, interface]
            right_element = neighbor_ids[2, interface]

            if orientations[interface] == 1
                # interface in x-direction
                for j in eachnode(dg)
                    for v in eachvariable(equations_parabolic)
                        # Interpolate to the interfaces using a local variable for
                        # the accumulation of values (to reduce global memory operations).
                        interface_u_1 = zero(eltype(interfaces_u))
                        interface_u_2 = zero(eltype(interfaces_u))
                        for ii in eachnode(dg)
                            # Not += to allow `@muladd` to turn these into FMAs
                            # (see comment at the top of the file)
                            # Need `boundary_interpolation` at right (+1) node for left element
                            interface_u_1 = (interface_u_1 +
                                             flux_parabolic_x[v, ii, j, left_element] *
                                             boundary_interpolation[ii, 2])
                            # Need `boundary_interpolation` at left (-1) node for right element
                            interface_u_2 = (interface_u_2 +
                                             flux_parabolic_x[v, ii, j, right_element] *
                                             boundary_interpolation[ii, 1])
                        end
                        interfaces_u[1, v, j, interface] = interface_u_1
                        interfaces_u[2, v, j, interface] = interface_u_2
                    end
                end
            else # if orientations[interface] == 2
                # interface in y-direction
                for i in eachnode(dg)
                    for v in eachvariable(equations_parabolic)
                        interface_u_1 = zero(eltype(interfaces_u))
                        interface_u_2 = zero(eltype(interfaces_u))
                        for jj in eachnode(dg)
                            # Need `boundary_interpolation` at right (+1) node for left element
                            interface_u_1 = (interface_u_1 +
                                             flux_parabolic_y[v, i, jj, left_element] *
                                             boundary_interpolation[jj, 2])
                            # Need `boundary_interpolation` at left (-1) node for right element
                            interface_u_2 = (interface_u_2 +
                                             flux_parabolic_y[v, i, jj, right_element] *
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

# This is the version used when calculating the divergence of the parabolic fluxes
function calc_interface_flux!(surface_flux_values, mesh::TreeMesh{2},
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
            left_direction = 2 * orientations[interface]
            right_direction = 2 * orientations[interface] - 1

            for i in eachnode(dg)
                # Get precomputed fluxes at interfaces
                flux_ll, flux_rr = get_surface_node_vars(cache.interfaces.u,
                                                         equations_parabolic,
                                                         dg, i, interface)

                flux = flux_parabolic(flux_ll, flux_rr, Divergence(),
                                      equations_parabolic, parabolic_scheme)

                # Copy flux to left and right element storage
                for v in eachvariable(equations_parabolic)
                    surface_flux_values[v, i, left_direction, left_id] = flux[v]
                    surface_flux_values[v, i, right_direction, right_id] = flux[v]
                end
            end
        end
    end

    return nothing
end

# This is the version used when calculating the divergence of the parabolic fluxes.
# Specialization `flux_parabolic::Tuple` needed to
# avoid ambiguity with the hyperbolic version of `prolong2boundaries!` in dg_2d.jl
# which is for the variables itself, i.e., `u::Array{uEltype, 4}`.
function prolong2boundaries!(cache, flux_parabolic::Tuple,
                             mesh::TreeMesh{2},
                             equations_parabolic::AbstractEquationsParabolic,
                             dg::DG)
    @unpack boundaries = cache
    @unpack orientations, neighbor_sides, neighbor_ids = boundaries

    # Note: `boundaries_u` stores the "interpolated" *fluxes* and *not the solution*!
    boundaries_u = boundaries.u
    flux_parabolic_x, flux_parabolic_y = flux_parabolic

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
        check_axes(boundaries, equations_parabolic, dg, cache)
    end

    @threaded for boundary in eachboundary(dg, cache)
        @inbounds begin
            element = neighbor_ids[boundary]

            if orientations[boundary] == 1
                # boundary in x-direction
                if neighbor_sides[boundary] == 1
                    # element in -x direction of boundary
                    for l in eachnode(dg), v in eachvariable(equations_parabolic)
                        boundaries_u[1, v, l, boundary] = flux_parabolic_x[v,
                                                                           nnodes(dg),
                                                                           l, element]
                    end
                else # Element in +x direction of boundary
                    for l in eachnode(dg), v in eachvariable(equations_parabolic)
                        boundaries_u[2, v, l, boundary] = flux_parabolic_x[v, 1,
                                                                           l, element]
                    end
                end
            else # if orientations[boundary] == 2
                # boundary in y-direction
                if neighbor_sides[boundary] == 1
                    # element in -y direction of boundary
                    for l in eachnode(dg), v in eachvariable(equations_parabolic)
                        boundaries_u[1, v, l, boundary] = flux_parabolic_y[v, l,
                                                                           nnodes(dg),
                                                                           element]
                    end
                else
                    # element in +y direction of boundary
                    for l in eachnode(dg), v in eachvariable(equations_parabolic)
                        boundaries_u[2, v, l, boundary] = flux_parabolic_y[v, l,
                                                                           1,
                                                                           element]
                    end
                end
            end
        end
    end

    return nothing
end

# This is the version used when calculating the divergence of the parabolic fluxes.
# Specialization `flux_parabolic::Tuple` needed to
# avoid ambiguity with the hyperbolic version of `prolong2boundaries!` in dg_2d.jl
# which is for the variables itself, i.e., `u::Array{uEltype, 4}`.
function prolong2boundaries!(cache, flux_parabolic::Tuple,
                             mesh::TreeMesh{2},
                             equations_parabolic::AbstractEquationsParabolic,
                             dg::DGSEM{<:GaussLegendreBasis})
    @unpack boundaries = cache
    @unpack orientations, neighbor_sides, neighbor_ids = boundaries
    @unpack boundary_interpolation = dg.basis

    # Note: `boundaries_u` stores the interpolated *fluxes* and *not the solution*!
    boundaries_u = boundaries.u
    flux_parabolic_x, flux_parabolic_y = flux_parabolic

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
        check_axes(boundaries, equations_parabolic, dg, cache)
        check_axes(boundary_interpolation, (eachnode(dg), Base.OneTo(2)))
    end

    @threaded for boundary in eachboundary(dg, cache)
        @inbounds begin
            element = neighbor_ids[boundary]

            if orientations[boundary] == 1
                # boundary in x-direction
                if neighbor_sides[boundary] == 1
                    # element in -x direction of boundary => interpolate to right boundary node (+1)
                    for l in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            # Interpolate to the boundaries using a local variable for
                            # the accumulation of values (to reduce global memory operations).
                            boundary_u = zero(eltype(boundaries_u))
                            for ii in eachnode(dg)
                                # Not += to allow `@muladd` to turn these into FMAs
                                # (see comment at the top of the file)
                                boundary_u = (boundary_u +
                                              flux_parabolic_x[v, ii, l, element] *
                                              boundary_interpolation[ii, 2])
                            end
                            boundaries_u[1, v, l, boundary] = boundary_u
                        end
                    end
                else # element in +x direction of boundary => interpolate to left boundary node (-1)
                    for l in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            boundary_u = zero(eltype(boundaries_u))
                            for ii in eachnode(dg)
                                boundary_u = (boundary_u +
                                              flux_parabolic_x[v, ii, l, element] *
                                              boundary_interpolation[ii, 1])
                            end
                            boundaries_u[2, v, l, boundary] = boundary_u
                        end
                    end
                end
            else # if orientations[boundary] == 2
                # boundary in y-direction
                if neighbor_sides[boundary] == 1
                    # element in -y direction of boundary => interpolate to right boundary node (+1)
                    for l in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            boundary_u = zero(eltype(boundaries_u))
                            for jj in eachnode(dg)
                                boundary_u = (boundary_u +
                                              flux_parabolic_y[v, l, jj, element] *
                                              boundary_interpolation[jj, 2])
                            end
                            boundaries_u[1, v, l, boundary] = boundary_u
                        end
                    end
                else # element in +y direction of boundary => interpolate to left boundary node (-1)
                    for l in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            boundary_u = zero(eltype(boundaries_u))
                            for jj in eachnode(dg)
                                boundary_u = (boundary_u +
                                              flux_parabolic_y[v, l, jj, element] *
                                              boundary_interpolation[jj, 1])
                            end
                            boundaries_u[2, v, l, boundary] = boundary_u
                        end
                    end
                end
            end
        end
    end

    return nothing
end

function calc_parabolic_fluxes!(flux_parabolic,
                                gradients, u_transformed,
                                mesh::Union{TreeMesh{2}, P4estMesh{2}},
                                equations_parabolic::AbstractEquationsParabolic,
                                dg::DG, cache)
    gradients_x, gradients_y = gradients
    flux_parabolic_x, flux_parabolic_y = flux_parabolic # output arrays
    # Variables of diffusion models, `nothing` for all other parabolic equations
    model_vars = get_model_vars(cache)

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u_transformed, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_x, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_y, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for j in eachnode(dg), i in eachnode(dg)
                # Get solution and gradients
                u_node = get_node_vars(u_transformed, equations_parabolic, dg,
                                       i, j, element)
                gradients_1_node = get_node_vars(gradients_x, equations_parabolic, dg,
                                                 i, j, element)
                gradients_2_node = get_node_vars(gradients_y, equations_parabolic, dg,
                                                 i, j, element)

                model_vars_node = get_model_node_vars(model_vars, equations_parabolic,
                                                      dg, i, j, element)

                # Calculate parabolic flux and store each component for later use
                flux_parabolic_node_x = flux(u_node,
                                             (gradients_1_node, gradients_2_node),
                                             model_vars_node...,
                                             1, equations_parabolic)
                flux_parabolic_node_y = flux(u_node,
                                             (gradients_1_node, gradients_2_node),
                                             model_vars_node...,
                                             2, equations_parabolic)
                set_node_vars!(flux_parabolic_x, flux_parabolic_node_x,
                               equations_parabolic, dg,
                               i, j, element)
                set_node_vars!(flux_parabolic_y, flux_parabolic_node_y,
                               equations_parabolic, dg,
                               i, j, element)
            end
        end
    end

    return nothing
end

# Unit normal vector pointing out of the domain at a boundary in the given `direction`,
# i.e., 1 => -x, 2 => +x, 3 => -y, 4 => +y
@inline function get_outward_normal_vector_2d(direction, ::Type{RealT}) where {RealT}
    if direction > 4 || direction < 1
        error("Direction = $direction; in 2D, direction should be 1, 2, 3, or 4.")
    end
    sign_normal = isodd(direction) ? -one(RealT) : one(RealT)
    if direction == 1 || direction == 2
        return SVector(sign_normal, zero(RealT))
    else
        return SVector(zero(RealT), sign_normal)
    end
end

function calc_boundary_flux_gradient!(cache, u_transformed, t,
                                      boundary_conditions_parabolic::NamedTuple,
                                      mesh::TreeMesh{2}, # for dispatch only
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

    return nothing
end

function calc_boundary_flux_by_direction_gradient!(surface_flux_values::AbstractArray{<:Any,
                                                                                      4},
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
        check_axes_surface_flux_values(surface_flux_values, Val(2),
                                       equations_parabolic, dg, cache)
    end

    normal_direction = get_outward_normal_vector_2d(direction,
                                                    eltype(node_coordinates))

    @threaded for boundary in first_boundary:last_boundary
        @inbounds begin
            # Get neighboring element
            neighbor = neighbor_ids[boundary]

            for i in eachnode(dg)
                # Get boundary flux
                u_ll, u_rr = get_surface_node_vars(u, equations_parabolic, dg,
                                                   i, boundary)
                if neighbor_sides[boundary] == 1 # Element is on the left, boundary on the right
                    u_inner = u_ll
                else # Element is on the right, boundary on the left
                    u_inner = u_rr
                end

                # This assumes the gradient numerical flux at the boundary is the gradient variable,
                # which is consistent with BR1, LDG.
                flux_inner = u_inner

                x = get_node_coords(node_coordinates, equations_parabolic, dg,
                                    i, boundary)
                flux = boundary_condition(flux_inner, u_inner,
                                          normal_direction,
                                          x, t, Gradient(), equations_parabolic)

                # Copy flux to left and right element storage
                for v in eachvariable(equations_parabolic)
                    surface_flux_values[v, i, direction, neighbor] = flux[v]
                end
            end
        end
    end

    return nothing
end

function calc_boundary_flux_divergence!(cache, u_transformed, t,
                                        boundary_conditions_parabolic::NamedTuple,
                                        mesh::TreeMesh{2},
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

    return nothing
end
function calc_boundary_flux_by_direction_divergence!(surface_flux_values::AbstractArray{<:Any,
                                                                                        4},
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
        check_axes_surface_flux_values(surface_flux_values, Val(2),
                                       equations_parabolic, dg, cache)
        check_axes(u_transformed, Val(2), equations_parabolic, dg, cache)
    end

    normal_direction = get_outward_normal_vector_2d(direction,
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

            for i in eachnode(dg)
                # Get parabolic boundary fluxes
                flux_ll, flux_rr = get_surface_node_vars(u, equations_parabolic, dg,
                                                         i, boundary)
                if neighbor_sides[boundary] == 1 # Element is on the left, boundary on the right
                    flux_inner = flux_ll
                else # Element is on the right, boundary on the left
                    flux_inner = flux_rr
                end

                x = get_node_coords(node_coordinates, equations_parabolic, dg,
                                    i, boundary)

                # The transformed solution at the boundary node is passed as `u_inner`,
                # e.g., for boundary conditions prescribing a state-dependent normal flux
                u_inner = get_boundary_node_vars_parabolic(u_transformed,
                                                           equations_parabolic, dg,
                                                           i, orientations[boundary],
                                                           neighbor_sides[boundary],
                                                           neighbor)

                flux = boundary_condition(sign_normal * flux_inner, u_inner,
                                          normal_direction,
                                          x, t, Divergence(), equations_parabolic)

                # Convert back to the flux in positive coordinate direction and copy it to
                # the element storage
                for v in eachvariable(equations_parabolic)
                    surface_flux_values[v, i, direction, neighbor] = sign_normal *
                                                                     flux[v]
                end
            end
        end
    end

    return nothing
end

# Transformed solution `u_transformed` at the boundary node `i` of `element`, which is on
# side `neighbor_side` of a boundary with orientation `orientation`, passed as `u_inner`
# to the parabolic boundary conditions in the `Divergence` stage, see the 1D version
Base.@propagate_inbounds function get_boundary_node_vars_parabolic(u_transformed,
                                                                   equations_parabolic,
                                                                   dg::DG, i,
                                                                   orientation,
                                                                   neighbor_side,
                                                                   element)
    # Element on the left of the boundary => right/upper node, otherwise left/lower node
    i_boundary = neighbor_side == 1 ? nnodes(dg) : 1
    if orientation == 1
        return get_node_vars(u_transformed, equations_parabolic, dg, i_boundary, i,
                             element)
    else # orientation == 2
        return get_node_vars(u_transformed, equations_parabolic, dg, i, i_boundary,
                             element)
    end
end

# Gauss-Legendre bases have no boundary nodes. Thus, the solution is interpolated to the
# boundary as in `prolong2boundaries!`.
Base.@propagate_inbounds function get_boundary_node_vars_parabolic(u_transformed,
                                                                   equations_parabolic,
                                                                   dg::DGSEM{<:GaussLegendreBasis},
                                                                   i,
                                                                   orientation,
                                                                   neighbor_side,
                                                                   element)
    @unpack boundary_interpolation = dg.basis
    # Element on the left of the boundary => right/upper boundary (+1),
    # otherwise left/lower boundary (-1)
    side = neighbor_side == 1 ? 2 : 1
    if orientation == 1
        u_boundary = boundary_interpolation[1, side] *
                     get_node_vars(u_transformed, equations_parabolic, dg, 1, i,
                                   element)
        for ii in 2:nnodes(dg)
            u_boundary = (u_boundary +
                          boundary_interpolation[ii, side] *
                          get_node_vars(u_transformed, equations_parabolic, dg, ii, i,
                                        element))
        end
    else # orientation == 2
        u_boundary = boundary_interpolation[1, side] *
                     get_node_vars(u_transformed, equations_parabolic, dg, i, 1,
                                   element)
        for jj in 2:nnodes(dg)
            u_boundary = (u_boundary +
                          boundary_interpolation[jj, side] *
                          get_node_vars(u_transformed, equations_parabolic, dg, i, jj,
                                        element))
        end
    end
    return u_boundary
end

# Specialization `flux_parabolic::Tuple` needed to
# avoid ambiguity with the hyperbolic version of `prolong2mortars!` in dg_2d.jl
# which is for the variables itself, i.e., `u::Array{uEltype, 4}`.
function prolong2mortars!(cache, flux_parabolic::Tuple,
                          mesh::TreeMesh{2},
                          equations_parabolic::AbstractEquationsParabolic,
                          mortar_l2::LobattoLegendreMortarL2,
                          dg::DGSEM)
    flux_parabolic_x, flux_parabolic_y = flux_parabolic

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(flux_parabolic_x, mesh, equations_parabolic, dg, cache)
        check_axes(flux_parabolic_y, mesh, equations_parabolic, dg, cache)
        check_axes(cache.mortars, equations_parabolic, dg, cache)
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
                        for v in eachvariable(equations_parabolic)
                            cache.mortars.u_upper[2, v, l, mortar] = flux_parabolic_x[v,
                                                                                      1,
                                                                                      l,
                                                                                      upper_element]
                            cache.mortars.u_lower[2, v, l, mortar] = flux_parabolic_x[v,
                                                                                      1,
                                                                                      l,
                                                                                      lower_element]
                        end
                    end
                else
                    # L2 mortars in y-direction
                    for l in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            cache.mortars.u_upper[2, v, l, mortar] = flux_parabolic_y[v,
                                                                                      l,
                                                                                      1,
                                                                                      upper_element]
                            cache.mortars.u_lower[2, v, l, mortar] = flux_parabolic_y[v,
                                                                                      l,
                                                                                      1,
                                                                                      lower_element]
                        end
                    end
                end
            else # large_sides[mortar] == 2 -> small elements on left side
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    for l in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            cache.mortars.u_upper[1, v, l, mortar] = flux_parabolic_x[v,
                                                                                      nnodes(dg),
                                                                                      l,
                                                                                      upper_element]
                            cache.mortars.u_lower[1, v, l, mortar] = flux_parabolic_x[v,
                                                                                      nnodes(dg),
                                                                                      l,
                                                                                      lower_element]
                        end
                    end
                else
                    # L2 mortars in y-direction
                    for l in eachnode(dg)
                        for v in eachvariable(equations_parabolic)
                            cache.mortars.u_upper[1, v, l, mortar] = flux_parabolic_y[v,
                                                                                      l,
                                                                                      nnodes(dg),
                                                                                      upper_element]
                            cache.mortars.u_lower[1, v, l, mortar] = flux_parabolic_y[v,
                                                                                      l,
                                                                                      nnodes(dg),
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
                    u_large = view(flux_parabolic_x, :, nnodes(dg), :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large)
                else
                    # L2 mortars in y-direction
                    u_large = view(flux_parabolic_y, :, :, nnodes(dg), large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large)
                end
            else # large_sides[mortar] == 2 -> large element on right side
                leftright = 2
                if cache.mortars.orientations[mortar] == 1
                    # L2 mortars in x-direction
                    u_large = view(flux_parabolic_x, :, 1, :, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large)
                else
                    # L2 mortars in y-direction
                    u_large = view(flux_parabolic_y, :, :, 1, large_element)
                    element_solutions_to_mortars!(cache.mortars, mortar_l2, leftright,
                                                  mortar, u_large)
                end
            end
        end
    end

    return nothing
end

# NOTE: Use analogy to "calc_mortar_flux!" for hyperbolic eqs with no nonconservative terms.
# Reasoning: "calc_interface_flux!" for parabolic part is implemented as the version for
# hyperbolic terms with conserved terms only, i.e., no nonconservative terms.
function calc_mortar_flux!(surface_flux_values, mesh::TreeMesh{2},
                           equations_parabolic::AbstractEquationsParabolic,
                           mortar_l2::LobattoLegendreMortarL2,
                           surface_integral, dg::DG,
                           parabolic_scheme, gradient_or_divergence,
                           cache)
    @unpack surface_flux = surface_integral
    @unpack u_lower, u_upper, orientations = cache.mortars
    @unpack fstar_primary_upper_threaded, fstar_primary_lower_threaded = cache

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(cache.mortars, equations_parabolic, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh,
                                       equations_parabolic, dg, cache)
    end

    @threaded for mortar in eachmortar(dg, cache)
        @inbounds begin
            # Choose thread-specific pre-allocated container
            fstar_upper = fstar_primary_upper_threaded[Threads.threadid()]
            fstar_lower = fstar_primary_lower_threaded[Threads.threadid()]

            # Calculate fluxes
            orientation = orientations[mortar]
            calc_fstar!(fstar_upper, mesh, equations_parabolic, surface_flux,
                        dg, parabolic_scheme, gradient_or_divergence,
                        u_upper, mortar, orientation)
            calc_fstar!(fstar_lower, mesh, equations_parabolic, surface_flux,
                        dg, parabolic_scheme, gradient_or_divergence,
                        u_lower, mortar, orientation)

            mortar_fluxes_to_elements!(surface_flux_values,
                                       mesh, equations_parabolic, mortar_l2, dg, cache,
                                       mortar, fstar_upper, fstar_lower)
        end
    end

    return nothing
end

# For Gauss-Legendre DGSEM mortars are not yet implemented
function calc_mortar_flux!(surface_flux_values, mesh::TreeMesh{2},
                           equations_parabolic::AbstractEquationsParabolic,
                           mortar::Nothing,
                           surface_integral, dg::DGSEM{<:GaussLegendreBasis},
                           parabolic_scheme, gradient_or_divergence,
                           cache)
    @assert isempty(eachmortar(dg, cache))
    return nothing
end

Base.@propagate_inbounds function calc_fstar!(destination::AbstractArray{<:Any, 2},
                                              mesh,
                                              equations_parabolic::AbstractEquationsParabolic,
                                              surface_flux, dg::DGSEM,
                                              parabolic_scheme, gradient_or_divergence,
                                              u_interfaces, interface, orientation)
    for i in eachnode(dg)
        # Call pointwise two-point numerical flux function
        u_ll, u_rr = get_surface_node_vars(u_interfaces, equations_parabolic, dg, i,
                                           interface)

        flux = flux_parabolic(u_ll, u_rr, gradient_or_divergence,
                              equations_parabolic, parabolic_scheme)

        # Copy flux to left and right element storage
        set_node_vars!(destination, flux, equations_parabolic, dg, i)
    end

    return nothing
end

Base.@propagate_inbounds function mortar_fluxes_to_elements!(surface_flux_values,
                                                             mesh::TreeMesh{2},
                                                             equations_parabolic::AbstractEquationsParabolic,
                                                             mortar_l2::LobattoLegendreMortarL2,
                                                             dg::DGSEM, cache,
                                                             mortar,
                                                             fstar_upper, fstar_lower)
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
    surface_flux_values[:, :, direction, upper_element] .= fstar_upper
    surface_flux_values[:, :, direction, lower_element] .= fstar_lower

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
                            mortar_l2.reverse_upper, fstar_upper,
                            mortar_l2.reverse_lower, fstar_lower)

    return nothing
end

function calc_volume_integral_gradient!(gradients, u_transformed,
                                        mesh::TreeMesh{2}, # for dispatch only
                                        equations_parabolic::AbstractEquationsParabolic,
                                        dg::DGSEM, cache)
    @unpack derivative_hat = dg.basis
    gradients_x, gradients_y = gradients

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u_transformed, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_x, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_y, mesh, equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            set_zero_element!(gradients_x, element)
            set_zero_element!(gradients_y, element)

            # Calculate volume terms in one element,
            # corresponds to `kernel` functions for the hyperbolic part of the flux
            for j in eachnode(dg), i in eachnode(dg)
                u_node = get_node_vars(u_transformed, equations_parabolic, dg,
                                       i, j, element)

                for ii in eachnode(dg)
                    multiply_add_to_node_vars!(gradients_x, derivative_hat[ii, i],
                                               u_node, equations_parabolic, dg,
                                               ii, j, element)
                end

                for jj in eachnode(dg)
                    multiply_add_to_node_vars!(gradients_y, derivative_hat[jj, j],
                                               u_node, equations_parabolic, dg,
                                               i, jj, element)
                end
            end
        end
    end

    return nothing
end

function calc_interface_flux_gradient!(surface_flux_values,
                                       mesh::TreeMesh{2},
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
            left_direction = 2 * orientations[interface]
            right_direction = 2 * orientations[interface] - 1

            for i in eachnode(dg)
                # Call pointwise Riemann solver
                u_ll, u_rr = get_surface_node_vars(cache.interfaces.u,
                                                   equations_parabolic, dg,
                                                   i, interface)

                flux = flux_parabolic(u_ll, u_rr, Gradient(),
                                      equations_parabolic, parabolic_scheme)
                # Copy flux to left and right element storage
                for v in eachvariable(equations_parabolic)
                    surface_flux_values[v, i, left_direction, left_id] = flux[v]
                    surface_flux_values[v, i, right_direction, right_id] = flux[v]
                end
            end
        end
    end

    return nothing
end

function calc_surface_integral_gradient!(gradients,
                                         mesh::TreeMesh{2}, # for dispatch only
                                         equations_parabolic::AbstractEquationsParabolic,
                                         dg::DGSEM, cache)
    @unpack inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements

    gradients_x, gradients_y = gradients

    # Note that the numerical traces do not include the sign of the outward normal vector,
    # which is applied below.
    # We also use explicit assignments instead of `+=` to let `@muladd` turn these
    # into FMAs (see comment at the top of the file).
    factor = inverse_weights[1] # For LGL basis: Identical to weighted boundary interpolation at x = ±1

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(gradients_x, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_y, mesh, equations_parabolic, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh,
                                       equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for l in eachnode(dg)
                for v in eachvariable(equations_parabolic)
                    # surface at -x
                    gradients_x[v, 1, l, element] = (gradients_x[v,
                                                                 1, l,
                                                                 element] -
                                                     surface_flux_values[v,
                                                                         l, 1,
                                                                         element] *
                                                     factor)

                    # surface at +x
                    gradients_x[v, nnodes(dg), l, element] = (gradients_x[v,
                                                                          nnodes(dg), l,
                                                                          element] +
                                                              surface_flux_values[v,
                                                                                  l, 2,
                                                                                  element] *
                                                              factor)

                    # surface at -y
                    gradients_y[v, l, 1, element] = (gradients_y[v,
                                                                 l, 1,
                                                                 element] -
                                                     surface_flux_values[v,
                                                                         l, 3,
                                                                         element] *
                                                     factor)

                    # surface at +y
                    gradients_y[v, l, nnodes(dg), element] = (gradients_y[v,
                                                                          l, nnodes(dg),
                                                                          element] +
                                                              surface_flux_values[v,
                                                                                  l, 4,
                                                                                  element] *
                                                              factor)
                end
            end
        end
    end

    return nothing
end

function calc_surface_integral_gradient!(gradients,
                                         mesh::TreeMesh{2}, # for dispatch only
                                         equations_parabolic::AbstractEquationsParabolic,
                                         dg::DGSEM{<:GaussLegendreBasis}, cache)
    @unpack boundary_interpolation_inverse_weights = dg.basis
    @unpack surface_flux_values = cache.elements

    gradients_x, gradients_y = gradients

    # Note that the numerical traces do not include the sign of the outward normal vector,
    # which is applied below.
    # We also use explicit assignments instead of `+=` to let `@muladd` turn these
    # into FMAs (see comment at the top of the file).

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(gradients_x, mesh, equations_parabolic, dg, cache)
        check_axes(gradients_y, mesh, equations_parabolic, dg, cache)
        check_axes_surface_flux_values(surface_flux_values, mesh,
                                       equations_parabolic, dg, cache)
        check_axes(boundary_interpolation_inverse_weights,
                   (eachnode(dg), Base.OneTo(2)))
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for l in eachnode(dg)
                for v in eachvariable(equations_parabolic)
                    # Aliases for repeatedly accessed variables
                    surface_flux_minus = surface_flux_values[v, l, 1, element]
                    surface_flux_plus = surface_flux_values[v, l, 2, element]
                    for ii in eachnode(dg)
                        factor_minus = boundary_interpolation_inverse_weights[ii, 1]
                        factor_plus = boundary_interpolation_inverse_weights[ii, 2]

                        # surface at -x
                        gradients_x[v, ii, l, element] = (gradients_x[v,
                                                                      ii, l,
                                                                      element] -
                                                          surface_flux_minus *
                                                          factor_minus)

                        # surface at +x
                        gradients_x[v, ii, l, element] = (gradients_x[v,
                                                                      ii, l,
                                                                      element] +
                                                          surface_flux_plus *
                                                          factor_plus)
                    end

                    surface_flux_minus = surface_flux_values[v, l, 3, element]
                    surface_flux_plus = surface_flux_values[v, l, 4, element]
                    for jj in eachnode(dg)
                        factor_minus = boundary_interpolation_inverse_weights[jj, 1]
                        factor_plus = boundary_interpolation_inverse_weights[jj, 2]

                        # surface at -y
                        gradients_y[v, l, jj, element] = (gradients_y[v,
                                                                      l, jj,
                                                                      element] -
                                                          surface_flux_minus *
                                                          factor_minus)

                        # surface at +y
                        gradients_y[v, l, jj, element] = (gradients_y[v,
                                                                      l, jj,
                                                                      element] +
                                                          surface_flux_plus *
                                                          factor_plus)
                    end
                end
            end
        end
    end

    return nothing
end

# Calculate the gradient of the transformed variables
function calc_gradient!(backend::Nothing, gradients, u_transformed, t,
                        mesh::Union{TreeMesh{2}, TreeMesh{3}},
                        equations_parabolic, boundary_conditions_parabolic,
                        dg::DG, parabolic_scheme, cache)

    # Calculate volume integral
    @trixi_timeit timer() "volume integral" begin
        calc_volume_integral_gradient!(gradients, u_transformed,
                                       mesh, equations_parabolic, dg, cache)
    end

    # Prolong solution to interfaces
    # This reuses `prolong2interfaces!` for the purely hyperbolic case.
    @trixi_timeit timer() "prolong2interfaces" begin
        prolong2interfaces!(nothing, cache, u_transformed, mesh,
                            equations_parabolic, dg)
    end

    # Calculate interface fluxes
    @trixi_timeit timer() "interface flux" begin
        @unpack surface_flux_values = cache.elements
        calc_interface_flux_gradient!(surface_flux_values, mesh, equations_parabolic,
                                      dg, parabolic_scheme, cache)
    end

    # Prolong solution to boundaries
    # This reuses `prolong2boundaries!` for the purely hyperbolic case.
    @trixi_timeit timer() "prolong2boundaries" begin
        prolong2boundaries!(backend, cache, u_transformed, mesh, equations_parabolic,
                            dg)
    end

    # Calculate boundary fluxes
    @trixi_timeit timer() "boundary flux" begin
        calc_boundary_flux_gradient!(cache, u_transformed, t,
                                     boundary_conditions_parabolic, mesh,
                                     equations_parabolic,
                                     dg.surface_integral, dg)
    end

    # Prolong solution to mortars.
    # This reuses `prolong2mortars` for the purely hyperbolic case.
    @trixi_timeit timer() "prolong2mortars" begin
        prolong2mortars!(cache, u_transformed, mesh, equations_parabolic,
                         dg.mortar, dg)
    end

    # Calculate mortar fluxes
    @trixi_timeit timer() "mortar flux" begin
        calc_mortar_flux!(surface_flux_values, mesh, equations_parabolic,
                          dg.mortar, dg.surface_integral, dg,
                          parabolic_scheme, Gradient(), cache)
    end

    # Calculate surface integrals
    @trixi_timeit timer() "surface integral" begin
        calc_surface_integral_gradient!(gradients, mesh, equations_parabolic,
                                        dg, cache)
    end

    # Apply Jacobian from mapping to reference element
    @trixi_timeit timer() "Jacobian" begin
        apply_jacobian_parabolic!(gradients, mesh, equations_parabolic, dg,
                                  cache)
    end

    return nothing
end

function apply_jacobian_parabolic!(gradients::NTuple{2},
                                   mesh::AbstractTensorProductMesh{2},
                                   equations_parabolic::AbstractEquationsParabolic,
                                   dg::DG, cache)
    gradients_x, gradients_y = gradients

    apply_jacobian_parabolic!(gradients_x, mesh, equations_parabolic, dg,
                              cache)
    apply_jacobian_parabolic!(gradients_y, mesh, equations_parabolic, dg,
                              cache)

    return nothing
end

# Needed to *not* flip the sign of the inverse Jacobian.
# This is because the parabolic fluxes are assumed to be of the form
#   `du/dt + df/dx = dg/dx + source(x,t)`,
# where f(u) is the inviscid flux and g(u) is the parabolic flux.
function apply_jacobian_parabolic!(du::AbstractArray, mesh::TreeMesh{2},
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

            for j in eachnode(dg), i in eachnode(dg)
                for v in eachvariable(equations_parabolic)
                    du[v, i, j, element] *= factor
                end
            end
        end
    end

    return nothing
end

# Need dimension specific version to avoid error at dispatching
function calc_sources_parabolic!(du, u, gradients, t, source_terms_parabolic::Nothing,
                                 equations_parabolic::AbstractEquations{2}, dg::DG,
                                 cache)
    return nothing
end

function calc_sources_parabolic!(du, u, gradients, t, source_terms_parabolic,
                                 equations_parabolic::AbstractEquations{2}, dg::DG,
                                 cache)
    @unpack node_coordinates = cache.elements
    gradients_x, gradients_y = gradients

    # Explicit bounds check, which allows us to assume inbounds access below
    @boundscheck begin
        check_axes(u, Val(2), equations_parabolic, dg, cache)
        check_axes(du, Val(2), equations_parabolic, dg, cache)
        check_axes(gradients_x, Val(2), equations_parabolic, dg, cache)
        check_axes(gradients_y, Val(2), equations_parabolic, dg, cache)
        check_axes(cache.elements, equations_parabolic, dg, cache)
    end

    @threaded for element in eachelement(dg, cache)
        @inbounds begin
            for j in eachnode(dg), i in eachnode(dg)
                u_local = get_node_vars(u, equations_parabolic, dg, i, j, element)
                gradients_x_local = get_node_vars(gradients_x, equations_parabolic, dg,
                                                  i, j, element)
                gradients_y_local = get_node_vars(gradients_y, equations_parabolic, dg,
                                                  i, j, element)
                gradients_local = (gradients_x_local, gradients_y_local)
                x_local = get_node_coords(node_coordinates, equations_parabolic, dg,
                                          i, j, element)
                du_local = source_terms_parabolic(u_local, gradients_local, x_local, t,
                                                  equations_parabolic)
                add_to_node_vars!(du, du_local, equations_parabolic, dg,
                                  i, j, element)
            end
        end
    end

    return nothing
end
end # @muladd
