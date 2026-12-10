# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

###############################################################################
# Auxiliary routine `get_boundary_outer_state` for non-periodic domains

"""
    get_boundary_outer_state(u_inner, t,
                             boundary_condition::Union{BoundaryConditionDirichlet,
                                                       BoundaryConditionFarField},
                             normal_direction
                             mesh, equations, dg, cache, indices...)
For subcell limiting, the calculation of local bounds for non-periodic domains requires the boundary
outer state. This function returns the boundary outer state for [`BoundaryConditionDirichlet`](@ref)
and [`BoundaryConditionFarField`](@ref) at time `t` and for node with spatial indices `indices`
at the boundary with `normal_direction`.

Should be used together with [`P4estMesh`](@ref).

!!! warning "Experimental implementation"
    This is an experimental feature and may change in future releases.
"""
@inline function get_boundary_outer_state(u_inner, t,
                                          boundary_condition::Union{BoundaryConditionDirichlet,
                                                                    BoundaryConditionFarField},
                                          normal_direction,
                                          mesh::P4estMesh,
                                          equations, dg, cache, indices...)
    (; node_coordinates) = cache.elements

    x = get_node_coords(node_coordinates, equations, dg, indices...)
    u_boundary = boundary_condition.boundary_value_function(x, t, equations)

    return boundary_outer_state(u_boundary, u_inner, boundary_condition,
                                normal_direction, mesh, equations, cache, indices...)
end

# For `BoundaryConditionFarField`, `u_boundary` is the free-stream state, which is combined
# with the interior state `u_inner` along the outward unit normal.
@inline function boundary_outer_state(u_freestream, u_inner,
                                      boundary_condition::BoundaryConditionFarField,
                                      normal_direction,
                                      mesh::P4estMesh, equations, cache, indices...)
    normal = normal_direction / norm(normal_direction)

    return far_field_state(u_inner, u_freestream, normal, equations)
end
end # @muladd
