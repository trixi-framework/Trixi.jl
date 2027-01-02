# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# This method is called when a SemidiscretizationHyperbolic is constructed.
# It constructs the basic `cache` used throughout the simulation to compute
# the RHS etc.
function create_cache_hyperbolic(mesh::P4estMesh, equations::AbstractEquations,
                                 dg::DG, ::Any, ::Type{uEltype}) where {uEltype <: Real}
    # Make sure to balance the `p4est` before creating any containers
    # in case someone has tampered with the `p4est` after creating the mesh
    balance!(mesh)

    elements = init_elements(mesh, equations, dg.basis, uEltype)
    interfaces = init_interfaces(mesh, equations, dg.basis, elements)
    boundaries = init_boundaries(mesh, equations, dg.basis, elements)
    mortars = init_mortars(mesh, equations, dg.basis, elements)

    # Container cache
    cache = (; elements, interfaces, boundaries, mortars)

    # Add Volume-Integral cache
    cache = (; cache...,
             create_cache_all_volume_integrals(mesh, equations, dg.volume_integral,
                                               dg, cache, uEltype)...)
    # Add Mortar cache
    cache = (; cache..., create_cache_mortar(mesh, equations, dg.mortar, uEltype)...)
    # Add the performance settings of the GPU and KernelAbstractions.jl kernels, which
    # can be changed via `trixi_adapt`. Creating them together with the `cache` ensures
    # that they are available for all backends, e.g., the KernelAbstractions.jl CPU
    # backend without calling `trixi_adapt`.
    cache = (; cache..., tuning = default_tuning())

    return cache
end

# This method is called when a SemidiscretizationHyperbolic is constructed.
# It constructs the basic `cache` used throughout the simulation to compute
# the RHS etc.
function create_cache_hyperbolic(mesh::P4estMeshView, equations::AbstractEquations,
                                 dg::DG, ::Any, ::Type{uEltype}) where {uEltype <: Real}
    # Make sure to balance the `p4est` before creating any containers
    # in case someone has tampered with the `p4est` after creating the mesh
    balance!(mesh.parent)

    elements_parent = init_elements(mesh.parent, equations, dg.basis, uEltype)
    interfaces_parent = init_interfaces(mesh.parent, equations, dg.basis,
                                        elements_parent)
    boundaries_parent = init_boundaries(mesh.parent, equations, dg.basis,
                                        elements_parent)
    mortars_parent = init_mortars(mesh.parent, equations, dg.basis, elements_parent)

    # The view uses the mortar container of the parent mesh unchanged, i.e., its
    # `neighbor_ids` refer to elements of the parent mesh, while all element arrays of
    # the view are indexed by the elements of the view. This is only consistent if
    # there are no mortars.
    if nmortars(mortars_parent) > 0
        throw(ArgumentError("`P4estMeshView` requires a conforming parent mesh, " *
                            "but the parent mesh has $(nmortars(mortars_parent)) mortars"))
    end

    # Extract data for views.
    elements, interfaces, boundaries, mortars, neighbor_ids_parent = extract_p4est_mesh_view(elements_parent,
                                                                                             interfaces_parent,
                                                                                             boundaries_parent,
                                                                                             mortars_parent,
                                                                                             mesh,
                                                                                             equations,
                                                                                             dg,
                                                                                             uEltype)
    init_boundary_node_coordinates!(boundaries, dg.basis, elements)

    cache = (; elements, interfaces, boundaries, mortars, neighbor_ids_parent)

    # Add Volume-Integral cache
    cache = (; cache...,
             create_cache_all_volume_integrals(mesh, equations, dg.volume_integral,
                                               dg, cache, uEltype)...)
    # Add Mortar cache
    cache = (; cache..., create_cache_mortar(mesh, equations, dg.mortar, uEltype)...)
    # Add the performance settings of the GPU and KernelAbstractions.jl kernels, which
    # can be changed via `trixi_adapt`. Creating them together with the `cache` ensures
    # that they are available for all backends, e.g., the KernelAbstractions.jl CPU
    # backend without calling `trixi_adapt`.
    cache = (; cache..., tuning = default_tuning())

    return cache
end

# Extract outward-pointing normal direction from element `contravariant_vectors`
# (contravariant vector ±Ja^i, i = index)
# Note that this vector is not normalized
Base.@propagate_inbounds function get_normal_direction(direction,
                                                       contravariant_vectors,
                                                       indices...)
    orientation = (direction + 1) >> 1
    normal = get_contravariant_vector(orientation, contravariant_vectors, indices...)

    # Contravariant vectors at interfaces in negative coordinate direction are pointing inwards,
    # flip sign to make them point outwards
    if isodd(direction)
        return -normal
    else
        return normal
    end
end

include("containers.jl")

include("dg_2d.jl")
include("dg_2d_parabolic.jl")
include("dg_2d_gpu.jl")
include("dg_2d_parabolic_gpu.jl")

include("dg_3d.jl")
include("dg_3d_parabolic.jl")
include("dg_parallel.jl")
include("dg_3d_gpu.jl")
include("dg_3d_parabolic_gpu.jl")

# Subcell limiters
include("subcell_limiters.jl")
include("subcell_limiters_2d.jl")
include("subcell_limiters_3d.jl")
include("dg_3d_subcell_limiters.jl")
end # @muladd
