@muladd begin
#! format: noindent

# This method is called when a `SemidiscretizationHyperbolic` is constructed.
# It constructs the basic `cache` used throughout the simulation to compute
# the RHS etc.
function create_cache_hyperbolic(mesh::T8codeMeshParallel, equations::AbstractEquations,
                                 dg::DG, ::Any, ::Type{uEltype}) where {uEltype <: Real}
    # Make sure to balance and partition the forest before creating any
    # containers in case someone has tampered with forest after creating the
    # mesh.
    balance!(mesh)
    partition!(mesh)

    count_required_surfaces!(mesh)

    elements = init_elements(mesh, equations, dg.basis, uEltype)
    mortars = init_mortars(mesh, equations, dg.basis, elements)
    interfaces = init_interfaces(mesh, equations, dg.basis, elements)
    boundaries = init_boundaries(mesh, equations, dg.basis, elements)

    mpi_mortars = init_mpi_mortars(mesh, equations, dg.basis, elements)
    mpi_interfaces = init_mpi_interfaces(mesh, equations, dg.basis, elements)

    mpi_mesh_info = (mpi_mortars = mpi_mortars,
                     mpi_interfaces = mpi_interfaces,
                     global_mortar_ids = fill(UInt128(0), nmpimortars(mpi_mortars)),
                     global_interface_ids = fill(UInt128(0),
                                                 nmpiinterfaces(mpi_interfaces)),
                     neighbor_ranks_mortar = Vector{Vector{Int}}(undef,
                                                                 nmpimortars(mpi_mortars)),
                     neighbor_ranks_interface = fill(-1,
                                                     nmpiinterfaces(mpi_interfaces)))

    fill_mesh_info!(mesh, interfaces, mortars, boundaries,
                    mesh.boundary_names; mpi_mesh_info = mpi_mesh_info)

    mpi_cache = init_mpi_cache(mesh, mpi_mesh_info,
                               nvariables(equations), nnodes(dg), uEltype)

    empty!(mpi_mesh_info.global_mortar_ids)
    empty!(mpi_mesh_info.global_interface_ids)
    empty!(mpi_mesh_info.neighbor_ranks_mortar)
    empty!(mpi_mesh_info.neighbor_ranks_interface)

    init_normal_directions!(mpi_interfaces, dg.basis, elements)
    exchange_normal_directions!(mpi_interfaces, mpi_cache, mesh, nnodes(dg))
    init_normal_directions!(mpi_mortars, dg.basis, elements)
    exchange_normal_directions!(mpi_mortars, mpi_cache, mesh, nnodes(dg))

    # Container cache
    cache = (; elements, interfaces, mpi_interfaces, boundaries, mortars,
             mpi_mortars, mpi_cache)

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

function init_mpi_cache(mesh::T8codeMeshParallel, mpi_mesh_info,
                        nvars, nnodes, uEltype)
    mpi_cache = P4estMPICache(uEltype)
    init_mpi_cache!(mpi_cache, mesh, mpi_mesh_info, nvars, nnodes, uEltype)
    return mpi_cache
end

function init_mpi_cache!(mpi_cache::P4estMPICache, mesh::T8codeMeshParallel,
                         mpi_mesh_info, nvars, nnodes, uEltype)
    mpi_neighbor_ranks, mpi_neighbor_interfaces, mpi_neighbor_mortars = init_mpi_neighbor_connectivity(mpi_mesh_info,
                                                                                                       mesh)

    (mpi_send_buffer, mpi_recv_buffer, mpi_buffer_ranges,
    mpi_interfaces_buffer_offsets,
    mpi_send_requests, mpi_recv_requests) = init_mpi_buffers(parent(mpi_neighbor_interfaces),
                                                             parent(mpi_neighbor_mortars),
                                                             ndims(mesh), nvars,
                                                             nnodes, uEltype)
    n_elements_global = Int(t8_forest_get_global_num_leaf_elements(mesh.forest))
    n_elements_local = Int(t8_forest_get_local_num_leaf_elements(mesh.forest))

    n_elements_by_rank = Vector{Int}(undef, mpi_nranks())
    n_elements_by_rank[mpi_rank() + 1] = n_elements_local

    MPI.Allgather!(MPI.UBuffer(n_elements_by_rank, 1), mpi_comm())

    n_elements_by_rank = OffsetArray(n_elements_by_rank, 0:(mpi_nranks() - 1))

    # Account for 1-based indexing in Julia.
    first_element_global_id = sum(n_elements_by_rank[0:(mpi_rank() - 1)]) + 1

    @assert n_elements_global==sum(n_elements_by_rank) "error in total number of elements"

    @pack! mpi_cache = mpi_neighbor_ranks, mpi_neighbor_interfaces,
                       mpi_neighbor_mortars,
                       mpi_send_buffer, mpi_recv_buffer, mpi_buffer_ranges,
                       mpi_interfaces_buffer_offsets,
                       mpi_send_requests, mpi_recv_requests,
                       n_elements_by_rank, n_elements_global,
                       first_element_global_id

    return mpi_cache
end

function init_mpi_neighbor_connectivity(mpi_mesh_info, mesh::T8codeMeshParallel)
    @unpack mpi_interfaces, mpi_mortars, global_interface_ids, neighbor_ranks_interface, global_mortar_ids, neighbor_ranks_mortar = mpi_mesh_info

    mpi_neighbor_ranks = vcat(neighbor_ranks_interface, neighbor_ranks_mortar...) |>
                         sort |> unique

    p = sortperm(global_interface_ids)

    neighbor_ranks_interface .= neighbor_ranks_interface[p]
    interface_ids = collect(1:nmpiinterfaces(mpi_interfaces))[p]

    p = sortperm(global_mortar_ids)
    neighbor_ranks_mortar .= neighbor_ranks_mortar[p]
    mortar_ids = collect(1:nmpimortars(mpi_mortars))[p]

    # For each neighbor rank, init connectivity data structures
    mpi_neighbor_interfaces = VectorOfArray(Vector{Vector{Int}}(undef,
                                                                length(mpi_neighbor_ranks)))
    mpi_neighbor_mortars = VectorOfArray(Vector{Vector{Int}}(undef,
                                                             length(mpi_neighbor_ranks)))
    for (index, rank) in enumerate(mpi_neighbor_ranks)
        parent(mpi_neighbor_interfaces)[index] = interface_ids[findall(==(rank),
                                                                       neighbor_ranks_interface)]
        parent(mpi_neighbor_mortars)[index] = mortar_ids[findall(x -> (rank in x),
                                                                 neighbor_ranks_mortar)]
    end

    # Check that all interfaces were counted exactly once
    @assert mapreduce(length, +, parent(mpi_neighbor_interfaces); init = 0) ==
            nmpiinterfaces(mpi_interfaces)

    return mpi_neighbor_ranks, mpi_neighbor_interfaces, mpi_neighbor_mortars
end
end # @muladd
