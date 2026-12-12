# Precompiles the direct dependencies of the active environment that do not depend on Trixi.
# They go into the shared depot, while Trixi is compiled afterwards into the depot of the pipeline.

using Pkg

const dependencies = Pkg.dependencies()
const trixi = only(uuid for (uuid, info) in dependencies if info.name == "Trixi")
const depends = Dict{Base.UUID, Bool}()

function depends_on_trixi(uuid)
    haskey(depends, uuid) && return depends[uuid]
    # The preliminary entry ends the recursion in circular dependencies.
    depends[uuid] = false
    depends[uuid] = uuid == trixi ||
                    (haskey(dependencies, uuid) &&
                     any(depends_on_trixi, values(dependencies[uuid].dependencies)))
end

Pkg.precompile([info.name
                for (uuid, info) in dependencies
                if info.is_direct_dep && !depends_on_trixi(uuid)])
