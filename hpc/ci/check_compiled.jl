# Fails if loading a package of the active environment would compile it with the flags and
# preferences of this process.
# Compute jobs run it first, because compiling on every rank can exceed the time limit before
# the job checks its depot.
# It is only needed for Julia 1.10, newer versions use `--compiled-modules=strict` instead,
# which fails on loading a package without a valid cache and also covers extensions.

using Pkg

stale = sort!([info.name
               for (uuid, info) in Pkg.dependencies()
               if (info.is_tracking_registry || info.is_tracking_path) &&
                  !Base.in_sysimage(Base.PkgId(uuid, info.name)) &&
                  !Base.isprecompiled(Base.PkgId(uuid, info.name))])
isempty(stale) ||
    error("The prepared depots have no valid caches of ", join(stale, ", "), ".")
