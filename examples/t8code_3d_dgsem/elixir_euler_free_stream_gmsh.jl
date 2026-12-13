using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# Free-stream preservation test on an unstructured hexahedral mesh read from a Gmsh
# file. This is the `T8codeMesh` counterpart of
# `examples/dgmulti_3d/elixir_euler_freestream.jl`.

polydeg = 3
solver = DGSEM(polydeg = polydeg, surface_flux = flux_hllc,
               volume_integral = VolumeIntegralWeakForm())

# Unstructured mesh of the cube [-1, 1]^3 consisting of 68 hexahedra. This is the mesh
# `cube_unstructured_1.inp` of `elixir_euler_free_stream.jl`, converted from Abaqus to
# Gmsh format. t8code only reads ASCII files of version 4.x, i.e., the mesh is written
# with `Mesh.MshFileVersion = 4.1`.
# The tetrahedral mesh `cube1.msh` of the `DGMulti` elixir cannot be used, since the
# `T8codeMesh` supports only hexahedra in 3D.
mesh_file = "/home/daniel/Sciebo/Job/Doktorand/Content/Meshes/Cube_hex_gmsh/cube_unstructured_1.msh"

mesh = T8codeMesh(mesh_file, 3)

equations = CompressibleEulerEquations3D(1.4)
initial_condition = initial_condition_constant

# A `T8codeMesh` read from a Gmsh file names all boundaries `:all`
boundary_conditions = (; all = BoundaryConditionDirichlet(initial_condition))

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = boundary_conditions)

tspan = (0.0, 2.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()
alive_callback = AliveCallback(alive_interval = 50)
analysis_interval = 200
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)
save_solution = SaveSolutionCallback(interval = analysis_interval,
                                     solution_variables = cons2prim)
stepsize_callback = StepsizeCallback(cfl = 1.0)
callbacks = CallbackSet(summary_callback, alive_callback,
                        analysis_callback, save_solution, stepsize_callback)

###############################################################################
# run the simulation

sol = solve(ode,
            CarpenterKennedy2N54(williamson_condition = false, thread = Trixi.Threaded());
            dt = 1, # solve needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks);
