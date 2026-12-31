using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################

polydeg = 3
solver = DGSEM(polydeg = polydeg, surface_flux = flux_hllc,
               volume_integral = VolumeIntegralWeakForm())

# Unstructured mesh of the cube [-1, 1]^3 consisting of 48 hexahedra. This is the mesh
# `cube_unstructured_2.inp` used in, e.g.,
# `examples/p4est_3d_dgsem/elixir_advection_amr_unstructured_curved.jl`,
# converted from Abaqus to Gmsh format.
# t8code only reads ASCII files of mesh file version 4.x, thus the mesh is written with `Mesh.MshFileVersion = 4.1`.
mesh_file = Trixi.download("https://gist.githubusercontent.com/DanielDoehring/6982e56e21fdf5a40a9dfe358c0fe607/raw/83668b04ae76bac771502d402223c19523fdedf5/cube_unstructured_2.msh",
                           joinpath(@__DIR__, "cube_unstructured_2.msh"))

ndims = 3
mesh = T8codeMesh(mesh_file, ndims)

equations = CompressibleEulerEquations3D(1.4)
initial_condition = initial_condition_constant

# A `T8codeMesh` read from a Gmsh file names all boundaries `:all`
boundary_conditions = (; all = BoundaryConditionDirichlet(initial_condition))

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = boundary_conditions)

tspan = (0.0, 5.0)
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
