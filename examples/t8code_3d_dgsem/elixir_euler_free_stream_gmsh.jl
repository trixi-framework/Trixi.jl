using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################

polydeg = 3
solver = DGSEM(polydeg = polydeg, surface_flux = flux_hllc,
               volume_integral = VolumeIntegralWeakForm())

# Unstructured mesh of the cube [-1, 1]^3 consisting of 96 hexahedra with different
# orientations. Each side of the cube is a physical group of the Gmsh file with its own
# name: "left" (x = -1), "right" (x = 1), "front" (y = -1), "back" (y = 1),
# "bottom" (z = -1), and "top" (z = 1).
mesh_file = Trixi.download("https://media.githubusercontent.com/media/DLR-AMR/t8data/6e0f907f0a71f71aaefe3268a1289c7c128e3a47/meshes/trixi/tests/cube_unstructured_boundary_names.msh",
                           joinpath(@__DIR__, "cube_unstructured_boundary_names.msh"))

ndims = 3
mesh = T8codeMesh(mesh_file, ndims)

equations = CompressibleEulerEquations3D(1.4)
initial_condition = initial_condition_constant

# A `T8codeMesh` read from a Gmsh file names the boundaries after the physical groups of
# the file. Faces without a physical group are named `:all`.
boundary_condition = BoundaryConditionDirichlet(initial_condition)
boundary_conditions = (; left = boundary_condition, right = boundary_condition,
                       front = boundary_condition, back = boundary_condition,
                       bottom = boundary_condition, top = boundary_condition)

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
