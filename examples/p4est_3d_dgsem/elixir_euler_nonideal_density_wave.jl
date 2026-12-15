using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# semidiscretization of the compressible Euler equations

eos = VanDerWaals(; a = 10, b = 1e-2, gamma = 1.4, R = 287)
equations = NonIdealCompressibleEulerEquations3D(eos)

# Density wave advected with constant velocity and pressure, i.e., the exact solution
# for any equation of state, see `elixir_euler_nonideal_density_wave.jl` in 2D
function initial_condition_density_wave_nonideal(x, t,
                                                 equations::NonIdealCompressibleEulerEquations3D;
                                                 amplitude = 0.98, k = 2)
    RealT = eltype(x)

    eos = equations.equation_of_state

    v1 = convert(RealT, 0.1)
    v2 = convert(RealT, 0.2)
    v3 = convert(RealT, -0.1)
    rho = 1 +
          convert(RealT, amplitude) *
          sinpi(k * (x[1] + x[2] + x[3] - t * (v1 + v2 + v3)) / 2)
    p = 20

    V = inv(rho)

    # invert for temperature given V, p
    T = temperature_given_Vp(V, p, eos; initial_T = one(RealT),
                             tol = 100 * eps(RealT), maxiter = 100)

    return thermo2cons(SVector(V, v1, v2, v3, T), equations)
end
initial_condition = initial_condition_density_wave_nonideal

polydeg = 3
volume_flux = flux_terashima_etal
surface_flux = flux_lax_friedrichs
solver = DGSEM(polydeg = polydeg, surface_flux = surface_flux,
               volume_integral = VolumeIntegralFluxDifferencing(volume_flux))

coordinates_min = (-1.0, -1.0, -1.0)
coordinates_max = (1.0, 1.0, 1.0)
trees_per_dimension = (2, 2, 2)
mesh = P4estMesh(trees_per_dimension, polydeg = polydeg,
                 coordinates_min = coordinates_min, coordinates_max = coordinates_max,
                 periodicity = true, initial_refinement_level = 1)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = boundary_condition_periodic)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 2.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

stepsize_callback = StepsizeCallback(cfl = 0.75)

callbacks = CallbackSet(summary_callback,
                        analysis_callback, alive_callback,
                        stepsize_callback)

###############################################################################
# run the simulation

sol = solve(ode,
            CarpenterKennedy2N54(williamson_condition = false, thread = Trixi.Threaded());
            dt = 1, # solve needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks);
