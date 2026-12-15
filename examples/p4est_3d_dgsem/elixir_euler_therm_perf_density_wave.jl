using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# semidiscretization of the compressible Euler equations

# Thermally perfect gas with temperature-dependent heat capacities c_p(T), c_v(T) given by
# NASA 9-coefficient polynomials. The default coefficients correspond to air, see
# https://ntrs.nasa.gov/api/citations/20020085330/downloads/20020085330.pdf page 276/284
eos = ThermallyPerfectGas9PolyFit()
equations = NonIdealCompressibleEulerEquations3D(eos)

# Density wave advected with constant velocity and pressure, which is an exact solution
# for any equation of state. The temperature varies between about 200 K and 1400 K,
# i.e., both temperature intervals of the polynomial fit for air (200-1000 K and
# 1000-6000 K) are used.
function initial_condition_density_wave_therm_perf(x, t,
                                                   equations::NonIdealCompressibleEulerEquations3D;
                                                   amplitude = 0.75, k = 2)
    RealT = eltype(x)
    eos = equations.equation_of_state

    v1 = convert(RealT, 10) # [m/s]
    v2 = convert(RealT, 20) # [m/s]
    v3 = convert(RealT, -10) # [m/s]
    rho = 1 +
          convert(RealT, amplitude) *
          sinpi(k * (x[1] + x[2] + x[3] - t * (v1 + v2 + v3)) / 2) # [kg/m^3]
    p = 101325 # [Pa]

    V = inv(rho)

    # invert for temperature given V, p
    T = temperature_given_Vp(V, p, eos; initial_T = convert(RealT, 298.15), # [K]
                             tol = 100 * eps(RealT), maxiter = 100)

    return thermo2cons(SVector(V, v1, v2, v3, T), equations)
end
initial_condition = initial_condition_density_wave_therm_perf

polydeg = 3
volume_flux = flux_terashima_etal
surface_flux = flux_lax_friedrichs
solver = DGSEM(polydeg = polydeg, surface_flux = surface_flux,
               volume_integral = VolumeIntegralFluxDifferencing(volume_flux))

coordinates_min = (-1.0, -1.0, -1.0) # [m]
coordinates_max = (1.0, 1.0, 1.0) # [m]
trees_per_dimension = (2, 2, 2)
mesh = P4estMesh(trees_per_dimension, polydeg = polydeg,
                 coordinates_min = coordinates_min, coordinates_max = coordinates_max,
                 periodicity = true, initial_refinement_level = 1)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = boundary_condition_periodic)

###############################################################################
# ODE solvers, callbacks etc.

# The wave travels exactly one period in the direction (1, 1, 1) until the final time
tspan = (0.0, 0.1) # [s]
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
