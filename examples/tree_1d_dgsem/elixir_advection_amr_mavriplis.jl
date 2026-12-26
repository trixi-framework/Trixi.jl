using OrdinaryDiffEqLowStorageRK
using Trixi

###############################################################################
# semidiscretization of the linear advection equation

advection_velocity = 1.0
equations = LinearScalarAdvectionEquation1D(advection_velocity)

# Large plateaus, a smooth high-frequency wave packet, and two discontinuities in the
# periodic domain [-1, 1]
function initial_condition_packet_and_jumps(x, t,
                                            equations::LinearScalarAdvectionEquation1D)
    x_periodic = mod(x[1] - equations.advection_velocity[1] * t + 1, 2) - 1
    if -0.75 < x_periodic < -0.25
        s = 2 * (x_periodic + 0.75)
        return SVector(1 + 0.5 * sinpi(s)^2 * sinpi(20 * s))
    elseif 0.3 < x_periodic < 0.6
        return SVector(2.0)
    else
        return SVector(1.0)
    end
end
initial_condition = initial_condition_packet_and_jumps

solver = DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs)

coordinates_min = -1.0
coordinates_max = 1.0
mesh = TreeMesh(coordinates_min, coordinates_max,
                initial_refinement_level = 4,
                periodicity = true)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = boundary_condition_periodic)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 2.0)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 1000
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

amr_controller = ControllerThreeLevel(semi, IndicatorMavriplis(semi, variable = first),
                                      base_level = 4,
                                      med_level = 6, med_threshold = 0.001,
                                      max_level = 8, max_threshold = 0.01)
amr_callback = AMRCallback(semi, amr_controller,
                           interval = 5,
                           adapt_initial_condition = true,
                           adapt_initial_condition_only_refine = true)

stepsize_callback = StepsizeCallback(cfl = 0.5)

callbacks = CallbackSet(summary_callback,
                        analysis_callback, alive_callback,
                        amr_callback, stepsize_callback)

###############################################################################
# run the simulation

sol = solve(ode, CarpenterKennedy2N54(williamson_condition = false);
            dt = 1, # solve needs some value here but it will be overwritten by the stepsize_callback
            ode_default_options()..., callback = callbacks);
