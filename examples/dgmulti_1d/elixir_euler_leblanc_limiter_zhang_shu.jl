using Trixi

###############################################################################
# semidiscretization of the compressible Euler equations

equations = CompressibleEulerEquations1D(5 / 3)

"""
    initial_condition_leblanc_shock_tube(x, t, equations::CompressibleEulerEquations1D)

Leblanc shock tube test case from Section 8.1.1 of
- Lin, Chan, Tomas (2023)
  A positivity preserving strategy for entropy stable discontinuous Galerkin
  discretizations of the compressible Euler and Navier-Stokes equations
  [arXiv: 2201.11816](https://arxiv.org/abs/2201.11816)
  [DOI: 10.1016/j.jcp.2022.111850](https://doi.org/10.1016/j.jcp.2022.111850)
"""
function initial_condition_leblanc_shock_tube(x, t,
                                              equations::CompressibleEulerEquations1D)
    RealT = eltype(x)
    gamma = equations.gamma
    x_interface = RealT(0.33)

    rho_ll = one(RealT)
    v1_ll = zero(RealT)
    p_ll = (gamma - 1) * RealT(1.0e-1)

    rho_rr = RealT(1.0e-3)
    v1_rr = zero(RealT)
    p_rr = (gamma - 1) * RealT(1.0e-10)

    if x[1] < x_interface
        rho = rho_ll
        v1 = v1_ll
        p = p_ll
    elseif x[1] ≈ x_interface
        rho = (rho_ll + rho_rr) / 2
        v1 = (v1_ll + v1_rr) / 2
        p = (p_ll + p_rr) / 2
    else
        rho = rho_rr
        v1 = v1_rr
        p = p_rr
    end

    return prim2cons(SVector(rho, v1, p), equations)
end
initial_condition = initial_condition_leblanc_shock_tube

# Shock capturing with SBP nodes blends the flux differencing volume integral with
# the algebraic low-order method on the SBP nodes.
surface_flux = flux_lax_friedrichs
volume_flux = flux_ranocha
polydeg = 3
basis = DGMultiBasis(Line(), polydeg, approximation_type = SBP())
indicator_sc = IndicatorHennemannGassner(equations, basis,
                                         alpha_max = 0.5,
                                         alpha_min = 0.001,
                                         alpha_smooth = true,
                                         variable = density_pressure)
volume_integral = VolumeIntegralShockCapturingHG(indicator_sc;
                                                 volume_flux_dg = volume_flux,
                                                 volume_flux_fv = surface_flux)
dg = DGMulti(basis,
             surface_integral = SurfaceIntegralWeakForm(surface_flux),
             volume_integral = volume_integral)

cells_per_dimension = (256,)
mesh = DGMultiMesh(dg, cells_per_dimension;
                   coordinates_min = (0.0,), coordinates_max = (1.0,),
                   periodicity = false)

# The waves do not reach the boundaries until the final time
boundary_conditions = BoundaryConditionDirichlet(initial_condition)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, dg;
                                    boundary_conditions)

###############################################################################
# ODE solvers, callbacks etc.

tspan = (0.0, 2 / 3)
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 1000
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

stepsize_callback = StepsizeCallback(cfl = 0.3)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        stepsize_callback)

###############################################################################
# run the simulation

# Without the positivity-preserving limiter, the shock capturing alone does not keep the
# nodal values admissible and the simulation fails in the first time step.
limiter! = PositivityPreservingLimiterZhangShu(thresholds = (1.0e-12, 1.0e-12),
                                               variables = (Trixi.density, pressure))

# The limiter is applied after each stage of the strong stability preserving method
sol = Trixi.solve(ode, Trixi.SimpleSSPRK33(stage_callbacks = (limiter!,));
                  dt = 1, # overwritten by the `stepsize_callback`
                  ode_default_options()..., callback = callbacks);
