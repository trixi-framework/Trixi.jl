using OrdinaryDiffEqSSPRK
using Trixi

###############################################################################
# semidiscretization of the compressible Euler equations

equations = CompressibleEulerEquations2D(1.4)

# Conditions of the classic transonic buffet case of the ONERA OAT15A airfoil
# (Jacquin et al., AIAA J. 47(9), 2009): Mach 0.73, angle of attack 3.5 degrees,
# Reynolds number Re_c = 3e6 based on the chord.
# Freestream state taken from https://www.nas.nasa.gov/LAVA/curv_docs/tutorials/oat15a_hrles/oat15a_hrles/
# Pressure, temperature and density correspond roughly to an altitude of 2800 m
P_inf() = 7.1840768006645056e+04 # [Pa]
T_inf() = 271.0 # [K]
R_specific_air() = 287.058 # [J/(kg*K)]
rho_inf() = P_inf() / (R_specific_air() * T_inf()) # [kg/m^3]

AoA() = deg2rad(3.5)
U_mag() = 2.4094645006722962e+02 # [m/s]
v1() = U_mag() * cos(AoA())
v2() = U_mag() * sin(AoA())

# The freestream state above is dimensional. It reproduces the Reynolds number
# Re_c = rho_inf * U_mag * chord / mu_inf = 3e6 of the experiment only for its chord
# length of 0.23 m (with mu_inf(271 K) = 1.705e-5 Pa s from Sutherland's law).
# A chord of 1 m would give Re_c = 1.3e7 instead. The mesh is generated with
# this chord, i.e., the mesh coordinates are in m.
chord() = 0.23 # [m]

@inline function initial_condition_freestream(x, t, equations::CompressibleEulerEquations2D)
    prim = SVector(rho_inf(), v1(), v2(), P_inf())
    return prim2cons(prim, equations)
end
initial_condition = initial_condition_freestream

volume_flux = flux_ranocha
surface_flux = flux_lax_friedrichs

polydeg = 3
basis = LobattoLegendreBasis(polydeg)
shock_indicator = IndicatorHennemannGassner(equations, basis,
                                            alpha_max = 0.5,
                                            alpha_min = 0.001,
                                            alpha_smooth = true,
                                            variable = density_pressure)
volume_integral = VolumeIntegralShockCapturingHG(shock_indicator;
                                                 volume_flux_dg = volume_flux,
                                                 volume_flux_fv = surface_flux)
solver = DGSEM(polydeg = polydeg, surface_flux = surface_flux,
               volume_integral = volume_integral)

# Quadrilateral mesh created by Gmsh from `oat15a_airfoil_quad_bl.geo` (chord 0.23 m,
# leading edge at the origin, circular farfield with radius 50 chords) with
# `-setnumber boundary_layer 0 -setnumber lc_airfoil_factor 2`: there is no support
# for the Navier-Stokes equations on the `T8codeMesh` yet, so the inviscid flow does
# not need the thin cells of a boundary layer, which would only restrict the time step
# severely. For the same reason, the size of the elements at the airfoil is doubled.
# The mesh with boundary layer is available as `oat15a_airfoil_quad_bl_v4.msh`.
# t8code only reads ASCII files of version 4.x, i.e., write the mesh with
# `Mesh.MshFileVersion = 4.1`.
mesh_file = "/home/daniel/Sciebo/Job/Doktorand/Content/Meshes/ONERA_OAT15/oat15a_airfoil_quad_v4.msh"

mesh = T8codeMesh(mesh_file, 2)

# A `T8codeMesh` read from a Gmsh file names all boundaries `:all`. Thus, the
# airfoil and the farfield are distinguished by the distance from the origin.
radius_farfield() = 50 * chord()

@inline function boundary_condition_airfoil_farfield(u_inner,
                                                     normal_direction::AbstractVector,
                                                     x, t,
                                                     surface_flux_function,
                                                     equations::CompressibleEulerEquations2D)
    if sqrt(x[1]^2 + x[2]^2) > 0.5f0 * radius_farfield()
        # The farfield is subsonic: use the numerical flux with the freestream state
        # to distinguish between inflow and outflow characteristics
        u_boundary = initial_condition_freestream(x, t, equations)
        return flux_hll(u_inner, u_boundary, normal_direction, equations)
    else
        return boundary_condition_slip_wall(u_inner, normal_direction, x, t,
                                            surface_flux_function, equations)
    end
end

boundary_conditions = (; all = boundary_condition_airfoil_farfield)

semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                    boundary_conditions = boundary_conditions)

###############################################################################
# ODE solvers, callbacks etc.

t_convective() = chord() / U_mag() # [s]
tspan = (0.0, 10.0 * t_convective())
ode = semidiscretize(semi, tspan)

summary_callback = SummaryCallback()

analysis_interval = 1000
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = analysis_interval)

save_solution = SaveSolutionCallback(interval = analysis_interval,
                                     save_initial_solution = true,
                                     save_final_solution = true,
                                     solution_variables = cons2prim)

stepsize_callback = StepsizeCallback(cfl = 1.0)

callbacks = CallbackSet(summary_callback, analysis_callback, alive_callback,
                        save_solution, stepsize_callback)

###############################################################################
# run the simulation

sol = solve(ode, SSPRK43(thread = Trixi.Threaded());
            dt = 1e-8, # solve needs some value here but it will be overwritten by the stepsize_callback
            adaptive = false, ode_default_options()..., callback = callbacks);
