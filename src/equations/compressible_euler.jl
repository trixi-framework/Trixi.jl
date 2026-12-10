# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# Dimension-independent functionality of the `CompressibleEulerEquations`

"""
    BoundaryConditionFarField(boundary_value_function)

Construct a characteristic far-field boundary condition for the ideal-gas compressible
Euler equations in one, two, or three dimensions. The function
`boundary_value_function(x, t, equations)` returns the free-stream state in
conservative variables, with the same signature as an initial condition.

The free-stream velocity and speed of sound determine the inflow and outflow regimes
along the outward normal. At subsonic boundaries, the outgoing acoustic Riemann
invariant is taken from the interior and the incoming invariant from the free stream.
Entropy and tangential velocity come from the free stream at inflow and from the
interior at outflow. At supersonic inflow or outflow, the full exterior state is
taken from the free stream or the interior, respectively.

The resulting exterior state is passed to the solver's numerical surface flux.
The reconstruction assumes positive densities, pressures, and reconstructed sound
speed.

The characteristic reconstruction is the standard locally 1D Riemann-invariant
far-field formulation (as implemented e.g. in FUN3D and SU2's
`CEulerSolver::BC_Far_Field` for stationary grids), see:
- Antony Jameson and Timothy J. Baker (1983)
  Solution of the Euler Equations for Complex Configurations
  [DOI: 10.2514/6.1983-1929](https://doi.org/10.2514/6.1983-1929)
- Jan-Reneé Carlson (2011)
  Inflow/Outflow Boundary Conditions with Application to FUN3D
  NASA/TM-2011-217181, Section 2.2
  [https://ntrs.nasa.gov/citations/20110022658](https://ntrs.nasa.gov/citations/20110022658)

# Examples
```julia
boundary_conditions = BoundaryConditionFarField(initial_condition_constant)
```
"""
struct BoundaryConditionFarField{F} <: AbstractBoundaryConditionOuterState
    boundary_value_function::F
end

# @eval due to @muladd
@eval Adapt.@adapt_structure(BoundaryConditionFarField)

# Exterior state of a `BoundaryConditionFarField` for use with TreeMesh or 1D StructuredMesh
@inline function boundary_outer_state(boundary_condition::BoundaryConditionFarField,
                                      u_inner, orientation::Integer, direction, x, t,
                                      equations::AbstractCompressibleEulerEquations)
    RealT = eltype(u_inner)
    sign_normal = iseven(direction) ? one(RealT) : -one(RealT)
    outward_normal = SVector(ntuple(i -> i == orientation ? sign_normal : zero(RealT),
                                    Val(ndims(equations))))
    u_freestream = boundary_condition.boundary_value_function(x, t, equations)

    return far_field_state(u_inner, u_freestream, outward_normal, equations)
end

# Exterior state of a `BoundaryConditionFarField` for use with 2D/3D StructuredMesh
@inline function boundary_outer_state(boundary_condition::BoundaryConditionFarField,
                                      u_inner, normal_direction::AbstractVector,
                                      direction, x, t,
                                      equations::AbstractCompressibleEulerEquations)
    normal = normal_direction / norm(normal_direction)
    outward_normal = iseven(direction) ? normal : -normal
    u_freestream = boundary_condition.boundary_value_function(x, t, equations)

    return far_field_state(u_inner, u_freestream, outward_normal, equations)
end

# Exterior state of a `BoundaryConditionFarField` for use with UnstructuredMesh2D,
# P4estMesh, or T8codeMesh. Here, `normal_direction` points outward.
@inline function boundary_outer_state(boundary_condition::BoundaryConditionFarField,
                                      u_inner, normal_direction::AbstractVector, x, t,
                                      equations::AbstractCompressibleEulerEquations)
    normal = normal_direction / norm(normal_direction)
    u_freestream = boundary_condition.boundary_value_function(x, t, equations)

    return far_field_state(u_inner, u_freestream, normal, equations)
end

# Reconstruct the characteristic far-field boundary state along the unit outward `normal`
# for `BoundaryConditionFarField`. Only valid for the ideal-gas
# `CompressibleEulerEquations1D`, `CompressibleEulerEquations2D`, and
# `CompressibleEulerEquations3D`.
# Follows Carlson (2011), NASA/TM-2011-217181, Section 2.2, Eqs. (8)-(18), using
# the free-stream normal velocity to determine the supersonic/subsonic and
# inflow/outflow regimes.
@inline function far_field_state(u_inner, u_freestream, normal,
                                 equations::AbstractCompressibleEulerEquations)
    gamma = equations.gamma
    # Free-stream normal velocity and speed of sound: Carlson (2011), Eq. (10).
    rho_freestream, v_freestream, p_freestream = density_velocity_pressure(u_freestream,
                                                                           equations)
    v_normal_freestream = dot(v_freestream, normal)
    c_squared_freestream = gamma * p_freestream / rho_freestream
    c_freestream = sqrt(c_squared_freestream)

    # Supersonic outflow / inflow shortcuts: Carlson (2011), Eqs. (12)-(13).
    if v_normal_freestream > c_freestream
        return u_inner
    elseif v_normal_freestream <= -c_freestream
        return u_freestream
    end

    # Interior normal velocity and speed of sound: Carlson (2011), Eq. (9).
    rho_inner, v_inner, p_inner = density_velocity_pressure(u_inner, equations)
    v_normal_inner = dot(v_inner, normal)
    c_squared_inner = gamma * p_inner / rho_inner
    c_inner = sqrt(c_squared_inner)

    # Combine outgoing R+ from the interior and incoming R- from the free stream
    # (Carlson (2011), Eqs. (8) and (14)). Group the terms to avoid cancellation
    # of the acoustic contributions at low Mach numbers.
    v_normal = (0.5f0 * (v_normal_inner + v_normal_freestream) +
                (c_inner - c_freestream) * equations.inv_gamma_minus_one)
    c = (0.5f0 * (c_inner + c_freestream) +
         0.25f0 * (gamma - 1) * (v_normal_inner - v_normal_freestream))

    # Select reference state for tangential velocity and entropy:
    # interior at outflow, free stream at inflow (Carlson (2011), Eqs. (15)-(16)).
    if v_normal_freestream > 0
        rho_ref, v_ref, v_normal_ref, c_squared_ref = (rho_inner, v_inner,
                                                       v_normal_inner, c_squared_inner)
    else
        rho_ref, v_ref, v_normal_ref, c_squared_ref = (rho_freestream, v_freestream,
                                                       v_normal_freestream,
                                                       c_squared_freestream)
    end

    # Reconstruct boundary velocity, density, and pressure (Carlson (2011), Eqs. (15)-(18)).
    # The entropy function s = p / rho^gamma = c^2 / (gamma * rho^(gamma - 1)) is advected
    # with the normal velocity and hence taken from the upwind reference state, s_b = s_ref.
    # Solving s_b = c^2 / (gamma * rho_b^(gamma - 1)) for rho_b yields
    # rho_b = rho_ref * (c^2 / c_ref^2)^(1 / (gamma - 1)).
    v = v_ref + (v_normal - v_normal_ref) * normal
    c_squared = c^2
    rho = rho_ref * (c_squared / c_squared_ref)^equations.inv_gamma_minus_one
    p = rho * c_squared / gamma
    return prim2cons(SVector(rho, v..., p), equations)
end

# Density, velocity vector, and pressure of the conservative state `u`, used by
# `far_field_state`
@inline function density_velocity_pressure(u,
                                           equations::AbstractCompressibleEulerEquations)
    prim = cons2prim(u, equations)
    rho = prim[1]
    v = SVector(ntuple(i -> prim[i + 1], Val(ndims(equations))))
    p = prim[ndims(equations) + 2]
    return rho, v, p
end
end # @muladd

include("compressible_euler_1d.jl")
include("compressible_euler_2d.jl")
include("compressible_euler_3d.jl")
