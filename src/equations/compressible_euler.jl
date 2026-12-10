# The dimension-dependent types need to be defined before the dimension-independent
# functionality below can be restricted to them
include("compressible_euler_1d.jl")
include("compressible_euler_2d.jl")
include("compressible_euler_3d.jl")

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
                                      equations::Union{CompressibleEulerEquations1D,
                                                       CompressibleEulerEquations2D,
                                                       CompressibleEulerEquations3D})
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
                                      equations::Union{CompressibleEulerEquations2D,
                                                       CompressibleEulerEquations3D})
    normal = normal_direction / norm(normal_direction)
    outward_normal = iseven(direction) ? normal : -normal
    u_freestream = boundary_condition.boundary_value_function(x, t, equations)

    return far_field_state(u_inner, u_freestream, outward_normal, equations)
end

# Exterior state of a `BoundaryConditionFarField` for use with UnstructuredMesh2D,
# P4estMesh, or T8codeMesh. Here, `normal_direction` points outward.
@inline function boundary_outer_state(boundary_condition::BoundaryConditionFarField,
                                      u_inner, normal_direction::AbstractVector, x, t,
                                      equations::Union{CompressibleEulerEquations2D,
                                                       CompressibleEulerEquations3D})
    normal = normal_direction / norm(normal_direction)
    u_freestream = boundary_condition.boundary_value_function(x, t, equations)

    return far_field_state(u_inner, u_freestream, normal, equations)
end
end # @muladd
