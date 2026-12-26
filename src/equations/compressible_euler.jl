# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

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
far-field formulation (as implemented e.g. by SU2's `CEulerSolver::BC_Far_Field`).
See also:
- Antony Jameson and Timothy J. Baker (1983)
  Solution of the Euler Equations for Complex Configurations
  [DOI: 10.2514/6.1983-1929](https://doi.org/10.2514/6.1983-1929)
- Jan-Reneé Carlson (2011)
  Inflow/Outflow Boundary Conditions with Application to FUN3D
  NASA/TM-2011-217181, Section 2.2
  [https://ntrs.nasa.gov/citations/20110022658](https://ntrs.nasa.gov/citations/20110022658)
"""
struct BoundaryConditionFarField{F} <: AbstractBoundaryConditionOuterState
    boundary_value_function::F
end

# @eval due to @muladd
@eval Adapt.@adapt_structure(BoundaryConditionFarField)

# Exterior state of a `BoundaryConditionFarField` for use with TreeMesh or 1D StructuredMesh
@inline function boundary_outer_state(boundary_condition::BoundaryConditionFarField,
                                      u_inner, orientation::Integer, direction, x, t,
                                      equations::AbstractIdealCompressibleEulerEquations)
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
                                      equations::AbstractIdealCompressibleEulerEquations)
    normal = normal_direction / norm(normal_direction)
    outward_normal = iseven(direction) ? normal : -normal
    u_freestream = boundary_condition.boundary_value_function(x, t, equations)

    return far_field_state(u_inner, u_freestream, outward_normal, equations)
end

# Exterior state of a `BoundaryConditionFarField` for use with UnstructuredMesh2D,
# P4estMesh, or T8codeMesh. Here, `normal_direction` points outward.
@inline function boundary_outer_state(boundary_condition::BoundaryConditionFarField,
                                      u_inner, normal_direction::AbstractVector, x, t,
                                      equations::AbstractIdealCompressibleEulerEquations)
    normal = normal_direction / norm(normal_direction)
    u_freestream = boundary_condition.boundary_value_function(x, t, equations)

    return far_field_state(u_inner, u_freestream, normal, equations)
end

# Reconstruct the characteristic far-field boundary state along the unit outward `normal`
# for `BoundaryConditionFarField`.
# Follows Carlson (2011), NASA/TM-2011-217181, Section 2.2, Eqs. (8)-(18), using
# the free-stream normal velocity to determine the supersonic/subsonic and
# inflow/outflow regimes.
@inline function far_field_state(u_inner, u_freestream, normal,
                                 equations::AbstractIdealCompressibleEulerEquations)
    gamma = equations.gamma
    # Free-stream normal velocity and speed of sound: Carlson (2011), Eq. (10).
    rho_freestream, v_freestream, p_freestream = density_velocities_pressure(u_freestream,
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
    rho_inner, v_inner, p_inner = density_velocities_pressure(u_inner, equations)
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

@inline function density_velocities_pressure(u,
                                             equations::AbstractIdealCompressibleEulerEquations{NDIMS}) where {NDIMS}
    prim = cons2prim(u, equations)
    rho = prim[1]
    v = SVector(ntuple(i -> prim[i + 1], Val(NDIMS)))
    p = prim[NDIMS + 2]
    return rho, v, p
end

"""
    BoundaryConditionCharacteristicUpwind(boundary_value_function)

Construct a characteristic upwind boundary condition for `CompressibleEulerEquations`.
The field `boundary_value_function(x, t, equations)` returns the exterior reference state
`u_outer` in conservative variables.

This boundary condition directly evaluates the normal flux linearized around `u_inner`
```math
F_n^*(u_\\text{inner}, u_\\text{outer}) = F_n(u_\\text{inner}) + A_n^-(u_\\text{inner}) (u_\\text{outer} - u_\\text{inner}),
```
where ``A_n^-(u_\\text{inner}) = R \\min(\\Lambda, 0) R^{-1}`` is the incoming part of the
normal flux Jacobian ``A_n = \\partial F_n / \\partial u``. The interior state `u_inner` must
have positive density and pressure.

Since this implementation is aware of the eigenvalues
``(v_n - c, v_n, \\dots, v_n + c)``,
it covers both supersonic inflow/outflow and subsonic inflow/outflow conditions.

## References
- Ralf Hartmann and Tobias Leicht (2014)
  Higher order and adaptive DG methods for compressible flows
  37th Advanced CFD Lecture Series, VKI LS 2014-03, Section 5.6.1, Eq. (201)
  [https://elib.dlr.de/90967](https://elib.dlr.de/90967)
"""
struct BoundaryConditionCharacteristicUpwind{F}
    boundary_value_function::F
end

# @eval due to @muladd
@eval Adapt.@adapt_structure(BoundaryConditionCharacteristicUpwind)

# Characteristic upwind boundary condition for use with TreeMesh or 1D StructuredMesh
@inline function (boundary_condition::BoundaryConditionCharacteristicUpwind)(u_inner,
                                                                             orientation::Integer,
                                                                             direction,
                                                                             x, t,
                                                                             surface_flux_function,
                                                                             equations::AbstractIdealCompressibleEulerEquations)
    RealT = eltype(u_inner)
    sign_normal = iseven(direction) ? one(RealT) : -one(RealT)
    outward_normal = SVector(ntuple(i -> i == orientation ? sign_normal : zero(RealT),
                                    Val(ndims(equations))))
    u_outer = boundary_condition.boundary_value_function(x, t, equations)

    return sign_normal *
           flux_characteristic_upwind(u_inner, u_outer, outward_normal, equations)
end

# Characteristic upwind boundary condition for use with 2D/3D StructuredMesh
@inline function (boundary_condition::BoundaryConditionCharacteristicUpwind)(u_inner,
                                                                             normal_direction::AbstractVector,
                                                                             direction,
                                                                             x, t,
                                                                             surface_flux_function,
                                                                             equations::AbstractIdealCompressibleEulerEquations)
    u_outer = boundary_condition.boundary_value_function(x, t, equations)
    if iseven(direction)
        return flux_characteristic_upwind(u_inner, u_outer, normal_direction, equations)
    else
        return -flux_characteristic_upwind(u_inner, u_outer, -normal_direction,
                                           equations)
    end
end

# Characteristic upwind boundary condition for use with UnstructuredMesh2D, P4estMesh,
# T8codeMesh, or DGMultiMesh. Here, `normal_direction` points outward.
@inline function (boundary_condition::BoundaryConditionCharacteristicUpwind)(u_inner,
                                                                             normal_direction::AbstractVector,
                                                                             x, t,
                                                                             surface_flux_function,
                                                                             equations::AbstractIdealCompressibleEulerEquations)
    u_outer = boundary_condition.boundary_value_function(x, t, equations)

    return flux_characteristic_upwind(u_inner, u_outer, normal_direction, equations)
end

# Evaluate `F_n(u_inner) + A_n^-(u_inner) * (u_outer - u_inner)` along the outward
# (possibly non-unit) `normal_direction`, homogeneous of degree one in `normal_direction`.
@inline function flux_characteristic_upwind(u_inner, u_outer,
                                            normal_direction::AbstractVector,
                                            equations::AbstractIdealCompressibleEulerEquations{NDIMS}) where {NDIMS}
    norm_ = norm(normal_direction)
    normal = normal_direction / norm_

    rho, v, p = density_velocities_pressure(u_inner, equations)
    c_squared = equations.gamma * p / rho
    c = sqrt(c_squared)
    v_normal = dot(v, normal)
    v_squared = dot(v, v)

    # total specific enthalpy `H = (rho_e + p) / rho`
    H = 0.5f0 * v_squared + c_squared * equations.inv_gamma_minus_one

    du = u_outer - u_inner
    drho = du[1]
    dm = SVector(ntuple(i -> du[i + 1], Val(NDIMS)))
    drho_e = du[NDIMS + 2]

    # The following code computes the matrix-vector product
    #
    #     `A_n^-(u_inner) * du = R * min(Lambda, 0) * R^{-1} * du`
    #
    # without forming the eigenvector matrix `R`, its inverse, or `A_n^-`. 
    # We expand `du = u_outer - u_inner` in the eigenvectors `r_k` of `A_n` as 
    # 
    #     `du = sum_k alpha_k * r_k`
    #     
    # then compute the matrix-vector product `A_n^- * du` as
    #
    #    `A_n^- * du = sum_k min(lambda_k, 0) * alpha_k * r_k`.
    # 

    # We first explicitly form the two acoustic eigenvectors `r_minus`, `r_plus` 
    # with eigenvalues `v_normal - c`, `v_normal + c`. 
    dp = (equations.gamma - 1) * (drho_e - dot(v, dm) + 0.5f0 * v_squared * drho)
    rho_dv_normal = dot(dm, normal) - v_normal * drho
    inv_2c_squared = 0.5f0 / c_squared

    alpha_minus = (dp - c * rho_dv_normal) * inv_2c_squared
    alpha_plus = (dp + c * rho_dv_normal) * inv_2c_squared
    r_minus = SVector(one(rho), (v - c * normal)..., H - c * v_normal)
    r_plus = SVector(one(rho), (v + c * normal)..., H + c * v_normal)

    # Since all remaining eigenvectors share the eigenvalue `v_normal`, 
    # only their combined contribution is needed, which turns out to 
    # admit a simple expression `w_zero`
    w_zero = du - alpha_minus * r_minus - alpha_plus * r_plus

    # Finally, the matrix-vector product `A_n^-(u_inner) * (u_outer - u_inner)`
    # is calculated by scaling with the upwind eigenvalues `min(Lambda, 0)`
    lambda_minus = min(v_normal - c, zero(v_normal))
    lambda_zero = min(v_normal, zero(v_normal))
    lambda_plus = min(v_normal + c, zero(v_normal))
    upwind_correction = (lambda_minus * alpha_minus * r_minus +
                         lambda_zero * w_zero +
                         lambda_plus * alpha_plus * r_plus)

    return flux(u_inner, normal_direction, equations) + norm_ * upwind_correction
end
end # @muladd

include("compressible_euler_1d.jl")
include("compressible_euler_2d.jl")
include("compressible_euler_3d.jl")
