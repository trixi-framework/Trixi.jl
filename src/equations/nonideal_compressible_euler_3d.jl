# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

@doc raw"""
    NonIdealCompressibleEulerEquations3D(equation_of_state)

The compressible Euler equations
```math
\frac{\partial}{\partial t}
\begin{pmatrix}
    \rho \\ \rho v_1 \\ \rho v_2 \\ \rho v_3 \\ \rho e_{\text{total}}
\end{pmatrix}
+
\frac{\partial}{\partial x}
\begin{pmatrix}
 \rho v_1 \\ \rho v_1^2 + p \\ \rho v_1 v_2 \\ \rho v_1 v_3 \\ (\rho e_{\text{total}} + p) v_1
\end{pmatrix}
+
\frac{\partial}{\partial y}
\begin{pmatrix}
\rho v_2 \\ \rho v_1 v_2 \\ \rho v_2^2 + p \\ \rho v_2 v_3 \\ (\rho e_{\text{total}} + p) v_2
\end{pmatrix}
+
\frac{\partial}{\partial z}
\begin{pmatrix}
\rho v_3 \\ \rho v_1 v_3 \\ \rho v_2 v_3 \\ \rho v_3^2 + p \\ (\rho e_{\text{total}} + p) v_3
\end{pmatrix}
=
\begin{pmatrix}
    0 \\ 0 \\ 0 \\ 0 \\ 0
\end{pmatrix}
```
for a gas with pressure ``p`` specified by some equation of state in three space dimensions.

Here, ``\rho`` is the density, ``v_1``, ``v_2``, ``v_3`` the velocities, ``e_{\text{total}}``
the specific total energy, and the pressure ``p`` is given in terms of specific volume ``V = 1/\rho``
and temperature ``T`` by some user-specified equation of state (EOS) (see [`pressure(V, T, eos::IdealGas)`](@ref),
[`pressure(V, T, eos::VanDerWaals)`](@ref)) as
```math
p = p(V, T)
```

Similarly, the specific internal energy is specified by `e_{\text{internal}} = energy_internal_specific(V, T, eos)`, see
[`energy_internal_specific(V, T, eos::IdealGas)`](@ref), [`energy_internal_specific(V, T, eos::VanDerWaals)`](@ref).

Note that this implementation also assumes a mass basis, so molar weight is not taken into account when calculating
specific volume.
"""
struct NonIdealCompressibleEulerEquations3D{EoS <: AbstractEquationOfState} <:
       AbstractNonIdealCompressibleEulerEquations{3, 5}
    equation_of_state::EoS
end

function Base.similar(equations::NonIdealCompressibleEulerEquations3D,
                      ::Type{NewRealT}) where {NewRealT}
    return NonIdealCompressibleEulerEquations3D(similar(equations.equation_of_state,
                                                        NewRealT))
end

function varnames(::typeof(cons2cons), ::NonIdealCompressibleEulerEquations3D)
    return ("rho", "rho_v1", "rho_v2", "rho_v3", "rho_e_total")
end

@inline function cons2prim(u, equations::NonIdealCompressibleEulerEquations3D)
    eos = equations.equation_of_state
    rho = u[1]
    V, v1, v2, v3, T = cons2thermo(u, equations)
    return SVector(rho, v1, v2, v3, pressure(V, T, eos))
end

function varnames(::typeof(cons2prim), ::NonIdealCompressibleEulerEquations3D)
    return ("rho", "v1", "v2", "v3", "p")
end

function varnames(::typeof(cons2thermo), ::NonIdealCompressibleEulerEquations3D)
    return ("V", "v1", "v2", "v3", "T")
end

# Calculate flux for a single point
@inline function flux(u, orientation::Integer,
                      equations::NonIdealCompressibleEulerEquations3D)
    eos = equations.equation_of_state

    _, rho_v1, rho_v2, rho_v3, rho_e_total = u
    V, v1, v2, v3, T = cons2thermo(u, equations)
    p = pressure(V, T, eos)

    if orientation == 1
        f1 = rho_v1
        f2 = rho_v1 * v1 + p
        f3 = rho_v1 * v2
        f4 = rho_v1 * v3
        f5 = (rho_e_total + p) * v1
    elseif orientation == 2
        f1 = rho_v2
        f2 = rho_v2 * v1
        f3 = rho_v2 * v2 + p
        f4 = rho_v2 * v3
        f5 = (rho_e_total + p) * v2
    else # if orientation == 3
        f1 = rho_v3
        f2 = rho_v3 * v1
        f3 = rho_v3 * v2
        f4 = rho_v3 * v3 + p
        f5 = (rho_e_total + p) * v3
    end
    return SVector(f1, f2, f3, f4, f5)
end

# Calculate 3D flux for a single point
@inline function flux(u, normal_direction::AbstractVector,
                      equations::NonIdealCompressibleEulerEquations3D)
    eos = equations.equation_of_state

    rho = first(u)
    rho_e_total = last(u)
    V, v1, v2, v3, T = cons2thermo(u, equations)
    p = pressure(V, T, eos)

    v_normal = v1 * normal_direction[1] + v2 * normal_direction[2] +
               v3 * normal_direction[3]
    rho_v_normal = rho * v_normal

    f1 = rho_v_normal
    f2 = rho_v_normal * v1 + p * normal_direction[1]
    f3 = rho_v_normal * v2 + p * normal_direction[2]
    f4 = rho_v_normal * v3 + p * normal_direction[3]
    f5 = (rho_e_total + p) * v_normal
    return SVector(f1, f2, f3, f4, f5)
end

"""
    boundary_condition_slip_wall(u_inner, orientation, direction, x, t,
                                 surface_flux_function, equations::NonIdealCompressibleEulerEquations3D)

Should be used together with [`TreeMesh`](@ref).
"""
@inline function boundary_condition_slip_wall(u_inner, orientation,
                                              direction, x, t,
                                              surface_flux_function,
                                              equations::NonIdealCompressibleEulerEquations3D)
    # get the appropriate normal vector from the orientation
    RealT = eltype(u_inner)
    if orientation == 1
        normal_direction = SVector(one(RealT), zero(RealT), zero(RealT))
    elseif orientation == 2
        normal_direction = SVector(zero(RealT), one(RealT), zero(RealT))
    else # orientation == 3
        normal_direction = SVector(zero(RealT), zero(RealT), one(RealT))
    end

    # compute and return the flux using `boundary_condition_slip_wall` routine below
    return boundary_condition_slip_wall(u_inner, normal_direction,
                                        x, t, surface_flux_function, equations)
end

"""
    boundary_condition_slip_wall(u_inner, normal_direction, x, t, surface_flux_function,
                                 equations::NonIdealCompressibleEulerEquations3D)

Determine the boundary numerical surface flux for a slip wall condition.
Imposes a zero normal velocity at the wall.
Density is taken from the internal solution state.

Should be used together with [`P4estMesh`](@ref) or [`T8codeMesh`](@ref).
"""
@inline function boundary_condition_slip_wall(u_inner, normal_direction::AbstractVector,
                                              x, t, surface_flux_function,
                                              equations::NonIdealCompressibleEulerEquations3D)
    p = pressure(u_inner, equations)

    # For the slip wall we directly set the flux as the normal velocity is zero
    return SVector(0,
                   p * normal_direction[1],
                   p * normal_direction[2],
                   p * normal_direction[3],
                   0)
end

"""
    boundary_condition_slip_wall(u_inner, normal_direction, direction, x, t,
                                 surface_flux_function, equations::NonIdealCompressibleEulerEquations3D)

Should be used together with [`StructuredMesh`](@ref).
"""
@inline function boundary_condition_slip_wall(u_inner, normal_direction::AbstractVector,
                                              direction, x, t,
                                              surface_flux_function,
                                              equations::NonIdealCompressibleEulerEquations3D)
    # flip sign of normal to make it outward pointing, then flip the sign of the normal flux back
    # to be inward pointing on the -x, -y, and -z sides due to the orientation convention
    # used by StructuredMesh
    if isodd(direction)
        boundary_flux = -boundary_condition_slip_wall(u_inner, -normal_direction,
                                                      x, t, surface_flux_function,
                                                      equations)
    else
        boundary_flux = boundary_condition_slip_wall(u_inner, normal_direction,
                                                     x, t, surface_flux_function,
                                                     equations)
    end

    return boundary_flux
end

"""
    flux_terashima_etal(u_ll, u_rr, orientation_or_normal_direction,
                        equations::NonIdealCompressibleEulerEquations3D)

Approximately pressure equilibrium conserving (APEC) flux.

- H. Terashima, N. Ly, M. Ihme (2025)
  Approximately pressure-equilibrium-preserving scheme for fully conservative simulations of
  compressible multi-species and real-fluid interfacial flows
  [DOI: 10.1016/j.jcp.2024.113701](https://doi.org/10.1016/j.jcp.2024.113701)
"""
@inline function flux_terashima_etal(u_ll, u_rr, orientation::Int,
                                     equations::NonIdealCompressibleEulerEquations3D)
    eos = equations.equation_of_state
    V_ll, v1_ll, v2_ll, v3_ll, T_ll = cons2thermo(u_ll, equations)
    V_rr, v1_rr, v2_rr, v3_rr, T_rr = cons2thermo(u_rr, equations)

    rho_ll = u_ll[1]
    rho_rr = u_rr[1]
    rho_e_internal_ll = energy_internal(u_ll, equations)
    rho_e_internal_rr = energy_internal(u_rr, equations)
    p_ll = pressure(V_ll, T_ll, eos)
    p_rr = pressure(V_rr, T_rr, eos)

    rho_avg = 0.5f0 * (rho_ll + rho_rr)
    v1_avg = 0.5f0 * (v1_ll + v1_rr)
    v2_avg = 0.5f0 * (v2_ll + v2_rr)
    v3_avg = 0.5f0 * (v3_ll + v3_rr)
    p_avg = 0.5f0 * (p_ll + p_rr)
    rho_e_internal_avg = 0.5f0 * (rho_e_internal_ll + rho_e_internal_rr)

    # chain rule from Terashima
    drho_e_internal_drho_p_ll = drho_e_internal_drho_at_const_p(V_ll, T_ll, eos)
    drho_e_internal_drho_p_rr = drho_e_internal_drho_at_const_p(V_rr, T_rr, eos)
    rho_e_internal_avg_corrected = (rho_e_internal_avg -
                                    0.25f0 *
                                    (drho_e_internal_drho_p_rr -
                                     drho_e_internal_drho_p_ll) *
                                    (rho_rr - rho_ll))
    e_kinetic_avg = 0.5f0 * ((v1_ll * v1_rr) + (v2_ll * v2_rr) + (v3_ll * v3_rr))

    if orientation == 1
        p_v_avg = 0.5f0 * (p_ll * v1_rr + p_rr * v1_ll)
        f_rho = rho_avg * v1_avg
        f_rho_v1 = f_rho * v1_avg + p_avg
        f_rho_v2 = f_rho * v2_avg
        f_rho_v3 = f_rho * v3_avg
        f_rho_e_total = (rho_e_internal_avg_corrected + rho_avg * e_kinetic_avg) *
                        v1_avg + p_v_avg
    elseif orientation == 2
        p_v_avg = 0.5f0 * (p_ll * v2_rr + p_rr * v2_ll)
        f_rho = rho_avg * v2_avg
        f_rho_v1 = f_rho * v1_avg
        f_rho_v2 = f_rho * v2_avg + p_avg
        f_rho_v3 = f_rho * v3_avg
        f_rho_e_total = (rho_e_internal_avg_corrected + rho_avg * e_kinetic_avg) *
                        v2_avg + p_v_avg
    else # if orientation == 3
        p_v_avg = 0.5f0 * (p_ll * v3_rr + p_rr * v3_ll)
        f_rho = rho_avg * v3_avg
        f_rho_v1 = f_rho * v1_avg
        f_rho_v2 = f_rho * v2_avg
        f_rho_v3 = f_rho * v3_avg + p_avg
        f_rho_e_total = (rho_e_internal_avg_corrected + rho_avg * e_kinetic_avg) *
                        v3_avg + p_v_avg
    end

    return SVector(f_rho, f_rho_v1, f_rho_v2, f_rho_v3, f_rho_e_total)
end

@inline function flux_terashima_etal(u_ll, u_rr, normal_direction::AbstractVector,
                                     equations::NonIdealCompressibleEulerEquations3D)
    eos = equations.equation_of_state
    V_ll, v1_ll, v2_ll, v3_ll, T_ll = cons2thermo(u_ll, equations)
    V_rr, v1_rr, v2_rr, v3_rr, T_rr = cons2thermo(u_rr, equations)

    rho_ll = u_ll[1]
    rho_rr = u_rr[1]
    rho_e_internal_ll = energy_internal(u_ll, equations)
    rho_e_internal_rr = energy_internal(u_rr, equations)
    p_ll = pressure(V_ll, T_ll, eos)
    p_rr = pressure(V_rr, T_rr, eos)

    v_dot_n_ll = v1_ll * normal_direction[1] + v2_ll * normal_direction[2] +
                 v3_ll * normal_direction[3]
    v_dot_n_rr = v1_rr * normal_direction[1] + v2_rr * normal_direction[2] +
                 v3_rr * normal_direction[3]
    v_dot_n_avg = 0.5f0 * (v_dot_n_ll + v_dot_n_rr)

    rho_avg = 0.5f0 * (rho_ll + rho_rr)
    v1_avg = 0.5f0 * (v1_ll + v1_rr)
    v2_avg = 0.5f0 * (v2_ll + v2_rr)
    v3_avg = 0.5f0 * (v3_ll + v3_rr)
    p_avg = 0.5f0 * (p_ll + p_rr)
    rho_e_internal_avg = 0.5f0 * (rho_e_internal_ll + rho_e_internal_rr)
    p_v_dot_n_avg = 0.5f0 * (p_ll * v_dot_n_rr + p_rr * v_dot_n_ll)

    # chain rule from Terashima
    drho_e_internal_drho_p_ll = drho_e_internal_drho_at_const_p(V_ll, T_ll, eos)
    drho_e_internal_drho_p_rr = drho_e_internal_drho_at_const_p(V_rr, T_rr, eos)
    rho_e_internal_avg_corrected = (rho_e_internal_avg -
                                    0.25f0 *
                                    (drho_e_internal_drho_p_rr -
                                     drho_e_internal_drho_p_ll) *
                                    (rho_rr - rho_ll))

    e_kinetic_avg = 0.5f0 * ((v1_ll * v1_rr) + (v2_ll * v2_rr) + (v3_ll * v3_rr))

    f_rho = rho_avg * v_dot_n_avg
    f_rho_v1 = f_rho * v1_avg + p_avg * normal_direction[1]
    f_rho_v2 = f_rho * v2_avg + p_avg * normal_direction[2]
    f_rho_v3 = f_rho * v3_avg + p_avg * normal_direction[3]
    f_rho_e_total = (rho_e_internal_avg_corrected + rho_avg * e_kinetic_avg) *
                    v_dot_n_avg +
                    p_v_dot_n_avg
    return SVector(f_rho, f_rho_v1, f_rho_v2, f_rho_v3, f_rho_e_total)
end

"""
    flux_central_terashima_etal(u_ll, u_rr, orientation_or_normal_direction,
                                equations::NonIdealCompressibleEulerEquations3D)

A version of the central flux which uses the approximately pressure equilibrium conserving
(APEC) internal energy correction.

- H. Terashima, N. Ly, M. Ihme (2025)
  Approximately pressure-equilibrium-preserving scheme for fully conservative simulations of
  compressible multi-species and real-fluid interfacial flows
  [DOI: 10.1016/j.jcp.2024.113701](https://doi.org/10.1016/j.jcp.2024.113701)
"""
@inline function flux_central_terashima_etal(u_ll, u_rr, orientation::Int,
                                             equations::NonIdealCompressibleEulerEquations3D)
    eos = equations.equation_of_state
    V_ll, v1_ll, v2_ll, v3_ll, T_ll = cons2thermo(u_ll, equations)
    V_rr, v1_rr, v2_rr, v3_rr, T_rr = cons2thermo(u_rr, equations)

    rho_ll, rho_v1_ll, rho_v2_ll, rho_v3_ll, rho_e_total_ll = u_ll
    rho_rr, rho_v1_rr, rho_v2_rr, rho_v3_rr, rho_e_total_rr = u_rr
    rho_e_internal_ll = energy_internal(u_ll, equations)
    rho_e_internal_rr = energy_internal(u_rr, equations)
    p_ll = pressure(V_ll, T_ll, eos)
    p_rr = pressure(V_rr, T_rr, eos)

    p_avg = 0.5f0 * (p_ll + p_rr)
    rho_e_internal_avg = 0.5f0 * (rho_e_internal_ll + rho_e_internal_rr)

    # chain rule from Terashima
    drho_e_internal_drho_p_ll = drho_e_internal_drho_at_const_p(V_ll, T_ll, eos)
    drho_e_internal_drho_p_rr = drho_e_internal_drho_at_const_p(V_rr, T_rr, eos)
    rho_e_internal_avg_corrected = (rho_e_internal_avg -
                                    0.25f0 *
                                    (drho_e_internal_drho_p_rr -
                                     drho_e_internal_drho_p_ll) *
                                    (rho_rr - rho_ll))

    # calculate internal energy (with APEC correction) and kinetic energy
    # contributions separately in energy equation
    e_kinetic_ll = 0.5f0 * (v1_ll^2 + v2_ll^2 + v3_ll^2)
    e_kinetic_rr = 0.5f0 * (v1_rr^2 + v2_rr^2 + v3_rr^2)

    if orientation == 1
        v1_avg = 0.5f0 * (v1_ll + v1_rr)
        f_rho = 0.5f0 * (rho_v1_ll + rho_v1_rr)
        f_rho_v1 = 0.5f0 * (rho_v1_ll * v1_ll + rho_v1_rr * v1_rr) + p_avg
        f_rho_v2 = 0.5f0 * (rho_v1_ll * v2_ll + rho_v1_rr * v2_rr)
        f_rho_v3 = 0.5f0 * (rho_v1_ll * v3_ll + rho_v1_rr * v3_rr)
        f_rho_e_total = rho_e_internal_avg_corrected * v1_avg +
                        0.5f0 * (rho_v1_ll * e_kinetic_ll + rho_v1_rr * e_kinetic_rr) +
                        0.5f0 * (p_ll * v1_ll + p_rr * v1_rr)
    elseif orientation == 2
        v2_avg = 0.5f0 * (v2_ll + v2_rr)
        f_rho = 0.5f0 * (rho_v2_ll + rho_v2_rr)
        f_rho_v1 = 0.5f0 * (rho_v2_ll * v1_ll + rho_v2_rr * v1_rr)
        f_rho_v2 = 0.5f0 * (rho_v2_ll * v2_ll + rho_v2_rr * v2_rr) + p_avg
        f_rho_v3 = 0.5f0 * (rho_v2_ll * v3_ll + rho_v2_rr * v3_rr)
        f_rho_e_total = rho_e_internal_avg_corrected * v2_avg +
                        0.5f0 * (rho_v2_ll * e_kinetic_ll + rho_v2_rr * e_kinetic_rr) +
                        0.5f0 * (p_ll * v2_ll + p_rr * v2_rr)
    else # if orientation == 3
        v3_avg = 0.5f0 * (v3_ll + v3_rr)
        f_rho = 0.5f0 * (rho_v3_ll + rho_v3_rr)
        f_rho_v1 = 0.5f0 * (rho_v3_ll * v1_ll + rho_v3_rr * v1_rr)
        f_rho_v2 = 0.5f0 * (rho_v3_ll * v2_ll + rho_v3_rr * v2_rr)
        f_rho_v3 = 0.5f0 * (rho_v3_ll * v3_ll + rho_v3_rr * v3_rr) + p_avg
        f_rho_e_total = rho_e_internal_avg_corrected * v3_avg +
                        0.5f0 * (rho_v3_ll * e_kinetic_ll + rho_v3_rr * e_kinetic_rr) +
                        0.5f0 * (p_ll * v3_ll + p_rr * v3_rr)
    end

    return SVector(f_rho, f_rho_v1, f_rho_v2, f_rho_v3, f_rho_e_total)
end

@inline function flux_central_terashima_etal(u_ll, u_rr,
                                             normal_direction::AbstractVector,
                                             equations::NonIdealCompressibleEulerEquations3D)
    eos = equations.equation_of_state
    V_ll, v1_ll, v2_ll, v3_ll, T_ll = cons2thermo(u_ll, equations)
    V_rr, v1_rr, v2_rr, v3_rr, T_rr = cons2thermo(u_rr, equations)

    rho_ll = u_ll[1]
    rho_rr = u_rr[1]
    rho_e_internal_ll = energy_internal(u_ll, equations)
    rho_e_internal_rr = energy_internal(u_rr, equations)
    p_ll = pressure(V_ll, T_ll, eos)
    p_rr = pressure(V_rr, T_rr, eos)

    v_dot_n_ll = v1_ll * normal_direction[1] + v2_ll * normal_direction[2] +
                 v3_ll * normal_direction[3]
    v_dot_n_rr = v1_rr * normal_direction[1] + v2_rr * normal_direction[2] +
                 v3_rr * normal_direction[3]
    v_dot_n_avg = 0.5f0 * (v_dot_n_ll + v_dot_n_rr)

    p_avg = 0.5f0 * (p_ll + p_rr)
    rho_e_internal_avg = 0.5f0 * (rho_e_internal_ll + rho_e_internal_rr)

    # chain rule from Terashima
    drho_e_internal_drho_p_ll = drho_e_internal_drho_at_const_p(V_ll, T_ll, eos)
    drho_e_internal_drho_p_rr = drho_e_internal_drho_at_const_p(V_rr, T_rr, eos)
    rho_e_internal_avg_corrected = (rho_e_internal_avg -
                                    0.25f0 *
                                    (drho_e_internal_drho_p_rr -
                                     drho_e_internal_drho_p_ll) *
                                    (rho_rr - rho_ll))

    # calculate internal energy (with APEC correction) and kinetic energy
    # contributions separately in energy equation
    e_kinetic_ll = 0.5f0 * (v1_ll^2 + v2_ll^2 + v3_ll^2)
    e_kinetic_rr = 0.5f0 * (v1_rr^2 + v2_rr^2 + v3_rr^2)

    rho_v_dot_n_ll = rho_ll * v_dot_n_ll
    rho_v_dot_n_rr = rho_rr * v_dot_n_rr
    f_rho = 0.5f0 * (rho_v_dot_n_ll + rho_v_dot_n_rr)
    f_rho_v1 = 0.5f0 * (rho_v_dot_n_ll * v1_ll + rho_v_dot_n_rr * v1_rr) +
               p_avg * normal_direction[1]
    f_rho_v2 = 0.5f0 * (rho_v_dot_n_ll * v2_ll + rho_v_dot_n_rr * v2_rr) +
               p_avg * normal_direction[2]
    f_rho_v3 = 0.5f0 * (rho_v_dot_n_ll * v3_ll + rho_v_dot_n_rr * v3_rr) +
               p_avg * normal_direction[3]
    f_rho_e_total = rho_e_internal_avg_corrected * v_dot_n_avg +
                    0.5f0 *
                    (rho_v_dot_n_ll * e_kinetic_ll + rho_v_dot_n_rr * e_kinetic_rr) +
                    0.5f0 * (p_ll * v_dot_n_ll + p_rr * v_dot_n_rr)
    return SVector(f_rho, f_rho_v1, f_rho_v2, f_rho_v3, f_rho_e_total)
end

# Less "cautious", i.e., less overestimating `λ_max` compared to `max_abs_speed_naive`
@inline function max_abs_speed(u_ll, u_rr, orientation::Integer,
                               equations::NonIdealCompressibleEulerEquations3D)
    V_ll, v1_ll, v2_ll, v3_ll, T_ll = cons2thermo(u_ll, equations)
    V_rr, v1_rr, v2_rr, v3_rr, T_rr = cons2thermo(u_rr, equations)

    # Get the velocity value in the appropriate direction
    if orientation == 1
        v_ll = v1_ll
        v_rr = v1_rr
    elseif orientation == 2
        v_ll = v2_ll
        v_rr = v2_rr
    else # orientation == 3
        v_ll = v3_ll
        v_rr = v3_rr
    end
    v_mag_ll = abs(v_ll)
    v_mag_rr = abs(v_rr)

    # Calculate primitive variables and speed of sound
    eos = equations.equation_of_state
    c_ll = speed_of_sound(V_ll, T_ll, eos)
    c_rr = speed_of_sound(V_rr, T_rr, eos)

    return max(v_mag_ll + c_ll, v_mag_rr + c_rr)
end

@inline function max_abs_speed(u_ll, u_rr, normal_direction::AbstractVector,
                               equations::NonIdealCompressibleEulerEquations3D)
    V_ll, v1_ll, v2_ll, v3_ll, T_ll = cons2thermo(u_ll, equations)
    V_rr, v1_rr, v2_rr, v3_rr, T_rr = cons2thermo(u_rr, equations)

    # Calculate normal velocities and sound speeds
    # left
    v_ll = (v1_ll * normal_direction[1] +
            v2_ll * normal_direction[2] +
            v3_ll * normal_direction[3])

    # right
    v_rr = (v1_rr * normal_direction[1] +
            v2_rr * normal_direction[2] +
            v3_rr * normal_direction[3])

    # Calculate primitive variables and speed of sound
    eos = equations.equation_of_state
    c_ll = speed_of_sound(V_ll, T_ll, eos)
    c_rr = speed_of_sound(V_rr, T_rr, eos)

    norm_ = norm(normal_direction)
    return max(abs(v_ll) + c_ll * norm_,
               abs(v_rr) + c_rr * norm_)
end

# More refined estimates for minimum and maximum wave speeds for HLL-type fluxes
@inline function min_max_speed_davis(u_ll, u_rr, orientation::Integer,
                                     equations::NonIdealCompressibleEulerEquations3D)
    V_ll, v1_ll, v2_ll, v3_ll, T_ll = cons2thermo(u_ll, equations)
    V_rr, v1_rr, v2_rr, v3_rr, T_rr = cons2thermo(u_rr, equations)

    # Calculate primitive variables and speed of sound
    eos = equations.equation_of_state
    c_ll = speed_of_sound(V_ll, T_ll, eos)
    c_rr = speed_of_sound(V_rr, T_rr, eos)

    if orientation == 1 # x-direction
        λ_min = min(v1_ll - c_ll, v1_rr - c_rr)
        λ_max = max(v1_ll + c_ll, v1_rr + c_rr)
    elseif orientation == 2 # y-direction
        λ_min = min(v2_ll - c_ll, v2_rr - c_rr)
        λ_max = max(v2_ll + c_ll, v2_rr + c_rr)
    else # z-direction
        λ_min = min(v3_ll - c_ll, v3_rr - c_rr)
        λ_max = max(v3_ll + c_ll, v3_rr + c_rr)
    end

    return λ_min, λ_max
end

# More refined estimates for minimum and maximum wave speeds for HLL-type fluxes
@inline function min_max_speed_davis(u_ll, u_rr, normal_direction::AbstractVector,
                                     equations::NonIdealCompressibleEulerEquations3D)
    V_ll, v1_ll, v2_ll, v3_ll, T_ll = cons2thermo(u_ll, equations)
    V_rr, v1_rr, v2_rr, v3_rr, T_rr = cons2thermo(u_rr, equations)

    norm_ = norm(normal_direction)

    # Calculate primitive variables and speed of sound
    eos = equations.equation_of_state
    c_ll = speed_of_sound(V_ll, T_ll, eos) * norm_
    c_rr = speed_of_sound(V_rr, T_rr, eos) * norm_

    v_normal_ll = v1_ll * normal_direction[1] + v2_ll * normal_direction[2] +
                  v3_ll * normal_direction[3]
    v_normal_rr = v1_rr * normal_direction[1] + v2_rr * normal_direction[2] +
                  v3_rr * normal_direction[3]

    # The v_normals are already scaled by the norm
    λ_min = min(v_normal_ll - c_ll, v_normal_rr - c_rr)
    λ_max = max(v_normal_ll + c_ll, v_normal_rr + c_rr)

    return λ_min, λ_max
end

@inline function max_abs_speeds(u, equations::NonIdealCompressibleEulerEquations3D)
    V, v1, v2, v3, T = cons2thermo(u, equations)

    # Calculate primitive variables and speed of sound
    eos = equations.equation_of_state
    c = speed_of_sound(V, T, eos)

    return (abs(v1) + c, abs(v2) + c, abs(v3) + c)
end

@inline function cons2thermo(u, equations::NonIdealCompressibleEulerEquations3D)
    eos = equations.equation_of_state
    rho, rho_v1, rho_v2, rho_v3, rho_e_total = u

    V = inv(rho)
    v1 = rho_v1 * V
    v2 = rho_v2 * V
    v3 = rho_v3 * V
    e_internal = energy_internal(u, equations) * V
    T = temperature(V, e_internal, eos)

    return SVector(V, v1, v2, v3, T)
end

# Convert conservative variables to entropy
@inline function cons2entropy(u, equations::NonIdealCompressibleEulerEquations3D)
    V, v1, v2, v3, T = cons2thermo(u, equations)
    eos = equations.equation_of_state
    gibbs = gibbs_free_energy(V, T, eos)
    return inv(T) * SVector(gibbs - 0.5f0 * (v1^2 + v2^2 + v3^2), v1, v2, v3, -1)
end

# Convert thermodynamic variables `V, v1, v2, v3, T` to conservative variables
@inline function thermo2cons(thermo, equations::NonIdealCompressibleEulerEquations3D)
    eos = equations.equation_of_state
    V, v1, v2, v3, T = thermo
    rho = inv(V)
    rho_v1 = rho * v1
    rho_v2 = rho * v2
    rho_v3 = rho * v3
    e_internal = energy_internal_specific(V, T, eos)
    rho_e_total = rho * e_internal + 0.5f0 * (rho_v1 * v1 + rho_v2 * v2 + rho_v3 * v3)
    return SVector(rho, rho_v1, rho_v2, rho_v3, rho_e_total)
end

@inline function velocity(u, orientation::Int,
                          equations::NonIdealCompressibleEulerEquations3D)
    rho = u[1]
    if orientation == 1
        v1 = u[2] / rho
        return v1
    elseif orientation == 2
        v2 = u[3] / rho
        return v2
    else # if orientation == 3
        v3 = u[4] / rho
        return v3
    end
end

@inline function velocity(u, equations::NonIdealCompressibleEulerEquations3D)
    rho = u[1]
    v1 = u[2] / rho
    v2 = u[3] / rho
    v3 = u[4] / rho
    return SVector(v1, v2, v3)
end

@inline function energy_internal(u,
                                 equations::NonIdealCompressibleEulerEquations3D)
    rho, rho_v1, rho_v2, rho_v3, rho_e_total = u
    rho_e_internal = rho_e_total - 0.5f0 * (rho_v1^2 + rho_v2^2 + rho_v3^2) / rho
    return rho_e_internal
end

@inline function entropy_potential(u, orientation::Int,
                                   equations::NonIdealCompressibleEulerEquations3D)
    eos = equations.equation_of_state
    V, v1, v2, v3, T = cons2thermo(u, equations)
    p = pressure(V, T, eos)
    if orientation == 1
        return p * v1 / T
    elseif orientation == 2
        return p * v2 / T
    else # if orientation == 3
        return p * v3 / T
    end
end

@inline function entropy_potential(u, normal_direction,
                                   equations::NonIdealCompressibleEulerEquations3D)
    eos = equations.equation_of_state
    V, v1, v2, v3, T = cons2thermo(u, equations)
    v_normal = v1 * normal_direction[1] + v2 * normal_direction[2] +
               v3 * normal_direction[3]
    p = pressure(V, T, eos)
    return p * v_normal / T
end
end # @muladd
