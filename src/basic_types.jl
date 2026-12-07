# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin
#! format: noindent

# abstract supertype of specific semidiscretizations such as
# - SemidiscretizationHyperbolic for hyperbolic conservation laws
# - SemidiscretizationEulerGravity for Euler with self-gravity
abstract type AbstractSemidiscretization end

"""
    AbstractEquations{NDIMS, NVARS}

An abstract supertype of specific equations such as the compressible Euler equations.
The type parameters encode the number of spatial dimensions (`NDIMS`) and the
number of primary variables (`NVARS`) of the physics model.
"""
abstract type AbstractEquations{NDIMS, NVARS} end

"""
    AbstractMesh{NDIMS}

An abstract supertype of specific mesh types such as `TreeMesh` or `StructuredMesh`.
The type parameters encode the number of spatial dimensions (`NDIMS`).
"""
abstract type AbstractMesh{NDIMS} end

"""
    AbstractTensorProductMesh{NDIMS} <: AbstractMesh{NDIMS}

An abstract supertype of mesh types whose solvers (e.g., [`DGSEM`](@ref),
[`FDSBP`](@ref), and [`BlockFV`](@ref)) store solution data in a tensor-product
layout, i.e., with one index per spatial dimension for the nodes in each
element, such as `u[v, i, j, element]` in 2D.
Examples are:
- [`TreeMesh`](@ref)
- [`StructuredMesh`](@ref)
- [`UnstructuredMesh2D`](@ref)
- [`P4estMesh`](@ref)
- [`T8codeMesh`](@ref)

!!! note
    The term "tensor product" refers to this data layout, not only to the element shapes:
    A [`DGMultiMesh`](@ref) is *not* an `AbstractTensorProductMesh`,
    even if it consists of quadrilateral or hexahedral elements.
"""
abstract type AbstractTensorProductMesh{NDIMS} <: AbstractMesh{NDIMS} end

# abstract supertype of specific SBP bases such as a Lobatto-Legendre nodal basis
abstract type AbstractBasisSBP{RealT <: Real} end

# abstract supertype of mortar methods, e.g. using L² projections
abstract type AbstractMortar{RealT <: Real} end

# abstract supertype of mortar methods using L² projection
# which will be specialized for different SBP bases
abstract type AbstractMortarL2{RealT <: Real} <: AbstractMortar{RealT} end

# abstract supertype of functionality related to the analysis of
# numerical solutions, e.g. the calculation of errors
abstract type SolutionAnalyzer{RealT <: Real} end

# Abstract supertype of indicators used for AMR, shock capturing, and
# adaptive volume-integral selection
abstract type AbstractIndicator end

# abstract supertype of grid-transfer methods used for AMR,
# e.g. refinement and coarsening based on L² projections
abstract type AdaptorAMR{RealT <: Real} end

# abstract supertype of AMR grid-transfer operations using L² projections
# which will be specialized for different SBP bases
abstract type AdaptorL2{RealT <: Real} <: AdaptorAMR{RealT} end

# TODO: Taal decide, which abstract types shall be defined here?

struct BoundaryConditionPeriodic end

"""
    boundary_condition_periodic = Trixi.BoundaryConditionPeriodic()

A singleton struct indicating periodic boundary conditions.
"""
const boundary_condition_periodic = BoundaryConditionPeriodic()

function Base.show(io::IO, ::BoundaryConditionPeriodic)
    print(io, "boundary_condition_periodic")
    return nothing
end

struct BoundaryConditionDoNothing end

# This version can be called by hyperbolic solvers on logically Cartesian meshes
@inline function (::BoundaryConditionDoNothing)(u_inner,
                                                orientation_or_normal_direction,
                                                direction::Integer, x, t, surface_flux,
                                                equations)
    return flux(u_inner, orientation_or_normal_direction, equations)
end

# This version can be called by hyperbolic solvers on logically Cartesian meshes
@inline function (::BoundaryConditionDoNothing)(u_inner,
                                                orientation_or_normal_direction,
                                                direction::Integer, x, t,
                                                surface_flux_functions::Tuple,
                                                equations)
    surface_flux_function, nonconservative_flux_function = surface_flux_functions
    return surface_flux_function(u_inner, u_inner,
                                 orientation_or_normal_direction, equations),
           nonconservative_flux_function(u_inner, u_inner,
                                         orientation_or_normal_direction, equations)
end

# This version can be called by hyperbolic solvers on unstructured, curved meshes
@inline function (::BoundaryConditionDoNothing)(u_inner,
                                                outward_direction::AbstractVector,
                                                x, t, surface_flux, equations)
    return flux(u_inner, outward_direction, equations)
end

# Version for equations involving nonconservative fluxes
@inline function (::BoundaryConditionDoNothing)(u_inner,
                                                outward_direction::AbstractVector,
                                                x, t, surface_flux_functions::Tuple,
                                                equations)
    surface_flux_function, nonconservative_flux_function = surface_flux_functions

    return surface_flux_function(u_inner, u_inner, outward_direction, equations),
           nonconservative_flux_function(u_inner, u_inner, outward_direction,
                                         equations)
end

# The versions for equations with auxiliary variables and for parabolic solvers are
# defined in `equations/equations.jl` after the parabolic operator types `Gradient` and
# `Divergence`.

"""
    boundary_condition_do_nothing = Trixi.BoundaryConditionDoNothing()

Imposing no boundary condition just evaluates the flux at the inner state.
This has the effect of extending the domain beyond the boundary with the same solution state as
in the interior.
Also applicable to parabolic equations.
"""
const boundary_condition_do_nothing = BoundaryConditionDoNothing()

function Base.show(io::IO, ::BoundaryConditionDoNothing)
    print(io, "boundary_condition_do_nothing")
    return nothing
end

"""
    NodeIndex

Enumeration describing how the volume node indices of an element are traversed
along one of its faces, e.g., at interfaces, boundaries, and mortars of a
[`P4estMesh`](@ref) or [`T8codeMesh`](@ref), or for a [`BoundaryConditionCoupled`](@ref).
A face is described by a tuple with one entry per spatial dimension, e.g.,
`(NodeIndex.End, NodeIndex.IForward)` in 2D for the right face (`x = +1`) of an element,
with nodes traversed in positive `y`-direction. The possible values are
- `NodeIndex.Begin`: the first node index (fixed along the face)
- `NodeIndex.End`: the last node index (fixed along the face)
- `NodeIndex.IForward`: increasing with the first surface index `i`
- `NodeIndex.IBackward`: decreasing with the first surface index `i`
- `NodeIndex.JForward`: increasing with the second surface index `j` (only in 3D)
- `NodeIndex.JBackward`: decreasing with the second surface index `j` (only in 3D)

The type of the values is `NodeIndex.T`.
"""
@enumx NodeIndex::Int8 Begin End IForward IBackward JForward JBackward
end # @muladd
