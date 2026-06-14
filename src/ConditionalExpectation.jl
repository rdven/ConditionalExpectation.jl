module ConditionalExpectation

using Convex, SCS
using QuadGK
using DataFrames
using Random
using Statistics

include("basis_functions.jl")
include("constraints.jl")
include("regularization.jl")
include("fit.jl")
include("hyperparams.jl")

export ConditionalMeanResult, conditional_mean, ci, LinearConstraint

struct ConditionalMeanResult
    interpolator::BasisFunction
    bootstrap_interpolators::Vector{BasisFunction}
    λ::Float64
end

function (r::ConditionalMeanResult)(x::Real)
    return ev(r.interpolator, x)
end

function (r::ConditionalMeanResult)(X::AbstractVector{<:Real})
    return [ev(r.interpolator, xi) for xi in X]
end

function Base.adjoint(r::ConditionalMeanResult)
    return ConditionalMeanResult(
        deriv(r.interpolator),
        [deriv(b) for b in r.bootstrap_interpolators],
        r.λ
    )
end

function ci(r::ConditionalMeanResult, x::Real, q::Tuple{<:Real,<:Real})
    isempty(r.bootstrap_interpolators) && error("No bootstrap samples available. Set bootstrap > 0.")
    vals = [ev(b, x) for b in r.bootstrap_interpolators]
    return quantile(vals, q[1]), quantile(vals, q[2])
end

function ci(r::ConditionalMeanResult, x::Real, q::Real)
    return ci(r, x, ((1 - q) / 2, (1 + q) / 2))
end

function ci(r::ConditionalMeanResult, X::AbstractVector{<:Real}, q)
    lower = Vector{Float64}(undef, length(X))
    upper = Vector{Float64}(undef, length(X))
    for (i, xi) in enumerate(X)
        lower[i], upper[i] = ci(r, xi, q)
    end
    return lower, upper
end

function _build_interpolator(α::AbstractVector{<:Real}, basis::Vector{<:BasisFunction})
    f = α[1] * basis[1]
    for i in 2:length(basis)
        f = f + α[i] * basis[i]
    end
    return f
end

function _get_support_points(bounds, support_points, support_count, support_strategy, x)
    if !isnothing(support_points)
        return Float64.(sort(support_points))
    end
    count = isnothing(support_count) ? max(10, round(Int, length(x)^(1 / 3))) : support_count
    if support_strategy === :equidistant
        return collect(LinRange(bounds[1], bounds[2], count))
    elseif support_strategy === :quantiles
        return quantile(x, collect(LinRange(0.0, 1.0, count)))
    else
        error("Unknown support_strategy: $support_strategy. Options: :equidistant, :quantiles")
    end
end

function _normalize_method(method::Symbol)
    method === :splines        && return :spline
    method === :steps          && return :step
    method === :polynomials    && return :polynomial
    method === :trigonometrics && return :trigonometric
    method === :periodics      && return :periodic
    return method
end

function _get_basis(method, degree, bounds, knots)
    if method === :polynomial
        return polynomials(degree)
    elseif method === :spline
        return bsplines(knots, degree)
    elseif method === :step
        return bsplines(knots, 0)
    elseif method === :trigonometric || method === :periodic
        return trigonometrics(bounds[1], bounds[2], degree)
    else
        error("Unknown method: $method. Supported: :spline, :polynomial, :step, :trigonometric, :periodic")
    end
end

function _localize_constraints(constraints, basis, support_pts)
    result = LinearExpressionEvaluationResult[]
    for c in constraints
        local_cs = is_global(c) ? c(support_pts) : [c]
        for lc in local_cs
            append!(result, ev(lc, basis))
        end
    end
    return isempty(result) ? nothing : result
end

function conditional_mean(
    x::Vector{<:Real}, y::Vector{<:Real},
    sy::Union{Nothing,Vector{<:Real}}=nothing;
    method::Symbol=:spline,
    degree::Int=3,
    bounds::Union{Nothing,Tuple{<:Real,<:Real}}=nothing,
    support_points::Union{Nothing,Vector{<:Real}}=nothing,
    support_count::Union{Nothing,Int}=nothing,
    support_strategy::Symbol=:equidistant,
    λ::Union{Nothing,Real}=nothing,
    regularization_order::Int=1,
    constraints::Vector{LinearConstraint}=LinearConstraint[],
    bootstrap::Int=100,
    test_frac::Real=0.1,
    scan_rep::Int=10
)::ConditionalMeanResult
    method = _normalize_method(method)
    n = length(x)
    xf = Float64.(x)
    yf = Float64.(y)

    if isnothing(bounds)
        (method === :trigonometric || method === :periodic) &&
            error("bounds must be explicitly provided for method=:trigonometric")
        bounds = (minimum(xf), maximum(xf))
    end

    support_pts = _get_support_points(bounds, support_points, support_count, support_strategy, xf)
    basis = _get_basis(method, degree, bounds, support_pts)
    R_base = compute_l2_regularization_matrix(bounds, basis, regularization_order)
    w = isnothing(sy) ? ones(Float64, n) : 1.0 ./ Float64.(sy) .^ 2
    c = _localize_constraints(constraints, basis, support_pts)

    # Evaluate every basis function on every data point once; reuse Φ for all bootstrap fits.
    Φ = _compute_design_matrix(xf, basis)

    λ_chosen = if !isnothing(λ)
        Float64(λ)
    elseif method === :step && regularization_order > 0
        0.0  # derivative-based regularization is meaningless for step functions
    else
        _scan_lambda(Φ, yf, w, R_base, c, n, test_frac, scan_rep)
    end
    R = (n * λ_chosen) .* R_base

    status, _, α_raw = _fit_with_Φ(Φ, yf, w, R, c)
    if isnothing(α_raw)
        error("Optimization failed with status: $status")
    end
    interp = _build_interpolator(vec(Float64.(α_raw)), basis)

    boot_interps = BasisFunction[]
    if bootstrap > 0
        for _ in 1:bootstrap
            idx = rand(1:n, n)
            wb = isnothing(sy) ? ones(Float64, n) : w[idx]
            _, _, αb_raw = _fit_with_Φ(Φ[idx, :], yf[idx], wb, R, c)
            isnothing(αb_raw) && continue
            push!(boot_interps, _build_interpolator(vec(Float64.(αb_raw)), basis))
        end
    end

    return ConditionalMeanResult(interp, boot_interps, λ_chosen)
end

function conditional_mean(
    df::DataFrame;
    x::Union{String,Symbol},
    y::Union{String,Symbol},
    sy::Union{Nothing,String,Symbol}=nothing,
    group::Union{Nothing,String,Symbol}=nothing,
    kwargs...
)::ConditionalMeanResult
    if !isnothing(group)
        !isnothing(sy) && error(
            "sy is not supported with group averaging: the canonical transformation " *
            "of sy for group means is ambiguous. Compute group-level sy manually and " *
            "pass it as a vector to conditional_mean(x, y, sy; ...)."
        )
        agg = combine(groupby(df, group), x => mean => x, y => mean => y)
        return conditional_mean(Float64.(agg[!, x]), Float64.(agg[!, y]); kwargs...)
    end
    xv = Float64.(df[!, x])
    yv = Float64.(df[!, y])
    syv = isnothing(sy) ? nothing : Float64.(df[!, sy])
    return conditional_mean(xv, yv, syv; kwargs...)
end

end # module ConditionalExpectation
