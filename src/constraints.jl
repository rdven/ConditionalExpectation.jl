
###
# Define constraints - local and global to be used in the optimization framework
###

export LinearExpression, LinearExpressionEvaluationResult, LinearOperation, MeanInterpolator

abstract type LinearExpression end

function is_global(e::LinearExpression)
    error("[ERR] Linear expression is an abstract type. You need to construct a specific subtype.\n")
end

function ev(e::LinearExpression, basis::Vector{<:BasisFunction})
    error("[ERR] Linear expression is an abstract type. You need to construct a specific subtype.\n")
end

struct LinearExpressionEvaluationResult
    β::Vector{Real}
    b::Real # encodes for an expression α -> β' α + b
    function LinearExpressionEvaluationResult(β::Vector{<:Real}, b::Real)
        return new(β, b)
    end
end

# addition, subtraction and scalar multiplication
Base.:+(b::Real, e::LinearExpressionEvaluationResult) = LinearExpressionEvaluationResult(e.β, e.b + b)
Base.:+(e::LinearExpressionEvaluationResult, b::Real) = LinearExpressionEvaluationResult(e.β, e.b + b)
Base.:+(e1::LinearExpressionEvaluationResult, e2::LinearExpressionEvaluationResult) = LinearExpressionEvaluationResult(e1.β + e2.β, e1.b + e2.b)
Base.:-(b::Real, e::LinearExpressionEvaluationResult) = LinearExpressionEvaluationResult(e .- β, b - e.b)
Base.:-(e::LinearExpressionEvaluationResult, b::Real) = LinearExpressionEvaluationResult(e.β, e.b - b)
Base.:-(e1::LinearExpressionEvaluationResult, e2::LinearExpressionEvaluationResult) = LinearExpressionEvaluationResult(e1.β - e2.β, e1.b - e2.b)
Base.:*(λ::Real, e::LinearExpressionEvaluationResult) = LinearExpressionEvaluationResult(λ * e.β, λ * e.b)
Base.:*(e::LinearExpressionEvaluationResult, λ::Real) = LinearExpressionEvaluationResult(λ * e.β, λ * e.b)

struct LinearOperation <: LinearExpression
    op::Symbol  # :add, :sub, :mul
    left::Union{LinearExpression,Real,Function}
    right::Union{LinearExpression,Real,Function}
end

Base.:+(e::LinearExpression, c::Real) = LinearOperation(:add, e, c)
Base.:+(c::Real, e::LinearExpression) = LinearOperation(:add, c, e)
Base.:-(e::LinearExpression, c::Real) = LinearOperation(:sub, e, c)
Base.:-(c::Real, e::LinearExpression) = LinearOperation(:sub, c, e)
Base.:*(e::LinearExpression, c::Real) = LinearOperation(:mul, e, c)
Base.:*(c::Real, e::LinearExpression) = LinearOperation(:mul, c, e)
Base.:+(e1::LinearExpression, e2::LinearExpression) = LinearOperation(:add, e1, e2)
Base.:-(e1::LinearExpression, e2::LinearExpression) = LinearOperation(:sub, e1, e2)
Base.:+(f::Function, e::LinearExpression) = LinearOperation(:add, f, e)
Base.:+(e::LinearExpression, f::Function) = LinearOperation(:add, e, f)
Base.:-(f::Function, e::LinearExpression) = LinearOperation(:sub, f, e)
Base.:-(e::LinearExpression, f::Function) = LinearOperation(:sub, e, f)
Base.:*(f::Function, e::LinearExpression) = LinearOperation(:mul, f, e)
Base.:*(e::LinearExpression, f::Function) = LinearOperation(:mul, e, f)

function is_global(op::LinearOperation)
    return is_global(op.left) | is_global(op.right)
end

function is_global(::Function)
    return true
end

function is_global(::Real)
    return false
end

function (op::LinearOperation)(x::Real)
    l = 0
    if isa(op.left, Real)
        l = op.left
    else
        l = (op.left)(x)
    end
    r = 0
    if isa(op.right, Real)
        r = op.right
    else
        r = (op.right)(x)
    end
    return LinearOperation(op.op, l, r)
end

function (op::LinearOperation)(X::Vector{<:Real})
    if !is_global(op)
        return [op]
    end
    l = 0
    if isa(op.left, Real)
        l = op.left
    elseif isa(op.left, Function)
        l = (op.left).(X)
    else
        l = (op.left)(X)
    end
    r = 0
    if isa(op.right, Real)
        r = op.right
    elseif isa(op.right, Function)
        r = (op.right).(X)
    else
        r = (op.right)(X)
    end
    lglob = is_global(op.left)
    rglob = is_global(op.right)
    if lglob & rglob
        return [LinearOperation(op.op, le, re) for (le, re) in zip(l, r)]
    end
    if lglob
        return [LinearOperation(op.op, le, op.right) for le in l]
    end
    if rglob
        return [LinearOperation(op.op, op.left, re) for re in r]
    end
    return [LinearOperation(op.op, op.left, op.right)]
end

function ev(op::LinearOperation, basis::Vector{<:BasisFunction})
    if is_global(op)
        error("Linear operation is global and needs to be localized first, before being evaluated.")
    end
    l = 0
    if isa(op.left, Real)
        l = op.left
    else
        l = ev(op.left, basis)
    end
    r = 0
    if isa(op.right, Real)
        r = op.right
    else
        r = ev(op.right, basis)
    end
    if op.op === :add
        return l + r
    elseif op.op === :sub
        return l - r
    elseif op.op === :mul
        return l * r
    else
        error("unknown op $(op.op)")
    end
end

struct MeanInterpolator <: LinearExpression
    deriv::Int64

    function MeanInterpolator(deriv::Int64)
        return new(deriv)
    end

    function MeanInterpolator()
        return new(0)
    end
end

function Base.adjoint(e::MeanInterpolator)
    return MeanInterpolator(e.deriv + 1)
end

struct MeanInterpolatorEvaluation <: LinearExpression
    mi::MeanInterpolator
    x::Real
end

function is_global(mi::MeanInterpolator)
    return true
end

function is_global(mi::MeanInterpolatorEvaluation)
    return false
end

function (mi::MeanInterpolator)(x::Real)
    return MeanInterpolatorEvaluation(mi, x)
end

function (mi::MeanInterpolator)(X::Vector{<:Real})
    return [(mi)(x) for x in X]
end

function (mi::MeanInterpolatorEvaluation)(x::Real)
    return mi
end

function (mi::MeanInterpolatorEvaluation)(x::Vector{<:Real})
    return [mi]
end

function ev(mi::MeanInterpolatorEvaluation, basis::Vector{<:BasisFunction})
    n = length(basis)
    β = zeros(Float64, n)
    for i ∈ 1:n
        β[i] = deriv(basis[i], mi.mi.deriv)(mi.x)
    end
    return LinearExpressionEvaluationResult(β, 0.0)
end

struct LinearConstraint
    left::LinearExpression
    right::LinearExpression
    op::Symbol
end

function is_global(c::LinearConstraint)
    return is_global(c.left) | is_global(c.right)
end

Base.:>=(a::LinearExpression, b::LinearExpression) = LinearConstraint(a, b, :>=)
Base.:<=(a::LinearExpression, b::LinearExpression) = LinearConstraint(a, b, :<=)
Base.:(==)(a::LinearExpression, b::LinearExpression) = LinearConstraint(a, b, :eq)
Base.:>=(a::LinearExpression, b::Real) = LinearConstraint(a, LinearOperation(:mul, b, 1.0), :>=)
Base.:<=(a::LinearExpression, b::Real) = LinearConstraint(a, LinearOperation(:mul, b, 1.0), :<=)
Base.:(==)(a::LinearExpression, b::Real) = LinearConstraint(a, LinearOperation(:mul, b, 1.0), :eq)
Base.:>=(a::Real, b::LinearExpression) = LinearConstraint(LinearOperation(:mul, a, 1.0), b, :>=)
Base.:<=(a::Real, b::LinearExpression) = LinearConstraint(LinearOperation(:mul, a, 1.0), b, :<=)
Base.:(==)(a::Real, b::LinearExpression) = LinearConstraint(LinearOperation(:mul, a, 1.0), b, :eq)
Base.:>=(a::LinearExpression, b::Function) = LinearConstraint(a, LinearOperation(:mul, b, 1.0), :>=)
Base.:<=(a::LinearExpression, b::Function) = LinearConstraint(a, LinearOperation(:mul, b, 1.0), :<=)
Base.:(==)(a::LinearExpression, b::Function) = LinearConstraint(a, LinearOperation(:mul, b, 1.0), :eq)
Base.:>=(a::Function, b::LinearExpression) = LinearConstraint(LinearOperation(:mul, a, 1.0), b, :>=)
Base.:<=(a::Function, b::LinearExpression) = LinearConstraint(LinearOperation(:mul, a, 1.0), b, :<=)
Base.:(==)(a::Function, b::LinearExpression) = LinearConstraint(LinearOperation(:mul, a, 1.0), b, :eq)


function (c::LinearConstraint)(x::Real)
    return LinearConstraint(c.left(x), c.right(x), c.op)
end

function (c::LinearConstraint)(X::Vector{<:Real})
    return [LinearConstraint(c.left(x), c.right(x), c.op) for x ∈ X]
end

function ev(c::LinearConstraint, basis::Vector{<:BasisFunction})
    # returns a linear constraints of the form <β,α> >= b
    if is_global(c)
        error("Constraint must be local before evaluation.\n")
    end
    β = zeros(Float64, length(basis))
    b = 0.0
    l = ev(c.left, basis)
    r = ev(c.right, basis)
    if isa(l, Real)
        b += l
    else
        β += l.β
        b += l.b
    end
    if isa(r, Real)
        b -= r
    else
        β -= r.β
        b -= r.b
    end
    if c.op === :>=
        return [LinearExpressionEvaluationResult(β, -b)]
    end
    if c.op === :<=
        return [LinearExpressionEvaluationResult(-β, b)]
    end
    if c.op === :eq
        return [LinearExpressionEvaluationResult(β, -b), LinearExpressionEvaluationResult(-β, b)]
    end
    error("unknown op $(c.op)")
end
