
export BasisFunction, ev, deriv, Polynomial, SIN, COS, polynomials, trigonometrics, StepFunction, step_functions, bsplines

abstract type BasisFunction end

function ev(f::BasisFunction, x)
    @warn "[ERR] Basis function is an abstract type. You need to construct a specific subtype.\n"
end

function deriv(f::BasisFunction)
    @warn "[ERR] Derivative is not implemented for this basis function. Implement it for the specific type.\n"
end

function deriv(f::BasisFunction, k::Int64)
    if k <= 0
        return f
    end
    return deriv(deriv(f), k - 1)
end

function (f::BasisFunction)(x)
    return ev(f, x)
end

Base.adjoint(f::BasisFunction) = deriv(f)

struct Operation <: BasisFunction
    op::Symbol  # :add, :sub, :mul
    left::Union{BasisFunction,Real}
    right::Union{BasisFunction,Real}
end

_ev(f::BasisFunction, x) = ev(f, x)
_ev(c::Real, _) = c

function ev(op::Operation, x)
    l, r = _ev(op.left, x), _ev(op.right, x)
    op.op === :add ? l + r :
    op.op === :sub ? l - r :
    op.op === :mul ? l * r : error("unknown op $(op.op)")
end

_deriv(f::BasisFunction) = deriv(f)
_deriv(::Real) = 0.0

function deriv(op::Operation)
    if op.op === :add || op.op === :sub
        return Operation(op.op, _deriv(op.left), _deriv(op.right))
    else  # :mul — product rule
        return _deriv(op.left) * op.right + op.left * _deriv(op.right)
    end
end

Base.:+(f::BasisFunction, g::BasisFunction) = Operation(:add, f, g)
Base.:+(f::BasisFunction, c::Real) = Operation(:add, f, c)
Base.:+(c::Real, f::BasisFunction) = Operation(:add, c, f)

Base.:-(f::BasisFunction, g::BasisFunction) = Operation(:sub, f, g)
Base.:-(f::BasisFunction, c::Real) = Operation(:sub, f, c)
Base.:-(c::Real, f::BasisFunction) = Operation(:sub, c, f)
Base.:-(f::BasisFunction) = Operation(:mul, -1.0, f)

Base.:*(f::BasisFunction, g::BasisFunction) = Operation(:mul, f, g)
Base.:*(f::BasisFunction, c::Real) = Operation(:mul, f, c)
Base.:*(c::Real, f::BasisFunction) = Operation(:mul, c, f)

###
# Implementing Polynomial basis functions 
###

struct Polynomial <: BasisFunction
    degree::Int64
end

function ev(p::Polynomial, x)
    if p.degree == 0
        return 1.0
    end
    return x^p.degree
end

function deriv(p::Polynomial)
    if p.degree == 0
        return 0.0 * Polynomial(0)
    end
    return p.degree * Polynomial(p.degree - 1)
end

function polynomials(degree::Int64)
    return [Polynomial(i) for i in 0:degree]
end

###
# Trigonometric basis functions
###

struct SIN <: BasisFunction
    index::Int64
    a::Real
    b::Real
    L::Real

    function SIN(k::Int64, a::Real, b::Real)
        new(k, a, b, b - a)
    end
end

function ev(f::SIN, x)
    return sin(2 * π * f.index * (x - f.a) / f.L)
end

function deriv(f::SIN)
    return (2 * π * f.index / f.L) * COS(f.index, f.a, f.b)
end

struct COS <: BasisFunction
    index::Int64
    a::Real
    b::Real
    L::Real

    function COS(k::Int64, a::Real, b::Real)
        new(k, a, b, b - a)
    end
end

function ev(f::COS, x)
    return cos(2 * π * f.index * (x - f.a) / f.L)
end

function deriv(f::COS)
    return (-2.0 * π * f.index / f.L) * SIN(f.index, f.a, f.b)
end

function trigonometrics(a::Real, b::Real, freq::Int64)
    return [[COS(k, a, b) for k ∈ 0:freq]; [SIN(k, a, b) for k ∈ 1:freq]]
end

###
# Step functions
###

struct StepFunction <: BasisFunction
    a::Real
    b::Real
    include_b::Bool
    function StepFunction(a::Real, b::Real, include_b::Bool)
        new(a, b, include_b)
    end

    function StepFunction(a::Real, b::Real)
        new(a, b, false)
    end
end

function ev(f::StepFunction, x)
    if f.include_b
        if (x >= f.a) & (x <= f.b)
            return 1.0
        end
        return 0.0
    else
        if (x >= f.a) & (x < f.b)
            return 1.0
        end
        return 0.0
    end
end

function deriv(f::StepFunction)
    return 0.0 * Polynomial(0)
end

function step_functions(knots::Vector{<:Real})
    t = sort(knots)
    return [StepFunction(t[i], t[i+1], i == (length(t) - 1)) for i in 1:length(t)-1]
end

function bsplines(knots::Vector{<:Real}, degree::Int64)
    t = sort(knots)
    # we need to clamp knots, based on the degree
    if degree > 0
        start = t[1] * ones(eltype(t), degree)
        stop = t[end] * ones(eltype(t), degree)
        t = [start; t; stop]
    end
    return bsplines_no_clamp(t, degree)
end

function bsplines_no_clamp(knots::Vector{<:Real}, degree::Int64)
    t = sort(knots)
    if degree <= 0
        return step_functions(t)
    end
    B = bsplines_no_clamp(t, degree - 1)
    p = degree
    splines = Vector{BasisFunction}()
    for i in 1:(length(t)-p-1)
        first = 0.0 * Polynomial(0)
        second = 0.0 * Polynomial(9)
        if t[i+p] > t[i]
            first = (1.0 / (t[i+p] - t[i])) * (Polynomial(1) - t[i]) * B[i]
        end
        if t[i+p+1] > t[i+1]
            second = (1.0 / (t[i+p+1] - t[i+1])) * (t[i+p+1] - Polynomial(1)) * B[i+1]
        end
        sp = first + second
        push!(splines, sp)
    end
    return splines
end
