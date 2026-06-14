####
# Provided vectorized data x,y, weights w for each sample, a regularization matrix R, basis functions b, and constraints c
# return the solution to the optimization problem of the conditional expectation fit. (Penalized least-square)
####

export fit_optimal_parameters

function fit_optimal_parameters(x::Vector{Float64}, y::Vector{Float64}, w::Vector{Float64}, R::Matrix{Float64}, b::Vector{<:BasisFunction}, c::Union{Nothing,Vector{LinearExpressionEvaluationResult}})
    n = length(x)
    m = length(b)

    # data consistency sanity checks
    if length(y) != n
        error("x and y must have same length: $(length(x)) != $(length(y))")
    end
    if length(w) != n
        error("x and w must have same length: $(length(x)) != $(length(w))")
    end
    if size(R) != (m, m)
        error("regularization matrix must fit shape of basis function ensemble: $(size(R)) != ($(m), $(m))")
    end

    # compute linear and quadratic data terms of the data loss
    M = zeros(Float64, m, m)
    for i ∈ 1:m
        bi = b[i]
        for j ∈ 1:m
            bj = b[j]
            for k ∈ 1:n
                M[i, j] += w[k] * bi(x[k]) * bj(x[k])
            end
        end
    end
    v = zeros(Float64, m)
    for i ∈ 1:m
        bi = b[i]
        for k ∈ 1:n
            v[i] += 2 * w[k] * y[k] * bi(x[k])
        end
    end

    # formulate the convex quadratic program
    α = Variable(m)
    if !isnothing(c)
        constraints = [dot(c.β, α) >= c.b for c ∈ c]
        problem = minimize(quadform(α, M) - dot(v, α) + quadform(α, R), constraints)
    else
        problem = minimize(quadform(α, M) - dot(v, α) + quadform(α, R))
    end
    solve!(problem, SCS.Optimizer; silent=true)
    return problem.status, problem.optval, α.value
end

# example tests
#=
using ConditionalExpectation
x = collect(LinRange(0.0, 1.0, 10000))
y = -1.0 .+ x .- x.^2 .+ randn(length(x))
w = ones(length(x))
basis = polynomials(3)
R = 10.0 .*ConditionalExpectation.compute_l2_regularization_matrix((0.0, 1.0), basis, 1)
res,α = fit_optimal_parameters(x, y, w, R, basis, nothing)
=#

#=
using ConditionalExpectation
x = collect(LinRange(0.0, 1.0, 10000))
y = 0.5 .+ x .+ randn(length(x))
w = ones(length(x))
basis = polynomials(1)
f = MeanInterpolator()
constr = (f >= (x -> 2.0*x^2))
#c = ev(f(1.0) <= 1.0, basis)
knots = collect(LinRange(0.0,1.0,10))
C = constr(knots)
c = [ev(c, basis)[1] for c ∈ C]
R = 0.0 .*ConditionalExpectation.compute_l2_regularization_matrix((0.0, 1.0), basis, 1)
res,α = fit_optimal_parameters(x, y, w, R, basis, c)
=#