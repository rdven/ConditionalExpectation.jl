####
# Provided vectorized data x,y, weights w for each sample, a regularization matrix R, basis functions b, and constraints c
# return the solution to the optimization problem of the conditional expectation fit. (Penalized least-square)
####

export fit_optimal_parameters

# Evaluate all basis functions on all data points once, producing an n×m design matrix.
function _compute_design_matrix(x::Vector{Float64}, b::Vector{<:BasisFunction})
    n, m = length(x), length(b)
    Φ = Matrix{Float64}(undef, n, m)
    for j ∈ 1:m
        bj = b[j]
        for k ∈ 1:n
            Φ[k, j] = bj(x[k])
        end
    end
    return Φ
end

# Core solver: accepts a pre-computed design matrix Φ (n×m) and uses BLAS for M and v.
function _fit_with_Φ(Φ::Matrix{Float64}, y::Vector{Float64}, w::Vector{Float64}, R::Matrix{Float64}, c::Union{Nothing,Vector{LinearExpressionEvaluationResult}})
    n, m = size(Φ)
    WΦ = Φ .* w          # n×m: row k scaled by w[k]
    # Divide by n so all terms are per-sample; keeps the optimizer well-conditioned for large n.
    M = (Φ' * WΦ) ./ n
    M = (M + M') / 2     # symmetrize against float drift
    v = 2 .* (Φ' * (w .* y)) ./ n
    Rsym = (R + R') / (2n)

    α = Variable(m)
    if !isnothing(c)
        constraints = [dot(c.β, α) >= c.b for c ∈ c]
        problem = minimize(quadform(α, M) - dot(v, α) + quadform(α, Rsym), constraints)
    else
        problem = minimize(quadform(α, M) - dot(v, α) + quadform(α, Rsym))
    end
    solve!(problem, SCS.Optimizer; silent=true)
    # optval is the mean squared error (loss per data point), not the total loss.
    return problem.status, problem.optval, α.value
end

function fit_optimal_parameters(x::Vector{Float64}, y::Vector{Float64}, w::Vector{Float64}, R::Matrix{Float64}, b::Vector{<:BasisFunction}, c::Union{Nothing,Vector{LinearExpressionEvaluationResult}})
    n, m = length(x), length(b)
    length(y) != n && error("x and y must have same length: $n != $(length(y))")
    length(w) != n && error("x and w must have same length: $n != $(length(w))")
    size(R) != (m, m) && error("R shape $(size(R)) does not match basis count ($m, $m)")
    return _fit_with_Φ(_compute_design_matrix(x, b), y, w, R, c)
end
