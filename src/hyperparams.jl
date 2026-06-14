###
# iteration procedures for hyper-parameter search
###

function _scan_lambda(
    Φ::AbstractMatrix{Float64}, yf::Vector{Float64}, w::Vector{Float64},
    R_base::AbstractMatrix, c, n::Int,
    test_frac::Real, scan_rep::Int
)::Float64
    n_test = max(1, round(Int, n * test_frac))
    n_train = n - n_test
    λ_upper = 10.0 * var(yf) * maximum(R_base)

    λ_candidates = Vector{Float64}(undef, scan_rep)
    for rep in 1:scan_rep
        perm = randperm(n)
        tr, te = perm[1:n_train], perm[n_train+1:end]

        Φ_tr, Φ_te = Φ[tr, :], Φ[te, :]
        y_tr, y_te = yf[tr], yf[te]
        w_tr = w[tr]

        oos_mse = let Φ_tr = Φ_tr, Φ_te = Φ_te, y_tr = y_tr, y_te = y_te, w_tr = w_tr, R_base = R_base, c = c, n_train = n_train
            λ_val -> begin
                _, _, α_raw = _fit_with_Φ(Φ_tr, y_tr, w_tr, (n_train * λ_val) .* R_base, c)
                isnothing(α_raw) && return Inf
                ŷ = Φ_te * vec(Float64.(α_raw))
                mean((y_te .- ŷ) .^ 2)
            end
        end

        λ_candidates[rep] = golden_ratio_search((0.0, λ_upper), oos_mse)
    end

    return median(λ_candidates)
end

function golden_ratio_search(bounds::Tuple{<:Real,<:Real}, f::Function, reltol::Real=1e-3, abstol::Real=1e-6)
    φ = (√5 - 1) / 2  # ≈ 0.618
    a, b = Float64(bounds[1]), Float64(bounds[2])
    x1 = b - φ * (b - a)
    x2 = a + φ * (b - a)
    f1, f2 = f(x1), f(x2)
    while (b - a) > abstol && (b - a) > reltol * max(abs(a), abs(b))
        if f1 < f2
            b, x2, f2 = x2, x1, f1
            x1 = b - φ * (b - a)
            f1 = f(x1)
        else
            a, x1, f1 = x1, x2, f2
            x2 = a + φ * (b - a)
            f2 = f(x2)
        end
    end
    return (a + b) / 2
end