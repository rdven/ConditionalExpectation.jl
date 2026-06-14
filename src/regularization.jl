####
# Compute regularization matrices for ensembles of basis-functions
# For any linear combination $f=∑α_i b_i$ of the basis functions $b_i$, α'Rα will evaluate to ∫(f')^2 dx (or any other derivative including 0th order)
####

# one can overwrite this for certain types of basis functions for exact results
function integral(f::BasisFunction, a::Real, b::Real)
    # atol guards against quadgk hitting maxevals on integrals whose true value
    # is exactly 0 (e.g. trig orthogonality), where rtol * 0 never converges.
    return quadgk(f, a, b; atol=1e-10)[1]
end

function compute_l2_regularization_matrix(interval::Tuple{Real,Real}, basis::Vector{<:BasisFunction}, derivative::Int64)
    n = length(basis)
    R = zeros(Float64, n, n)
    for i ∈ 1:n
        f = deriv(basis[i], derivative)
        for j ∈ i:n
            g = deriv(basis[j], derivative)
            # compute the integral
            R[i, j] = integral(f * g, interval[1], interval[2])
            if i != j
                R[j, i] = R[i, j]
            end
        end
    end
    return R
end