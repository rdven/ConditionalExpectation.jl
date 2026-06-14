using Test
using ConditionalExpectation
using DataFrames
using Random

# ── JIT warm-up ─────────────────────────────────────────────────────────────
# Trigger compilation before timing begins so that timings reflect steady-state
# cost, not first-call latency.
println("Warming up JIT...")
let x = collect(LinRange(0.0, 1.0, 60)), y = randn(60)
    conditional_mean(x, y; λ=1.0, bootstrap=1)
end
println("Done.\n")

# ── Spline ───────────────────────────────────────────────────────────────────

t_spline = @elapsed @testset "Spline" begin
    Random.seed!(1)
    n = 300
    x = collect(LinRange(0.0, 2π, n))
    y = sin.(x) .+ 0.15 .* randn(n)

    @testset "Point accuracy" begin
        f = conditional_mean(x, y; method=:spline, degree=3, support_count=15, λ=3.3e-4, bootstrap=0)
        @test abs(f(π / 2) - 1.0) < 0.1    # sin(π/2) = 1
        @test abs(f(π) - 0.0) < 0.1    # sin(π)   = 0
        @test abs(f(3π / 2) + 1.0) < 0.1   # sin(3π/2) = -1
    end

    @testset "First derivative" begin
        f = conditional_mean(x, y; method=:spline, degree=3, support_count=15, λ=3.3e-4, bootstrap=0)
        @test abs(f'(π / 2)) < 0.25          # cos(π/2) = 0
        @test f'(0.2) > 0.5                  # cos(x) > 0 near 0, so derivative is positive
    end

    @testset "Confidence interval ordering" begin
        f = conditional_mean(x, y; method=:spline, degree=3, support_count=15, λ=3.3e-4, bootstrap=30)
        lo, hi = ci(f, π / 2, 0.9)
        @test lo < hi
        @test hi - lo < 0.8
        X = [π / 4, π / 2, π]
        lv, hv = ci(f, X, (0.05, 0.95))
        @test all(lv .< hv)
    end

    @testset "Quantile support strategy" begin
        f = conditional_mean(x, y; method=:spline, degree=3, support_count=15,
            support_strategy=:quantiles, λ=3.3e-4, bootstrap=0)
        @test abs(f(π / 2) - 1.0) < 0.15
        @test abs(f(3π / 2) + 1.0) < 0.15
    end

    @testset "Lambda scan" begin
        f = conditional_mean(x, y; method=:spline, degree=3, support_count=15,
            bootstrap=0, scan_rep=3)
        @test isfinite(f.λ)
        @test f.λ > 0
        @test abs(f(π / 2) - 1.0) < 0.15
        @test abs(f(π) - 0.0) < 0.15
        @test abs(f(3π / 2) + 1.0) < 0.15
    end
end
println("Spline:        $(round(t_spline, digits=2))s")

# ── Polynomial ───────────────────────────────────────────────────────────────

t_poly = @elapsed @testset "Polynomial" begin
    Random.seed!(2)
    n = 400
    x = collect(LinRange(0.0, 1.0, n))
    y = x .^ 2 .+ 0.1 .* randn(n)

    @testset "Point accuracy" begin
        f = conditional_mean(x, y; method=:polynomial, degree=3, λ=2.5e-6, bootstrap=0)
        for xv in [0.2, 0.4, 0.6, 0.8]
            @test abs(f(xv) - xv^2) < 0.05
        end
    end

    @testset "Second derivative" begin
        # f ≈ x², so f'' ≈ 2 everywhere
        f = conditional_mean(x, y; method=:polynomial, degree=3, λ=2.5e-6, bootstrap=0)
        for xv in [0.3, 0.5, 0.7]
            @test abs(f''(xv) - 2.0) < 0.8
        end
    end

    @testset "Confidence interval coverage" begin
        f = conditional_mean(x, y; method=:polynomial, degree=3, λ=2.5e-6, bootstrap=30)
        X = collect(LinRange(0.2, 0.8, 5))
        lo, hi = ci(f, X, (0.025, 0.975))
        @test all(lo .< hi)
        # wide 95% CI should comfortably bracket the fitted values
        @test all(lo .< f(X))
        @test all(f(X) .< hi)
    end

    @testset "DataFrame interface" begin
        df = DataFrame(u=x, v=y)
        f = conditional_mean(df; x=:u, y=:v, method=:polynomial, degree=3, λ=2.5e-6, bootstrap=0)
        @test abs(f(0.5) - 0.25) < 0.08
        # result type is correct
        @test f isa ConditionalMeanResult
    end

    @testset "Local constraints" begin
        Random.seed!(10)
        n = 200
        xc = collect(LinRange(0.0, 1.0, n))
        # y = 5 - 3x: unconstrained fit gives f(0) ≈ 5 and f'(0) ≈ -3, violating both constraints
        yc = 5.0 .- 3.0 .* xc .+ 0.1 .* randn(n)
        mi = MeanInterpolator()
        f = conditional_mean(xc, yc; method=:polynomial, degree=2, λ=5e-6, bootstrap=0,
            constraints=[mi(0.0) <= 2.0, mi'(0.0) >= 0.0])
        @test f(0.0) <= 2.0 + 1e-3
        @test f'(0.0) >= -1e-3
    end
end
println("Polynomial:    $(round(t_poly, digits=2))s")

# ── Step ─────────────────────────────────────────────────────────────────────

t_step = @elapsed @testset "Step" begin
    Random.seed!(3)
    n = 400
    x = collect(LinRange(0.0, 1.0, n))
    y = ifelse.(x .< 0.5, 1.0, 3.0) .+ 0.1 .* randn(n)

    @testset "Piecewise-constant accuracy" begin
        f = conditional_mean(x, y; method=:step, support_count=20, λ=0.0, bootstrap=0)
        @test abs(f(0.2) - 1.0) < 0.2
        @test abs(f(0.8) - 3.0) < 0.2
    end

    @testset "Derivative is exactly zero" begin
        f = conditional_mean(x, y; method=:step, support_count=20, λ=0.0, bootstrap=0)
        for xv in [0.1, 0.3, 0.6, 0.9]
            @test f'(xv) == 0.0
        end
    end

    @testset "Confidence interval ordering" begin
        f = conditional_mean(x, y; method=:step, support_count=20, λ=0.0, bootstrap=30)
        lo_low, hi_low = ci(f, 0.2, 0.9)
        lo_hi, hi_hi = ci(f, 0.8, 0.9)
        @test lo_low < hi_low
        @test lo_hi < hi_hi
        # CIs around the two levels should not overlap much
        @test hi_low < lo_hi + 1.0
    end

    @testset "Custom support points" begin
        knots = collect(LinRange(0.0, 1.0, 25))
        f = conditional_mean(x, y; method=:step, support_points=knots, λ=0.0, bootstrap=0)
        @test abs(f(0.2) - 1.0) < 0.2
        @test abs(f(0.8) - 3.0) < 0.2
    end
end
println("Step:          $(round(t_step, digits=2))s")

# ── Trigonometric ─────────────────────────────────────────────────────────────

t_trig = @elapsed @testset "Trigonometric" begin
    Random.seed!(4)
    n = 300
    x = collect(LinRange(0.0, 1.0, n))
    y = sin.(2π .* x) .+ 0.1 .* randn(n)

    @testset "Point accuracy" begin
        f = conditional_mean(x, y; method=:trigonometric, degree=4,
            bounds=(0.0, 1.0), λ=3.3e-5, bootstrap=0)
        @test abs(f(0.25) - 1.0) < 0.1    # sin(π/2) = 1
        @test abs(f(0.75) + 1.0) < 0.1    # sin(3π/2) = -1
        @test abs(f(0.5)) < 0.1    # sin(π) = 0
    end

    @testset "First derivative" begin
        f = conditional_mean(x, y; method=:trigonometric, degree=4,
            bounds=(0.0, 1.0), λ=3.3e-5, bootstrap=0)
        # d/dx sin(2πx) = 2π cos(2πx)
        @test abs(f'(0.25)) < 1.5          # cos(π/2) = 0 → derivative ≈ 0
        @test f'(0.05) > 3.0               # cos(2π·0.05) ≈ 1 → derivative ≈ 2π ≈ 6.28
    end

    @testset "Confidence interval ordering" begin
        f = conditional_mean(x, y; method=:trigonometric, degree=4,
            bounds=(0.0, 1.0), λ=3.3e-5, bootstrap=30)
        lo, hi = ci(f, 0.25, 0.9)
        @test lo < hi
        @test lo < f(0.25) < hi
    end

    @testset ":periodic alias" begin
        f = conditional_mean(x, y; method=:periodic, degree=4,
            bounds=(0.0, 1.0), λ=3.3e-5, bootstrap=0)
        @test abs(f(0.25) - 1.0) < 0.1
        @test abs(f(0.75) + 1.0) < 0.1
    end

    @testset "Global upper bound constraint" begin
        Random.seed!(11)
        n = 300
        xg = collect(LinRange(0.0, 2π, n))
        # 2sin(x) peaks at 2, which violates f <= 1; unconstrained fit would exceed 1
        yg = 2.0 .* sin.(xg) .+ 0.1 .* randn(n)
        mi = MeanInterpolator()
        f = conditional_mean(xg, yg; method=:trigonometric, degree=4,
            bounds=(0.0, 2π), λ=3.3e-5, support_count=20,
            bootstrap=0, constraints=[mi <= 1.0])
        # constraint is enforced at the 20 equidistant support points; check there
        X_check = collect(LinRange(0.0, 2π, 20))
        @test all(f(X_check) .<= 1.0 + 1e-3)
        # in the negative lobe 2sin(x) ≈ -2, well below the bound, so the fit should track it
        @test f(3π / 2) < -0.8
    end
end
println("Trigonometric: $(round(t_trig, digits=2))s")

println()
println("Total (excl. warm-up): $(round(t_spline + t_poly + t_step + t_trig, digits=2))s")
