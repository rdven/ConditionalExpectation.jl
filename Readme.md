# ConditionalExpectation.jl

A lightweight package for fitting estimates of conditional expectation values, subject to model choices, regularization, and constraints.

## Setting
We consider two continuous random variables $X$ and $Y$, where $X$ is bounded on $[a,b]$. We want to estimate $$f(x):=\mathbb{E}(Y|X=x)$$, assuming it exists. We do so by representing $f(x)=\sum_{b \in B} \alpha_b g_b(x)$ for some ensemble of basis functions. Derived from the least-squares approximation property of the conditional mean, we seek the minimum of

$$L(\alpha)=\sum_{i=1}^n w_i \left(y_i - \sum_{b \in B} \alpha_b g_b(x_i)\right)^2+ n\lambda \cdot \alpha^t R \alpha$$

for appropriate weights $w_i$, a regularization matrix $R$, and the regularization strength $\lambda$. The penalty is proportional to $n$ so that the balance between fit and regularization remains stable as the sample size changes — $\lambda$ is interpretable independently of $n$. We compute $R$ such that it penalizes

$$\int_{a}^b (f^{(k)}(x))^2dx$$

with $k=0,1,2,\ldots$ the $k$-th order derivative. The weights used for estimation are $w_i=1$ by default; if standard deviations for the $y_i$ are provided, $w_i = \sigma_i^{-2}$.

### Prior Knowledge and Constraints

The minimization above is a quadratic programming problem. Sometimes it is necessary to incorporate prior knowledge into the fit beyond regularization. This can be done by posing constraints on $f$ and its derivatives. This package allows arbitrary linear constraints. Examples include
- Local constraints like $f(3) \geq 5$ or $f'(0)=0$.
- Global constraints like $f'\geq 3$ or $f'+f=g$ for some real-valued Julia function $g$.

Note that global constraints are in practice evaluated on a finite set of support points.

## Usage
The work-horse function of this package is `conditional_mean()`, which can be called in two ways. Either by providing data directly as vectors (`sy` is optional):
```julia
conditional_mean(x, y, sy; ...)
```
or by providing a DataFrame and the respective column names for $x$, $y$ (and `sy`) as strings or symbols:
```julia
conditional_mean(df; x="sqft", y="price", ...)
```

The estimation uses a set of basis functions, which can be changed with the `method` keyword. Supported values are `:spline`, `:polynomial`, `:step`, and `:trigonometric` (`:periodic` is an alias). `:step` produces step functions and is simply an alias for `:spline` with degree 0. The `degree` keyword controls the polynomial/spline order — and in the case of `:trigonometric`, the smallest wavelength. `bounds` is a tuple defining the interval on which $X$ lives. If not provided, the interval is inferred from the data extrema, except for `method=:trigonometric`, where `bounds` must be explicitly provided.

Further keywords are:
- `support_points` (optional): A vector of support points on which global constraints are evaluated. For `method=:spline` these also define the knot positions.
- `support_count` (optional): Number of support points. If `support_points` is not provided, this determines the number of support points, arranged according to `support_strategy`. Defaults to $\max(10,\,n^{1/3})$ for $n$ the number of data points.
- `support_strategy` (optional, default `:equidistant`): Strategy for distributing knot points. `:equidistant` places knots uniformly (including boundaries) on the support of $X$ (or the provided bounds). `:quantiles` places knots uniformly in the empirical quantiles of $x$ (including boundaries).
- `λ`: Regularization strength. If omitted, selected automatically (see [Regularization](#regularization)).
- `regularization_order`: Integer $0,1,2,\ldots$ indicating the derivative order for the regularization term. Defaults to $1$, i.e. quadratically penalizing variation.
- `constraints`: Vector of `LinearConstraint` specifying constraints on $f$.
- `bootstrap`: Number of bootstrap samples (set to $0$ to skip). Defaults to $100$.
- `test_frac` (optional, default `0.1`): Fraction of data held out as a test set for automatic $\lambda$ selection.
- `scan_rep` (optional, default `10`): Number of random train/test splits used when selecting $\lambda$ automatically.

### Regularization

The regularization term penalizes the $k$-th derivative of the fitted function:

$$n\lambda \cdot \int_{a}^{b} \bigl(f^{(k)}(x)\bigr)^2 dx$$

where $k$ is set by `regularization_order` (default $k=1$, penalizing slope variation) and $n$ is the number of data points. The factor of $n$ matches the scaling of the data-fit term, so $\lambda$ remains comparably interpretable across datasets of different sizes. $k=0$ shrinks $f$ toward zero; $k=2$ penalizes curvature and yields smoother fits at the cost of less local adaptation.

**Setting $\lambda$ explicitly** — pass `λ` as a keyword:
```julia
f = conditional_mean(x, y; λ = 0.5)
```

**Automatic selection** — when `λ` is omitted, the package selects it by minimizing out-of-sample MSE. Concretely, for each of `scan_rep` random train/test splits (test fraction `test_frac`), a golden-ratio search finds the optimal $\lambda$ on the training fold and evaluates it on the held-out fold. The final value is the median over all repetitions. The search upper bound is set adaptively from the variance of $y$ and the scale of the regularization matrix.

For `method = :step` with `regularization_order > 0`, derivative-based regularization is undefined (step functions have zero-derivative almost everywhere), so $\lambda$ is set to $0$ regardless of the selection procedure.

The selected $\lambda$ is stored on the result and can be inspected:
```julia
f = conditional_mean(x, y)
f.λ   # the regularization strength used
```

#### Grouping (DataFrame only)

When calling with a DataFrame, the `group` keyword (String or Symbol) can be used to aggregate data before fitting:
```julia
conditional_mean(df; x="attendance", y="test_score", group="school")
```
This groups `df` by the `group` column, computes the per-group mean of `x` and `y`, and then fits the conditional mean on those group-level averages. This is useful when the unit of interest is the group rather than individual observations — for example, averaging over all students per school before estimating the school-level relationship.

If `sy` is provided together with `group`, an error is raised, because the canonical transformation of `sy` under group averaging is ambiguous. In that case, compute group-level uncertainties manually and pass them as a vector to the vector method directly.

#### Constraints

Constraints are built using `MeanInterpolator`, a symbolic placeholder for the fitted function $f$. Its adjoint `'` represents the derivative, so `mi'` stands for $f'$, `mi''` for $f''$, and so on. Calling it at a specific point produces a **local** constraint (enforced exactly at that point); leaving it unevaluated produces a **global** constraint (enforced at each support point).

```julia
mi = MeanInterpolator()
```

**Local constraints** — enforced at a single point:
```julia
mi(0.0) <= 2.0      # f(0) ≤ 2
mi'(0.0) >= 0.0     # f'(0) ≥ 0
mi(0.5) == 1.0      # f(0.5) = 1  (adds both ≤ and ≥ internally)
```

**Global constraints** — enforced at every support point:
```julia
mi <= 1.0           # f(x) ≤ 1  for all x
mi' >= 0.0          # f'(x) ≥ 0 for all x  (monotone fit)
```

**Combined expressions** — `MeanInterpolator` objects support arithmetic, so constraints can involve sums of $f$ and its derivatives, or right-hand sides given by arbitrary Julia functions:
```julia
g = x -> exp(-x)
mi + mi' == g       # f(x) + f'(x) = e^{-x}  (global, at support points)
```

**Absolute-value bounds** — $|f'| \leq 5$ has no direct representation as a single linear constraint, but is straightforward with two inequalities:
```julia
constraints = [mi' <= 5.0, mi' >= -5.0]
```

All constraints are passed as a vector to the `constraints` keyword:
```julia
mi = MeanInterpolator()
f = conditional_mean(x, y;
    constraints = [mi(0.0) <= 0.0, mi' >= 0.0, mi' <= 5.0],
    λ = 0.1)
```

Note that because global constraints are evaluated on a finite grid of support points, they are enforced pointwise there but may be violated between grid points. Use a larger `support_count` for tighter coverage.

### Output and Evaluation

The return value is of type `ConditionalMeanResult`. The result and its derivatives can be evaluated directly:
```julia
f = conditional_mean(df; x="sqft", y="price")
# evaluate at a point
f(0.5)
# evaluate on a grid
X = collect(LinRange(0.0, 1.0, 100))
y = f(X)
# evaluate the second derivative
f''(0.5)
# or the first derivative on a grid
f'(X)
```

If bootstrap samples were drawn, confidence intervals can be computed via `ci(f, x, q)`, where `x` is either a scalar or a vector and `q` is a tuple of lower and upper probability levels. If `q` is a single value, the interval is taken symmetrically as $((1-q)/2,\,(1+q)/2)$. Confidence intervals can also be computed for derivatives:
```julia
lower, upper = ci(f', X, (0.025, 0.975))
```

## Examples

### Regularization

We demonstrate the use of regularization fitting splines with 20 knots, the unregularized splines overfit, while the regularized splines are more smoothly. The regularization strength here is selected for best generalization on the test data.
```Julia
x = collect(LinRange(0.0, 1.0, 100))
y = sin.(2 * π .* x) .+ (4.0 * (x .- 0.5) .^ 2 .+ 0.05) .* randn(100)
data = DataFrame(x=x, y=y);

fit_free = conditional_mean(data, x="x", y="y", method=:spline, degree=3, bounds=(0.0, 1.0), support_count=20, λ=0.0)
fit_auto = conditional_mean(data, x="x", y="y", method=:spline, degree=3, bounds=(0.0, 1.0), support_count=20)
```
![image](examples/regularization.png)

### Constraints

#### Local

The simples form of constraints are local constraints that compare (`>=`,`<=`,`==`) point-wise evaluations of the function and it's derivative like $f(5)>=2$, $f''(0)==0$.
```Julia
x = collect(LinRange(0.0, 1.0, 100))
y = sin.(2 * π .* x) .+ (4.0 * (x .- 0.5) .^ 2 .+ 0.05) .* randn(100)
data = DataFrame(x=x, y=y);

f = MeanInterpolator()
fit_local = conditional_mean(data, x="x", y="y", method=:trigonometric, degree=5, constraints=[f(0.5) == -1, f'(0.5) == 0.0], bounds=(0.0, 1.0))
``` 
![image](examples/local.png)

#### Concavity

Often global constraints are bounds on derivatives, like $|f'| \leq L$ which can be represented as $f' \geq L$ and $f' \geq -L$. Here we give the example of a concavity condition $f''\leq 0$:
```Julia
x = collect(LinRange(0.0, 1.0, 100))
y = sin.(2 * π .* x) .+ (4.0 * (x .- 0.5) .^ 2 .+ 0.05) .* randn(100)
data = DataFrame(x=x, y=y);

fit_unconstrained = conditional_mean(data, x="x", y="y", method=:spline, degree=3)
f = MeanInterpolator()
fit_constrained = conditional_mean(data, x="x", y="y", method=:spline, degree=3, constraints=[f'' <= 0.0])
```
![image](examples/concavity.png)

#### Boundaries

Global constraints can also be expressed in terms of Julia functions i.e. $f \leq g$. Here we provide an example with an upper and lower bound on the interpolator:
```Julia
x = collect(LinRange(0.0, 1.0, 500))
y = sin.(2 * π .* x) .+ (4.0 * (x .- 0.5) .^ 2 .+ 0.05) .* randn(500)
data = DataFrame(x=x, y=y);

upper_bound(x) = 1 + cos(2 * π * x)
lower_bound(x) = -1 - sin(2 * π * x)

f = MeanInterpolator()
fit_bounded = conditional_mean(data, x="x", y="y", method=:trigonometric, degree=5, constraints=[f >= lower_bound, f <= upper_bound], bounds=(0.0, 1.0), support_count=30)
```
![image](examples/bounded.png)

#### Linear ODE as Constraint

Linear constraints also support addition/subtraction of the interpolator and it's derivatives as well as multiplications with scalars and functions. For example we can encode the prior knowledge that the conditional mean fulfills a linear ODE, like $\omega^2 f+f''=0$. This forces the spline interpolation to (approximately) solve the provided ODE. Comparing to a free unconstrained fit, adding the ODE constraint forces the solution to be a harmonic function, greatly improoving the accuracy of the estimation. 
```Julia
x = collect(LinRange(0.0, 1.0, 500))
y = sin.(2 * π .* x) .+ (4.0 * (x .- 0.5) .^ 2 .+ 0.05) .* randn(500)
data = DataFrame(x=x, y=y);

fit_free = conditional_mean(data, x="x", y="y", method=:spline, degree=3)

f = MeanInterpolator()
fit_ode = conditional_mean(data, x="x", y="y", method=:spline, degree=3, bounds=(0.0, 1.0), constraints=[f'' + (4 * π^2) * f == 0.0])
```
![image](examples/ode.png)
