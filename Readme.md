# ConditionalExpectation.jl

This is a lightweight package to fit estimates for conditional expecation values - subject to model choices, regularization and constraints. 

### Setting
We consider two continous random variables $X$ and $Y$, where $X$ is bounded on $[a,b]$. We want to estimate $f(x):=\mathbb{E}(Y|X=x)$, assuming it exists. We do so by representing $f(x)=\sum_{b \in B} \alpha_b g_b(x)$ for some ensemble of basis functions. Derived from the least-square approximation property of the conditional mean, we seek the minimum of$$L(\alpha)=\sum_{i=1}^n w_i \left(y_i - \sum_{b \in B} \alpha_b g_b(x_i)\right)^2+\lambda \cdot \alpha^t R \alpha$$ for appropriate weights $w_i$, a regularization matrix $R$ and the regularization strenght $\lambda$. We compute $R$ s.t. it penalizes $$\int_{a}^b (f^{(k)}(x))^2dx$$ with $k=0,1,2,..$ the k-th order derivative. The weights used for the estimation are by default $w_i=1$ unless standard deviations for the $y_i$ are provided, in this case $w_i = \sigma_i^{-2}$.

##### Prior Knowledge and Constraints

The minimization above is a quadratic minimization problem. Sometimes it may be necessary to incorporate prior knowledge into the fit - on top of regularization. This can be realized by posing constraints on $f$. This package allows arbitrary linear constraints to be placed on $f$ and it's derivatives. Examples of such include
- Local constraints like $f(3) \geq 5$ or $f'(0)=0$.
- Global constraints like $f'\geq 3$ or $f'+f=g$ with some real valued julia function $g$

Note that global constraints are in practice evaluated on a finite set of support points. 
[NOTE TO CLAUDE: constraints.jl provided a working interface to integrate symbolically defined constraints into the fitting routine, see also the examples in fit.jl]

### Usage
The work-horse function of this package is `conditional_mean()`, which can be called with data in two different manners. Either by directly providing data as Vectors (sy optional)
```Julia
conditional_mean(x,y,sy; ..)
```
or by providing a DataFrame and the respective column names for $x,y$ (and $sy$) as string or symbols.
```Julia
conditional_mean(df, x="sqft", y="price", ..)
```
The estimation uses a different set of basis functions, which can be changed with the key-word `method`. Supported values are ':spline',':polynomial','step' and ':trigonometric' (or ':periodic' as alias). ':step' produces step functions and is simply an alias for ':spline' with a degree of 0. The `degree` keyword controls the order of polynomials and splines - and in the case of ':trigonometric' the smallest wavelength. `bounds` is a tuple that defines the interval on which $X$ lives. If it is not provided the interval is estimated from the data extrema, except if `method=:trigonometric`, when `bounds` must be explicitely provided.
Further key-words are
- `support_points` (optional): A vector of support points, on which global constraints are evaluated. If `method=:splines` these support points also define the knots of the splines.
- `support_count` (optional): Number of support points. If `support_points` is not provided, this determines the number of support points, aranged according to `support_strategy`. Defaults to $\mathrm{max}(10,n^{1/3})$ for $n$ the number of data-points.
- `support_strategy` (optional, default: `:equidistant`) Strategy how to distribute the know points. Options are `:equidistant`, which distributes knots uniformly (including the boundaries) on the support of $X$ (or the bounds if provided). Alternative is `:quantiles` which positions knots uniformly in the (empirical) quantiles of $x$ (including the boundaries). 
- $\lambda$: Regularization strength
- `regularization_order`: Integer $0,1,2,..$ indicating the order of the derivative for the regularization term. Defaults to $1$, i.e. penalizing variation quadratically.
- `constraints`: Vector of `LinearConstraint` indicating the constraints.
- `bootstrap`: Number of bootstrap samples to perform (set to $0$, to avoid bootstrap). Defaults to $1000$.

The return value of the function is of type `ConditionalMeanResult`. The result and it's derivatives can be easily evaluated. Example:
```Julia
f=conditional_mean(df, x, y, ..)
# evaluate the result function
f(0.5)
# evaluate the result on a grid
X = collect(LinRange(0.0,1.0,100))
y = f(X)
# evaluate the second derivative
f''(0.5)
# or the first on a grid
f'(X)
```
If the bootstrap was conducted, so can the confidence interval by calling `ci(f, x, q)`, where x can either be a single point or a vector and `q` is a tuple of the lower and upper probability range of the confidence interval. If only a single value is provided, the ci is taken symmetrically $((1-q)/2, (1+q)/2)$. Note that a confidence interval can also be evaluated for derivatives i.e.
```Julia
lower, upper = ci(f', X, (0.025, 0.975))
```
[NOTE TO CLAUDE: Solving the optimization problem results in coefficients. The basis functions support addition and multiplication. This way one can construct a callable function object that easily allows for evaluation of the interpolator and it's exact derivatives. During bootstrapping, construct one such interpolator for each bootstrap. For the ci's, point-wise evaluate all of them and compute the quantiles.]
