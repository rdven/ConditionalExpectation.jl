module ConditionalExpectation

using Convex, SCS
using QuadGK
using DataFrames
using Random

# basic frame-work to build upon
include("basis_functions.jl")
include("constraints.jl")
include("regularization.jl")
include("fit.jl")

export ConditionalExpectationResult, conditional_expectation

struct ConditionalExpectationResult

end

function conditional_expectation()::ConditionalExpectationResult

end


end # module ConditionalExpectation
