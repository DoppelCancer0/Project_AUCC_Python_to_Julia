
#   This file is for the AUCC function only;

module aucc

export aucc

using Pkg

Pkg.add([
    "Clustering",
    "Distances",
    "StatsBase",
    "Statistics",
    "DataFrames",
    "CSV"
])

using Clustering
using Distances
using StatsBase
using Statistics
using DataFrames
using CSV


    #   Function AUCC


function aucc_function(
    X::AbstractMatrix,
    labels::AbstractVector;
    metric = Euclidean()
)

    n = size(X, 2)

    length(labels) == n ||
        throw(ArgumentError("Labels and observations must have the same length"))

    n >= 3 ||
        throw(ArgumentError("At least three observations are required"))

    any(ismissing, labels) &&
        throw(ArgumentError("Missing labels are not allowed"))

    # Generate all unordered pairs
    distances = Float64[]
    within = Bool[]

    for j in 2:n
        for i in 1:(j-1)

            push!(
                distances,
                evaluate(metric, X[:, i], X[:, j])
            )

            push!(
                within,
                labels[i] == labels[j]
            )

        end
    end

    # Count within-cluster and between-cluster pairs
    W = count(within)
    B = length(within) - W

    if W == 0 || B == 0
        throw(ArgumentError(
            "Both within-cluster and between-cluster pairs are required"
        ))
    end

    # Average ranks, descending distance order
    ranks = tiedrank(-distances)

    # AUCC calculation
    score = (
        sum(ranks[within]) - W * (W + 1) / 2
    ) / (W * B)

    return score
end
end