
#   This is the use for AUCC scoring function
#   with DBScan Clustering and Datasets from CSV files

println("Installation Phase")

using Pkg

Pkg.add([
    "Clustering",
    "Distances",
    "StatsBase",
    "Statistics",
    "DataFrames",
    "CSV"
])

include("aucc.jl")

println("Import Phase")

using CSV
using DataFrames
using Clustering
using Distances

using .aucc

println("Reading Dataset Phase")

csv_path = joinpath(@__DIR__, "..", "datasets", "iris.csv")

df = CSV.read(
    csv_path,
    DataFrame
)

X = Matrix{Float64}(df)

# Clustering.jl expects observations in columns
points = permutedims(X)

println("DBScan Clustering Phase")

# DBSCAN
result = Clustering.dbscan(
    points,
    0.5;
    metric=Euclidean(),
    min_neighbors=5,
    min_cluster_size=1
)

# Julia uses 0 for noise
labels = copy(result.assignments)

# Convert noise to Python convention
labels[labels .== 0] .= -1

println("DBScan writing labels")

CSV.write(
    "../results/julia/iris_labels.csv",
    DataFrame(label=labels)
)

println("Clusters: ", length(unique(filter(!=(-1), labels))))
println("Noise: ", count(==(-1), labels))