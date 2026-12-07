
#   This is the beginning of AUCC Project in Julia.
#   Everything is WIP.
#   I'll be translating more and more functions that are called in the original library of AUCC.

function euclidean_distance(x, y)

    distance = 0.0

    for i in eachindex(x)
        distance += (x[i] - y[i])^2
    end

    return sqrt(distance)

end

#   Test Example of the function(x,y):

X = [
    5,
    3,
    7,
    4,
    2
]

Y = [
    2,
    4,
    9,
    1,
    0
]

Z = euclidean_distance(X, Y)
println(Z)