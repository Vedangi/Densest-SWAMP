
using Gurobi
using SparseArrays
using LinearAlgebra
using JuMP

const gurobi_env = Gurobi.Env()

"""
Solve the decision ILP for a given density threshold alp.

The objective is:
    max f(S) - alp * |S|

EdgeList[e] contains the vertices of hyperedge e.
reward_d[e][i+1] is the marginal reward for including
the i-th vertex of hyperedge e.
order[e] is the size of hyperedge e.
eweights[e] is the weight of hyperedge e.

The solver also records its termination status, best objective
bound, runtime, and experimental configuration.

The original three-value return interface is preserved unless
return_info=true is specified.
"""
function genden_decision(
    alp::Float64,
    EdgeList::Vector{Vector{Int64}},
    reward_d::Vector{Vector{Float64}},
    order::Vector{Int64},
    eweights::Vector{Float64},
    n::Int64,
    pair2lin::Dict,
    outflag::Bool=false;
    remaining_time::Real=36000.0,
    threads::Int=32,
    logfile::Union{Nothing,String}=nothing,
    return_info::Bool=false
)

    build_start = time_ns()

    # Number of auxiliary variables
    L = sum(order)
    M = length(EdgeList)

    # Set up Gurobi model
    m = Model(() -> Gurobi.Optimizer(gurobi_env))

    # =====================================================
    # GUROBI CONFIGURATION
    # =====================================================

    set_optimizer_attribute(m, "Threads", threads)
    set_optimizer_attribute(m, "Seed", 0)

    # Default numerical tolerances, explicitly specified
    set_optimizer_attribute(m, "FeasibilityTol", 1e-6)
    set_optimizer_attribute(m, "IntFeasTol", 1e-5)
    set_optimizer_attribute(m, "OptimalityTol", 1e-6)

    # MIP optimality tolerances
    set_optimizer_attribute(m, "MIPGap", 1e-4)
    set_optimizer_attribute(m, "MIPGapAbs", 1e-10)

    # Control solver logging
    set_optimizer_attribute(
        m,
        "OutputFlag",
        Int(outflag || logfile !== nothing)
    )

    set_optimizer_attribute(m, "LogToConsole", Int(outflag))

    if logfile !== nothing
        mkpath(dirname(logfile))
        set_optimizer_attribute(m, "LogFile", logfile)
    end

    # =====================================================
    # ILP FORMULATION
    # =====================================================

    @variable(m, y[1:L], Bin)
    @variable(m, x[1:n], Bin)

    # Maximize f(S) - alp * |S|
    @objective(
        m, Max,
        -alp * sum(x[i] for i = 1:n)
        +
        sum(
            eweights[e] *
            sum(
                reward_d[e][i+1] *
                y[pair2lin[(e, i)]]
                for i = 1:order[e]
            )
            for e = 1:M
        )
    )

    for e = 1:M

        edge = EdgeList[e]

        for i = 1:order[e]

            l = pair2lin[(e, i)]

            # Equivalent to:
            # y[l] <= (1/i) * sum(x[v] for v in edge)
            #
            # Using integer coefficients avoids fractions.
            # Since y is binary, y[l] can be 1 only if
            # at least i vertices of the edge are selected.

            @constraint(
                m,
                i * y[l] <= sum(x[v] for v in edge)
            )
        end
    end

    build_time = (time_ns() - build_start) / 1e9

    # =====================================================
    # PRINT MODEL AND SOLVER INFORMATION
    # =====================================================

    println("\n========== ILP CONFIGURATION ==========")
    println("Alpha: ", alp)
    println("Vertices: ", n)
    println("Hyperedges: ", M)
    println("Maximum hyperedge size: ", maximum(order; init=0))

    println("Number of variables: ", num_variables(m))

    println(
        "Number of structural constraints: ",
        num_constraints(
            m;
            count_variable_in_set_constraints=false
        )
    )

    for param in [
        "Threads",
        "Seed",
        "FeasibilityTol",
        "IntFeasTol",
        "OptimalityTol",
        "MIPGap",
        "MIPGapAbs",
        "NumericFocus",
        "MIPFocus",
        "Presolve",
        "Method"
    ]

        println(
            param, " = ",
            get_optimizer_attribute(m, param)
        )
    end

    println("Model construction time (s): ", build_time)

    # Account for model construction and setup time in the
    # remaining overall experimental time budget.

    elapsed = (time_ns() - build_start) / 1e9

    solver_time_limit = max(
        0.0,
        Float64(remaining_time) - elapsed
    )

    set_optimizer_attribute(
        m,
        "TimeLimit",
        solver_time_limit
    )

    println(
        "Solver time limit (s): ",
        get_optimizer_attribute(m, "TimeLimit")
    )

    flush(stdout)

    # =====================================================
    # SOLVE ILP
    # =====================================================

    JuMP.optimize!(m)

    # =====================================================
    # RETRIEVE SOLVER RESULTS
    # =====================================================

    status = termination_status(m)
    pstatus = primal_status(m)
    runtime = solve_time(m)

    # A missing bound must not be mistaken for a zero bound.
    bound = try
        objective_bound(m)
    catch
        Inf
    end

    nodes_explored = try
        node_count(m)
    catch
        missing
    end

    println("\n========== ILP RESULTS ==========")
    println("Termination status: ", status)
    println("Primal status: ", pstatus)
    println("Raw solver status: ", raw_status(m))
    println("Result count: ", result_count(m))
    println("Best objective bound: ", bound)
    println("Solver runtime (s): ", runtime)
    println("Branch-and-bound nodes: ", nodes_explored)

    # Default values when no feasible incumbent is available
    X = nothing
    Y = nothing
    OPT = nothing

    absolute_mip_gap = missing
    relative_mip_gap = missing

    # Only access the variables if Gurobi returned
    # a feasible incumbent.
    if has_values(m) &&
       pstatus == JuMP.MOI.FEASIBLE_POINT

        X = JuMP.value.(x)
        Y = JuMP.value.(y)
        OPT = JuMP.objective_value(m)

        absolute_mip_gap = abs(bound - OPT)

        println("Incumbent objective: ", OPT)
        println("Absolute MIP gap: ", absolute_mip_gap)

        if OPT != 0.0

            relative_mip_gap = relative_gap(m)

            println(
                "Relative MIP gap: ",
                relative_mip_gap
            )

        else

            println(
                "Relative MIP gap: N/A (zero incumbent)"
            )
        end

        println(
            "Selected subset size: ",
            sum(round.(Int64, X))
        )

    else

        println("No feasible incumbent available.")
    end

    flush(stdout)

    info = (
        status = status,
        primal_status = pstatus,
        objective_bound = bound,
        incumbent_objective = OPT,
        absolute_mip_gap = absolute_mip_gap,
        relative_mip_gap = relative_mip_gap,
        solve_time = runtime,
        build_time = build_time,
        nodes_explored = nodes_explored,
        time_limit = solver_time_limit
    )

    # Backward compatibility with the original function.
    if return_info
        return X, Y, OPT, info
    else
        return X, Y, OPT
    end
end


"""
Compute the original generalized densest subhypergraph objective
for a set S.

The input eS is either:
    - a binary indicator vector of length n, or
    - a vector of selected vertex indices of length less than n.

The ILP routine uses the binary indicator representation.
"""
function check_gdsh_objective(
    eS::Vector{Int64},
    EdgeList::Vector{Vector{Int64}},
    reward_d::Vector{Vector{Float64}},
    order::Vector{Int64},
    eweights::Vector{Float64},
    n::Int64
)

    if length(eS) < n

        S = eS
        Snum = length(S)
        eS = zeros(Int64, n)
        eS[S] .= 1

    else

        Snum = sum(eS)
    end

    if Snum == 0
        return 0.0
    end

    M = length(EdgeList)
    reward = 0.0

    for e = 1:M

        edge = EdgeList[e]

        # Number of vertices of edge e contained in S
        se = round(Int64, sum(eS[edge]))

        # The first element of reward_d corresponds to
        # zero selected vertices.
        reward += eweights[e] *
                  sum(reward_d[e][2:se+1])
    end

    return reward / Snum
end


"""
Save the selected vertices of the current best feasible solution.

Called after each completed iteration so that the best known
solution is preserved even if a later ILP call is interrupted.
"""
function save_best_swamp_solution(
    logdir::Union{Nothing,String},
    Sbest::Vector{Int64},
    density::Float64
)

    if logdir === nothing
        return
    end

    mkpath(logdir)

    open(joinpath(logdir, "best_solution.txt"), "w") do io

        println(io, "Density: ", density)
        println(io, "Solution size: ", sum(Sbest))
        println(io, "Selected vertices:")

        for v in findall(==(1), Sbest)
            println(io, v)
        end
    end
end


"""
Repeatedly solve the decision ILP to find the densest SWAMP.

Assumes nonnegative marginal reward values and nonnegative
hyperedge weights.

The algorithm maintains:
    - the best feasible density found so far;
    - an upper bound on the globally optimal density;
    - numerical optimality certificates.

The time limit is applied across the entire iterative procedure,
including model construction.

A run is labeled CERTIFIED only if the best available numerical
upper bound differs from the best feasible density by at most
density_tol.

The original two-value return interface is preserved unless
return_info=true is specified.
"""
function genden_ILP_full(
    EdgeList::Vector{Vector{Int64}},
    reward_d::Vector{Vector{Float64}},
    order::Vector{Int64},
    eweights::Vector{Float64},
    n::Int64,
    outflag::Bool=false;
    time_limit::Real=36000.0,
    density_tol::Float64=1e-6,
    threads::Int=32,
    logdir::Union{Nothing,String}=nothing,
    return_info::Bool=false
)

    @assert n > 0 "Hypergraph must contain vertices."
    @assert time_limit > 0 "Time limit must be positive."
    @assert density_tol >= 0 "Tolerance must be nonnegative."
    @assert threads > 0 "Thread count must be positive."

    start_time = time_ns()

    M = length(EdgeList)

    # =====================================================
    # INITIALIZE
    # =====================================================

    # Start with the density of the entire hypergraph.
    eS = ones(Int64, n)

    alpbest = Float64(
        check_gdsh_objective(
            eS,
            EdgeList,
            reward_d,
            order,
            eweights,
            n
        )
    )

    Sbest = copy(eS)

    # Upper bound on the globally optimal SWAMP density.
    density_ub = Inf

    # Runtime counters
    total_solve_time = 0.0
    total_build_time = 0.0

    iter = 0
    run_status = "UNCERTIFIED"

    println("\n========================================")
    println("INITIAL EXPERIMENT CONFIGURATION")
    println("========================================")
    println("Vertices: ", n)
    println("Hyperedges: ", M)
    println("Maximum hyperedge size: ", maximum(order; init=0))
    println("Full hypergraph density: ", alpbest)
    println("Total time budget (s): ", time_limit)
    println("Gurobi threads: ", threads)
    println("Density certification tolerance: ", density_tol)
    println("========================================")

    if logdir !== nothing

        mkpath(logdir)

        # Create machine-readable per-iteration log.
        open(
            joinpath(logdir, "iterations.tsv"),
            "w"
        ) do io

            println(
                io,
                join([
                    "iteration",
                    "alpha",
                    "termination_status",
                    "primal_status",
                    "incumbent_objective",
                    "objective_bound",
                    "absolute_mip_gap",
                    "relative_mip_gap",
                    "recomputed_density",
                    "recomputed_residual",
                    "best_density",
                    "density_upper_bound",
                    "absolute_density_gap",
                    "solution_size",
                    "solve_time",
                    "build_time",
                    "nodes_explored",
                    "solver_time_limit"
                ], "\t")
            )
        end
    end

    # Save the initial feasible solution.
    save_best_swamp_solution(logdir, Sbest, alpbest)

    # =====================================================
    # MAP AUXILIARY VARIABLES
    # =====================================================

    pair2lin = Dict()
    next = 0

    for e = 1:M

        for i = 1:length(EdgeList[e])

            next += 1
            pair2lin[(e, i)] = next
        end
    end

    # =====================================================
    # ITERATIVE ILP PROCEDURE
    # =====================================================

    while true

        elapsed = (time_ns() - start_time) / 1e9
        remaining_time = Float64(time_limit) - elapsed

        # Check the time budget for the complete procedure.
        if remaining_time <= 0

            run_status = "TIME_LIMIT"

            println("Overall time limit reached.")
            break
        end

        iter += 1

        # Remember the threshold used for this ILP.
        # This is needed when converting the objective bound
        # to a bound on the optimal density.
        alp = alpbest

        println("\n========== ITERATION $iter ==========")
        println("Current best density: ", alpbest)
        println("Elapsed wall-clock time (s): ", elapsed)
        println("Remaining time (s): ", remaining_time)

        logfile = if logdir === nothing
            nothing
        else
            joinpath(logdir, "iteration_$(iter).log")
        end

        # Solve the decision problem.
        X, Y, OPT, info = genden_decision(
            alp,
            EdgeList,
            reward_d,
            order,
            eweights,
            n,
            pair2lin,
            outflag;
            remaining_time=remaining_time,
            threads=threads,
            logfile=logfile,
            return_info=true
        )

        total_solve_time += info.solve_time
        total_build_time += info.build_time

        improved = false
        alpnew = missing
        recomputed_residual = missing

        numerical_issue = false

        # =================================================
        # VERIFY AND UPDATE THE FEASIBLE SOLUTION
        # =================================================

        if X !== nothing

            X = round.(Int64, X)

            # Check that the rounded vector is binary.
            if !all(v -> v == 0 || v == 1, X)

                println("WARNING: Nonbinary rounded solution.")
                numerical_issue = true

            else

                # Recompute the original objective independently
                # of the auxiliary ILP variables.
                alpnew = check_gdsh_objective(
                    X,
                    EdgeList,
                    reward_d,
                    order,
                    eweights,
                    n
                )

                println("Recomputed SWAMP density: ", alpnew)
                println("Selected subset size: ", sum(X))

                # Independently computed decision objective:
                # f(S) - alp * |S|
                recomputed_residual = (alpnew - alp) * sum(X)

                println(
                    "Recomputed decision objective: ",
                    recomputed_residual
                )

                println(
                    "Solver/recomputed objective difference: ",
                    OPT - recomputed_residual
                )

                # Update the best feasible solution even if
                # the current ILP terminated at the time limit.
                if alpnew > alpbest

                    Sbest = copy(X)
                    alpbest = alpnew
                    improved = true

                    println(
                        "Found better feasible density: ",
                        alpbest
                    )

                    save_best_swamp_solution(
                        logdir,
                        Sbest,
                        alpbest
                    )
                end
            end

        else

            println("No new feasible solution returned.")
        end

        # =================================================
        # COMPUTE UPPER BOUND ON OPTIMAL SWAMP DENSITY
        # =================================================

        bound = info.objective_bound

        # Conservative selection of solver statuses for
        # which the reported objective bound is used.
        valid_status = info.status in (
            JuMP.MOI.OPTIMAL,
            JuMP.MOI.TIME_LIMIT,
            JuMP.MOI.INTERRUPTED
        )

        if valid_status && isfinite(bound)

            # The empty set is feasible for the decision ILP
            # and has objective zero. Therefore, a substantially
            # negative upper bound indicates an inconsistency.
            if bound < -density_tol

                println(
                    "WARNING: Unexpected negative objective bound."
                )

                numerical_issue = true
            end

            # The solver bound must also be consistent with
            # independently evaluated feasible solutions.
            if !ismissing(recomputed_residual) &&
               bound < recomputed_residual - density_tol

                println(
                    "WARNING: Objective bound is below a ",
                    "recomputed feasible decision objective."
                )

                numerical_issue = true
            end

            if !numerical_issue

                # If U upper-bounds
                # max_S [f(S) - alp * |S|],
                # then alp + U upper-bounds the optimal density,
                # since any nonempty solution has |S| >= 1.
                iteration_ub = alp + max(0.0, bound)

                density_ub = min(
                    density_ub,
                    iteration_ub
                )
            end
        end

        # Check that the global density bound is consistent
        # with the best known feasible density.
        if density_ub < alpbest - density_tol

            println(
                "WARNING: Density upper bound is below ",
                "the best known feasible density."
            )

            numerical_issue = true
        end

        # Do not report a numerical certificate when bounds
        # are inconsistent.
        if numerical_issue

            density_ub = Inf
        end

        abs_gap = max(
            0.0,
            density_ub - alpbest
        )

        println("Best feasible density: ", alpbest)
        println("Density upper bound: ", density_ub)
        println("Absolute density gap: ", abs_gap)
        println("Best solution size: ", sum(Sbest))

        save_best_swamp_solution(
            logdir,
            Sbest,
            alpbest
        )

        # =================================================
        # SAVE PER-ITERATION RESULTS
        # =================================================

        if logdir !== nothing

            open(
                joinpath(logdir, "iterations.tsv"),
                "a"
            ) do io

                row = [
                    iter,
                    alp,
                    string(info.status),
                    string(info.primal_status),
                    OPT,
                    bound,
                    info.absolute_mip_gap,
                    info.relative_mip_gap,
                    alpnew,
                    recomputed_residual,
                    alpbest,
                    density_ub,
                    abs_gap,
                    sum(Sbest),
                    info.solve_time,
                    info.build_time,
                    info.nodes_explored,
                    info.time_limit
                ]

                println(io, join(row, "\t"))
            end
        end

        flush(stdout)

        # =================================================
        # STOPPING CRITERIA
        # =================================================

        # Case 1: Numerical inconsistency.
        if numerical_issue

            run_status = "NUMERICAL_ISSUE"
            break
        end

        # Case 2: Numerically certified optimal density.
        if valid_status &&
           isfinite(density_ub) &&
           abs_gap <= density_tol

            run_status = "CERTIFIED"

            println(
                "Optimal density certified within tolerance ",
                density_tol
            )

            break
        end

        # Case 3: Solver time limit reached.
        if info.status == JuMP.MOI.TIME_LIMIT

            run_status = "TIME_LIMIT"

            println(
                "Time limit reached without an ",
                "optimality certificate."
            )

            break
        end

        # Case 4: Solver interrupted.
        if info.status == JuMP.MOI.INTERRUPTED

            run_status = "INTERRUPTED"

            println(
                "Solver interrupted. ",
                "Retaining the best feasible solution."
            )

            break
        end

        # Case 5: Other abnormal solver termination.
        if info.status != JuMP.MOI.OPTIMAL

            run_status = string(info.status)

            println(
                "Solver did not terminate normally: ",
                info.status
            )

            break
        end

        # Case 6: No improvement, but the bound does not
        # establish numerical optimality.
        if !improved

            run_status = "NO_IMPROVEMENT_UNCERTIFIED"

            println(
                "No improvement found, but the objective ",
                "bound does not certify optimality."
            )

            break
        end
    end

    # =====================================================
    # FINAL RESULTS
    # =====================================================

    # Account for minor floating-point roundoff.
    final_upper_bound = max(
        alpbest,
        density_ub
    )

    final_gap = max(
        0.0,
        final_upper_bound - alpbest
    )

    # Gap relative to the upper bound on optimal density.
    relative_density_gap = if isfinite(final_upper_bound) &&
                              final_upper_bound > 0.0

        final_gap / final_upper_bound

    elseif final_upper_bound == 0.0

        0.0

    else

        Inf
    end

    total_runtime = (time_ns() - start_time) / 1e9

    summary = (
        status = run_status,
        certified = run_status == "CERTIFIED",
        density = alpbest,
        upper_bound = final_upper_bound,
        absolute_gap = final_gap,
        relative_gap = relative_density_gap,
        density_tolerance = density_tol,
        solution_size = sum(Sbest),
        vertices = n,
        hyperedges = M,
        max_edge_size = maximum(order; init=0),
        iterations = iter,
        threads = threads,
        time_limit = time_limit,
        solve_time = total_solve_time,
        build_time = total_build_time,
        total_runtime = total_runtime
    )

    println("\n========================================")
    println("FINAL EXPERIMENT SUMMARY")
    println("========================================")

    println("Run status: ", summary.status)
    println("Certified: ", summary.certified)
    println("Number of ILP calls: ", summary.iterations)
    println("Best feasible density: ", summary.density)
    println("Density upper bound: ", summary.upper_bound)
    println("Absolute density gap: ", summary.absolute_gap)

    println(
        "Relative density gap: ",
        summary.relative_gap
    )

    println(
        "Numerical density tolerance: ",
        summary.density_tolerance
    )

    println("Final solution size: ", summary.solution_size)
    println("Selected vertices: ", findall(==(1), Sbest))

    println(
        "Total Gurobi solve time (s): ",
        summary.solve_time
    )

    println(
        "Total model construction time (s): ",
        summary.build_time
    )

    println(
        "Total wall-clock runtime (s): ",
        summary.total_runtime
    )

    println("========================================")

    # Save final experimental summary.
    if logdir !== nothing

        open(
            joinpath(logdir, "summary.txt"),
            "w"
        ) do io

            for (key, value) in pairs(summary)
                println(io, key, " = ", value)
            end
        end
    end

    save_best_swamp_solution(
        logdir,
        Sbest,
        alpbest
    )

    flush(stdout)

    # Maintain compatibility with existing experiment scripts.
    if return_info

        return Sbest, alpbest, summary

    else

        return Sbest, alpbest
    end
end
