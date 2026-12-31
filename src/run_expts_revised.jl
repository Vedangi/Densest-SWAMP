

# const DATA_DIR = "datafolder"
const REPO_ROOT = dirname(@__DIR__)
const DATA_DIR = joinpath(REPO_ROOT, "datafolder")
# Explicit paths relative to DATA_DIR: each dataset may live in a different folder.
const DATASETS = [
    joinpath("large-datasets", "house-committees.mat"),
    joinpath("large-datasets", "senate-committees.mat"),
    joinpath("large-datasets", "contact-high-school.mat"),
    joinpath("large-datasets", "contact-primary-school.mat"),
    # joinpath("small_benchmarks", "trivago-small", "trivago_379_lcc.mat"),
]

# 1 PeelMax, 2 Greedy, 3 PeelZero, 4 DegPeel,
# 5 PeelMaxProj, 6 GreedyProj, 7 PeelZeroProj, 8 DegPeelProj,
# 9 ILP, 10 ProjILP, 11 Flow, 12 ProjFlow.
const METHOD_IDS = [9]

# 1 standard, 2 all_but_one, 3 atleast_half, 4 scaled_power1,
# 5 scaled_power2, 6 power_0pt5, 7 atleast_two.
const REWARD_IDS = [3,7,2,6]

const GUROBI_THREADS = 32
const TIME_LIMIT = 8 * 60 * 60.0  # seconds, for the entire iterative ILP procedure
const DENSITY_TOL = 1e-6
# const RESULTS_ROOT = joinpath("results", "journal_rerun")
const RESULTS_ROOT = joinpath(REPO_ROOT, "results", "test_5min")
const RESUME = true  # skips any attempt with a saved result, including time-limit runs

# ===========================================================

using MAT, JSON, SparseArrays, Statistics, Dates, LinearAlgebra
include(joinpath(@__DIR__, "header.jl"))
BLAS.set_num_threads(1)

const EXPT_REWARDS = [
    "standard", "all_but_one", "atleast_half", "scaled_power1",
    "scaled_power2", "power_0pt5", "atleast_two",
]
const EXPT_METHODS = [
    "PeelMax", "Greedy", "PeelZero", "DegPeel", "PeelMaxProj",
    "GreedyProj", "PeelZeroProj", "DegPeelProj", "ILP",
    "ProjILP", "Flow", "ProjFlow",
]
const EXPT_DENSITY_TOL = DENSITY_TOL

# Preserve the flow tolerance defined by the old experiment driver.
flowtol = 1e-6

# JSON does not support NaN or infinity. Use null instead.
expt_json(x) = x
expt_json(x::AbstractFloat) = isfinite(x) ? x : nothing
expt_json(x::Missing) = nothing
expt_json(x::Symbol) = string(x)
expt_json(x::NamedTuple) = Dict(string(k) => expt_json(v) for (k, v) in pairs(x))
expt_json(x::AbstractDict) = Dict(string(k) => expt_json(v) for (k, v) in pairs(x))
expt_json(x::AbstractArray) = map(expt_json, x)
expt_json(x::Tuple) = map(expt_json, x)

function save_experiment_result(path, result)
    # Atomic rename prevents a partially written result.json.
    tmp = path * ".tmp"
    open(tmp, "w") do io
        JSON.print(io, expt_json(result))
        println(io)
    end
    mv(tmp, path; force=true)
end

expt_seconds(t) = (time_ns() - t) / 1e9

function make_experiment_rewards(obj, order)
    if obj == 1
        return standard_reward(order)
    elseif obj == 2
        return allbutone_reward(order)
    elseif obj == 3
        return atleast_half_reward(order)
    elseif obj == 4
        return scaled_power_reward(order, 1.0)
    elseif obj == 5
        return scaled_power_reward(order, 2.0)
    elseif obj == 6
        return power_reward(order, 0.5)
    else
        return atleast_two_reward(order)
    end
end

function run_experiment(datafile, obj, method, run_dir; threads=32, hours=10.0)
    @assert threads >= 1
    @assert isfinite(hours) && hours > 0
    datafile = abspath(datafile)
    run_dir = abspath(run_dir)
    isfile(datafile) || error("Dataset does not exist: $datafile")
    mkpath(run_dir)
    result_path = joinpath(run_dir, "result.json")
    ispath(result_path) && error("Result already exists: $result_path")
    # Never reuse a Gurobi log directory from an earlier run.
    method in (9, 10) && ispath(joinpath(run_dir, "gurobi")) &&
        error("Gurobi logs already exist in $run_dir; choose a new run directory.")

    started = time_ns()
    result = Dict{String,Any}(
        "dataset" => splitext(basename(datafile))[1],
        "datafile" => datafile,
        "reward_id" => obj,
        "reward" => EXPT_REWARDS[obj],
        "method_id" => method,
        "method" => EXPT_METHODS[method],
        "started_at_utc" => string(now(UTC)),
        "julia_version" => string(VERSION),
        "julia_threads" => Threads.nthreads(),
        "gurobi_threads" => (method in (9, 10) ? threads : nothing),
        "ilp_time_limit_seconds" => (method in (9, 10) ? hours * 3600.0 : nothing),
        "density_tolerance" => (method in (9, 10) ? EXPT_DENSITY_TOL : nothing),
        "status" => "RUNNING",
    )

    println("Dataset: ", result["dataset"])
    println("Reward: ", result["reward"], "; method: ", result["method"])
    println("Output: ", run_dir)
    flush(stdout)

    # Shared preprocessing; not included in algorithm_wall_seconds.
    prep_start = time_ns()
    data = matread(datafile)
    H = sparse(Float64.(data["H"]))
    M, n = size(H)
    n > 0 || error("Dataset has no vertices")
    order = vec(round.(Int64, sum(H, dims=2)))
    edge_list = incidence2elist(H)
    eweights = ones(Float64, M)
    reward_d, s_d, issup_list = make_experiment_rewards(obj, order)
    nonconvex = 0 in issup_list
    needs_vertex2edges = method in 1:8
    vertex2edges = needs_vertex2edges ? build_vertex_to_edges(edge_list) : nothing

    result["vertices"] = n
    result["hyperedges"] = M
    result["incidences"] = sum(order)
    result["max_edge_size"] = maximum(order; init=0)
    result["mean_edge_size"] = isempty(order) ? nothing : mean(order)
    result["nonconvex_reward_present"] = nonconvex
    result["preprocessing_seconds"] = expt_seconds(prep_start)

    projected_method = method in (5, 6, 7, 8, 10, 12)
    projection_applied = projected_method && nonconvex
    result["projected_method"] = projected_method
    result["projection_applied"] = projection_applied

    if method == 11 && nonconvex
        result["status"] = "SKIPPED_NONCONVEX_FLOW"
        result["algorithm_wall_seconds"] = nothing
        result["total_driver_seconds"] = expt_seconds(started)
        result["finished_at_utc"] = string(now(UTC))
        save_experiment_result(result_path, result)
        println("Skipped: the direct flow method requires convex rewards.")
        return result
    end

    # Retain original cumulative rewards for final objective evaluation.
    algo_start = time_ns()
    projection_start = time_ns()
    working_reward = projection_applied ?
        project_to_convex(deepcopy(reward_d), copy(issup_list)) : deepcopy(reward_d)
    result["projection_seconds"] = projection_applied ? expt_seconds(projection_start) : 0.0
    # Save a clean copy so methods cannot change the evaluation reward.
    evaluation_reward = projection_applied ? deepcopy(working_reward) : reward_d

    S_opt = Int64[]
    reported_runtime = nothing
    reported_density = nothing
    solver_info = nothing
    status = "COMPLETED"
    certified_original = nothing

    if method in (9, 10)
        inc_reward = cumulative_to_incremental(working_reward)
        eS, alpS, info = genden_ILP_full(
            edge_list, inc_reward, order, eweights, n, false;
            time_limit=hours * 3600.0,
            density_tol=EXPT_DENSITY_TOL,
            threads=threads,
            logdir=joinpath(run_dir, "gurobi"),
            return_info=true,
        )
        S_opt = findall(x -> x == 1, eS)
        reported_density = alpS
        reported_runtime = info.total_runtime
        solver_info = expt_json(info)
        status = string(info.status)
        certified_original = !projection_applied && info.certified
    elseif method in (11, 12)
        S, time_taken = densest(edge_list, working_reward)
        S_opt = collect(Int64, S)
        reported_runtime = time_taken
    else
        # All peeling methods use the same result and evaluation code.
        base_method = projected_method ? method - 4 : method
        if base_method == 4
            gp_res = peeling_by_degree_edge_list(edge_list, working_reward, vertex2edges)
        else
            se = if base_method == 1
                projection_applied ? [maximal_si(r) for r in working_reward] : deepcopy(s_d)
            elseif base_method == 2
                working_reward
            else
                all_zero_si(order)
            end
            gp_res = peeling_with_se_edge_list(edge_list, working_reward, se, vertex2edges)
        end
        S_opt = collect(Int64, gp_res["optsol"])
        reported_runtime = gp_res["total_dt"]
        reported_density = gp_res["optval"]
    end

    result["algorithm_wall_seconds"] = expt_seconds(algo_start)

    # Evaluate every method against the original problem, consistently.
    S_opt = sort!(unique!(S_opt))
    all(v -> 1 <= v <= n, S_opt) || error("Invalid vertex ID in solution")
    original_density = isempty(S_opt) ? 0.0 : hedensity_non_uniform(H, S_opt, reward_d)
    working_density = isempty(S_opt) ? 0.0 : hedensity_non_uniform(H, S_opt, evaluation_reward)
    if isempty(S_opt)
        etouchS_edges, einS_edges = Int64[], Int64[]
    else
        _, etouchS_edges = etouchS(H, S_opt)
        _, einS_edges = einS(H, order, S_opt)
    end

    result["status"] = status
    result["certified_original"] = certified_original
    result["density"] = original_density
    result["working_reward_density"] = working_density
    result["method_reported_density"] = reported_density
    result["method_reported_seconds"] = reported_runtime
    result["solution_size"] = length(S_opt)
    result["solution"] = S_opt
    result["contained_edges"] = collect(einS_edges)
    result["touched_edges"] = collect(etouchS_edges)
    result["solver_info"] = solver_info
    # A projected ILP's upper bound is NOT an upper bound for the original problem.
    if !isnothing(solver_info)
        result["solver_bound_applies_to"] = projection_applied ? "projected_reward" : "original_reward"
    end
    result["total_driver_seconds"] = expt_seconds(started)
    result["finished_at_utc"] = string(now(UTC))

    save_experiment_result(result_path, result)
    println("Status: ", status)
    println("Original density: ", original_density)
    println("Solution size: ", length(S_opt))
    println("Algorithm wall time (seconds): ", result["algorithm_wall_seconds"])
    println("Saved: ", result_path)
    flush(stdout)
    return result
end


# -----------------------------------------------------------------------------
# Sequential experiment loop, with independent logs and resumable results
# -----------------------------------------------------------------------------

function experiment_attempts(job_dir)
    isdir(job_dir) || return String[]
    return sort([p for p in readdir(job_dir; join=true)
        if isdir(p) && occursin(r"^attempt_[0-9]+$", basename(p))];
        by=p -> parse(Int, split(basename(p), "_")[end]))
end

function existing_result(job_dir, datafile, method)
    for attempt in reverse(experiment_attempts(job_dir))
        path = joinpath(attempt, "result.json")
        if isfile(path)
            old = JSON.parsefile(path)
            get(old, "datafile", nothing) == datafile || continue
            if method in (9, 10)
                get(old, "gurobi_threads", nothing) == GUROBI_THREADS || continue
                get(old, "ilp_time_limit_seconds", nothing) == TIME_LIMIT || continue
                get(old, "density_tolerance", nothing) == DENSITY_TOL || continue
            end
            return path
        end
    end
    return nothing
end

function new_attempt(job_dir)
    attempts = experiment_attempts(job_dir)
    idx = isempty(attempts) ? 1 : parse(Int, split(basename(last(attempts)), "_")[end]) + 1
    path = joinpath(job_dir, "attempt_" * lpad(string(idx), 3, '0'))
    mkpath(job_dir)
    mkdir(path) # Never overwrite an earlier attempt.
    return path
end

const SUMMARY_FIELDS = [
    "dataset", "reward", "method", "status", "density", "solution_size",
    "certified_original", "solver_bound_applies_to", "upper_bound",
    "absolute_gap", "relative_gap", "iterations", "algorithm_wall_seconds",
    "method_reported_seconds", "preprocessing_seconds", "projection_seconds",
    "solve_time", "build_time", "total_runtime", "vertices", "hyperedges",
    "gurobi_threads", "ilp_time_limit_seconds", "result_path",
]

function summary_value(v)
    isnothing(v) && return ""
    ismissing(v) && return ""
    # TSV escaping for path/status text.
    return replace(string(v), '\t' => ' ', '\n' => ' ', '\r' => ' ')
end

function write_summary_row(io, result, path)
    row = Dict{String,Any}(string(k) => v for (k, v) in pairs(result))
    solver = get(row, "solver_info", nothing)
    if !isnothing(solver)
        for key in ("upper_bound", "absolute_gap", "relative_gap",
                    "iterations", "solve_time", "build_time", "total_runtime")
            row[key] = get(solver, key, nothing)
        end
    end
    row["result_path"] = path
    println(io, join([summary_value(get(row, k, nothing)) for k in SUMMARY_FIELDS], '\t'))
    flush(io)
end

function gurobi_version_string()
    major, minor, technical = Ref{Cint}(0), Ref{Cint}(0), Ref{Cint}(0)
    Gurobi.GRBversion(major, minor, technical)
    return join((major[], minor[], technical[]), ".")
end

function run_experiments()
    all(i -> 1 <= i <= length(EXPT_METHODS), METHOD_IDS) || error("Invalid method ID")
    all(i -> 1 <= i <= length(EXPT_REWARDS), REWARD_IDS) || error("Invalid reward ID")
    datafiles = [abspath(joinpath(DATA_DIR, name)) for name in DATASETS]
    for path in datafiles
        isfile(path) || error("Input dataset not found: $path. Check DATA_DIR/DATASETS.")
    end
    names = [splitext(basename(p))[1] for p in datafiles]
    length(unique(names)) == length(names) || error("Dataset basenames must be unique.")

    mkpath(RESULTS_ROOT)
    # A separate summary per launch; previous summaries remain intact.
    stamp = string(Dates.format(now(UTC), dateformat"yyyymmdd_HHMMSS"), "_", getpid())
    summary_path = joinpath(RESULTS_ROOT, "summary_" * stamp * ".tsv")
    config_path = joinpath(RESULTS_ROOT, "config_" * stamp * ".json")
    save_experiment_result(config_path, Dict(
        "datasets" => datafiles,
        "methods" => METHOD_IDS,
        "rewards" => REWARD_IDS,
        "gurobi_threads" => GUROBI_THREADS,
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
        "ilp_time_limit_seconds" => TIME_LIMIT,
        "density_tolerance" => DENSITY_TOL,
        "execution" => "sequential",
        "resume" => RESUME,
        "julia_version" => string(VERSION),
        "jump_version" => string(Base.pkgversion(JuMP)),
        "gurobi_jl_version" => string(Base.pkgversion(Gurobi)),
        "gurobi_optimizer_version" => gurobi_version_string(),
    ))

    total = length(datafiles) * length(unique(REWARD_IDS)) * length(unique(METHOD_IDS))
    completed = 0
    failures = 0
    open(summary_path, "w") do summary
        println(summary, join(SUMMARY_FIELDS, '\t'))
        flush(summary)
        # Change the loop order if you want to prioritize reward functions over datasets.
        for datafile in datafiles, obj in unique(REWARD_IDS), method in unique(METHOD_IDS)
            completed += 1
            dataset = splitext(basename(datafile))[1]
            reward_name, method_name = EXPT_REWARDS[obj], EXPT_METHODS[method]
            job_dir = joinpath(RESULTS_ROOT, dataset, reward_name, method_name)
            old_result = RESUME ? existing_result(job_dir, datafile, method) : nothing
            if !isnothing(old_result)
                println("[$completed/$total] Reusing $dataset / $reward_name / $method_name")
                write_summary_row(summary, JSON.parsefile(old_result), old_result)
                flush(stdout)
                continue
            end

            run_dir = new_attempt(job_dir)
            result_path = joinpath(run_dir, "result.json")
            log_path = joinpath(run_dir, "console.log")
            println("[$completed/$total] Starting $dataset / $reward_name / $method_name")
            println("  Log: ", abspath(log_path))
            flush(stdout)
            try
                result = open(log_path, "w") do log
                    redirect_stdout(log) do
                        redirect_stderr(log) do
                            try
                                run_experiment(datafile, obj, method, run_dir;
                                    threads=GUROBI_THREADS, hours=TIME_LIMIT / 3600.0)
                            catch err
                                showerror(stderr, err, catch_backtrace())
                                println(stderr)
                                flush(stderr)
                                rethrow()
                            end
                        end
                    end
                end
                write_summary_row(summary, result, result_path)
                println("  Finished: ", result["status"], "; density = ", get(result, "density", "N/A"))
            catch err
                # The failed attempt has its own logs. Leave it without result.json
                # so RESUME=true will retry it in a fresh attempt directory.
                err isa InterruptException && rethrow()
                err isa OutOfMemoryError && rethrow()
                failures += 1
                println(stderr, "  ERROR: ", sprint(showerror, err), "; see ", log_path)
                write_summary_row(summary, Dict(
                    "dataset" => dataset, "reward" => reward_name,
                    "method" => method_name, "status" => "ERROR",
                ), log_path)
            finally
                flush(stdout)
                flush(stderr)
                GC.gc()
            end
        end
    end
    println("Batch finished; $failures experiment(s) failed.")
    println("Summary saved to ", abspath(summary_path))
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    run_experiments()
end
