# scripts/pomdp_demo.jl
#
# Self-contained demonstration of the DevOps POMDP pipeline.
# Shows how the agent's particle belief tracks the hidden true state across 5 decision steps, each with a fixed random seed for reproducibility.
#
# Run from the repo root:
#   julia scripts/pomdp_demo.jl

include(joinpath(@__DIR__, "..", "pomdp_sample.jl"))

using Random
using Printf

# ── Initial conditions ────────────────────────────────────────────────────────

rng = MersenneTwister(20260802)

# True latent state: stressed team, high debt, slow delivery
state = DevOpsState(480.0, 7.0, 1.5, 0.25, 72.0, 2.8)

# Constraint context: mid-quarter, some budget spent, no headcount freeze
context = ConstraintContext(
    quarterly_budget    = 100.0,
    spent_budget        = 15.0,
    headcount_frozen    = false,
    current_cognitive_load = 0.20,
    max_cognitive_load  = 1.0,
    major_refactor_active = false,
)

# Observation model with default noise parameters
obs_model = ObservationModel()

# Seed the initial belief with 200 particles drawn around the true state
# by adding small Gaussian jitter — simulating imperfect initial knowledge.
function jitter_state(base::DevOpsState, rng::AbstractRNG)
    return DevOpsState(
        base.pr_size             + 30.0  * randn(rng),
        base.lead_time           + 1.0   * randn(rng),
        base.deployment_frequency + 0.3  * randn(rng),
        base.change_failure_rate  + 0.05 * randn(rng),
        base.tech_debt            + 8.0  * randn(rng),
        base.team_morale          + 0.3  * randn(rng),
    )
end

n_particles = 200
init_particles = [jitter_state(state, rng) for _ in 1:n_particles]
belief = BeliefState(init_particles, fill(1.0 / n_particles, n_particles))

# Intervention preference order — pick the first feasible match by name
intervention_preference = [
    ("TechDebtSprint", true),    # with IC hire if budget allows
    ("TechDebtSprint", false),
    ("AddTestCoverage", false),
    ("WIPLimit", false),
    ("None", false),
]

function choose_action(state, context)
    feasible = feasible_actions(state, context)
    for (name, hire) in intervention_preference
        match = findfirst(a -> a.intervention == name && a.hire_ic == hire, feasible)
        if match !== nothing
            return feasible[match]
        end
    end
    return DevOpsAction("None", 0.0, false)
end

# ── Header ────────────────────────────────────────────────────────────────────

println()
println("=" ^ 72)
println("  DevOps POMDP — 5-step belief tracking demo")
println("=" ^ 72)
println()
println("  Legend")
println("    True state  : the latent ground truth (hidden from agent)")
println("    Belief mean : the agent's weighted particle mean estimate")
println("    ESS         : effective sample size (max = $n_particles particles)")
println()

# ── Helper: print one row ─────────────────────────────────────────────────────

function print_step(step, action, true_s, obs, bm, ess, rwd)
    println("─" ^ 72)
    @printf("  Step %-2d  action: %s\n", step, action)
    println()
    @printf("  %-26s  %8s  %8s  %8s\n", "Field", "True", "Observed", "Belief μ")
    @printf("  %-26s  %8s  %8s  %8s\n", "─"^26, "─"^8, "─"^8, "─"^8)
    for (label, tv, ov, bv) in [
        ("pr_size (lines)",         true_s.pr_size,              obs.pr_size,              bm.pr_size),
        ("lead_time (weeks)",       true_s.lead_time,             obs.lead_time,            bm.lead_time),
        ("deploy_freq (per week)",  true_s.deployment_frequency,  obs.deployment_frequency, bm.deployment_frequency),
        ("change_fail_rate",        true_s.change_failure_rate,   obs.change_failure_rate,  bm.change_failure_rate),
        ("tech_debt (score)",       true_s.tech_debt,             obs.tech_debt_proxy,      bm.tech_debt),
        ("team_morale (1–5)",       true_s.team_morale,           obs.team_morale_proxy,    bm.team_morale),
    ]
        @printf("  %-26s  %8.2f  %8.2f  %8.2f\n", label, tv, ov, bv)
    end
    @printf("\n  Reward: %+.2f    ESS: %.1f / %d\n", rwd, ess, n_particles)
    println()
end

# ── Main loop ─────────────────────────────────────────────────────────────────

function run_demo(initial_state, initial_belief, initial_context, obs_model, rng, n_particles)
    state   = initial_state
    belief  = initial_belief
    context = initial_context
    total_reward = 0.0
    for step in 1:5
        action = choose_action(state, context)
        result = pomdp_step(state, belief, context, action;
                            observation_model=obs_model, rng=rng)

        ess = effective_sample_size(result.next_belief)
        print_step(step, action, result.next_state, result.observation,
                   result.belief_mean, ess, result.reward)

        total_reward += result.reward
        state  = result.next_state
        belief = result.next_belief

        # Update context: spend budget, lock headcount if hired, flag major refactor
        new_spent = context.spent_budget + get(INTERVENTION_COSTS, action.intervention, 0.0) +
                    (action.hire_ic ? HIRE_IC_COST : 0.0)
        context = ConstraintContext(
            quarterly_budget       = context.quarterly_budget,
            spent_budget           = new_spent,
            headcount_frozen       = action.hire_ic ? true : context.headcount_frozen,
            current_cognitive_load = context.current_cognitive_load,
            max_cognitive_load     = context.max_cognitive_load,
            major_refactor_active  = action.intervention in MAJOR_REFACTOR_INTERVENTIONS,
        )
    end
    return total_reward
end

cumulative_reward = run_demo(state, belief, context, obs_model, rng, n_particles)

println("=" ^ 72)
@printf("  Cumulative reward over 5 steps: %+.2f\n", cumulative_reward)
println("=" ^ 72)
println()
