# pomdp_evidence.jl
#
# Review-gated qualitative evidence for the DevOps POMDP teaching model.
# This layer corrects a belief from calibrated categorical observations without changing the MDP transition, reward, constraint, or numeric observation APIs.

using Dates
using Random
using Statistics

isdefined(@__MODULE__, :BeliefState) || include(joinpath(@__DIR__, "pomdp_belief.jl"))
isdefined(@__MODULE__, :ConstraintContext) || include(joinpath(@__DIR__, "mdp_constraints.jl"))
isdefined(@__MODULE__, :load_evidence_source_snapshot) || include(joinpath(@__DIR__, "pomdp_evidence_sources.jl"))

const EVIDENCE_CALIBRATION_VERSION = "v1"
const DEFAULT_EVALUATION_TIME = DateTime(2026, 8, 4)
const DEFAULT_PARTICLE_COUNT = 1000
const STALE_EVIDENCE_DAYS = 14.0
const INDEPENDENT_RANGE_PRIOR_VERSION = "independent_uniform_ranges_v1"
const DELAY_RISK_COST = 10_000.0
const DELIVERY_VELOCITY_LOSS_COST = 5_000.0
const COGNITIVE_OVERLOAD_COST = 5_000.0

const SUPPORTED_EVIDENCE_SOURCES = (
    :retrospective,
    :incident_report,
    :stakeholder_feedback,
    :architecture_review,
    :survey,
)

const CALIBRATED_EVIDENCE_TARGETS = (
    :team_morale,
    :architecture_coupling,
)

const BUSINESS_EXPOSURES = Dict(
    :team_morale => "sustainable delivery capacity, burnout, and attrition risk",
    :architecture_coupling => "structural delay, coordination, and change-failure exposure",
)

const EVIDENCE_BANDS = Dict(
    :team_morale => (:strained, :mixed, :healthy),
    :architecture_coupling => (:low, :mixed, :high),
)

const LATENT_BANDS = Dict(
    :team_morale => (:low, :moderate, :high),
    :architecture_coupling => (:low, :medium, :high),
)

const CALIBRATION_TABLES = Dict{Symbol, Dict{Symbol, Dict{Symbol, Float64}}}(
    :team_morale => Dict(
        :low => Dict(:strained => 0.75, :mixed => 0.20, :healthy => 0.05),
        :moderate => Dict(:strained => 0.20, :mixed => 0.60, :healthy => 0.20),
        :high => Dict(:strained => 0.05, :mixed => 0.20, :healthy => 0.75),
    ),
    :architecture_coupling => Dict(
        :low => Dict(:low => 0.75, :mixed => 0.20, :high => 0.05),
        :medium => Dict(:low => 0.20, :mixed => 0.60, :high => 0.20),
        :high => Dict(:low => 0.05, :mixed => 0.20, :high => 0.75),
    ),
)

"""
    CandidateEvidence

A reviewable candidate extracted from authorised qualitative material. `evidence_summary` must be a short, non-sensitive explanation rather than raw source text. Candidates can describe unmodelled factors, but only calibrated targets can become `AdmittedEvidence`.
"""
struct CandidateEvidence
    proposed_target::Symbol
    proposed_band::Union{Nothing, Symbol}
    source::Symbol
    observed_at::DateTime
    correlation_group::String
    evidence_summary::String
    source_ref::Union{Nothing, String}
    abstained::Bool
    contextual_findings::Vector{String}

    function CandidateEvidence(
        proposed_target::Symbol,
        proposed_band::Union{Nothing, Symbol},
        source::Symbol,
        observed_at::DateTime,
        correlation_group::AbstractString,
        evidence_summary::AbstractString;
        source_ref::Union{Nothing, AbstractString}=nothing,
        abstained::Bool=false,
        contextual_findings::AbstractVector{<:AbstractString}=String[],
    )
        source in SUPPORTED_EVIDENCE_SOURCES || throw(ArgumentError(
            "Unsupported evidence source \"$source\". Supported sources: $(join(string.(SUPPORTED_EVIDENCE_SOURCES), ", "))."
        ))
        isempty(String(proposed_target)) && throw(ArgumentError("evidence target must not be empty."))
        isempty(strip(correlation_group)) && throw(ArgumentError("evidence requires a correlation group."))
        isempty(strip(evidence_summary)) && throw(ArgumentError("evidence requires a non-empty safe summary."))
        abstained == (proposed_band === nothing) || throw(ArgumentError(
            "abstained evidence must omit its band, and non-abstained evidence must provide one."
        ))
        return new(
            proposed_target,
            proposed_band,
            source,
            observed_at,
            String(correlation_group),
            String(evidence_summary),
            source_ref === nothing ? nothing : String(source_ref),
            abstained,
            String.(contextual_findings),
        )
    end
end

"""
    AdmittedEvidence

A candidate observation that cleared the symbolic source, calibration, and provenance checks for a calibrated belief update. Admission does not make the observation ground truth; it only permits the configured observation likelihood to influence particle weights.
"""
struct AdmittedEvidence
    candidate::CandidateEvidence
    calibration_version::String
end

function _require_calibrated_target(target::Symbol)
    target in CALIBRATED_EVIDENCE_TARGETS || throw(ArgumentError(
        "Evidence target \"$target\" is unmodelled context, not a calibrated belief target."
    ))
    return nothing
end

function admit_evidence(
    candidate::CandidateEvidence;
    calibration_version::AbstractString=EVIDENCE_CALIBRATION_VERSION,
)
    candidate.abstained && throw(ArgumentError("Abstained evidence cannot update belief."))
    _require_calibrated_target(candidate.proposed_target)
    candidate.proposed_band in EVIDENCE_BANDS[candidate.proposed_target] || throw(ArgumentError(
        "Unsupported band \"$(candidate.proposed_band)\" for target \"$(candidate.proposed_target)\"."
    ))
    calibration_version == EVIDENCE_CALIBRATION_VERSION || throw(ArgumentError(
        "Unsupported calibration version \"$calibration_version\"."
    ))
    return AdmittedEvidence(candidate, String(calibration_version))
end

function validate_calibration_tables()
    for target in CALIBRATED_EVIDENCE_TARGETS
        table = get(CALIBRATION_TABLES, target, nothing)
        table === nothing && throw(ArgumentError("Missing calibration table for $target."))
        Set(keys(table)) == Set(LATENT_BANDS[target]) || throw(ArgumentError(
            "Calibration table for $target must define every latent band."
        ))
        for latent_band in LATENT_BANDS[target]
            row = table[latent_band]
            Set(keys(row)) == Set(EVIDENCE_BANDS[target]) || throw(ArgumentError(
                "Calibration row for $target/$latent_band must define every evidence band."
            ))
            all(isfinite, values(row)) && all(value >= 0 for value in values(row)) || throw(ArgumentError(
                "Calibration row for $target/$latent_band must contain finite non-negative values."
            ))
            sum(values(row)) ≈ 1.0 || throw(ArgumentError(
                "Calibration row for $target/$latent_band must sum to one."
            ))
        end
    end
    return true
end

function latent_band(target::Symbol, state::DevOpsState)
    _require_calibrated_target(target)
    if target == :team_morale
        return state.team_morale < 2.5 ? :low : state.team_morale < 3.5 ? :moderate : :high
    end
    # Architecture coupling is deliberately a calibrated proxy for the existing
    # tech-debt dimension, not a new causal state variable.
    return state.tech_debt < 35.0 ? :low : state.tech_debt < 65.0 ? :medium : :high
end

function qualitative_observation_likelihood(evidence::AdmittedEvidence, state::DevOpsState)
    candidate = evidence.candidate
    table = CALIBRATION_TABLES[candidate.proposed_target]
    return table[latent_band(candidate.proposed_target, state)][candidate.proposed_band]
end

"""
    calibration_likelihoods(target, band)

Returns the calibrated observation likelihood row for a supported target and
categorical band. This is a symbolic measurement contract, not language-model
confidence.
"""
function calibration_likelihoods(target::Symbol, band::Union{Nothing, Symbol})
    _require_calibrated_target(target)
    band === nothing && throw(ArgumentError(
        "A calibrated band is required for target \"$target\"."
    ))
    band in EVIDENCE_BANDS[target] || throw(ArgumentError(
        "Unsupported band \"$band\" for target \"$target\"."
    ))
    table = CALIBRATION_TABLES[target]
    return Dict(
        latent_band => table[latent_band][band]
        for latent_band in LATENT_BANDS[target]
    )
end

"""
    update_belief(belief, evidence)

Applies an admitted qualitative observation as a correction-only step. It does not
transition particles, because source text describes the current information state
rather than an operational action in the simulated environment.
"""
function update_belief(belief::BeliefState, evidence::AdmittedEvidence)
    likelihoods = [qualitative_observation_likelihood(evidence, particle)
                   for particle in belief.particles]
    all(isfinite, likelihoods) || throw(ArgumentError("qualitative likelihoods must be finite."))
    any(likelihood > 0 for likelihood in likelihoods) || throw(ArgumentError(
        "qualitative evidence has zero likelihood under every belief particle."
    ))
    return BeliefState(belief.particles, belief.weights .* likelihoods)
end

"""
    correct_belief(belief, evidence)

Applies at most one admitted observation per correlation group. Later observations in
the same group are returned as held back instead of being treated as independent.
Stale observations are held back first by the default policy. Within an eligible
group, the newest representative observation is selected deterministically.
"""
function correct_belief(
    belief::BeliefState,
    evidence::AbstractVector{<:AdmittedEvidence};
    evaluated_at::DateTime=DEFAULT_EVALUATION_TIME,
    exclude_stale::Bool=true,
)
    updated = belief
    applied = AdmittedEvidence[]
    held_back = NamedTuple[]
    eligible_by_group = Dict{String, Vector{AdmittedEvidence}}()

    for item in evidence
        age_days = evidence_age_days(item; evaluated_at=evaluated_at)
        age_days >= 0 || throw(ArgumentError("evidence cannot be observed after its evaluation time."))
        if exclude_stale && age_days > STALE_EVIDENCE_DAYS
            push!(held_back, (
                evidence=item,
                reason="source is $(round(age_days, digits=1)) days old and exceeds the 14-day stale-evidence policy",
                reason_code="stale_observation",
            ))
            continue
        end

        group = item.candidate.correlation_group
        eligible_by_group[group] = get(eligible_by_group, group, AdmittedEvidence[])
        push!(eligible_by_group[group], item)
    end

    for group in sort(collect(keys(eligible_by_group)))
        items = eligible_by_group[group]
        representative_index = argmax(
            index -> (
                Dates.value(items[index].candidate.observed_at),
                String(items[index].candidate.source),
                items[index].candidate.evidence_summary,
            ),
            eachindex(items),
        )

        for index in eachindex(items)
            index == representative_index && continue
            item = items[index]
            push!(held_back, (
                evidence=item,
                reason="shares correlation group \"$group\" with a newer representative observation",
                reason_code="correlated_duplicate",
            ))
        end

        representative = items[representative_index]
        updated = update_belief(updated, representative)
        push!(applied, representative)
    end

    return (
        next_belief=updated,
        applied,
        held_back,
        submitted_observation_count=length(evidence),
        stale_policy_excludes_over_days=exclude_stale ? STALE_EVIDENCE_DAYS : nothing,
    )
end

"""
    StateRanges(; ...)

Declared uncertainty ranges for a reproducible initial particle belief. Defaults are
illustrative teaching assumptions and are always reported by the CLI.
"""
struct StateRanges
    pr_size::Tuple{Float64, Float64}
    lead_time::Tuple{Float64, Float64}
    deployment_frequency::Tuple{Float64, Float64}
    change_failure_rate::Tuple{Float64, Float64}
    tech_debt::Tuple{Float64, Float64}
    team_morale::Tuple{Float64, Float64}
end

function _validated_range(name::AbstractString, values, minimum::Float64, maximum::Float64)
    values isa Tuple && length(values) == 2 || throw(ArgumentError("$name must be a two-value tuple."))
    lower, upper = values
    lower isa Real && upper isa Real || throw(ArgumentError("$name bounds must be numeric."))
    isfinite(lower) && isfinite(upper) || throw(ArgumentError("$name bounds must be finite."))
    minimum <= lower <= upper <= maximum || throw(ArgumentError(
        "$name bounds must be ordered and stay within [$minimum, $maximum]."
    ))
    return (Float64(lower), Float64(upper))
end

function StateRanges(
    ;
    pr_size=(350.0, 550.0),
    lead_time=(4.0, 8.0),
    deployment_frequency=(1.0, 3.0),
    change_failure_rate=(0.10, 0.30),
    tech_debt=(45.0, 80.0),
    team_morale=(2.0, 4.0),
)
    return StateRanges(
        _validated_range("pr_size", pr_size, 0.0, Inf),
        _validated_range("lead_time", lead_time, 0.0, Inf),
        _validated_range("deployment_frequency", deployment_frequency, 0.0, Inf),
        _validated_range("change_failure_rate", change_failure_rate, 0.0, 1.0),
        _validated_range("tech_debt", tech_debt, 0.0, 100.0),
        _validated_range("team_morale", team_morale, 1.0, 5.0),
    )
end

function _sample_range(range::Tuple{Float64, Float64}, rng::AbstractRNG)
    lower, upper = range
    return lower + (upper - lower) * rand(rng)
end

function sample_prior(
    ranges::StateRanges=StateRanges();
    particle_count::Int=DEFAULT_PARTICLE_COUNT,
    seed::Int=20260804,
)
    particle_count >= 1 || throw(ArgumentError("particle_count must be >= 1, got $particle_count."))
    rng = MersenneTwister(seed)
    particles = [
        DevOpsState(
            _sample_range(ranges.pr_size, rng),
            _sample_range(ranges.lead_time, rng),
            _sample_range(ranges.deployment_frequency, rng),
            _sample_range(ranges.change_failure_rate, rng),
            _sample_range(ranges.tech_debt, rng),
            _sample_range(ranges.team_morale, rng),
        )
        for _ in 1:particle_count
    ]
    return BeliefState(particles, fill(1.0 / particle_count, particle_count))
end

function belief_band_probabilities(belief::BeliefState, target::Symbol)
    _require_calibrated_target(target)
    probabilities = Dict(band => 0.0 for band in LATENT_BANDS[target])
    for index in eachindex(belief.particles)
        probabilities[latent_band(target, belief.particles[index])] += belief.weights[index]
    end
    return probabilities
end

function posterior_summary(belief::BeliefState)
    return (
        belief_mean=belief_mean(belief),
        effective_sample_size=effective_sample_size(belief),
        team_morale_bands=belief_band_probabilities(belief, :team_morale),
        architecture_coupling_bands=belief_band_probabilities(belief, :architecture_coupling),
    )
end

function telemetry_observation_model(;
    pr_size_std::Real=60.0,
    lead_time_std::Real=0.8,
    deployment_frequency_std::Real=0.4,
    change_failure_rate_std::Real=0.05,
    tech_debt_std::Real=10.0,
    team_morale_std::Real=0.35,
)
    return ObservationModel(
        pr_size_std=pr_size_std,
        lead_time_std=lead_time_std,
        deployment_frequency_std=deployment_frequency_std,
        change_failure_rate_std=change_failure_rate_std,
        tech_debt_std=tech_debt_std,
        team_morale_std=team_morale_std,
    )
end

"""
    validate_numeric_observation(observation, ranges; source_refs=String[], known_source_refs=nothing)

Checks a `PartialDevOpsObservation` against declared `StateRanges` support and
optional `known_source_refs` provenance. Reports channels outside prior support
and suggests expanded bounds so the Bayesian filter never truncates an observed
signal onto zero prior mass.
"""
function validate_numeric_observation(
    observation::Union{Nothing, PartialDevOpsObservation},
    ranges::StateRanges;
    source_refs::AbstractVector{<:AbstractString}=String[],
    known_source_refs=nothing,
)
    observation === nothing && return (
        provided=false,
        observed_channels=String[],
        outside_prior_support=String[],
        unknown_source_refs=String[],
        valid=true,
        recommended_prior_ranges=ranges,
    )

    channels = observed_channels(observation)
    outside = String[]
    new_pr = ranges.pr_size
    new_lt = ranges.lead_time
    new_df = ranges.deployment_frequency
    new_cfr = ranges.change_failure_rate
    new_debt = ranges.tech_debt
    new_morale = ranges.team_morale

    if observation.pr_size !== nothing && !(ranges.pr_size[1] <= observation.pr_size <= ranges.pr_size[2])
        push!(outside, "pr_size")
        new_pr = (min(ranges.pr_size[1], observation.pr_size), max(ranges.pr_size[2], observation.pr_size))
    end
    if observation.lead_time !== nothing && !(ranges.lead_time[1] <= observation.lead_time <= ranges.lead_time[2])
        push!(outside, "lead_time")
        new_lt = (min(ranges.lead_time[1], observation.lead_time), max(ranges.lead_time[2], observation.lead_time))
    end
    if observation.deployment_frequency !== nothing && !(ranges.deployment_frequency[1] <= observation.deployment_frequency <= ranges.deployment_frequency[2])
        push!(outside, "deployment_frequency")
        new_df = (min(ranges.deployment_frequency[1], observation.deployment_frequency), max(ranges.deployment_frequency[2], observation.deployment_frequency))
    end
    if observation.change_failure_rate !== nothing && !(ranges.change_failure_rate[1] <= observation.change_failure_rate <= ranges.change_failure_rate[2])
        push!(outside, "change_failure_rate")
        new_cfr = (min(ranges.change_failure_rate[1], observation.change_failure_rate), max(ranges.change_failure_rate[2], observation.change_failure_rate))
    end
    if observation.tech_debt_proxy !== nothing && !(ranges.tech_debt[1] <= observation.tech_debt_proxy <= ranges.tech_debt[2])
        push!(outside, "tech_debt_proxy")
        new_debt = (min(ranges.tech_debt[1], observation.tech_debt_proxy), max(ranges.tech_debt[2], observation.tech_debt_proxy))
    end
    if observation.team_morale_proxy !== nothing && !(ranges.team_morale[1] <= observation.team_morale_proxy <= ranges.team_morale[2])
        push!(outside, "team_morale_proxy")
        new_morale = (min(ranges.team_morale[1], observation.team_morale_proxy), max(ranges.team_morale[2], observation.team_morale_proxy))
    end

    unknown_refs = if known_source_refs === nothing
        String[]
    else
        [String(ref) for ref in source_refs if !(String(ref) in known_source_refs)]
    end

    recommended = StateRanges(
        pr_size=new_pr,
        lead_time=new_lt,
        deployment_frequency=new_df,
        change_failure_rate=new_cfr,
        tech_debt=new_debt,
        team_morale=new_morale,
    )

    return (
        provided=true,
        observed_channels=String.(channels),
        outside_prior_support=outside,
        unknown_source_refs=unknown_refs,
        valid=isempty(unknown_refs),
        recommended_prior_ranges=recommended,
    )
end

"""
    augment_belief(prior; previous_action, numeric_observation, observation_history,
                   observation_model, qualitative_evidence, evaluated_at, exclude_stale, seed)

Executes the Part 4 + Part 5 POMDP belief update:
1. Optional sequential `bayes_step` filtering over `observation_history`
   (each entry `(action, observation)` runs `predict_belief` -> `update_belief`);
2. Optional single-step transition prediction (`predict_belief`) if `previous_action`
   is supplied, followed by quantitative observation reweighting (`update_belief`);
3. Qualitative observation augmentation (`correct_belief`) with calibrated likelihoods,
   stale filtering, and correlation holdbacks over orthogonal latent dimensions.
"""
function augment_belief(
    prior::BeliefState;
    previous_action::Union{Nothing, DevOpsAction}=nothing,
    numeric_observation::Union{Nothing, DevOpsObservation, PartialDevOpsObservation}=nothing,
    observation_history::AbstractVector=NamedTuple[],
    observation_model::ObservationModel=telemetry_observation_model(),
    qualitative_evidence::AbstractVector{<:AdmittedEvidence}=AdmittedEvidence[],
    evaluated_at::DateTime=DEFAULT_EVALUATION_TIME,
    exclude_stale::Bool=true,
    seed::Int=20260804,
)
    rng = MersenneTwister(seed)
    current = prior
    history_steps = 0
    history_channels = Set{Symbol}()

    for step in observation_history
        step_action = hasproperty(step, :action) && step.action !== nothing ?
            step.action : DevOpsAction("None", 0.0, false)
        step_obs = step.observation
        current = bayes_step(current, step_action, step_obs, observation_model; rng=rng)
        history_steps += 1
        if step_obs isa DevOpsObservation
            union!(history_channels, (:pr_size, :lead_time, :deployment_frequency, :change_failure_rate, :tech_debt_proxy, :team_morale_proxy))
        else
            union!(history_channels, observed_channels(step_obs))
        end
    end

    predicted = previous_action === nothing ?
        current :
        predict_belief(current, previous_action; rng=rng)

    action_for_obs = previous_action === nothing ? DevOpsAction("None", 0.0, false) : previous_action
    single_channels = if numeric_observation === nothing
        Symbol[]
    elseif numeric_observation isa DevOpsObservation
        [:pr_size, :lead_time, :deployment_frequency, :change_failure_rate, :tech_debt_proxy, :team_morale_proxy]
    else
        observed_channels(numeric_observation)
    end
    single_numeric_applied = !isempty(single_channels)
    post_numeric_belief = single_numeric_applied ?
        update_belief(predicted, action_for_obs, numeric_observation, observation_model) :
        predicted

    all_channels = collect(union(history_channels, Set(single_channels)))
    numeric_applied = history_steps > 0 || single_numeric_applied

    correction = isempty(qualitative_evidence) ?
        (
            next_belief=post_numeric_belief,
            applied=AdmittedEvidence[],
            held_back=NamedTuple[],
            submitted_observation_count=0,
            stale_policy_excludes_over_days=exclude_stale ? STALE_EVIDENCE_DAYS : nothing,
        ) :
        correct_belief(
            post_numeric_belief,
            qualitative_evidence;
            evaluated_at=evaluated_at,
            exclude_stale=exclude_stale,
        )

    return (
        prior_belief=prior,
        predicted_belief=predicted,
        post_numeric_belief=post_numeric_belief,
        next_belief=correction.next_belief,
        applied=correction.applied,
        held_back=correction.held_back,
        submitted_observation_count=correction.submitted_observation_count,
        stale_policy_excludes_over_days=correction.stale_policy_excludes_over_days,
        numeric_applied=numeric_applied,
        history_steps=history_steps,
        observed_channels=all_channels,
        previous_action=previous_action,
        observation_model=observation_model,
    )
end

"""
    story_facts(prior, correction, posterior, recommendation;
                dashboard_status=nothing, numeric_applied=false,
                observed_channels=Symbol[])

Assembles purely structured symbolic facts for Stage 6 (neural narrative
synthesis): prior baseline, numeric + qualitative observation shifts,
dashboard-conflict diagnostic, feasible/rejected actions, held-back items, and
uncertainty metrics. Contains no canned English prose and performs no belief
update.
"""
function story_facts(
    prior::BeliefState,
    correction,
    posterior::BeliefState,
    recommendation;
    dashboard_status=nothing,
    numeric_applied::Bool=false,
    observed_channels::AbstractVector{Symbol}=Symbol[],
)
    prior_summary = posterior_summary(prior)
    post_numeric_summary = hasproperty(correction, :post_numeric_belief) ?
        posterior_summary(correction.post_numeric_belief) :
        prior_summary
    posterior_summary_value = posterior_summary(posterior)

    evidence_used = [
        (
            source=String(item.candidate.source),
            target=String(item.candidate.proposed_target),
            band=String(item.candidate.proposed_band),
            source_ref=item.candidate.source_ref,
            evidence_summary=item.candidate.evidence_summary,
        )
        for item in correction.applied
    ]

    evidence_held_back = [
        (
            source=String(item.evidence.candidate.source),
            target=String(item.evidence.candidate.proposed_target),
            band=String(item.evidence.candidate.proposed_band),
            source_ref=item.evidence.candidate.source_ref,
            reason_code=item.reason_code,
            reason=item.reason,
        )
        for item in correction.held_back
    ]

    has_any_observation = numeric_applied || !isempty(evidence_used)
    dashboard_conflict = dashboard_antipattern_diagnostic(dashboard_status, correction.applied)
    best = recommendation.recommendation
    stability = recommendation.decision_stability

    recommendation_status = if !has_any_observation
        :insufficient_evidence
    elseif stability.status == :stable
        :recommendation
    else
        :conditional_recommendation
    end

    return (
        recommendation_status=String(recommendation_status),
        has_admissible_observation=has_any_observation,
        how_we_got_here=(
            particle_count=length(prior.particles),
            belief_mean=prior_summary.belief_mean,
            team_morale_bands=prior_summary.team_morale_bands,
            architecture_coupling_bands=prior_summary.architecture_coupling_bands,
        ),
        what_is_happening=(
            numeric_applied=numeric_applied,
            observed_channels=String.(observed_channels),
            post_numeric_mean=post_numeric_summary.belief_mean,
            posterior_mean=posterior_summary_value.belief_mean,
            team_morale_bands=posterior_summary_value.team_morale_bands,
            architecture_coupling_bands=posterior_summary_value.architecture_coupling_bands,
            dashboard_antipattern=(
                status=String(dashboard_conflict.status),
                detected=dashboard_conflict.detected,
                dashboard_status=dashboard_conflict.dashboard_status,
                trigger_target=dashboard_conflict.trigger_target,
                trigger_band=dashboard_conflict.trigger_band,
            ),
        ),
        how_to_move_forward=(
            recommended_intervention=best.action.intervention,
            effort_allocation=best.action.effort_allocation,
            hire_ic=best.action.hire_ic,
            expected_friction_cost=-best.mean_reward,
            expected_mdp_reward=best.expected_mdp_reward,
            predicted_next_state_mean=best.predicted_next_state_mean,
            feasibility_thresholds=best.feasibility_thresholds,
            feasible_action_count=recommendation.constraint_diagnostics.feasible_action_count,
            rejected_action_count=recommendation.constraint_diagnostics.rejected_action_count,
            decision_stability=String(stability.status),
            paired_win_rate=stability.paired_win_rate,
            recommended_action_support=stability.recommended_action_support,
        ),
        evidence_used=evidence_used,
        evidence_held_back=evidence_held_back,
        uncertainty=(
            prior_effective_sample_size=prior_summary.effective_sample_size,
            post_numeric_effective_sample_size=post_numeric_summary.effective_sample_size,
            posterior_effective_sample_size=posterior_summary_value.effective_sample_size,
            decision_stability=String(stability.status),
        ),
    )
end

"""
    evaluate_reward(state, action, context)

Evaluates the immediate risk-adjusted delivery-friction cost for a candidate state. The
cost units are the same illustrative units used by `ConstraintContext`'s budget.
The state argument is normally the sampled post-action state so that an
intervention receives credit for reducing technical and change-failure risk.
"""
function evaluate_reward_components(
    state::DevOpsState,
    action::DevOpsAction,
    context::ConstraintContext,
)
    financial_cost = action_cost(action)
    delay_risk_penalty = (state.tech_debt / 100.0) * state.change_failure_rate * DELAY_RISK_COST
    delivery_velocity_loss = max(0.0, state.lead_time - 4.0) * DELIVERY_VELOCITY_LOSS_COST
    cognitive_penalty = max(
        0.0,
        (context.current_cognitive_load + action_cognitive_load(action)) - context.max_cognitive_load,
    ) * COGNITIVE_OVERLOAD_COST
    return (
        financial_cost=financial_cost,
        delay_risk_penalty=delay_risk_penalty,
        delivery_velocity_loss=delivery_velocity_loss,
        cognitive_penalty=cognitive_penalty,
        reward=-(financial_cost + delay_risk_penalty + delivery_velocity_loss + cognitive_penalty),
    )
end

function evaluate_reward(
    state::DevOpsState,
    action::DevOpsAction,
    context::ConstraintContext,
)
    return evaluate_reward_components(state, action, context).reward
end

function evidence_age_days(
    evidence::Union{CandidateEvidence, AdmittedEvidence};
    evaluated_at::DateTime=DEFAULT_EVALUATION_TIME,
)
    candidate = evidence isa CandidateEvidence ? evidence : evidence.candidate
    milliseconds = Dates.value(evaluated_at - candidate.observed_at)
    return milliseconds / (24.0 * 60.0 * 60.0 * 1000.0)
end

"""
    validate_candidate_evidence(candidate; evaluated_at, exclude_stale)

Performs the pre-correction symbolic validation stage. It validates provenance,
source, target, band, timestamp, age, and calibration without updating belief
weights.
"""
function validate_candidate_evidence(
    candidate::CandidateEvidence;
    evaluated_at::DateTime=DEFAULT_EVALUATION_TIME,
    exclude_stale::Bool=true,
    known_source_refs=nothing,
)
    age_days = evidence_age_days(candidate; evaluated_at=evaluated_at)

    if age_days < 0
        return (
            status=:invalid_future_timestamp,
            source_age_days=age_days,
            posterior_effect=:none,
            calibration_likelihood=nothing,
            interpretation="The evidence timestamp occurs after the evaluation time.",
        )
    end

    if candidate.source_ref === nothing
        return (
            status=:missing_source_ref,
            source_age_days=age_days,
            posterior_effect=:none,
            calibration_likelihood=nothing,
            interpretation="The candidate has no source reference; provenance cannot be validated.",
        )
    end

    if known_source_refs !== nothing &&
       !(candidate.source_ref in known_source_refs)
        return (
            status=:unknown_source_ref,
            source_age_days=age_days,
            posterior_effect=:none,
            calibration_likelihood=nothing,
            interpretation="The source reference is not registered in the source manifest.",
        )
    end

    if candidate.abstained
        return (
            status=:abstained,
            source_age_days=age_days,
            posterior_effect=:none,
            calibration_likelihood=nothing,
            interpretation="The material does not support a calibrated categorical band.",
        )
    end

    if !(candidate.proposed_target in CALIBRATED_EVIDENCE_TARGETS)
        return (
            status=:contextual_only,
            source_age_days=age_days,
            posterior_effect=:none,
            calibration_likelihood=nothing,
            interpretation="The target is not calibrated in v1 and remains contextual.",
        )
    end

    if !(candidate.proposed_band in EVIDENCE_BANDS[candidate.proposed_target])
        return (
            status=:unsupported_band,
            source_age_days=age_days,
            posterior_effect=:none,
            calibration_likelihood=nothing,
            interpretation="The proposed band is not supported for the candidate target.",
        )
    end

    if exclude_stale && age_days > STALE_EVIDENCE_DAYS
        return (
            status=:stale,
            source_age_days=age_days,
            posterior_effect=:none,
            calibration_likelihood=calibration_likelihoods(
                candidate.proposed_target,
                candidate.proposed_band,
            ),
            interpretation="The observation exceeds the 14-day stale-evidence policy.",
        )
    end

    return (
        status=:reviewable,
        source_age_days=age_days,
        posterior_effect=:eligible_for_correction,
        calibration_likelihood=calibration_likelihoods(
            candidate.proposed_target,
            candidate.proposed_band,
        ),
        interpretation= candidate.proposed_target == :team_morale ?
            "Candidate evidence for the latent team-morale bands." :
            "Candidate evidence for the latent technical-debt band proxy.",
    )
end

"""
    validate_evidence_batch(candidates; evaluated_at, exclude_stale)

Validates a batch of candidate observations before correction. Correlation
groups are de-duplicated deterministically for review, but no particle weight
is changed until `correct_belief` receives admitted evidence.
"""
function validate_evidence_batch(
    candidates::AbstractVector{<:CandidateEvidence};
    evaluated_at::DateTime=DEFAULT_EVALUATION_TIME,
    exclude_stale::Bool=true,
    known_source_refs=nothing,
)
    validations = NamedTuple[]
    eligible_by_group = Dict{String, Vector{Int}}()

    for index in eachindex(candidates)
        candidate = candidates[index]
        validation = validate_candidate_evidence(
            candidate;
            evaluated_at=evaluated_at,
            exclude_stale=exclude_stale,
            known_source_refs=known_source_refs,
        )
        push!(validations, (
            candidate=candidate,
            status=validation.status,
            source_age_days=validation.source_age_days,
            posterior_effect=validation.posterior_effect,
            calibration_likelihood=validation.calibration_likelihood,
            interpretation=validation.interpretation,
        ))

        if validation.status == :reviewable
            group = candidate.correlation_group
            eligible_by_group[group] = get(eligible_by_group, group, Int[])
            push!(eligible_by_group[group], index)
        end
    end

    for group in sort(collect(keys(eligible_by_group)))
        indexes = eligible_by_group[group]
        representative_index = argmax(
            index -> (
                Dates.value(candidates[index].observed_at),
                String(candidates[index].source),
                candidates[index].evidence_summary,
            ),
            indexes,
        )

        for index in indexes
            index == representative_index && continue
            validations[index] = (
                candidate=validations[index].candidate,
                status=:correlated_duplicate,
                source_age_days=validations[index].source_age_days,
                posterior_effect=:none,
                calibration_likelihood=validations[index].calibration_likelihood,
                interpretation="Repeated evidence in correlation group \"$group\" will be held back from the posterior.",
            )
        end
    end

    return (; validations, evaluated_at, exclude_stale)
end

function admit_evidence_batch(
    candidates::AbstractVector{<:CandidateEvidence};
    evaluated_at::DateTime=DEFAULT_EVALUATION_TIME,
    exclude_stale::Bool=true,
    known_source_refs=nothing,
)
    validation = validate_evidence_batch(
        candidates;
        evaluated_at=evaluated_at,
        exclude_stale=exclude_stale,
        known_source_refs=known_source_refs,
    )
    admitted = AdmittedEvidence[]
    excluded = NamedTuple[]

    for item in validation.validations
        if item.status in (:invalid_future_timestamp, :missing_source_ref, :unknown_source_ref, :unsupported_band)
            throw(ArgumentError("Candidate evidence rejected ($(item.status)): $(item.interpretation)"))
        elseif item.status in (:abstained, :contextual_only)
            push!(excluded, (
                candidate=item.candidate,
                status=item.status,
                reason=item.interpretation,
            ))
        else
            # :reviewable, :correlated_duplicate, and :stale pass schema/provenance/calibration;
            # correct_belief applies stale exclusion and correlation-group holdbacks deterministically.
            push!(admitted, admit_evidence(item.candidate))
        end
    end

    return (; admitted, excluded, validation)
end

function evidence_diagnostics(
    evidence::AbstractVector{<:AdmittedEvidence};
    evaluated_at::DateTime=DEFAULT_EVALUATION_TIME,
)
    ages = [evidence_age_days(item; evaluated_at=evaluated_at) for item in evidence]
    all(age >= 0 for age in ages) || throw(ArgumentError("evidence cannot be observed after its evaluation time."))
    return (
        evaluation_time=evaluated_at,
        source_ages_days=ages,
        oldest_age_days=isempty(ages) ? nothing : maximum(ages),
        stale_observation_count=count(age -> age > STALE_EVIDENCE_DAYS, ages),
        admitted_observation_count=length(evidence),
    )
end

"""
    dashboard_antipattern_diagnostic(dashboard_status, evidence)

Flags the green-dashboard anti-pattern when an explicit green status coexists
with applied high architecture-coupling evidence. This diagnostic explains a
conflict in the information presented to leaders; it does not perform another
posterior update.
"""
function dashboard_antipattern_diagnostic(
    dashboard_status,
    evidence::AbstractVector{<:AdmittedEvidence},
)
    status = dashboard_status === nothing ? nothing : Symbol(lowercase(String(dashboard_status)))
    status === nothing && return (
        status=:not_evaluable,
        detected=false,
        dashboard_status=nothing,
        trigger_target=nothing,
        trigger_band=nothing,
        executive_explanation="No structured dashboard status was supplied.",
        posterior_update=false,
    )
    status in (:green, :amber, :red) || throw(ArgumentError(
        "dashboard_status must be one of green, amber, or red."
    ))
    isempty(evidence) && return (
        status=:not_evaluable,
        detected=false,
        dashboard_status=String(status),
        trigger_target=nothing,
        trigger_band=nothing,
        executive_explanation="No applied qualitative evidence was supplied.",
        posterior_update=false,
    )

    coupling_evidence = findfirst(
        item -> item.candidate.proposed_target == :architecture_coupling &&
                item.candidate.proposed_band == :high,
        evidence,
    )
    detected = status == :green && coupling_evidence !== nothing
    return (
        status=detected ? :detected : :not_detected,
        detected,
        dashboard_status=String(status),
        trigger_target=detected ? "architecture_coupling" : nothing,
        trigger_band=detected ? "high" : nothing,
        executive_explanation=detected ?
            "The green completion signal conflicts with applied high-coupling evidence; investigate the migration's hidden integration risk before declaring it healthy." :
            "No green-dashboard conflict was detected from the supplied applied evidence.",
        posterior_update=false,
    )
end

function _draw_particle(belief::BeliefState, rng::AbstractRNG)
    target = rand(rng)
    cumulative = 0.0
    for index in eachindex(belief.weights)
        cumulative += belief.weights[index]
        target <= cumulative && return belief.particles[index]
    end
    return belief.particles[lastindex(belief.particles)]
end

function evidence_actions()
    # Keep the Part 4 canonical action list unchanged while making the evidence
    # decision path explicit about the costly intervention-plus-hire option.
    return vcat(canonical_actions(), [DevOpsAction("TechDebtSprint", 0.5, true)])
end

function score_belief_action(
    belief::BeliefState,
    action::DevOpsAction;
    context::ConstraintContext=ConstraintContext(),
    samples::Int=100,
    seed::Int=20260804,
)
    samples >= 1 || throw(ArgumentError("samples must be >= 1, got $samples."))
    rng = MersenneTwister(seed)
    rewards = Vector{Float64}(undef, samples)
    mdp_rewards = Vector{Float64}(undef, samples)
    financial_costs = Vector{Float64}(undef, samples)
    delay_risk_penalties = Vector{Float64}(undef, samples)
    delivery_velocity_losses = Vector{Float64}(undef, samples)
    cognitive_penalties = Vector{Float64}(undef, samples)
    sum_pr_size = 0.0
    sum_lead_time = 0.0
    sum_deployment_frequency = 0.0
    sum_change_failure_rate = 0.0
    sum_tech_debt = 0.0
    sum_team_morale = 0.0

    for index in eachindex(rewards)
        state = _draw_particle(belief, rng)
        next_state = transition(state, action; rng=rng)
        components = evaluate_reward_components(next_state, action, context)
        rewards[index] = components.reward
        mdp_rewards[index] = reward(state, action, next_state)
        financial_costs[index] = components.financial_cost
        delay_risk_penalties[index] = components.delay_risk_penalty
        delivery_velocity_losses[index] = components.delivery_velocity_loss
        cognitive_penalties[index] = components.cognitive_penalty
        sum_pr_size += next_state.pr_size
        sum_lead_time += next_state.lead_time
        sum_deployment_frequency += next_state.deployment_frequency
        sum_change_failure_rate += next_state.change_failure_rate
        sum_tech_debt += next_state.tech_debt
        sum_team_morale += next_state.team_morale
    end

    predicted_next_state_mean = DevOpsState(
        sum_pr_size / samples,
        sum_lead_time / samples,
        sum_deployment_frequency / samples,
        sum_change_failure_rate / samples,
        sum_tech_debt / samples,
        sum_team_morale / samples,
    )

    return (
        mean_reward=mean(rewards),
        reward_std=std(rewards; corrected=false),
        expected_mdp_reward=mean(mdp_rewards),
        predicted_next_state_mean=predicted_next_state_mean,
        financial_cost=mean(financial_costs),
        delay_risk_penalty=mean(delay_risk_penalties),
        delivery_velocity_loss=mean(delivery_velocity_losses),
        cognitive_penalty=mean(cognitive_penalties),
        reward_model=:risk_adjusted_delivery_friction_cost,
        samples,
        seed,
    )
end

function _sample_rewards_paired(
    belief::BeliefState,
    action::DevOpsAction,
    context::ConstraintContext;
    samples::Int,
    seed::Int,
)
    rng = MersenneTwister(seed)
    rewards = Vector{Float64}(undef, samples)
    for index in eachindex(rewards)
        state = _draw_particle(belief, rng)
        next_state = transition(state, action; rng=rng)
        rewards[index] = evaluate_reward_components(next_state, action, context).reward
    end
    return rewards
end

function _paired_margin_stats(
    belief::BeliefState,
    best_action::DevOpsAction,
    runner_up_action::DevOpsAction,
    context::ConstraintContext;
    samples::Int,
    seed::Int,
)
    r_best = _sample_rewards_paired(belief, best_action, context; samples=samples, seed=seed)
    r_runner = _sample_rewards_paired(belief, runner_up_action, context; samples=samples, seed=seed)
    diffs = r_best .- r_runner
    se = samples > 1 ? std(diffs; corrected=true) / sqrt(samples) : 0.0
    ci95 = 1.96 * se
    win_rate = count(>(0.0), diffs) / samples
    return (; se, ci95, win_rate)
end

function _score_state_action(
    state::DevOpsState,
    action::DevOpsAction,
    context::ConstraintContext;
    samples::Int,
    seed::Int,
)
    return score_belief_action(
        BeliefState([state], [1.0]),
        action;
        context=context,
        samples=samples,
        seed=seed,
    )
end

function _particle_action_support(
    belief::BeliefState,
    context::ConstraintContext,
    feasible::AbstractVector{DevOpsAction};
    samples::Int,
    seed::Int,
)
    support = Dict(action_label(action) => 0.0 for action in feasible)
    for index in eachindex(belief.particles)
        particle = belief.particles[index]
        rankings = [
            (
                action=action,
                score=_score_state_action(
                    particle,
                    action,
                    context;
                    samples=samples,
                    seed=seed + index,
                ).mean_reward,
            )
            for action in feasible
        ]
        sort!(rankings; by=item -> (-item.score, action_label(item.action)))
        support[action_label(first(rankings).action)] += belief.weights[index]
    end
    return support
end

"""
    recommend_from_belief(belief, context; samples=100, seed=20260804)

Ranks feasible actions by one-step risk-adjusted delivery-friction cost over weighted
particle samples. Feasibility still uses the existing teaching context layer; the
belief mean is passed only to preserve its MDP-facing signature. The original
MDP reward and the evidence-layer business-friction objective remain separate APIs.
"""
function action_feasibility_thresholds(action::DevOpsAction, context::ConstraintContext)
    cost = action_cost(action)
    load = action_cognitive_load(action)
    remaining_budget = max(0.0, context.quarterly_budget - context.spent_budget)
    max_load = max(0.0, context.max_cognitive_load - load)
    reasons = action_rejection_reasons(action, context)
    return (
        currently_feasible=isempty(reasons),
        min_remaining_budget=cost,
        budget_headroom=remaining_budget - cost,
        max_current_cognitive_load=max_load,
        cognitive_headroom=max_load - context.current_cognitive_load,
        requires_unfrozen_headcount=action.hire_ic,
        requires_no_active_major_refactor=action.intervention in MAJOR_REFACTOR_INTERVENTIONS,
    )
end

function recommend_from_belief(
    belief::BeliefState,
    context::ConstraintContext;
    samples::Int=100,
    seed::Int=20260804,
)
    samples >= 1 || throw(ArgumentError("samples must be >= 1, got $samples."))
    reference_state = belief_mean(belief)
    actions = evidence_actions()
    feasible = feasible_actions(reference_state, context; actions=actions)
    isempty(feasible) && throw(ArgumentError("No feasible actions remain under the supplied ConstraintContext."))

    rankings = [
        (
            action=action,
            action_label=action_label(action),
            action_cost=action_cost(action),
            action_cognitive_load=action_cognitive_load(action),
            feasibility_thresholds=action_feasibility_thresholds(action, context),
            score_belief_action(
                belief,
                action;
                context=context,
                samples=samples,
                seed=seed,
            )...,
        )
        for action in feasible
    ]
    sort!(rankings; by=item -> (-item.mean_reward, item.action_label))

    rejected_actions = [
        (
            action=action,
            action_label=action_label(action),
            reasons=action_rejection_reasons(action, context),
            feasibility_thresholds=action_feasibility_thresholds(action, context),
        )
        for action in actions if !isempty(action_rejection_reasons(action, context))
    ]
    support = _particle_action_support(
        belief,
        context,
        feasible;
        samples=min(samples, 20),
        seed=seed,
    )
    runner_up = length(rankings) > 1 ? rankings[2] : nothing
    margin = runner_up === nothing ? nothing : first(rankings).mean_reward - runner_up.mean_reward
    paired = if runner_up === nothing
        nothing
    else
        _paired_margin_stats(
            belief,
            first(rankings).action,
            runner_up.action,
            context;
            samples=samples,
            seed=seed,
        )
    end
    ranking_margin_uncertainty = paired === nothing ? nothing : paired.ci95
    paired_margin_se = paired === nothing ? nothing : paired.se
    paired_win_rate = paired === nothing ? nothing : paired.win_rate
    recommendation_support = support[first(rankings).action_label]
    margin_is_significant = margin !== nothing &&
                            ranking_margin_uncertainty !== nothing &&
                            margin > ranking_margin_uncertainty
    decision_stability = (
        recommended_action_support=recommendation_support,
        ranking_margin=margin,
        ranking_margin_uncertainty=ranking_margin_uncertainty,
        paired_margin_se=paired_margin_se,
        paired_win_rate=paired_win_rate,
        status=recommendation_support >= 0.60 && (margin === nothing || margin_is_significant) ? :stable : :sensitive,
        particle_action_support=support,
    )
    return (
        belief_reference=reference_state,
        recommendation=first(rankings),
        rankings=rankings,
        rejected_actions=rejected_actions,
        constraint_diagnostics=constraint_diagnostics(actions, context),
        decision_stability=decision_stability,
    )
end

validate_calibration_tables()