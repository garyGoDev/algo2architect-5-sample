#!/usr/bin/env julia
#
# Machine-readable entry point for the source-gated qualitative POMDP evidence
# workflow. It accepts no raw source text and stores no request data.

using Dates
using JSON3

include(joinpath(@__DIR__, "..", "pomdp_evidence.jl"))

function optional_value(values, key::Symbol, default)
    values === nothing && return default
    return haskey(values, key) ? getproperty(values, key) : default
end

function required_value(values, key::Symbol)
    haskey(values, key) || throw(ArgumentError("Missing required field \"$key\"."))
    return getproperty(values, key)
end

function parse_range(values, key::Symbol, default::Tuple{Float64, Float64})
    raw = optional_value(values, key, default)
    length(raw) == 2 || throw(ArgumentError("$key must contain exactly two bounds."))
    return (Float64(raw[1]), Float64(raw[2]))
end

function parse_ranges(values)
    defaults = StateRanges()
    values === nothing && return defaults, collect(string.(fieldnames(StateRanges)))

    defaulted = String[]
    function range_or_default(key, default)
        haskey(values, key) || push!(defaulted, String(key))
        return parse_range(values, key, default)
    end

    ranges = StateRanges(
        pr_size=range_or_default(:pr_size, defaults.pr_size),
        lead_time=range_or_default(:lead_time, defaults.lead_time),
        deployment_frequency=range_or_default(:deployment_frequency, defaults.deployment_frequency),
        change_failure_rate=range_or_default(:change_failure_rate, defaults.change_failure_rate),
        tech_debt=range_or_default(:tech_debt, defaults.tech_debt),
        team_morale=range_or_default(:team_morale, defaults.team_morale),
    )
    return ranges, defaulted
end

function parse_context(values)
    values === nothing && return ConstraintContext(), [
        "quarterly_budget",
        "spent_budget",
        "headcount_frozen",
        "current_cognitive_load",
        "max_cognitive_load",
        "major_refactor_active",
    ]

    defaults = ConstraintContext()
    defaulted = String[]
    function context_or_default(key, default)
        haskey(values, key) || push!(defaulted, String(key))
        return optional_value(values, key, default)
    end

    context = ConstraintContext(
        quarterly_budget=context_or_default(:quarterly_budget, defaults.quarterly_budget),
        spent_budget=context_or_default(:spent_budget, defaults.spent_budget),
        headcount_frozen=context_or_default(:headcount_frozen, defaults.headcount_frozen),
        current_cognitive_load=context_or_default(:current_cognitive_load, defaults.current_cognitive_load),
        max_cognitive_load=context_or_default(:max_cognitive_load, defaults.max_cognitive_load),
        major_refactor_active=context_or_default(:major_refactor_active, defaults.major_refactor_active),
    )
    return context, defaulted
end

function parse_datetime(value, field_name::AbstractString)
    try
        return DateTime(String(value))
    catch exception
        throw(ArgumentError("$field_name must be an ISO-8601 DateTime: $(sprint(showerror, exception))"))
    end
end

function parse_dashboard_status(value)
    value === nothing && return nothing
    status = Symbol(lowercase(String(value)))
    status in (:green, :amber, :red) || throw(ArgumentError(
        "dashboard_status must be one of green, amber, or red."
    ))
    return status
end

function parse_candidate_evidence(values)
    values isa AbstractVector || throw(ArgumentError("evidence must be an array."))
    candidates = CandidateEvidence[]
    for item in values
        abstained = Bool(optional_value(item, :abstained, false))
        raw_band = optional_value(item, :proposed_band, nothing)
        source_ref = optional_value(item, :source_ref, nothing)
        candidate = CandidateEvidence(
            Symbol(String(required_value(item, :proposed_target))),
            raw_band === nothing ? nothing : Symbol(String(raw_band)),
            Symbol(String(required_value(item, :source))),
            parse_datetime(required_value(item, :observed_at), "observed_at"),
            String(required_value(item, :correlation_group)),
            String(required_value(item, :evidence_summary));
            source_ref=source_ref,
            abstained=abstained,
            contextual_findings=String.(optional_value(item, :contextual_findings, String[])),
        )
        push!(candidates, candidate)
    end
    return candidates
end

function parse_contextual_findings(values)
    values === nothing && return String[]
    values isa AbstractVector || throw(ArgumentError("contextual_findings must be an array."))
    return String.(values)
end

function parse_numeric_observation(values)
    values === nothing && return nothing
    return PartialDevOpsObservation(
        pr_size=optional_value(values, :pr_size, nothing),
        lead_time=optional_value(values, :lead_time, nothing),
        deployment_frequency=optional_value(values, :deployment_frequency, nothing),
        change_failure_rate=optional_value(values, :change_failure_rate, nothing),
        tech_debt_proxy=optional_value(values, :tech_debt_proxy, nothing),
        team_morale_proxy=optional_value(values, :team_morale_proxy, nothing),
    )
end

function parse_observation_model(values)
    defaults = telemetry_observation_model()
    values === nothing && return defaults
    return ObservationModel(
        pr_size_std=optional_value(values, :pr_size_std, defaults.pr_size_std),
        lead_time_std=optional_value(values, :lead_time_std, defaults.lead_time_std),
        deployment_frequency_std=optional_value(values, :deployment_frequency_std, defaults.deployment_frequency_std),
        change_failure_rate_std=optional_value(values, :change_failure_rate_std, defaults.change_failure_rate_std),
        tech_debt_std=optional_value(values, :tech_debt_std, defaults.tech_debt_std),
        team_morale_std=optional_value(values, :team_morale_std, defaults.team_morale_std),
    )
end

function parse_previous_action(values)
    values === nothing && return nothing
    return DevOpsAction(
        String(optional_value(values, :intervention, "None")),
        Float64(optional_value(values, :effort_allocation, 0.0)),
        Bool(optional_value(values, :hire_ic, false)),
    )
end

function parse_observation_history(values)
    values === nothing && return NamedTuple[]
    values isa AbstractVector || throw(ArgumentError("observation_history must be an array."))
    steps = NamedTuple[]
    for item in values
        raw_action = optional_value(item, :action, nothing)
        action = parse_previous_action(raw_action)
        raw_obs = haskey(item, :observation) ? getproperty(item, :observation) : item
        obs = parse_numeric_observation(raw_obs)
        obs === nothing && throw(ArgumentError("each observation_history step requires numeric observation fields."))
        push!(steps, (
            action=action,
            observation=obs,
            source_ref=optional_value(item, :source_ref, nothing),
            window=optional_value(item, :window, nothing),
        ))
    end
    return steps
end

function parse_numeric_source_refs(values, numeric_raw)
    refs = String[]
    if values !== nothing
        values isa AbstractVector || throw(ArgumentError("numeric_source_refs must be an array."))
        append!(refs, String.(values))
    end
    if numeric_raw !== nothing && haskey(numeric_raw, :source_ref)
        raw_ref = getproperty(numeric_raw, :source_ref)
        raw_ref === nothing || push!(refs, String(raw_ref))
    end
    return refs
end

function numeric_validation_json(validation)
    return (
        provided=validation.provided,
        observed_channels=validation.observed_channels,
        outside_prior_support=validation.outside_prior_support,
        unknown_source_refs=validation.unknown_source_refs,
        valid=validation.valid,
        recommended_prior_ranges=ranges_json(validation.recommended_prior_ranges),
    )
end

function numeric_observation_json(obs::Nothing)
    return nothing
end

function numeric_observation_json(obs::PartialDevOpsObservation)
    return (
        pr_size=obs.pr_size,
        lead_time=obs.lead_time,
        deployment_frequency=obs.deployment_frequency,
        change_failure_rate=obs.change_failure_rate,
        tech_debt_proxy=obs.tech_debt_proxy,
        team_morale_proxy=obs.team_morale_proxy,
    )
end

function observation_model_json(model::ObservationModel)
    return (
        pr_size_std=model.pr_size_std,
        lead_time_std=model.lead_time_std,
        deployment_frequency_std=model.deployment_frequency_std,
        change_failure_rate_std=model.change_failure_rate_std,
        tech_debt_std=model.tech_debt_std,
        team_morale_std=model.team_morale_std,
    )
end

function state_json(state::DevOpsState)
    return (
        pr_size=state.pr_size,
        lead_time=state.lead_time,
        deployment_frequency=state.deployment_frequency,
        change_failure_rate=state.change_failure_rate,
        tech_debt=state.tech_debt,
        team_morale=state.team_morale,
    )
end

function ranges_json(ranges::StateRanges)
    return (
        pr_size=collect(ranges.pr_size),
        lead_time=collect(ranges.lead_time),
        deployment_frequency=collect(ranges.deployment_frequency),
        change_failure_rate=collect(ranges.change_failure_rate),
        tech_debt=collect(ranges.tech_debt),
        team_morale=collect(ranges.team_morale),
    )
end

function context_json(context::ConstraintContext)
    return (
        quarterly_budget=context.quarterly_budget,
        spent_budget=context.spent_budget,
        headcount_frozen=context.headcount_frozen,
        current_cognitive_load=context.current_cognitive_load,
        max_cognitive_load=context.max_cognitive_load,
        major_refactor_active=context.major_refactor_active,
    )
end

function action_json(action::DevOpsAction)
    return (
        intervention=action.intervention,
        effort_allocation=action.effort_allocation,
        hire_ic=action.hire_ic,
        cost=action_cost(action),
        financial_burn=action_cost(action),
        cognitive_load=action_cognitive_load(action),
    )
end

function probabilities_json(probabilities)
    return Dict(String(band) => probability for (band, probability) in probabilities)
end

function summary_json(summary)
    return (
        belief_mean=state_json(summary.belief_mean),
        effective_sample_size=summary.effective_sample_size,
        team_morale_bands=probabilities_json(summary.team_morale_bands),
        architecture_coupling_bands=probabilities_json(summary.architecture_coupling_bands),
    )
end

function feasibility_thresholds_json(thresholds)
    return (
        currently_feasible=thresholds.currently_feasible,
        min_remaining_budget=thresholds.min_remaining_budget,
        budget_headroom=thresholds.budget_headroom,
        max_current_cognitive_load=thresholds.max_current_cognitive_load,
        cognitive_headroom=thresholds.cognitive_headroom,
        requires_unfrozen_headcount=thresholds.requires_unfrozen_headcount,
        requires_no_active_major_refactor=thresholds.requires_no_active_major_refactor,
    )
end

function ranking_json(item)
    return (
        action=action_json(item.action),
        expected_immediate_reward=item.mean_reward,
        expected_risk_adjusted_delivery_margin=item.mean_reward,
        expected_risk_adjusted_delivery_friction_cost=-item.mean_reward,
        expected_mdp_reward=item.expected_mdp_reward,
        predicted_next_state_mean=state_json(item.predicted_next_state_mean),
        feasibility_thresholds=feasibility_thresholds_json(item.feasibility_thresholds),
        reward_standard_deviation=item.reward_std,
        financial_cost=item.financial_cost,
        delay_risk_penalty=item.delay_risk_penalty,
        delivery_velocity_loss=item.delivery_velocity_loss,
        cognitive_penalty=item.cognitive_penalty,
        reward_model=String(item.reward_model),
        samples=item.samples,
        seed=item.seed,
    )
end

function constraint_diagnostics_json(diagnostics)
    return (
        total_action_count=diagnostics.total_action_count,
        feasible_action_count=diagnostics.feasible_action_count,
        rejected_action_count=diagnostics.rejected_action_count,
        rejection_reason_counts=diagnostics.rejection_reason_counts,
        remaining_budget=diagnostics.remaining_budget,
        remaining_cognitive_capacity=diagnostics.remaining_cognitive_capacity,
        headcount_frozen=diagnostics.headcount_frozen,
        major_refactor_active=diagnostics.major_refactor_active,
    )
end

function recommendation_json(recommendation)
    return (
        belief_reference=state_json(recommendation.belief_reference),
        recommendation=ranking_json(recommendation.recommendation),
        rankings=ranking_json.(recommendation.rankings),
        rejected_actions=[
            (
                action=action_json(item.action),
                reasons=item.reasons,
                feasibility_thresholds=feasibility_thresholds_json(item.feasibility_thresholds),
            )
            for item in recommendation.rejected_actions
        ],
        constraint_diagnostics=constraint_diagnostics_json(recommendation.constraint_diagnostics),
        decision_stability=(
            recommended_action_support=recommendation.decision_stability.recommended_action_support,
            ranking_margin=recommendation.decision_stability.ranking_margin,
            ranking_margin_uncertainty=recommendation.decision_stability.ranking_margin_uncertainty,
            paired_margin_se=recommendation.decision_stability.paired_margin_se,
            paired_win_rate=recommendation.decision_stability.paired_win_rate,
            status=String(recommendation.decision_stability.status),
            particle_action_support=Dict(
                label => support
                for (label, support) in recommendation.decision_stability.particle_action_support
            ),
        ),
        method="one-step expected reward across weighted particle samples; not a multi-sprint policy",
    )
end

function evidence_json(evidence::AdmittedEvidence)
    candidate = evidence.candidate
    return (
        proposed_target=String(candidate.proposed_target),
        proposed_band=String(candidate.proposed_band),
        source=String(candidate.source),
        observed_at=string(candidate.observed_at),
        correlation_group=candidate.correlation_group,
        evidence_summary=candidate.evidence_summary,
        source_ref=candidate.source_ref,
        business_exposure=BUSINESS_EXPOSURES[candidate.proposed_target],
        contextual_findings=candidate.contextual_findings,
        calibration_version=evidence.calibration_version,
        calibrated_likelihood_by_latent_band=probabilities_json(
            calibration_likelihoods(candidate.proposed_target, candidate.proposed_band),
        ),
    )
end

function story_facts_json(facts)
    return (
        recommendation_status=facts.recommendation_status,
        has_admissible_observation=facts.has_admissible_observation,
        how_we_got_here=(
            particle_count=facts.how_we_got_here.particle_count,
            belief_mean=state_json(facts.how_we_got_here.belief_mean),
            team_morale_bands=probabilities_json(facts.how_we_got_here.team_morale_bands),
            architecture_coupling_bands=probabilities_json(facts.how_we_got_here.architecture_coupling_bands),
        ),
        what_is_happening=(
            numeric_applied=facts.what_is_happening.numeric_applied,
            observed_channels=facts.what_is_happening.observed_channels,
            post_numeric_mean=state_json(facts.what_is_happening.post_numeric_mean),
            posterior_mean=state_json(facts.what_is_happening.posterior_mean),
            team_morale_bands=probabilities_json(facts.what_is_happening.team_morale_bands),
            architecture_coupling_bands=probabilities_json(facts.what_is_happening.architecture_coupling_bands),
            dashboard_antipattern=facts.what_is_happening.dashboard_antipattern,
        ),
        how_to_move_forward=(
            recommended_intervention=facts.how_to_move_forward.recommended_intervention,
            effort_allocation=facts.how_to_move_forward.effort_allocation,
            hire_ic=facts.how_to_move_forward.hire_ic,
            expected_friction_cost=facts.how_to_move_forward.expected_friction_cost,
            expected_mdp_reward=facts.how_to_move_forward.expected_mdp_reward,
            predicted_next_state_mean=state_json(facts.how_to_move_forward.predicted_next_state_mean),
            feasibility_thresholds=feasibility_thresholds_json(facts.how_to_move_forward.feasibility_thresholds),
            feasible_action_count=facts.how_to_move_forward.feasible_action_count,
            rejected_action_count=facts.how_to_move_forward.rejected_action_count,
            decision_stability=facts.how_to_move_forward.decision_stability,
            paired_win_rate=facts.how_to_move_forward.paired_win_rate,
            recommended_action_support=facts.how_to_move_forward.recommended_action_support,
        ),
        evidence_used=facts.evidence_used,
        evidence_held_back=facts.evidence_held_back,
        uncertainty=facts.uncertainty,
    )
end

function candidate_evidence_json(candidate::CandidateEvidence)
    return (
        proposed_target=String(candidate.proposed_target),
        proposed_band=candidate.proposed_band === nothing ? nothing : String(candidate.proposed_band),
        source=String(candidate.source),
        observed_at=string(candidate.observed_at),
        correlation_group=candidate.correlation_group,
        evidence_summary=candidate.evidence_summary,
        source_ref=candidate.source_ref,
        abstained=candidate.abstained,
        contextual_findings=candidate.contextual_findings,
        business_exposure=get(BUSINESS_EXPOSURES, candidate.proposed_target, "unmodelled contextual finding"),
    )
end

function candidate_validation_json(validation)
    return (
        candidate=candidate_evidence_json(validation.candidate),
        status=String(validation.status),
        source_age_days=validation.source_age_days,
        posterior_effect=String(validation.posterior_effect),
        calibrated_likelihood_by_latent_band=
            validation.calibration_likelihood === nothing ?
            nothing :
            probabilities_json(validation.calibration_likelihood),
        interpretation=validation.interpretation,
    )
end

function held_back_json(item; evaluated_at::DateTime=DEFAULT_EVALUATION_TIME)
    age_days = evidence_age_days(item.evidence; evaluated_at=evaluated_at)
    age_days >= 0 || throw(ArgumentError("evidence cannot be observed after its evaluation time."))
    reason_code = item.reason_code
    executive_message = reason_code == "stale_observation" ?
        "Retained for audit; excluded by the stale-evidence policy." :
        "Retained for audit; not counted as an independent validation point."
    return (
        evidence=evidence_json(item.evidence),
        reason=item.reason,
        reason_code=reason_code,
        posterior_effect="not_applied",
        source_age_days=age_days,
        executive_message=executive_message,
    )
end

function diagnostics_json(
    diagnostics;
    submitted_observation_count=nothing,
    applied_observation_count=nothing,
    held_back_observation_count=nothing,
)
    return (
        evaluation_time=string(diagnostics.evaluation_time),
        source_ages_days=diagnostics.source_ages_days,
        oldest_age_days=diagnostics.oldest_age_days,
        stale_observation_count=diagnostics.stale_observation_count,
        admitted_observation_count=diagnostics.admitted_observation_count,
        submitted_observation_count=submitted_observation_count,
        applied_observation_count=applied_observation_count,
        held_back_observation_count=held_back_observation_count,
        stale_policy_excludes_over_days=STALE_EVIDENCE_DAYS,
    )
end

function shared_response(
    operation::String,
    ranges::StateRanges,
    prior::BeliefState,
    context::ConstraintContext,
    particle_count::Int,
    seed::Int,
    samples::Int,
    defaulted_ranges::Vector{String},
    defaulted_constraints::Vector{String},
    contextual_findings::Vector{String},
)
    return (
        operation=operation,
        calibration_version=EVIDENCE_CALIBRATION_VERSION,
        prior=(
            ranges=ranges_json(ranges),
            model=INDEPENDENT_RANGE_PRIOR_VERSION,
            independence_assumption="dimensions are sampled independently and uniformly within declared ranges",
            particle_count=particle_count,
            seed=seed,
        ),
        constraints=context_json(context),
        defaults=(prior_ranges=defaulted_ranges, constraints=defaulted_constraints),
        contextual_findings=contextual_findings,
        prior_summary=summary_json(posterior_summary(prior)),
        reward_model=(
            name="risk_adjusted_delivery_friction_cost",
            delay_risk_cost=DELAY_RISK_COST,
            delivery_velocity_loss_cost=DELIVERY_VELOCITY_LOSS_COST,
            cognitive_overload_cost=COGNITIVE_OVERLOAD_COST,
        ),
        neuro_symbolic_pipeline=(
            stage_1="messy organisational evidence",
            stage_2="agent candidate extraction",
            stage_3="symbolic schema and provenance validation",
            stage_4="calibrated symbolic likelihood",
            stage_5="particle belief correction",
            stage_6="constraint-aware narrative summary",
            stage_7="recommendation or insufficient-evidence conclusion",
        ),
        limitation="Only team morale and architecture coupling as a tech-debt proxy are calibrated. Other qualitative findings remain context, not posterior evidence.",
        samples=samples,
    )
end

function source_snapshot_json(snapshot)
    return (
        schema_version=String(getproperty(snapshot.manifest, :schema_version)),
        evaluation_time=String(getproperty(snapshot.manifest, :evaluation_time)),
        known_source_refs=collect(snapshot.known_source_refs),
        sources=[
            (
                source_id=source.source_id,
                system=source.system,
                format=source.format,
                path=source.path,
                authorization=source.authorization,
                freshness_window_days=source.freshness_window_days,
                source_refs=source.source_refs,
                payload=source.payload,
            )
            for source in snapshot.sources
        ],
    )
end

function main()
    request = JSON3.read(read(stdin, String))
    operation = String(optional_value(request, :operation, "assess"))
    ranges, defaulted_ranges = parse_ranges(optional_value(request, :prior_ranges, nothing))
    context, defaulted_constraints = parse_context(optional_value(request, :constraints, nothing))
    particle_count = Int(optional_value(request, :particle_count, DEFAULT_PARTICLE_COUNT))
    seed = Int(optional_value(request, :seed, 20260804))
    samples = Int(optional_value(request, :samples, 100))
    prior = sample_prior(ranges; particle_count=particle_count, seed=seed)
    contextual_findings = parse_contextual_findings(optional_value(request, :contextual_findings, nothing))
    dashboard_status = parse_dashboard_status(optional_value(request, :dashboard_status, nothing))

    response = if operation == "assess"
        recommendation = recommend_from_belief(prior, context; samples=samples, seed=seed)
        empty_correction = (
            applied=AdmittedEvidence[],
            held_back=NamedTuple[],
        )
        facts = story_facts(
            prior,
            empty_correction,
            prior,
            recommendation;
            dashboard_status=dashboard_status,
        )
        (
            shared_response(
                operation,
                ranges,
                prior,
                context,
                particle_count,
                seed,
                samples,
                defaulted_ranges,
                defaulted_constraints,
                contextual_findings,
            )...,
            posterior_summary=summary_json(posterior_summary(prior)),
            recommendation=recommendation_json(recommendation),
            story_facts=story_facts_json(facts),
            pipeline_stage="stage_1_prior_assessment_and_stage_6_story_facts_preview",
            dashboard_status=dashboard_status,
            dashboard_antipattern=dashboard_antipattern_diagnostic(dashboard_status, AdmittedEvidence[]),
        )
    elseif operation == "sources"
        repo_root = abspath(joinpath(@__DIR__, ".."))
        manifest_path = String(optional_value(
            request,
            :source_manifest,
            "data/devops_evidence_source_manifest.json",
        ))
        snapshot = load_evidence_source_snapshot(
            manifest_path;
            repo_root=repo_root,
            preview_rows=Int(optional_value(request, :preview_rows, 20)),
            preview_lines=Int(optional_value(request, :preview_lines, 40)),
        )
        (
            operation="sources",
            sources=source_snapshot_json(snapshot),
        )
    elseif operation == "validate"
        raw_evidence = optional_value(request, :evidence, nothing)
        candidates = raw_evidence === nothing ? CandidateEvidence[] : parse_candidate_evidence(raw_evidence)
        raw_numeric = optional_value(request, :numeric_observation, nothing)
        numeric_observation = parse_numeric_observation(raw_numeric)
        observation_history = parse_observation_history(optional_value(request, :observation_history, nothing))
        numeric_source_refs = parse_numeric_source_refs(
            optional_value(request, :numeric_source_refs, nothing),
            raw_numeric,
        )
        for step in observation_history
            step.source_ref === nothing || push!(numeric_source_refs, String(step.source_ref))
        end

        has_numeric = numeric_observation !== nothing && !isempty(observed_channels(numeric_observation))
        (isempty(candidates) && !has_numeric && isempty(observation_history)) && throw(ArgumentError(
            "validate requires at least one candidate observation, numeric_observation, or observation_history step."
        ))

        evaluated_at = parse_datetime(optional_value(request, :evaluated_at, string(DEFAULT_EVALUATION_TIME)), "evaluated_at")
        exclude_stale = Bool(optional_value(request, :exclude_stale, true))
        repo_root = abspath(joinpath(@__DIR__, ".."))
        manifest_path = String(optional_value(
            request,
            :source_manifest,
            "data/devops_evidence_source_manifest.json",
        ))
        source_snapshot = load_evidence_source_snapshot(
            manifest_path;
            repo_root=repo_root,
        )
        validation = validate_evidence_batch(
            candidates;
            evaluated_at=evaluated_at,
            exclude_stale=exclude_stale,
            known_source_refs=source_snapshot.known_source_refs,
        )
        numeric_validation = validate_numeric_observation(
            numeric_observation,
            ranges;
            source_refs=numeric_source_refs,
            known_source_refs=source_snapshot.known_source_refs,
        )
        constraint_preview = (
            diagnostics=constraint_diagnostics_json(constraint_diagnostics(evidence_actions(), context)),
            action_thresholds=[
                (
                    action=action_json(action),
                    feasibility_thresholds=feasibility_thresholds_json(
                        action_feasibility_thresholds(action, context),
                    ),
                )
                for action in evidence_actions()
            ],
        )
        (
            shared_response(
                operation,
                ranges,
                prior,
                context,
                particle_count,
                seed,
                samples,
                defaulted_ranges,
                defaulted_constraints,
                contextual_findings,
            )...,
            pipeline_stage="stage_3_symbolic_schema_and_provenance_validation",
            evaluated_at=string(evaluated_at),
            exclude_stale=exclude_stale,
            source_manifest=manifest_path,
            known_source_refs=collect(source_snapshot.known_source_refs),
            no_belief_update=true,
            recommendation_ready=any(item.status == :reviewable for item in validation.validations) ||
                ((has_numeric || !isempty(observation_history)) && numeric_validation.valid),
            candidate_validations=candidate_validation_json.(validation.validations),
            numeric_validation=numeric_validation_json(numeric_validation),
            observation_history_steps=length(observation_history),
            constraint_preview=constraint_preview,
        )
    elseif operation == "decide"
        raw_evidence = optional_value(request, :evidence, nothing)
        candidates = raw_evidence === nothing ? CandidateEvidence[] : parse_candidate_evidence(raw_evidence)
        raw_numeric = optional_value(request, :numeric_observation, nothing)
        numeric_observation = parse_numeric_observation(raw_numeric)
        observation_history = parse_observation_history(optional_value(request, :observation_history, nothing))
        observation_model = parse_observation_model(optional_value(request, :observation_model, nothing))
        previous_action = parse_previous_action(optional_value(request, :previous_action, nothing))
        numeric_source_refs = parse_numeric_source_refs(
            optional_value(request, :numeric_source_refs, nothing),
            raw_numeric,
        )
        for step in observation_history
            step.source_ref === nothing || push!(numeric_source_refs, String(step.source_ref))
        end

        has_numeric = (numeric_observation !== nothing && !isempty(observed_channels(numeric_observation))) ||
                      !isempty(observation_history)
        (isempty(candidates) && !has_numeric) && throw(ArgumentError(
            "decide requires at least one candidate observation, numeric_observation, or observation_history."
        ))

        evaluated_at = parse_datetime(optional_value(request, :evaluated_at, string(DEFAULT_EVALUATION_TIME)), "evaluated_at")
        exclude_stale = Bool(optional_value(request, :exclude_stale, true))
        repo_root = abspath(joinpath(@__DIR__, ".."))
        manifest_path = optional_value(
            request,
            :source_manifest,
            "data/devops_evidence_source_manifest.json",
        )
        known_source_refs = if manifest_path === nothing
            nothing
        else
            load_evidence_source_snapshot(
                String(manifest_path);
                repo_root=repo_root,
            ).known_source_refs
        end
        numeric_validation = validate_numeric_observation(
            numeric_observation,
            ranges;
            source_refs=numeric_source_refs,
            known_source_refs=known_source_refs,
        )
        isempty(numeric_validation.unknown_source_refs) || throw(ArgumentError(
            "Numeric observation references unregistered source_ref(s): $(join(numeric_validation.unknown_source_refs, ", "))"
        ))
        admission = admit_evidence_batch(
            candidates;
            evaluated_at=evaluated_at,
            exclude_stale=exclude_stale,
            known_source_refs=known_source_refs,
        )
        correction = augment_belief(
            prior;
            previous_action=previous_action,
            numeric_observation=numeric_observation,
            observation_history=observation_history,
            observation_model=observation_model,
            qualitative_evidence=admission.admitted,
            evaluated_at=evaluated_at,
            exclude_stale=exclude_stale,
            seed=seed,
        )
        posterior = correction.next_belief
        recommendation = recommend_from_belief(posterior, context; samples=samples, seed=seed)
        facts = story_facts(
            prior,
            correction,
            posterior,
            recommendation;
            dashboard_status=dashboard_status,
            numeric_applied=correction.numeric_applied,
            observed_channels=correction.observed_channels,
        )
        correction_model = if correction.numeric_applied && !isempty(correction.applied)
            "pomdp_numeric_and_qualitative_augmentation"
        elseif correction.numeric_applied
            "pomdp_numeric_only"
        else
            "qualitative_correction_only"
        end
        raw_sensitivity = optional_value(request, :sensitivity_contexts, nothing)
        posterior_ref = belief_mean(posterior)
        sensitivity_results = if raw_sensitivity === nothing
            NamedTuple[]
        else
            [
                let
                    sc, _ = parse_context(item)
                    sc_feasible = feasible_actions(posterior_ref, sc; actions=evidence_actions())
                    if isempty(sc_feasible)
                        (
                            constraints=context_json(sc),
                            top_action=nothing,
                            feasible_action_count=0,
                            decision_stability="infeasible",
                        )
                    else
                        s_rec = recommend_from_belief(posterior, sc; samples=samples, seed=seed)
                        (
                            constraints=context_json(sc),
                            top_action=action_json(s_rec.recommendation.action),
                            feasible_action_count=s_rec.constraint_diagnostics.feasible_action_count,
                            decision_stability=String(s_rec.decision_stability.status),
                        )
                    end
                end
                for item in raw_sensitivity
            ]
        end
        (
            shared_response(
                operation,
                ranges,
                prior,
                context,
                particle_count,
                seed,
                samples,
                defaulted_ranges,
                defaulted_constraints,
                contextual_findings,
            )...,
            numeric_observation_update=(
                applied=correction.numeric_applied,
                prediction_step_applied=previous_action !== nothing || correction.history_steps > 0,
                history_steps=correction.history_steps,
                previous_action=previous_action === nothing ? nothing : action_json(previous_action),
                observed_channels=String.(correction.observed_channels),
                observation=numeric_observation_json(numeric_observation),
                observation_model=observation_model_json(observation_model),
                outside_prior_support=numeric_validation.outside_prior_support,
                post_numeric_summary=summary_json(posterior_summary(correction.post_numeric_belief)),
            ),
            admitted_evidence=evidence_json.(correction.applied),
            held_back_evidence=[
                held_back_json(item; evaluated_at=evaluated_at)
                for item in correction.held_back
            ],
            excluded_candidates=[
                (
                    candidate=candidate_evidence_json(item.candidate),
                    status=String(item.status),
                    reason=item.reason,
                )
                for item in admission.excluded
            ],
            evidence_diagnostics=diagnostics_json(
                evidence_diagnostics(admission.admitted; evaluated_at=evaluated_at);
                submitted_observation_count=correction.submitted_observation_count,
                applied_observation_count=length(correction.applied),
                held_back_observation_count=length(correction.held_back),
            ),
            evidence_policy=(
                evaluated_at=string(evaluated_at),
                exclude_stale=exclude_stale,
                stale_threshold_days=STALE_EVIDENCE_DAYS,
            ),
            posterior_summary=summary_json(posterior_summary(posterior)),
            recommendation=recommendation_json(recommendation),
            constraint_sensitivity=sensitivity_results,
            story_facts=story_facts_json(facts),
            pomdp_workings=(
                how_we_got_here_prior_b0=summary_json(posterior_summary(prior)),
                what_is_happening_observation_O=(
                    numeric_channels=String.(correction.observed_channels),
                    history_steps=correction.history_steps,
                    post_numeric_summary=summary_json(posterior_summary(correction.post_numeric_belief)),
                    qualitative_applied_count=length(correction.applied),
                    qualitative_held_back_count=length(correction.held_back),
                    orthogonal_channels_note="Numeric telemetry conditions on (pr_size, lead_time, deployment_frequency, change_failure_rate); qualitative augmentation conditions on orthogonal latent bands (team_morale, tech_debt).",
                ),
                posterior_b1=summary_json(posterior_summary(posterior)),
                why_it_matters_and_how_to_move_forward=(
                    top_action=action_json(recommendation.recommendation.action),
                    predicted_next_state_mean=state_json(recommendation.recommendation.predicted_next_state_mean),
                    expected_risk_adjusted_delivery_friction_cost=-recommendation.recommendation.mean_reward,
                    expected_mdp_reward=recommendation.recommendation.expected_mdp_reward,
                    feasibility_thresholds=feasibility_thresholds_json(recommendation.recommendation.feasibility_thresholds),
                    paired_win_rate=recommendation.decision_stability.paired_win_rate,
                    ranking_margin=recommendation.decision_stability.ranking_margin,
                    ranking_margin_uncertainty=recommendation.decision_stability.ranking_margin_uncertainty,
                    decision_stability=String(recommendation.decision_stability.status),
                ),
            ),
            pipeline_stage="stages_4_to_7_calibration_correction_ranking_and_decision_support",
            belief_correction=(
                prior_effective_sample_size=posterior_summary(prior).effective_sample_size,
                post_numeric_effective_sample_size=posterior_summary(correction.post_numeric_belief).effective_sample_size,
                posterior_effective_sample_size=posterior_summary(posterior).effective_sample_size,
                history_steps=correction.history_steps,
                applied_observation_count=length(correction.applied),
                held_back_observation_count=length(correction.held_back),
                numeric_applied=correction.numeric_applied,
                correction_model=correction_model,
            ),
            dashboard_status=dashboard_status,
            dashboard_antipattern=dashboard_antipattern_diagnostic(dashboard_status, correction.applied),
        )
    else
        throw(ArgumentError("Unsupported operation \"$operation\". Use \"assess\", \"sources\", \"validate\", or \"decide\"."))
    end

    print(JSON3.write(response))
end

try
    main()
catch exception
    println(stderr, sprint(showerror, exception))
    exit(1)
end