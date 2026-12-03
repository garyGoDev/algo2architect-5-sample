using Dates
using Test

include("../pomdp_evidence.jl")

@testset "Qualitative evidence validation" begin
    @test validate_calibration_tables()

    @test_throws ArgumentError CandidateEvidence(
        :team_morale,
        :strained,
        :unknown_source,
        DateTime(2026, 8, 1),
        "team-retro",
        "A safe summary.",
    )

    abstained = CandidateEvidence(
        :team_morale,
        nothing,
        :retrospective,
        DateTime(2026, 8, 1),
        "team-retro",
        "The material does not support a morale band.";
        abstained=true,
    )
    @test_throws ArgumentError admit_evidence(abstained)

    context_only = CandidateEvidence(
        :stakeholder_engagement,
        :strained,
        :stakeholder_feedback,
        DateTime(2026, 8, 1),
        "stakeholder-interviews",
        "Stakeholders described unresolved approval delays.";
        contextual_findings=["Stakeholder engagement requires a separate model."],
    )
    @test_throws ArgumentError admit_evidence(context_only)

    admitted = admit_evidence(
        CandidateEvidence(
            :team_morale,
            :mixed,
            :survey,
            DateTime(2026, 8, 1),
            "team-pulse",
            "A source-authorised teaching pulse.",
            source_ref="api://pulse/migration-survey-24",
        ),
    )
    @test admitted isa AdmittedEvidence
    @test admitted.calibration_version == EVIDENCE_CALIBRATION_VERSION
end

@testset "Qualitative evidence reweights a reproducible prior" begin
    ranges = StateRanges(
        pr_size=(450.0, 450.0),
        lead_time=(6.0, 6.0),
        deployment_frequency=(2.0, 2.0),
        change_failure_rate=(0.20, 0.20),
        tech_debt=(20.0, 90.0),
        team_morale=(1.5, 4.5),
    )
    prior_one = sample_prior(ranges; particle_count=120, seed=19)
    prior_two = sample_prior(ranges; particle_count=120, seed=19)
    @test prior_one.particles == prior_two.particles
    @test prior_one.weights == prior_two.weights

    morale_evidence = admit_evidence(
        CandidateEvidence(
            :team_morale,
            :strained,
            :retrospective,
            DateTime(2026, 8, 1),
            "team-retro",
            "Fictional retrospective described sustained exhaustion.",
        ),
    )
    morale_posterior = update_belief(prior_one, morale_evidence)
    @test sum(morale_posterior.weights) ≈ 1.0
    @test belief_band_probabilities(morale_posterior, :team_morale)[:low] >
          belief_band_probabilities(prior_one, :team_morale)[:low]

    coupling_evidence = admit_evidence(
        CandidateEvidence(
            :architecture_coupling,
            :high,
            :architecture_review,
            DateTime(2026, 8, 1),
            "dependency-audit",
            "Fictional review found repeated cross-team dependencies.",
        ),
    )
    coupling_posterior = update_belief(prior_one, coupling_evidence)
    @test belief_band_probabilities(coupling_posterior, :architecture_coupling)[:high] >
          belief_band_probabilities(prior_one, :architecture_coupling)[:high]

    duplicate_group = admit_evidence(
        CandidateEvidence(
            :team_morale,
            :strained,
            :survey,
            DateTime(2026, 8, 2),
            "team-retro",
            "Fictional survey repeated the same team's concern.",
        ),
    )
    corrected = correct_belief(prior_one, [morale_evidence, duplicate_group])
    @test length(corrected.applied) == 1
    @test length(corrected.held_back) == 1
    @test corrected.next_belief.particles == morale_posterior.particles
    @test corrected.next_belief.weights == morale_posterior.weights

    diagnostics = evidence_diagnostics([morale_evidence]; evaluated_at=DateTime(2026, 8, 20))
    @test diagnostics.stale_observation_count == 1
    @test diagnostics.oldest_age_days == 19.0
end

@testset "Pre-correction symbolic validation" begin
    reviewable = CandidateEvidence(
        :team_morale,
        :strained,
        :retrospective,
        DateTime(2026, 8, 1),
        "team-retro",
        "Fictional retrospective described sustained exhaustion.",
        source_ref="file://data/logs/retrospective.md#migration-retro-17",
    )
    validation = validate_candidate_evidence(
        reviewable;
        evaluated_at=DateTime(2026, 8, 4),
        exclude_stale=true,
    )
    @test validation.status == :reviewable
    @test validation.posterior_effect == :eligible_for_correction
    @test validation.calibration_likelihood[:low] == 0.75

    missing_ref = CandidateEvidence(
        :team_morale,
        :mixed,
        :survey,
        DateTime(2026, 8, 3),
        "team-pulse",
        "Fictional survey missing source provenance.",
    )
    missing_validation = validate_candidate_evidence(
        missing_ref;
        evaluated_at=DateTime(2026, 8, 4),
        exclude_stale=true,
    )
    @test missing_validation.status == :missing_source_ref

    unknown_ref = CandidateEvidence(
        :team_morale,
        :mixed,
        :survey,
        DateTime(2026, 8, 3),
        "team-pulse",
        "Fictional survey with an unregistered source.",
        source_ref="api://unknown/source",
    )
    unknown_validation = validate_candidate_evidence(
        unknown_ref;
        evaluated_at=DateTime(2026, 8, 4),
        exclude_stale=true,
        known_source_refs=Set(["api://known/source"]),
    )
    @test unknown_validation.status == :unknown_source_ref

    duplicate = CandidateEvidence(
        :team_morale,
        :strained,
        :survey,
        DateTime(2026, 8, 3),
        "team-retro",
        "Fictional survey repeated the retrospective.",
        source_ref="api://pulse/migration-survey-24",
    )
    batch = validate_evidence_batch(
        [reviewable, duplicate];
        evaluated_at=DateTime(2026, 8, 4),
        exclude_stale=true,
    )
    @test count(item.status == :correlated_duplicate for item in batch.validations) == 1
    @test count(item.status == :reviewable for item in batch.validations) == 1

    abstained = CandidateEvidence(
        :team_morale,
        nothing,
        :survey,
        DateTime(2026, 8, 3),
        "team-pulse",
        "The response was ambiguous.",
        source_ref="api://pulse/migration-survey-ambiguous";
        abstained=true,
    )
    abstention_validation = validate_candidate_evidence(
        abstained;
        evaluated_at=DateTime(2026, 8, 4),
    )
    @test abstention_validation.status == :abstained
    @test abstention_validation.calibration_likelihood === nothing
end

@testset "Multi-source evidence snapshot" begin
    repo_root = dirname(@__DIR__)
    manifest_path = joinpath(repo_root, "data", "devops_evidence_source_manifest.json")
    snapshot = load_evidence_source_snapshot(
        manifest_path;
        repo_root=repo_root,
        preview_rows=5,
        preview_lines=12,
    )

    @test length(snapshot.sources) == 10
    @test "api://delivery-dashboard/migration-2026-07-24" in snapshot.known_source_refs
    @test "file://data/logs/architecture_review.md#migration-rfc-42" in snapshot.known_source_refs
    @test "api://pulse/migration-survey-ambiguous" in snapshot.known_source_refs
    @test "csv://devops_metrics.csv" in snapshot.known_source_refs
    @test "csv://devops_mdp_scenarios.csv" in snapshot.known_source_refs

    api_source = only(filter(source -> source.source_id == "api-evidence-pull", snapshot.sources))
    @test api_source.payload.record_count == 10
    @test "api://git/pull-requests/weekly-trend" in snapshot.known_source_refs
    @test "csv://devops_operational_events.csv#pr-window-w27" in snapshot.known_source_refs
    @test "csv://devops_operational_events.csv#deploy-109" in snapshot.known_source_refs

    csv_source = only(filter(source -> source.source_id == "devops-metrics", snapshot.sources))
    @test csv_source.payload.record_count == 2000
    @test length(csv_source.payload.preview) == 5

    text_source = only(filter(source -> source.source_id == "architecture-review", snapshot.sources))
    @test text_source.payload.line_count >= 8
    @test !isempty(text_source.payload.preview)
    @test text_source.payload.line_count >= 8
end

@testset "Stale and correlation policies" begin
    ranges = StateRanges(
        pr_size=(450.0, 450.0),
        lead_time=(6.0, 6.0),
        deployment_frequency=(2.0, 2.0),
        change_failure_rate=(0.20, 0.20),
        tech_debt=(20.0, 90.0),
        team_morale=(1.5, 4.5),
    )
    prior = sample_prior(ranges; particle_count=60, seed=41)

    old_evidence = admit_evidence(
        CandidateEvidence(
            :team_morale,
            :strained,
            :retrospective,
            DateTime(2026, 7, 1),
            "old-retro",
            "Fictional old retrospective.",
        ),
    )

    excluded = correct_belief(
        prior,
        [old_evidence];
        evaluated_at=DateTime(2026, 8, 20),
        exclude_stale=true,
    )
    @test isempty(excluded.applied)
    @test length(excluded.held_back) == 1
    @test excluded.held_back[1].reason_code == "stale_observation"
    @test excluded.next_belief.weights == prior.weights

    included = correct_belief(
        prior,
        [old_evidence];
        evaluated_at=DateTime(2026, 8, 20),
        exclude_stale=false,
    )
    @test length(included.applied) == 1
    @test isempty(included.held_back)

    older = admit_evidence(
        CandidateEvidence(
            :team_morale,
            :strained,
            :retrospective,
            DateTime(2026, 8, 1),
            "same-event",
            "Older report.",
        ),
    )
    newer = admit_evidence(
        CandidateEvidence(
            :team_morale,
            :strained,
            :survey,
            DateTime(2026, 8, 3),
            "same-event",
            "Newer representative report.",
        ),
    )
    forward = correct_belief(prior, [older, newer]; evaluated_at=DateTime(2026, 8, 4))
    reverse = correct_belief(prior, [newer, older]; evaluated_at=DateTime(2026, 8, 4))
    @test forward.applied == reverse.applied
    @test forward.next_belief.weights == reverse.next_belief.weights
    @test length(forward.held_back) == 1
end

@testset "Posterior recommendation preserves feasibility" begin
    belief = sample_prior(; particle_count=50, seed=23)
    context = ConstraintContext(quarterly_budget=10.0, headcount_frozen=true)
    result = recommend_from_belief(belief, context; samples=20, seed=29)

    @test result.recommendation.action.hire_ic == false
    @test all(item.action.hire_ic == false for item in result.rankings)
    @test any("violates the active headcount freeze" in item.reasons for item in result.rejected_actions)
    @test result.decision_stability.status in (:stable, :sensitive)
end

@testset "Business reward exposes operational friction" begin
    state = DevOpsState(450.0, 6.0, 2.0, 0.25, 80.0, 2.8)
    action = DevOpsAction("WIPLimit", 0.3, false)
    context = ConstraintContext(current_cognitive_load=0.98, max_cognitive_load=1.0)
    components = evaluate_reward_components(state, action, context)

    @test components.financial_cost == 5.0
    @test components.delay_risk_penalty == 2_000.0
    @test components.delivery_velocity_loss == 10_000.0
    @test components.cognitive_penalty ≈ 125.0
    @test evaluate_reward(state, action, context) ≈ -(5.0 + 2_000.0 + 10_000.0 + 125.0)

    hired_sprint = only(filter(action -> action.intervention == "TechDebtSprint" && action.hire_ic, evidence_actions()))
    @test action_rejection_reasons(hired_sprint, ConstraintContext(headcount_frozen=true)) ==
          ["violates the active headcount freeze"]
end

@testset "Story facts structure the evidence decision" begin
    prior = sample_prior(
        StateRanges(
            pr_size=(450.0, 450.0),
            lead_time=(6.0, 6.0),
            deployment_frequency=(2.0, 2.0),
            change_failure_rate=(0.20, 0.20),
            tech_debt=(20.0, 90.0),
            team_morale=(1.5, 4.5),
        );
        particle_count=60,
        seed=41,
    )
    evidence = admit_evidence(
        CandidateEvidence(
            :architecture_coupling,
            :high,
            :architecture_review,
            DateTime(2026, 8, 1),
            "migration-rfc",
            "Fictional review found repeated cross-service patches.",
        ),
    )
    correction = correct_belief(prior, [evidence]; evaluated_at=DateTime(2026, 8, 4))
    posterior = correction.next_belief
    recommendation = recommend_from_belief(
        posterior,
        ConstraintContext(headcount_frozen=true);
        samples=20,
        seed=29,
    )
    facts = story_facts(
        prior,
        correction,
        posterior,
        recommendation;
        dashboard_status=:green,
    )

    @test facts.has_admissible_observation
    @test facts.recommendation_status in ("recommendation", "conditional_recommendation")
    @test facts.how_we_got_here.particle_count == 60
    @test facts.what_is_happening.dashboard_antipattern.detected
    @test facts.how_to_move_forward.recommended_intervention in
          ("WIPLimit", "DecomposeMonolith", "AddTestCoverage", "TechDebtSprint", "None")
    @test length(facts.evidence_used) == 1
    @test facts.evidence_used[1].target == "architecture_coupling"
    @test isempty(facts.evidence_held_back)
    @test facts.uncertainty.posterior_effective_sample_size >= 1
end

@testset "Business diagnostics explain evidence decisions" begin
    diagnostics = constraint_diagnostics(
        evidence_actions(),
        ConstraintContext(
            quarterly_budget=75.0,
            spent_budget=10.0,
            headcount_frozen=true,
            current_cognitive_load=0.9,
        ),
    )
    @test diagnostics.feasible_action_count == 3
    @test diagnostics.rejected_action_count == 4
    @test diagnostics.remaining_budget == 65.0
    @test diagnostics.remaining_cognitive_capacity ≈ 0.1
    @test diagnostics.rejection_reason_counts["violates the active headcount freeze"] == 2

    high_coupling = admit_evidence(
        CandidateEvidence(
            :architecture_coupling,
            :high,
            :architecture_review,
            DateTime(2026, 8, 1),
            "migration-rfc",
            "Fictional review found repeated cross-service patches.",
        ),
    )
    detector = dashboard_antipattern_diagnostic(:green, [high_coupling])
    @test detector.status == :detected
    @test detector.detected
    @test detector.trigger_target == "architecture_coupling"
    @test detector.posterior_update == false
    @test dashboard_antipattern_diagnostic(:green, AdmittedEvidence[]).status == :not_evaluable
end

@testset "Unified POMDP numeric and qualitative augmentation" begin
    ranges = StateRanges(
        pr_size=(420.0, 800.0),
        lead_time=(5.0, 8.5),
        deployment_frequency=(1.0, 2.5),
        change_failure_rate=(0.15, 0.32),
        tech_debt=(45.0, 85.0),
        team_morale=(2.0, 4.0),
    )
    prior = sample_prior(ranges; particle_count=120, seed=20260804)
    numeric_obs = PartialDevOpsObservation(
        pr_size=780.0,
        lead_time=7.8,
        deployment_frequency=1.4,
        change_failure_rate=0.28,
    )
    coupling_candidate = CandidateEvidence(
        :architecture_coupling,
        :high,
        :architecture_review,
        DateTime(2026, 7, 23, 15, 30),
        "migration-rfc-42",
        "Repeated manual cross-service patches.",
        source_ref="file://data/logs/architecture_review.md#migration-rfc-42",
    )
    morale_candidate = CandidateEvidence(
        :team_morale,
        :strained,
        :survey,
        DateTime(2026, 7, 24, 9, 0),
        "migration-retro-17",
        "Survey repeated exhaustion concerns.",
        source_ref="api://pulse/migration-survey-24",
    )
    abstained_candidate = CandidateEvidence(
        :team_morale,
        nothing,
        :survey,
        DateTime(2026, 7, 24, 9, 0),
        "pulse-july",
        "Ambiguous coping response.",
        source_ref="api://pulse/migration-survey-ambiguous";
        abstained=true,
    )
    admission = admit_evidence_batch(
        [coupling_candidate, morale_candidate, abstained_candidate];
        evaluated_at=DateTime(2026, 8, 4),
    )
    @test length(admission.admitted) == 2
    @test length(admission.excluded) == 1
    @test admission.excluded[1].status == :abstained

    augmented = augment_belief(
        prior;
        numeric_observation=numeric_obs,
        qualitative_evidence=admission.admitted,
        evaluated_at=DateTime(2026, 8, 4),
    )
    @test augmented.numeric_applied
    @test Set(augmented.observed_channels) == Set([:pr_size, :lead_time, :deployment_frequency, :change_failure_rate])
    @test belief_mean(augmented.post_numeric_belief).pr_size > belief_mean(prior).pr_size
    @test belief_mean(augmented.post_numeric_belief).lead_time > belief_mean(prior).lead_time
    @test belief_band_probabilities(augmented.next_belief, :team_morale)[:low] >
          belief_band_probabilities(prior, :team_morale)[:low]
    @test belief_band_probabilities(augmented.next_belief, :architecture_coupling)[:high] >
          belief_band_probabilities(prior, :architecture_coupling)[:high]

    context = ConstraintContext(
        quarterly_budget=75.0,
        spent_budget=10.0,
        headcount_frozen=true,
        current_cognitive_load=0.90,
    )
    rec = recommend_from_belief(augmented.next_belief, context; samples=100, seed=20260804)
    @test rec.recommendation.action.intervention == "WIPLimit"
    @test rec.recommendation.predicted_next_state_mean isa DevOpsState
    @test isfinite(rec.recommendation.expected_mdp_reward)
    @test rec.decision_stability.status == :stable
    @test rec.decision_stability.paired_win_rate >= 0.90
    @test rec.decision_stability.ranking_margin > rec.decision_stability.ranking_margin_uncertainty

    repo_root = dirname(@__DIR__)
    api_pull = load_json_evidence_source(joinpath(repo_root, "data", "devops_evidence_api_pull.json")).content
    deploy_record = only(filter(r -> r.record_id == "deploy-108", api_pull.records))
    @test deploy_record.status == "failed"
    @test haskey(rec.recommendation, :feasibility_thresholds)
    @test rec.recommendation.feasibility_thresholds.min_remaining_budget == 5.0
    @test rec.recommendation.feasibility_thresholds.max_current_cognitive_load ≈ 0.955

    # Sequential multi-window bayes_step + qualitative augmentation
    history = [
        (action=DevOpsAction("None", 0.0, false), observation=PartialDevOpsObservation(pr_size=430.0, lead_time=5.1, deployment_frequency=2.0, change_failure_rate=0.0)),
        (action=DevOpsAction("None", 0.0, false), observation=PartialDevOpsObservation(pr_size=560.0, lead_time=6.2, deployment_frequency=2.0, change_failure_rate=0.33)),
    ]
    seq = augment_belief(
        prior;
        observation_history=history,
        numeric_observation=numeric_obs,
        qualitative_evidence=admission.admitted,
        evaluated_at=DateTime(2026, 8, 4),
    )
    @test seq.history_steps == 2
    @test seq.numeric_applied

    # Prior coverage and numeric provenance validation
    narrow_ranges = StateRanges(pr_size=(350.0, 550.0))
    num_val = validate_numeric_observation(
        numeric_obs,
        narrow_ranges;
        source_refs=["api://ci-cd/deployments/108", "api://git/pull-requests/weekly-trend"],
        known_source_refs=Set(["api://ci-cd/deployments/108", "api://git/pull-requests/weekly-trend"]),
    )
    @test num_val.valid
    @test "pr_size" in num_val.outside_prior_support
    @test num_val.recommended_prior_ranges.pr_size[2] >= 780.0
end