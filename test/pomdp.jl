using Test
using Random

include("../pomdp_sample.jl")

@testset "POMDP observation model" begin
    state = DevOpsState(450.0, 6.0, 2.0, 0.20, 65.0, 3.2)
    action = DevOpsAction("WIPLimit", 0.3, false)
    model = ObservationModel()

    observation1 = sample_observation(state, action, model; rng=MersenneTwister(44))
    observation2 = sample_observation(state, action, model; rng=MersenneTwister(44))
    @test observation1 == observation2
    @test observation1.pr_size >= 0
    @test observation1.lead_time >= 0
    @test observation1.deployment_frequency >= 0
    @test 0 <= observation1.change_failure_rate <= 1
    @test 0 <= observation1.tech_debt_proxy <= 100
    @test 1 <= observation1.team_morale_proxy <= 5
    @test isfinite(observation_likelihood(observation1, state, action, model))
end

@testset "Clamped observation likelihoods" begin
    action = DevOpsAction("None", 0.0, false)
    model = ObservationModel(
        pr_size_std=8.0,
        lead_time_std=0.2,
        deployment_frequency_std=0.1,
        change_failure_rate_std=0.02,
        tech_debt_std=4.0,
        team_morale_std=0.15,
    )
    boundary = DevOpsObservation(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    upper_boundary = DevOpsObservation(450.0, 6.0, 2.0, 1.0, 100.0, 5.0)
    lower_state = DevOpsState(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    upper_state = DevOpsState(450.0, 6.0, 2.0, 1.0, 100.0, 5.0)

    @test observation_likelihood(boundary, lower_state, action, model) > 0
    @test isfinite(observation_loglikelihood(boundary, lower_state, action, model))
    @test observation_likelihood(upper_boundary, upper_state, action, model) > 0
    @test isfinite(observation_loglikelihood(upper_boundary, upper_state, action, model))
end

@testset "Partial numeric observation update" begin
    low_lt = DevOpsState(450.0, 4.5, 2.5, 0.12, 50.0, 3.5)
    high_lt = DevOpsState(450.0, 7.8, 1.4, 0.28, 70.0, 3.0)
    belief = BeliefState([low_lt, high_lt], [0.5, 0.5])
    action = DevOpsAction("None", 0.0, false)
    partial_obs = PartialDevOpsObservation(
        lead_time=7.8,
        deployment_frequency=1.4,
        change_failure_rate=0.28,
    )
    @test Set(observed_channels(partial_obs)) == Set([:lead_time, :deployment_frequency, :change_failure_rate])

    model = ObservationModel(
        pr_size_std=60.0,
        lead_time_std=0.8,
        deployment_frequency_std=0.4,
        change_failure_rate_std=0.05,
        tech_debt_std=10.0,
        team_morale_std=0.35,
    )
    updated = update_belief(belief, action, partial_obs, model)
    @test sum(updated.weights) ≈ 1.0
    @test updated.weights[2] > updated.weights[1]
    @test belief_mean(updated).lead_time > 6.5

    resampled = resample_belief(updated; rng=MersenneTwister(11))
    @test length(resampled.particles) == length(updated.particles)
    @test all(w -> w ≈ 0.5, resampled.weights)
end

@testset "Particle belief validation and exact Bayes update" begin
    low_morale = DevOpsState(450.0, 6.0, 2.0, 0.20, 65.0, 2.0)
    high_morale = DevOpsState(450.0, 6.0, 2.0, 0.20, 65.0, 4.0)
    belief = BeliefState([low_morale, high_morale], [0.5, 0.5])
    action = DevOpsAction("None", 0.0, false)
    observation = DevOpsObservation(450.0, 6.0, 2.0, 0.20, 65.0, 4.0)
    model = ObservationModel(
        pr_size_std=1.0,
        lead_time_std=1.0,
        deployment_frequency_std=1.0,
        change_failure_rate_std=1.0,
        tech_debt_std=1.0,
        team_morale_std=0.5,
    )

    updated = update_belief(belief, action, observation, model)
    @test sum(updated.weights) ≈ 1.0
    @test updated.weights[2] > updated.weights[1]
    @test belief_mean(updated).team_morale > 3.0
    @test effective_sample_size(updated) >= 1.0

    identity_transition = (state, action; rng) -> state
    predicted = predict_belief(belief, action; transition_fn=identity_transition, rng=MersenneTwister(9))
    @test length(predicted.particles) == length(belief.particles)
    @test sum(predicted.weights) ≈ 1.0
end

@testset "POMDP step preserves MDP reward and feasibility boundary" begin
    state = DevOpsState(450.0, 6.0, 2.0, 0.20, 65.0, 3.2)
    action = DevOpsAction("None", 0.0, true)
    belief = BeliefState([state], [1.0])
    context = ConstraintContext()
    rng = MersenneTwister(20260728)
    result = pomdp_step(state, belief, context, action; rng=rng)

    @test result.reward ≈ reward(state, action, result.next_state)
    @test result.next_belief isa BeliefState
    @test sum(result.next_belief.weights) ≈ 1.0
    @test result.next_state.team_morale < state.team_morale || result.next_state.pr_size > state.pr_size
end
