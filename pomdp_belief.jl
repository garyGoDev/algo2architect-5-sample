# pomdp_belief.jl
#
# Particle belief filtering for the continuous DevOps POMDP extension.

using Random

isdefined(@__MODULE__, :DevOpsObservation) || include(joinpath(@__DIR__, "pomdp_model.jl"))

"""
    BeliefState(particles, weights)

A normalized weighted particle approximation to a distribution over latent `DevOpsState` values.
"""
struct BeliefState
    particles::Vector{DevOpsState}
    weights::Vector{Float64}

    function BeliefState(particles::AbstractVector{DevOpsState}, weights::AbstractVector{<:Real})
        isempty(particles) && throw(ArgumentError("belief must contain at least one particle."))
        length(particles) == length(weights) || throw(ArgumentError("particles and weights must have the same length."))
        all(isfinite, weights) || throw(ArgumentError("belief weights must be finite."))
        all(weight >= 0 for weight in weights) || throw(ArgumentError("belief weights must be non-negative."))
        total = sum(weights)
        total > 0 || throw(ArgumentError("belief weights must have positive total mass."))
        return new(collect(particles), Float64.(weights) ./ total)
    end
end

function effective_sample_size(belief::BeliefState)
    return 1.0 / sum(weight^2 for weight in belief.weights)
end

function _sample_index(weights::Vector{Float64}, rng::AbstractRNG)
    target = rand(rng)
    cumulative = 0.0
    for index in eachindex(weights)
        cumulative += weights[index]
        target <= cumulative && return index
    end
    return lastindex(weights)
end

"""
    resample_belief(belief; rng)

Performs low-variance systematic resampling of a weighted particle belief,
returning a uniform-weight `BeliefState` of the same particle count.
"""
function resample_belief(
    belief::BeliefState;
    rng::AbstractRNG=Random.default_rng(),
)
    n = length(belief.particles)
    step = 1.0 / n
    offset = rand(rng) * step
    resampled = Vector{DevOpsState}(undef, n)
    cumulative = belief.weights[1]
    idx = 1
    for j in 1:n
        target = offset + (j - 1) * step
        while target > cumulative && idx < n
            idx += 1
            cumulative += belief.weights[idx]
        end
        resampled[j] = belief.particles[idx]
    end
    return BeliefState(resampled, fill(1.0 / n, n))
end

"""
    predict_belief(belief, action; transition_fn=transition, rng)

Samples a new particle cloud from the transition kernel using low-variance
systematic resampling before propagating forward. `transition_fn` must accept
`(state, action; rng)`; injecting it makes deterministic fixtures easy to test
without changing the real MDP transition function.
"""
function predict_belief(
    belief::BeliefState,
    action::DevOpsAction;
    transition_fn=transition,
    rng::AbstractRNG=Random.default_rng(),
)
    resampled = resample_belief(belief; rng=rng)
    predicted_particles = [transition_fn(particle, action; rng=rng)
                           for particle in resampled.particles]
    return BeliefState(predicted_particles, fill(1.0 / length(predicted_particles), length(predicted_particles)))
end

"""
    update_belief(belief, action, observation, observation_model)

Applies the observation likelihood O(o | s′, a) to a predicted particle belief and normalizes the result.
"""
function update_belief(
    belief::BeliefState,
    action::DevOpsAction,
    observation::DevOpsObservation,
    observation_model::ObservationModel=ObservationModel(),
)
    log_likelihoods = [observation_loglikelihood(observation, particle, action, observation_model)
                       for particle in belief.particles]
    all(isfinite, log_likelihoods) || throw(ArgumentError("observation log-likelihoods must be finite."))
    maximum_log_likelihood = maximum(log_likelihoods)
    likelihoods = exp.(log_likelihoods .- maximum_log_likelihood)
    any(likelihood > 0 for likelihood in likelihoods) ||
        throw(ArgumentError("observation has zero likelihood under every belief particle."))
    return BeliefState(belief.particles, belief.weights .* likelihoods)
end

function update_belief(
    belief::BeliefState,
    action::DevOpsAction,
    observation::PartialDevOpsObservation,
    observation_model::ObservationModel=ObservationModel(),
)
    isempty(observed_channels(observation)) && return belief
    log_likelihoods = [partial_observation_loglikelihood(observation, particle, action, observation_model)
                       for particle in belief.particles]
    all(isfinite, log_likelihoods) || throw(ArgumentError("observation log-likelihoods must be finite."))
    maximum_log_likelihood = maximum(log_likelihoods)
    likelihoods = exp.(log_likelihoods .- maximum_log_likelihood)
    any(likelihood > 0 for likelihood in likelihoods) ||
        throw(ArgumentError("observation has zero likelihood under every belief particle."))
    return BeliefState(belief.particles, belief.weights .* likelihoods)
end

"""
    bayes_step(belief, action, observation, observation_model; transition_fn, rng)

Executes the two-phase particle belief update:
  1. Predict — propagates the current particles forward through `transition_fn`, producing a uniform-weight cloud of candidate next states.
  2. Correct — weights each candidate by its observation likelihood O(o | s′, a) and normalizes.

The resulting `BeliefState` is the agent's updated hypothesis of reality. Call `effective_sample_size(next_belief)` after each step to monitor particle degeneracy; effective sample size near 1 indicates severe weight collapse.
"""
function bayes_step(
    belief::BeliefState,
    action::DevOpsAction,
    observation::Union{DevOpsObservation, PartialDevOpsObservation},
    observation_model::ObservationModel=ObservationModel();
    transition_fn=transition,
    rng::AbstractRNG=Random.default_rng(),
)
    predicted = predict_belief(belief, action; transition_fn=transition_fn, rng=rng)
    return update_belief(predicted, action, observation, observation_model)
end

function belief_mean(belief::BeliefState)
    values = map(field -> sum(belief.weights[index] * getfield(belief.particles[index], field)
                              for index in eachindex(belief.particles)),
                 fieldnames(DevOpsState))
    return DevOpsState(values...)
end
