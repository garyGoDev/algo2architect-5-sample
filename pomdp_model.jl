# pomdp_model.jl
#
# Observation layer for the DevOps POMDP extension. The existing MDP remains the source of truth for latent state, actions, transitions, and rewards.

using Random
using Distributions

isdefined(@__MODULE__, :DevOpsState) || include(joinpath(@__DIR__, "mdp_model.jl"))

"""
    DevOpsObservation

Agent-facing measurements generated from a latent `DevOpsState`.
All six fields are noisy because each is corrupted by independent Gaussian noise in `sample_observation`.
The first four channels (pr_size, lead_time, deployment_frequency, change_failure_rate) are relatively direct operational signals with comparatively low noise.
The final two (tech_debt_proxy, team_morale_proxy) are named proxies that reflect the harder-to-measure latent variables tech_debt and team_morale with higher noise and a wider gap between the observed value and the latent truth.
"""
struct DevOpsObservation
    pr_size::Float64
    lead_time::Float64
    deployment_frequency::Float64
    change_failure_rate::Float64
    tech_debt_proxy::Float64
    team_morale_proxy::Float64

    function DevOpsObservation(
        pr_size::Real,
        lead_time::Real,
        deployment_frequency::Real,
        change_failure_rate::Real,
        tech_debt_proxy::Real,
        team_morale_proxy::Real,
    )
        pr_size >= 0 || throw(ArgumentError("pr_size observation must be non-negative."))
        lead_time >= 0 || throw(ArgumentError("lead_time observation must be non-negative."))
        deployment_frequency >= 0 || throw(ArgumentError("deployment_frequency observation must be non-negative."))
        0 <= change_failure_rate <= 1 || throw(ArgumentError("change_failure_rate observation must be in [0, 1]."))
        0 <= tech_debt_proxy <= 100 || throw(ArgumentError("tech_debt_proxy observation must be in [0, 100]."))
        1 <= team_morale_proxy <= 5 || throw(ArgumentError("team_morale_proxy observation must be in [1, 5]."))
        return new(
            Float64(pr_size),
            Float64(lead_time),
            Float64(deployment_frequency),
            Float64(change_failure_rate),
            Float64(tech_debt_proxy),
            Float64(team_morale_proxy),
        )
    end
end

"""
    ObservationModel(; ...)

Gaussian observation noise for the six observation channels.
The action is retained by the public likelihood API so later versions can model action-conditioned reporting or sensing bias without changing callers.
"""
struct ObservationModel
    pr_size_std::Float64
    lead_time_std::Float64
    deployment_frequency_std::Float64
    change_failure_rate_std::Float64
    tech_debt_std::Float64
    team_morale_std::Float64

    function ObservationModel(;
        pr_size_std::Real=8.0,
        lead_time_std::Real=0.2,
        deployment_frequency_std::Real=0.1,
        change_failure_rate_std::Real=0.02,
        tech_debt_std::Real=4.0,
        team_morale_std::Real=0.15,
    )
        values = (pr_size_std, lead_time_std, deployment_frequency_std,
                  change_failure_rate_std, tech_debt_std, team_morale_std)
        all(value > 0 for value in values) || throw(ArgumentError("all observation standard deviations must be positive."))
        return new((Float64(value) for value in values)...)
    end
end

function _normal_density(value::Float64, mean_value::Float64, standard_deviation::Float64)
    standardized = (value - mean_value) / standard_deviation
    return exp(-0.5 * standardized^2) / (sqrt(2.0 * π) * standard_deviation)
end

function _bounded_normal_likelihood(
    value::Float64,
    mean_value::Float64,
    standard_deviation::Float64,
    lower::Union{Nothing, Float64}=nothing,
    upper::Union{Nothing, Float64}=nothing,
)
    distribution = Normal(mean_value, standard_deviation)
    if lower !== nothing && value == lower
        return cdf(distribution, lower)
    elseif upper !== nothing && value == upper
        return ccdf(distribution, upper)
    end
    return _normal_density(value, mean_value, standard_deviation)
end

function _bounded_normal_loglikelihood(
    value::Float64,
    mean_value::Float64,
    standard_deviation::Float64,
    lower::Union{Nothing, Float64}=nothing,
    upper::Union{Nothing, Float64}=nothing,
)
    distribution = Normal(mean_value, standard_deviation)
    if lower !== nothing && value == lower
        return logcdf(distribution, lower)
    elseif upper !== nothing && value == upper
        return logccdf(distribution, upper)
    end
    standardized = (value - mean_value) / standard_deviation
    return -0.5 * standardized^2 - log(standard_deviation) - log(sqrt(2.0 * π))
end

"""
    sample_observation(state, action, model; rng)

Samples an agent-facing observation from a latent state. The first model is action-independent, but accepts the action to keep the POMDP O(o | s′, a) contract explicit.
"""
function sample_observation(
    state::DevOpsState,
    action::DevOpsAction,
    model::ObservationModel=ObservationModel();
    rng::AbstractRNG=Random.default_rng(),
)
    return DevOpsObservation(
        clamp(state.pr_size + model.pr_size_std * randn(rng), 0.0, Inf),
        clamp(state.lead_time + model.lead_time_std * randn(rng), 0.0, Inf),
        clamp(state.deployment_frequency + model.deployment_frequency_std * randn(rng), 0.0, Inf),
        clamp(state.change_failure_rate + model.change_failure_rate_std * randn(rng), 0.0, 1.0),
        clamp(state.tech_debt + model.tech_debt_std * randn(rng), 0.0, 100.0),
        clamp(state.team_morale + model.team_morale_std * randn(rng), 1.0, 5.0),
    )
end

"""
    observation_likelihood(observation, state, action, model)

Returns the independent-channel Gaussian likelihood for an observation given a latent state. This is a likelihood density, not a probability mass, so it is not expected to sum to one over arbitrary continuous samples.
"""
function observation_likelihood(
    observation::DevOpsObservation,
    state::DevOpsState,
    action::DevOpsAction,
    model::ObservationModel=ObservationModel(),
)
    densities = (
        _bounded_normal_likelihood(observation.pr_size, state.pr_size, model.pr_size_std, 0.0, nothing),
        _bounded_normal_likelihood(observation.lead_time, state.lead_time, model.lead_time_std, 0.0, nothing),
        _bounded_normal_likelihood(observation.deployment_frequency, state.deployment_frequency, model.deployment_frequency_std, 0.0, nothing),
        _bounded_normal_likelihood(observation.change_failure_rate, state.change_failure_rate, model.change_failure_rate_std, 0.0, 1.0),
        _bounded_normal_likelihood(observation.tech_debt_proxy, state.tech_debt, model.tech_debt_std, 0.0, 100.0),
        _bounded_normal_likelihood(observation.team_morale_proxy, state.team_morale, model.team_morale_std, 1.0, 5.0),
    )
    return prod(densities)
end

function observation_loglikelihood(
    observation::DevOpsObservation,
    state::DevOpsState,
    action::DevOpsAction,
    model::ObservationModel=ObservationModel(),
)
    log_likelihoods = (
        _bounded_normal_loglikelihood(observation.pr_size, state.pr_size, model.pr_size_std, 0.0, nothing),
        _bounded_normal_loglikelihood(observation.lead_time, state.lead_time, model.lead_time_std, 0.0, nothing),
        _bounded_normal_loglikelihood(observation.deployment_frequency, state.deployment_frequency, model.deployment_frequency_std, 0.0, nothing),
        _bounded_normal_loglikelihood(observation.change_failure_rate, state.change_failure_rate, model.change_failure_rate_std, 0.0, 1.0),
        _bounded_normal_loglikelihood(observation.tech_debt_proxy, state.tech_debt, model.tech_debt_std, 0.0, 100.0),
        _bounded_normal_loglikelihood(observation.team_morale_proxy, state.team_morale, model.team_morale_std, 1.0, 5.0),
    )
    return sum(log_likelihoods)
end

"""
    PartialDevOpsObservation(; ...)

Partial numeric telemetry observation over any subset of the six `DevOpsObservation`
channels. Unobserved channels remain `nothing` and contribute zero log-likelihood,
so operational telemetry (e.g., `pr_size`, `lead_time`, `deployment_frequency`,
`change_failure_rate`) can update the POMDP belief even when numeric debt or
morale proxies are absent.
"""
struct PartialDevOpsObservation
    pr_size::Union{Nothing, Float64}
    lead_time::Union{Nothing, Float64}
    deployment_frequency::Union{Nothing, Float64}
    change_failure_rate::Union{Nothing, Float64}
    tech_debt_proxy::Union{Nothing, Float64}
    team_morale_proxy::Union{Nothing, Float64}

    function PartialDevOpsObservation(;
        pr_size::Union{Nothing, Real}=nothing,
        lead_time::Union{Nothing, Real}=nothing,
        deployment_frequency::Union{Nothing, Real}=nothing,
        change_failure_rate::Union{Nothing, Real}=nothing,
        tech_debt_proxy::Union{Nothing, Real}=nothing,
        team_morale_proxy::Union{Nothing, Real}=nothing,
    )
        pr_size === nothing || pr_size >= 0 || throw(ArgumentError("pr_size observation must be non-negative."))
        lead_time === nothing || lead_time >= 0 || throw(ArgumentError("lead_time observation must be non-negative."))
        deployment_frequency === nothing || deployment_frequency >= 0 || throw(ArgumentError("deployment_frequency observation must be non-negative."))
        change_failure_rate === nothing || 0 <= change_failure_rate <= 1 || throw(ArgumentError("change_failure_rate observation must be in [0, 1]."))
        tech_debt_proxy === nothing || 0 <= tech_debt_proxy <= 100 || throw(ArgumentError("tech_debt_proxy observation must be in [0, 100]."))
        team_morale_proxy === nothing || 1 <= team_morale_proxy <= 5 || throw(ArgumentError("team_morale_proxy observation must be in [1, 5]."))
        return new(
            pr_size === nothing ? nothing : Float64(pr_size),
            lead_time === nothing ? nothing : Float64(lead_time),
            deployment_frequency === nothing ? nothing : Float64(deployment_frequency),
            change_failure_rate === nothing ? nothing : Float64(change_failure_rate),
            tech_debt_proxy === nothing ? nothing : Float64(tech_debt_proxy),
            team_morale_proxy === nothing ? nothing : Float64(team_morale_proxy),
        )
    end
end

function observed_channels(observation::PartialDevOpsObservation)
    channels = Symbol[]
    observation.pr_size === nothing || push!(channels, :pr_size)
    observation.lead_time === nothing || push!(channels, :lead_time)
    observation.deployment_frequency === nothing || push!(channels, :deployment_frequency)
    observation.change_failure_rate === nothing || push!(channels, :change_failure_rate)
    observation.tech_debt_proxy === nothing || push!(channels, :tech_debt_proxy)
    observation.team_morale_proxy === nothing || push!(channels, :team_morale_proxy)
    return channels
end

function partial_observation_loglikelihood(
    observation::PartialDevOpsObservation,
    state::DevOpsState,
    action::DevOpsAction,
    model::ObservationModel=ObservationModel(),
)
    total = 0.0
    observation.pr_size === nothing || (total += _bounded_normal_loglikelihood(observation.pr_size, state.pr_size, model.pr_size_std, 0.0, nothing))
    observation.lead_time === nothing || (total += _bounded_normal_loglikelihood(observation.lead_time, state.lead_time, model.lead_time_std, 0.0, nothing))
    observation.deployment_frequency === nothing || (total += _bounded_normal_loglikelihood(observation.deployment_frequency, state.deployment_frequency, model.deployment_frequency_std, 0.0, nothing))
    observation.change_failure_rate === nothing || (total += _bounded_normal_loglikelihood(observation.change_failure_rate, state.change_failure_rate, model.change_failure_rate_std, 0.0, 1.0))
    observation.tech_debt_proxy === nothing || (total += _bounded_normal_loglikelihood(observation.tech_debt_proxy, state.tech_debt, model.tech_debt_std, 0.0, 100.0))
    observation.team_morale_proxy === nothing || (total += _bounded_normal_loglikelihood(observation.team_morale_proxy, state.team_morale, model.team_morale_std, 1.0, 5.0))
    return total
end

function partial_observation_likelihood(
    observation::PartialDevOpsObservation,
    state::DevOpsState,
    action::DevOpsAction,
    model::ObservationModel=ObservationModel(),
)
    return exp(partial_observation_loglikelihood(observation, state, action, model))
end
