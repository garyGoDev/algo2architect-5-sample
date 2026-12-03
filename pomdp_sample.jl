# pomdp_sample.jl
#
# Small POMDP integration layer. It preserves the existing MDP transition, reward, and constraint APIs while adding observations and beliefs.

using Random

isdefined(@__MODULE__, :BeliefState) || include(joinpath(@__DIR__, "pomdp_belief.jl"))
isdefined(@__MODULE__, :ConstraintContext) || include(joinpath(@__DIR__, "mdp_constraints.jl"))

"""
    pomdp_step(state, belief, context, action; ...)

Executes one hidden-state step, emits an observation, and updates the agent's belief. 
The supplied `state` is simulator ground truth (the hidden latent state); it is never seen by a real agent. The `belief` is what the agent actually carries forward and acts on.

Feasibility is checked against the latent `state` rather than the belief mean.
This is a deliberate teaching simplification: it keeps the constraint logic from Part 3 intact and focusses the POMDP extension on the observation and belief layer. In a production system, constraint assessment would operate on the belief (e.g. `belief_mean(belief)`) or a conservative belief quantile.

Returns a named tuple with fields:
  state, action, next_state, reward, observation, belief, next_belief, belief_mean, context
"""
function pomdp_step(
    state::DevOpsState,
    belief::BeliefState,
    context::ConstraintContext,
    action::DevOpsAction;
    observation_model::ObservationModel=ObservationModel(),
    transition_fn=transition,
    rng::AbstractRNG=Random.default_rng(),
)
    action in feasible_actions(state, context) ||
        throw(ArgumentError("action is not feasible under the supplied ConstraintContext."))
    next_state = transition_fn(state, action; rng=rng)
    step_reward = reward(state, action, next_state)
    observation = sample_observation(next_state, action, observation_model; rng=rng)
    next_belief = bayes_step(
        belief,
        action,
        observation,
        observation_model;
        transition_fn=transition_fn,
        rng=rng,
    )
    return (; state, action, next_state, reward=step_reward, observation, belief, next_belief,
             belief_mean=belief_mean(next_belief), context)
end
