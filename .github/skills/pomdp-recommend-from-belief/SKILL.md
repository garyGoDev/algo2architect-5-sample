---
name: pomdp-recommend-from-belief
description: "Use when applying validated qualitative POMDP observations, updating a particle belief, checking correlation and source age, or ranking feasible DevOps actions from the posterior belief."
argument-hint: "Provide validated candidates, ranges, and planning constraints"
---

# Recommend from an Evidence-Updated Belief

Use this skill after source validation and candidate extraction. It should not pause for reviewer approval labels.

## Procedure

1. Submit the validated `CandidateEvidence` items directly (same JSON shape
   used for `validate`—no `"approved": true` or reviewer metadata needed).
   `decide` runs symbolic admission (`admit_evidence_batch`) against the source
   manifest, excludes abstentions/contextual-only items into
   `excluded_candidates`, and holds back stale or correlated duplicates into
   `held_back_evidence`:
   - calibrated target and supported band;
   - registered `source_ref`;
   - source, ISO-8601 timestamp, correlation group, and safe summary.
2. Include `numeric_observation` (and `observation_history` when prior actions
   are known) alongside the qualitative `evidence` so the Part 4 Gaussian POMDP
   observation update runs with the Part 5 qualitative augmentation. Ensure
   `prior_ranges` covers the observed telemetry (from `validate`'s
   `recommended_prior_ranges`).
3. Send `operation:"decide"` to `julia --project=. scripts/pomdp_evidence_decide.jl`.
   Pass `sensitivity_contexts` when budget or capacity was given qualitatively
   (e.g., remaining budget 15 vs 5 units and baseline load 0.90 vs 0.95).
4. Lead the response with the business narrative (`## Recommendation` or
   `## Insufficient Evidence`), synthesized in natural business prose from
   `story_facts` and `recommendation` in Julia's JSON response:
   - headline recommendation (or insufficient-evidence conclusion if no active
     intervention is feasible or evidence is uninformative/contradictory);
   - How we got here / What is happening now / What is feasible next / What remains uncertain;
   - explicit feasibility conditions from `feasibility_thresholds` (e.g.,
     remaining budget `>= min_remaining_budget`, cognitive load `<= max_current_cognitive_load`).
5. Place the full POMDP mechanics in `## Model Workings` below using
   `pomdp_workings` from the JSON response:
   - Prior 6D belief $b_0(s)$ (`pr_size`, `lead_time`, `df`, `cfr`, `tech_debt`, `team_morale`), band probabilities, particle count, and seed;
   - Quantitative POMDP update $O(o_{\text{num}} \mid s)$: observed channels (and any `observation_history` steps), observation noise assumptions, post-numeric 6D state mean, and intermediate ESS;
   - Qualitative augmentation $O_q(e \mid s)$: calibrated likelihoods, source ages, held-back correlated/stale items, orthogonal-channel boundary, and contextual-only findings;
   - Posterior 6D belief $b_1(s)$ and final ESS;
   - Transition projection $T(s' \mid s, a)$ (`predicted_next_state_mean`) and scoring (`expected_risk_adjusted_delivery_friction_cost`, friction breakdown, Part 4 `expected_mdp_reward`, rejected actions, exact `feasibility_thresholds`, `constraint_sensitivity`, paired win rate, and `ranking_margin ± ci95`);
   - Model limitations.
6. End with `## Insufficient Evidence` only when the evidence itself is absent,
   stale, all-abstained, unmodelled-only, or genuinely non-discriminating, or
   when *all* active modeled interventions are infeasible under the stated
   baseline constraints. When an intervention is feasible and stable across the
   stated baseline and tight sensitivity bounds, conclude `## Recommendation`
   with its exact constraint boundary in `What remains uncertain`.
7. Never instruct execution. The result is decision support, not an implementation command.
