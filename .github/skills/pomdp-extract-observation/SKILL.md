---
name: pomdp-extract-observation
description: "Use when extracting a reviewable categorical POMDP observation from an authorised retrospective, incident report, survey, stakeholder feedback, or architecture review, or when deciding to abstain."
argument-hint: "Provide authorised qualitative material or choose a synthetic fixture"
---

# Extract a Reviewable Observation

Turn authorised multi-source material into **both** quantitative POMDP telemetry observations (`numeric_observation`) and structured qualitative candidates. Do not call `decide` in this skill.

## Procedure

1. Inspect `data/devops_evidence_source_manifest.json` (or run
   `operation:"sources"`) and examine the relevant JSON, CSV, log, and markdown
   sources.
2. Extract available **quantitative telemetry channels** for the Part 4 numeric
   POMDP observation model (`numeric_observation`, using the current decision
   window; only supply `observation_history` when intervening actions across
   prior windows are actually known, so you do not invent an action history)
   and collect their registered `numeric_source_refs`:
   - `pr_size` (e.g., PR lines changed or weekly mean PR size),
   - `lead_time` (in days),
   - `deployment_frequency` (per week, with explicit window/count denominator),
   - `change_failure_rate` (in `[0, 1]`, with failed/total denominator).
   Use multi-week rollups (such as w27–w29 PR rework rates and sizes) to answer
   trend questions directly without feeding unmodeled drift as `action = None`.
3. Confirm each qualitative source is permitted, and identify its source type,
   timestamp, correlation group, and registered `source_ref`.
4. Extract only one calibrated target per qualitative item when supported:
   - `team_morale`: `strained`, `mixed`, or `healthy`.
   - `architecture_coupling`: `low`, `mixed`, or `high`.
5. Produce a short safe evidence summary. Do not copy raw organisational text
   into the CLI or use language-model confidence as a likelihood.
6. When support is inadequate, emit an abstention and explain what follow-up
   observation would resolve the ambiguity.
7. When the material concerns politics, trust, stakeholder engagement, or an
   unmodelled factor, return it as contextual-only.
8. Call `julia --project=. scripts/pomdp_evidence_decide.jl` with
   `operation:"validate"` passing `prior_ranges`, `constraints`,
   `numeric_observation`, `numeric_source_refs`, `observation_history`, and
   qualitative `evidence`.
9. Inspect `candidate_validations` (`reviewable`, `abstained`, `contextual_only`,
   `stale`, `unsupported_band`, `correlated_duplicate`, `missing_source_ref`,
   `unknown_source_ref`), `numeric_validation` (`outside_prior_support`,
   `recommended_prior_ranges`, `unknown_source_refs`), and `constraint_preview`
   thresholds before calling `decide`. If `outside_prior_support` is non-empty,
   adopt `recommended_prior_ranges` so the prior supports the observed data.
10. Do not pause for reviewer approval labels or reasons. Admissible
    `reviewable` candidates proceed directly alongside `numeric_observation`
    into `decide`.
