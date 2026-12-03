---
name: pomdp-assess-evidence
description: "Use when: assessing whether DevOps POMDP evidence is sufficient, eliciting uncertainty ranges, checking source age or missingness, or building a reproducible qualitative-evidence prior."
argument-hint: "Provide the decision, prior ranges, planning constraints, and authorised evidence provenance"
---

# Assess POMDP Evidence

Use this skill before extracting observations or running a posterior
recommendation.

## Procedure

1. Identify the decision at stake; plausible prior ranges for all six
   `DevOpsState` fields (widen `pr_size` / `lead_time` ranges when observed
   telemetry lies outside `StateRanges()` defaults so particles cover the
   observation); budget, headcount, cognitive-load, and refactor constraints;
   particle count; seed; and evaluation timestamp.
2. When the user describes budget or capacity qualitatively (e.g., "spent most
   of our budget" or "at least 90% capacity"), do not assume `spent_budget = 0.0`.
   Set the baseline `constraints` conservatively (for example, `spent_budget = 85.0`
   out of `100.0` and `current_cognitive_load = 0.90`) and define
   `sensitivity_contexts` covering tighter plausible bounds (such as
   `spent_budget = 95.0` and `current_cognitive_load = 0.95`) so `decide` tests
   them in one pass and reports exact `feasibility_thresholds`.
3. Do not request or store raw organisational text when a short summary is
   enough. For a demonstration, use `data/devops_evidence_source_manifest.json`,
   `data/devops_evidence_api_pull.json`, the existing synthetic CSVs
   (`data/devops_operational_events.csv`, `data/devops_metrics.csv`,
   `data/devops_mdp_scenarios.csv`), and the synthetic files under `data/logs/`.
4. Default omitted prior ranges to `StateRanges()` (expanding to cover observed
   telemetry via `validate`'s `recommended_prior_ranges` when needed), particle
   count to `1000`, seed to `20260804`, samples to `100`, evaluation time to
   `2026-08-04` in the teaching demo, stale threshold to `14` days, and the
   planning context to `ConstraintContext()`. Track each default for
   `## Model Workings`.
5. Send `operation:"assess"` to `julia --project=. scripts/pomdp_evidence_decide.jl`
   through stdin to establish the baseline prior $b_0(s)$ and initial feasible
   action envelope before observations are applied.