# Acceptance criteria v1

Every executed verification appends a timestamped JSONL record to `verifier/runs/v1.jsonl`.

## Track A

- A1: all project modules compile and import in the documented environment.
- A2: parameterized preprocessing fails nonzero and clearly for missing inputs.
- A3: identical seeds produce identical serialized datasets and splits.
- A4: preprocessing generates all training artifacts, including connectivity distances.
- A5: A→B→A receives a detour penalty using the correct previous-road history.
- A6: training creates, saves, reloads, and evaluates a best checkpoint.
- A7: synthetic roads and labeled trajectories complete preprocessing, optimization, save/reload, and evaluation.
- A8: original oracle candidates are explicitly labeled and are not deployable GNSS-only candidates or paper-table proof.

## Track B

- B1: OSM XML converts with directed connectivity and coordinate round-trip; OSM supplies roads, not trajectory labels.
- B2: candidates consume observed GNSS and roads only, with Recall@K measured separately.
- B3: unreachable or physically impossible transitions are rejected without rejecting reachable alternatives.
- B4: max-marginal FPR preserves non-winning candidates within the configured margin.
- B5: geometric and RLOMM scorers use the same decoder for controlled ablations.
- B6: corrected committed paths update road history and fixed-lag suffixes remain revisable.
- B7: tests report candidate recall, true rejection, connectivity violations, AccT/LCSR, runtime, and lag where applicable.

## Final gate

All checks pass, the final run is logged, generated data/checkpoints/dependencies are excluded from version control, and the pull request distinguishes synthetic verification from original-dataset reproduction and licensing.
