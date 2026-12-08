# Verifier index

## v1 — 2026-12-08T06:23:51Z

- Scope: Track A engineering reproducibility and Track B deployable candidate generation / connected-path FPR.
- Measures: static regression checks, synthetic end-to-end preprocessing/training/evaluation, deterministic preprocessing, OSM adapter round-trip, GNSS-only candidate recall, max-marginal rejection, fixed-lag state synchronization.
- Initial version; there is no prior verifier.
- Run records are appended under `verifier/runs/` with command, exit code, and measured values.
