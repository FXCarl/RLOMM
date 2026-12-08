# RLOMM — reproducibility repair and structured decoding

Fork of `faceless0124/RLOMM`, the SIGMOD 2025 RLOMM implementation, starting from upstream commit `c58a9712c09c8b49b3c8ab88109683afbe25e720`.

No additional license is asserted by this fork. Consult the upstream authors regarding licensing and redistribution.

## Verified scope

The versioned verifier proves, on a deterministic synthetic fixture:

- fail-fast deterministic preprocessing and complete artifact generation;
- one real optimization episode, checkpoint save/reload, and evaluation;
- the A→B→A detour reward regression;
- directed OSM XML import and release-format round-trip;
- GNSS-only candidates and Recall@K measurement;
- directed Viterbi and max-marginal false-positive rejection;
- fixed-lag corrected-history commitment and corrected-road RNN replay.

It does **not** reproduce the paper's Beijing/Porto/Chengdu tables. Original trajectories, labels, splits, and benchmark protocol are still required. Synthetic accuracy is a smoke-test value, not a benchmark claim.

## Track A — repaired original pipeline

Install with Python 3.11 recommended:

```bash
python3 -m pip install -r requirements.txt
```

Input layout:

```text
data/<city>_road.txt
data/<city>/<city>_trace.txt
```

Trace rows use `YYYY/MM/DD HH:MM:SS,latitude,longitude,ground_truth_road_id` below `#trajectory_id` headers.

```bash
CITY=beijing DOWNSAMPLE_RATE=0.5 SEED=12418 bash data_process.sh
python3 main.py --config config/beijing_config.json --gpus 0
```

The compatibility pipeline preserves the released candidate generation and marks manifests `oracle_ground_truth_neighborhood`. It constructs candidates around the ground-truth link; this is useful for repairing the trainer but is not deployable and must not be reported as GNSS-only matching.

The repair removes hard-coded road counts, uses all loaded trajectories by default, fixes directory disagreement, generates connectivity artifacts, saves and reloads checkpoints, and makes `main` importable without CLI arguments. `torch-sparse` is no longer required.

## Track B — OSM, GNSS candidates, connected-path FPR

Convert a small OSM XML extract:

```bash
python3 -m map_matching.osm_to_release --osm city.osm --output data/osm_city_road.txt
```

The adapter splits ways at shared junctions and preserves one-way direction. OSM supplies roads, not trajectories or ground-truth labels. Use a dedicated ETL step for large PBF extracts.

Export candidates:

```bash
python3 -m map_matching.export_candidates \
  --road-file data/osm_city_road.txt \
  --trace-file data/osm_city/osm_city_trace.txt \
  --output gnss_candidates.json --k 10
```

`GnssCandidateProvider` consumes only observed coordinates and roads. Labels, when present, are read separately by the export CLI only for Recall@K.

`ConnectedPathDecoder` accepts geometric scores or RLOMM tensors through `rlomm_scores`. It implements hard rejection for impossible transitions, soft feasible-detour penalties, Viterbi decoding, and max-marginal candidate rejection. `FixedLagOnlineMatcher` commits corrected prefixes; `replay_corrected_road_history` replays corrected rather than raw argmax road IDs.

Compare geometric/RLOMM scorers with independent argmax and the same structured decoder. Always report candidate Recall@K and true-candidate rejection: FPR cannot recover a true road omitted by the candidate generator.

## Verification

```bash
python3 verifier/v1/verify.py
```

Criteria are in `verifier/v1/acceptance.md`; every run, including failures, is appended to `verifier/runs/v1.jsonl`. The latest result is `verifier/v1/results.json`.

## Citation

```bibtex
@inproceedings{Chen2025RLOMM,
  author = {Minxiao Chen and Haitao Yuan and Nan Jiang and Zhihan Zheng and Sai Wu and Ao Zhou and Shangguang Wang},
  title = {{RLOMM:} An Efficient and Robust Online Map Matching Framework with Reinforcement Learning},
  booktitle = {SIGMOD}, volume = {3}, number = {3}, pages = {209:1--209:26}, year = {2025}
}
```
