"""Fail-fast, deterministic preprocessing entry point."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PREPROCESS = ROOT / "data_preprocess"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(script: str, *args: str, seed: int) -> None:
    env = os.environ.copy()
    env["RLOMM_SEED"] = str(seed)
    env["PYTHONHASHSEED"] = str(seed)
    subprocess.run([sys.executable, str(PREPROCESS / script), *args], cwd=PREPROCESS, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", required=True)
    parser.add_argument("--downsample-rate", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=12418)
    parser.add_argument("--skip-connectivity", action="store_true")
    args = parser.parse_args()
    if not 0 < args.downsample_rate <= 1:
        parser.error("--downsample-rate must be in (0, 1]")
    city_dir = ROOT / "data" / args.city
    road_file = ROOT / "data" / f"{args.city}_road.txt"
    trace_file = city_dir / f"{args.city}_trace.txt"
    for required in (road_file, trace_file):
        if not required.is_file():
            raise FileNotFoundError(f"Required input is missing: {required}")
    city_dir.mkdir(parents=True, exist_ok=True)
    rate = str(args.downsample_rate)
    run("build_road_graph.py", args.city, seed=args.seed)
    run("build_road_dis.py", args.city, seed=args.seed)
    run("data_process.py", rate, args.city, seed=args.seed)
    run("build_trace_graph.py", rate, args.city, seed=args.seed)
    run("maproad2grid.py", rate, args.city, seed=args.seed)
    run("build_grid_road_matrix.py", rate, args.city, seed=args.seed)
    if not args.skip_connectivity:
        sys.path.insert(0, str(ROOT))
        from road_graph import RoadGraph
        RoadGraph(city_dir, device="cpu", precompute=True)
    dataset_dir = city_dir / f"data{rate}_0.1"
    split_files = {name: sha256(dataset_dir / "data_split" / name)
                   for name in ("train_trace.txt", "val_trace.txt", "test_trace.txt")}
    manifest = {"city": args.city, "downsample_rate": args.downsample_rate, "seed": args.seed,
                "candidate_mode": "oracle_ground_truth_neighborhood", "road_sha256": sha256(road_file),
                "trace_sha256": sha256(trace_file), "split_sha256": split_files}
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
