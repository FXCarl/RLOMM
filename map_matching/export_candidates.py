import argparse
import json
from pathlib import Path
from .candidates import GnssCandidateProvider, candidate_recall_at_k
from .road_network import DirectedRoadNetwork


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--road-file", required=True)
    parser.add_argument("--trace-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--max-distance-m", type=float)
    args = parser.parse_args()
    provider = GnssCandidateProvider(DirectedRoadNetwork.from_release_file(args.road_file), args.k, args.max_distance_m)
    records = []
    for line in Path(args.trace_file).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        columns = line.split(",")
        lat, lng = float(columns[1]), float(columns[2])
        target = int(columns[3]) if len(columns) > 3 and columns[3] else None
        candidates = provider.candidates(lat, lng)
        records.append({"timestamp": columns[0], "lat": lat, "lng": lng,
                        "target_road_id_for_metric_only": target,
                        "candidates": [{"road_id": c.road_id, "distance_m": c.distance_m} for c in candidates]})
    labeled = [r for r in records if r["target_road_id_for_metric_only"] is not None]
    recall = candidate_recall_at_k([[c["road_id"] for c in r["candidates"]] for r in labeled],
                                   [r["target_road_id_for_metric_only"] for r in labeled]) if labeled else None
    Path(args.output).write_text(json.dumps({"candidate_mode": "gnss_only", "k": args.k,
                                             "recall_at_k": recall, "points": records}, indent=2)+"\n")
    print(json.dumps({"points": len(records), "recall_at_k": recall}))


if __name__ == "__main__":
    main()
