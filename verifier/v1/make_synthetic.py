from datetime import datetime, timedelta
from pathlib import Path
import json


def generate(root: Path, trajectories: int = 40) -> dict:
    data = root/"data"
    city_dir = data/"synthetic"
    city_dir.mkdir(parents=True, exist_ok=True)
    road_count = 12
    points = [(120.0+i*0.0003, 30.0) for i in range(road_count+1)]
    lines = []
    for road_id in range(road_count):
        neighbors = []
        if road_id > 0:
            neighbors.append(f"{road_id-1},0,0")
        if road_id+1 < road_count:
            neighbors.append(f"{road_id+1},0,0")
        start, end = points[road_id], points[road_id+1]
        geometry = f"{start[0]} {start[1]},{end[0]} {end[1]}"
        lines.append(f"{road_id}\tn{road_id}\tn{road_id+1}\t2\t40\t2\t{geometry}|{';'.join(neighbors)}\n")
    road_file = data/"synthetic_road.txt"
    road_file.write_text("".join(lines))
    trace_lines, base = [], datetime(2024, 1, 1, 8)
    for trajectory_id in range(trajectories):
        start_road = trajectory_id % 9
        trace_lines.append(f"#{trajectory_id}\n")
        timestamp = base+timedelta(minutes=trajectory_id*30)
        for offset in range(4):
            road_id = start_road+offset
            start, end = points[road_id], points[road_id+1]
            for step in range(5):
                ratio = step/4
                lng = start[0]+ratio*(end[0]-start[0])
                trace_lines.append(f"{timestamp.strftime('%Y/%m/%d %H:%M:%S')},{start[1]:.9f},{lng:.9f},{road_id}\n")
                timestamp += timedelta(seconds=15)
    trace_file = city_dir/"synthetic_trace.txt"
    trace_file.write_text("".join(trace_lines))
    return {"road_file": str(road_file), "trace_file": str(trace_file), "road_count": road_count}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.root), sort_keys=True))
