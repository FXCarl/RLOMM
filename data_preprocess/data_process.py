"""Legacy-format trajectory preprocessing with deterministic oracle candidates."""
import heapq
import json
import os
from pathlib import Path
import pickle
import random
import sys
from tqdm import tqdm
from utils import create_dir, get_border


def random_down_sample(sample_data, sample_rate):
    sampled, pure, indices = [], [], []
    for trajectory in sample_data:
        current = [trajectory[0], trajectory[1]]
        current_indices = [0]
        for index in range(2, len(trajectory) - 1):
            if random.random() <= sample_rate:
                current.append(trajectory[index])
                current_indices.append(index - 1)
        current.append(trajectory[-1])
        current_indices.append(len(trajectory) - 2)
        sampled.append(current)
        pure.append(trajectory)
        indices.append(current_indices)
    return sampled, pure, indices


class DataProcess:
    def __init__(self, traj_input_path, output_dir, sample_rate, max_road_len=25, min_road_len=15):
        self.output_dir = output_dir
        self.sample_rate = sample_rate
        self.max_road_len = max_road_len
        self.min_road_len = min_road_len
        self.full_trajectories = self._cut(self._read(traj_input_path))
        self.traces, self.targets, self.candidates, self.timestamps, _, sampled = self._sampling()
        self._split()
        with open(self.output_dir + "data_split/downsample_trace.txt", "w") as f:
            for trajectory in sampled:
                f.writelines(trajectory)

    @staticmethod
    def _read(path):
        trajectories, current = [], []
        for line in Path(path).read_text().splitlines(keepends=True):
            if line.startswith("#"):
                if current:
                    trajectories.append(current)
                current = [line]
            else:
                current.append(line)
        if current:
            trajectories.append(current)
        return trajectories

    def _cut(self, trajectories):
        result = []
        for trajectory in trajectories:
            title, points = trajectory[0], trajectory[1:]
            for start in range(0, len(points), self.max_road_len):
                chunk = points[start:start + self.max_road_len]
                if len(chunk) >= self.min_road_len:
                    result.append([title] + chunk)
        return result

    @staticmethod
    def _oracle_candidates(target, distances):
        candidates = []
        link_ids = sorted({road_id for pair in distances for road_id in pair})
        for candidate in link_ids:
            distance = distances.get((target, candidate))
            if distance is None:
                continue
            if len(candidates) < 10:
                heapq.heappush(candidates, (-distance, candidate))
            elif distance < -candidates[0][0]:
                heapq.heapreplace(candidates, (-distance, candidate))
        return [item[1] for item in candidates]

    def _sampling(self):
        sampled, _, downsample_indices = random_down_sample(self.full_trajectories, self.sample_rate)
        traces, targets, candidates, timestamps = [], [], [], []
        with open(Path(self.output_dir).parent / "real_distances.pkl", "rb") as f:
            distances = pickle.load(f)
        for trajectory in tqdm(sampled, desc="oracle candidates"):
            trace_rows, target_rows, candidate_rows, time_rows = [], [], [], []
            for row in trajectory:
                if row.startswith("#"):
                    continue
                columns = row.split(",")
                target = int(columns[3])
                candidate = self._oracle_candidates(target, distances)
                trace_rows.append((float(columns[1]), float(columns[2])))
                time_rows.append(columns[0])
                candidate_rows.append(candidate)
                target_rows.append(candidate.index(target))
            traces.append(trace_rows)
            targets.append(target_rows)
            candidates.append(candidate_rows)
            timestamps.append(time_rows)
        return traces, targets, candidates, timestamps, downsample_indices, sampled

    def _split(self, train_rate=0.7, val_rate=0.2):
        for directory in ("", "data_split/", "train_data/", "val_data/", "test_data/"):
            create_dir(self.output_dir + directory)
        indices = list(range(len(self.traces)))
        random.shuffle(indices)
        train_end = int(len(indices) * train_rate)
        val_end = train_end + int(len(indices) * val_rate)
        groups = [indices[:train_end], indices[train_end:val_end], indices[val_end:]]
        for name, group in zip(("train", "val", "test"), groups):
            payload, full_trace = [], []
            for index in group:
                payload.extend([self.traces[index], self.timestamps[index], self.targets[index], self.candidates[index]])
                full_trace.append(self.full_trajectories[index])
            with open(self.output_dir + f"{name}_data/{name}.json", "w") as f:
                json.dump(payload, f)
            with open(self.output_dir + f"data_split/{name}_trace.txt", "w") as f:
                for trajectory in full_trace:
                    f.writelines(trajectory)


if __name__ == "__main__":
    rate, city = sys.argv[1], sys.argv[2]
    random.seed(int(os.environ.get("RLOMM_SEED", "12418")))
    get_border("../data/" + city + "_road.txt")
    root = "../data/" + city + "/"
    DataProcess(root + city + "_trace.txt", root + "data" + rate + "_0.1/", float(rate))
