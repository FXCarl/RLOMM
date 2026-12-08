from collections import deque
import argparse
import pickle
from pathlib import Path

import torch
from tqdm import tqdm


class RoadGraph:
    """Road features plus the original undirected connectivity reward table."""

    def __init__(self, root_path, layer=4, gamma=10000, device="cpu", precompute=True):
        self.device = device
        self.root_path = str(Path(root_path))
        root = Path(root_path)
        with (root / "road_graph.pkl").open("rb") as f:
            road_graph = pickle.load(f)
        self.num_roads = road_graph.number_of_nodes()
        road_pt = root / "road_graph_pt"
        self.road_edge_index = torch.load(
            road_pt / "edge_index.pt", map_location="cpu", weights_only=True
        ).long()
        self.road_x = torch.load(
            road_pt / "x.pt", map_location="cpu", weights_only=True
        ).float().to(device)
        self.connectivity_path = root / "connectivity_distances.pkl"
        if self.connectivity_path.exists():
            with self.connectivity_path.open("rb") as f:
                self.connectivity_distances = pickle.load(f)
        elif precompute:
            self.connectivity_distances = self.precompute_distances()
        else:
            self.connectivity_distances = {}
        self.real_distances = None

    def _neighbors(self):
        neighbors = {i: set() for i in range(self.num_roads)}
        rows, cols = self.road_edge_index.cpu()
        for src, dst in zip(rows.tolist(), cols.tolist()):
            neighbors[src].add(dst)
        return {key: sorted(value) for key, value in neighbors.items()}

    def precompute_distances(self):
        neighbors = self._neighbors()
        distances = {}
        for road_id1 in tqdm(range(self.num_roads), desc="connectivity"):
            queue = deque([road_id1])
            distance = {road_id1: 0}
            while queue:
                current_id = queue.popleft()
                for neighbor_id in neighbors[current_id]:
                    if neighbor_id not in distance:
                        queue.append(neighbor_id)
                        distance[neighbor_id] = distance[current_id] + 1
            for road_id2 in range(self.num_roads):
                if road_id1 != road_id2:
                    distances[(road_id1, road_id2)] = distance.get(road_id2, -1)
        self.connectivity_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connectivity_path.open("wb") as f:
            pickle.dump(distances, f)
        return distances


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    RoadGraph(args.root, device=args.device, precompute=True)
