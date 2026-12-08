from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from .candidates import Candidate
from .road_network import DirectedRoadNetwork


class NoFeasiblePath(RuntimeError):
    pass


@dataclass
class DecodeResult:
    path: list
    score: float
    max_marginals: list
    kept_candidates: list
    connectivity_violations: int


class ConnectedPathDecoder:
    def __init__(self, network, max_speed_mps=60.0, speed_slack_m=50.0, distance_weight=0.01,
                 rejection_margin=20.0, temperature=1.0):
        self.network = network
        self.max_speed_mps = max_speed_mps
        self.speed_slack_m = speed_slack_m
        self.distance_weight = distance_weight
        self.rejection_margin = rejection_margin
        self.temperature = temperature

    def transition_score(self, previous, current, dt_seconds):
        dt = max(float(dt_seconds), 1e-6)
        distance = self.network.shortest_distance_m(previous, current)
        if not isfinite(distance) or distance > self.max_speed_mps*dt + self.speed_slack_m:
            return float("-inf")
        return -self.distance_weight*distance

    def _forward(self, scores, timestamps, initial_road, initial_time):
        forward, pointers = [], []
        for t, node_scores in enumerate(scores):
            current_f, current_p = {}, {}
            for road_id, raw in node_scores.items():
                node = raw/self.temperature
                if t == 0:
                    if initial_road is None:
                        current_f[road_id], current_p[road_id] = node, None
                    else:
                        trans = self.transition_score(initial_road, road_id, timestamps[0]-initial_time)
                        if isfinite(trans):
                            current_f[road_id], current_p[road_id] = node+trans, initial_road
                    continue
                best, previous_best = float("-inf"), None
                for previous, previous_score in forward[t-1].items():
                    trans = self.transition_score(previous, road_id, timestamps[t]-timestamps[t-1])
                    value = previous_score+trans
                    if value > best:
                        best, previous_best = value, previous
                if previous_best is not None and isfinite(best):
                    current_f[road_id], current_p[road_id] = node+best, previous_best
            if not current_f:
                raise NoFeasiblePath(f"No feasible candidate at index {t}")
            forward.append(current_f)
            pointers.append(current_p)
        return forward, pointers

    def decode(self, scores, timestamps, initial_road=None, initial_time=None):
        if not scores or len(scores) != len(timestamps):
            raise ValueError("Scores and timestamps must be nonempty and equally sized")
        forward, pointers = self._forward(scores, timestamps, initial_road, initial_time)
        best_score = max(forward[-1].values())
        current = max(forward[-1], key=forward[-1].get)
        path = [current]
        for t in range(len(scores)-1, 0, -1):
            current = pointers[t][current]
            path.append(current)
        path.reverse()
        backward = [{} for _ in scores]
        backward[-1] = {r: v/self.temperature for r, v in scores[-1].items()}
        for t in range(len(scores)-2, -1, -1):
            for road_id, raw in scores[t].items():
                values = []
                for nxt in scores[t+1]:
                    if nxt in backward[t+1]:
                        trans = self.transition_score(road_id, nxt, timestamps[t+1]-timestamps[t])
                        if isfinite(trans):
                            values.append(trans+backward[t+1][nxt])
                if values:
                    backward[t][road_id] = raw/self.temperature+max(values)
        marginals, kept = [], []
        for t, nodes in enumerate(scores):
            current = {}
            for road_id, raw in nodes.items():
                if road_id in forward[t] and road_id in backward[t]:
                    current[road_id] = forward[t][road_id]+backward[t][road_id]-raw/self.temperature
            marginals.append(current)
            kept.append({r for r, value in current.items() if best_score-value <= self.rejection_margin})
        violations = sum(not isfinite(self.network.shortest_distance_m(a, b)) for a, b in zip(path, path[1:]))
        return DecodeResult(path, best_score, marginals, kept, violations)


def geometric_scores(candidate_sets):
    return [{c.road_id: -c.distance_m for c in candidates} for candidates in candidate_sets]
