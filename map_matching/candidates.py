from __future__ import annotations
from dataclasses import dataclass
from math import cos, radians
from .road_network import haversine_m


@dataclass(frozen=True)
class Candidate:
    road_id: int
    distance_m: float


def _point_segment_distance_m(point, a, b):
    scale_x = 111320.0 * cos(radians(point[0]))
    scale_y = 110540.0
    px, py = point[1]*scale_x, point[0]*scale_y
    ax, ay = a[1]*scale_x, a[0]*scale_y
    bx, by = b[1]*scale_x, b[0]*scale_y
    dx, dy = bx-ax, by-ay
    if dx == 0 and dy == 0:
        return haversine_m(point, a)
    ratio = max(0.0, min(1.0, ((px-ax)*dx+(py-ay)*dy)/(dx*dx+dy*dy)))
    qx, qy = ax+ratio*dx, ay+ratio*dy
    return ((px-qx)**2+(py-qy)**2)**0.5


def point_road_distance_m(point, road):
    return min((_point_segment_distance_m(point, a, b) for a, b in zip(road.points, road.points[1:])),
               default=haversine_m(point, road.points[0]))


class GnssCandidateProvider:
    """GNSS-only candidates; ground-truth road IDs are absent from this interface."""
    def __init__(self, network, k=10, max_distance_m=None):
        if k <= 0:
            raise ValueError("k must be positive")
        self.network, self.k, self.max_distance_m = network, k, max_distance_m

    def candidates(self, lat, lng):
        point = (lat, lng)
        ranked = sorted((Candidate(road_id, point_road_distance_m(point, road))
                         for road_id, road in self.network.roads.items()), key=lambda x: (x.distance_m, x.road_id))
        if self.max_distance_m is not None:
            ranked = [x for x in ranked if x.distance_m <= self.max_distance_m]
        return ranked[:self.k]

    def batch(self, points):
        return [self.candidates(lat, lng) for lat, lng in points]


def candidate_recall_at_k(candidate_sets, ground_truth_road_ids):
    if len(candidate_sets) != len(ground_truth_road_ids) or not candidate_sets:
        raise ValueError("Candidate sets and labels must be nonempty and equally sized")
    hits = 0
    for candidates, target in zip(candidate_sets, ground_truth_road_ids):
        ids = {x if isinstance(x, int) else x.road_id for x in candidates}
        hits += int(target in ids)
    return hits / len(candidate_sets)
