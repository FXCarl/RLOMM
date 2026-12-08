from __future__ import annotations
from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Iterable


def haversine_m(a, b):
    lat1, lng1, lat2, lng2 = map(radians, (a[0], a[1], b[0], b[1]))
    dlat, dlng = lat2-lat1, lng2-lng1
    h = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlng/2)**2
    return 6371008.7714 * 2 * asin(min(1.0, sqrt(h)))


@dataclass
class Road:
    road_id: int
    start_node: str
    end_node: str
    points: list
    speed_kph: float = 40.0
    outgoing: set = field(default_factory=set)

    @property
    def length_m(self):
        return sum(haversine_m(a, b) for a, b in zip(self.points, self.points[1:]))


class DirectedRoadNetwork:
    def __init__(self, roads: Iterable[Road]):
        self.roads = {road.road_id: road for road in roads}
        if not self.roads:
            raise ValueError("Road network is empty")
        self._from_node = {}
        for road in self.roads.values():
            self._from_node.setdefault(road.start_node, set()).add(road.road_id)
        for road in self.roads.values():
            road.outgoing = set(self._from_node.get(road.end_node, set()))

    @classmethod
    def from_release_file(cls, path):
        roads = []
        for line in Path(path).read_text().splitlines():
            columns = line.split("\t")
            if len(columns) != 7 or "|" not in columns[6]:
                continue
            geometry = columns[6].split("|", 1)[0]
            points = []
            for pair in geometry.split(","):
                lng, lat = map(float, pair.split(" "))
                points.append((lat, lng))
            roads.append(Road(int(columns[0]), columns[1], columns[2], points,
                              float(columns[4]) if columns[4] else 40.0))
        return cls(roads)

    def shortest_distance_m(self, source, target, max_distance_m=None):
        if source == target:
            return 0.0
        if source not in self.roads or target not in self.roads:
            return float("inf")
        queue, best = [(0.0, source)], {source: 0.0}
        while queue:
            distance, road_id = heappop(queue)
            if distance != best.get(road_id):
                continue
            if max_distance_m is not None and distance > max_distance_m:
                break
            for nxt in self.roads[road_id].outgoing:
                candidate = distance + self.roads[road_id].length_m
                if candidate >= best.get(nxt, float("inf")):
                    continue
                best[nxt] = candidate
                if nxt == target:
                    return candidate
                heappush(queue, (candidate, nxt))
        return best.get(target, float("inf"))

    def distances_from(self, source):
        queue, best = [(0.0, source)], {source: 0.0}
        while queue:
            distance, road_id = heappop(queue)
            if distance != best.get(road_id):
                continue
            for nxt in self.roads[road_id].outgoing:
                candidate = distance + self.roads[road_id].length_m
                if candidate < best.get(nxt, float("inf")):
                    best[nxt] = candidate
                    heappush(queue, (candidate, nxt))
        return best
