from __future__ import annotations
from collections import Counter
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from .road_network import DirectedRoadNetwork, Road

EXCLUDED_HIGHWAYS = {"construction", "proposed", "raceway", "steps", "pedestrian", "footway", "cycleway", "path"}


def _speed_kph(value, highway):
    if value:
        match = re.search(r"\d+(?:\.\d+)?", value)
        if match:
            speed = float(match.group())
            return speed * 1.609344 if "mph" in value else speed
    return {"motorway": 100.0, "trunk": 80.0, "residential": 30.0, "service": 20.0}.get(highway, 40.0)


def load_osm_xml(path):
    root = ET.parse(path).getroot()
    coordinates = {n.attrib["id"]: (float(n.attrib["lat"]), float(n.attrib["lon"]))
                   for n in root.findall("node") if "lat" in n.attrib and "lon" in n.attrib}
    ways, usage = [], Counter()
    for way in root.findall("way"):
        tags = {t.attrib["k"]: t.attrib["v"] for t in way.findall("tag")}
        highway = tags.get("highway", "").lower()
        if highway and highway not in EXCLUDED_HIGHWAYS:
            refs = [nd.attrib["ref"] for nd in way.findall("nd") if nd.attrib["ref"] in coordinates]
            if len(refs) >= 2:
                ways.append((refs, tags, highway))
                usage.update(set(refs))
    if not ways:
        raise ValueError(f"No drivable OSM ways found in {path}")
    roads = []
    def add(refs, tags, highway, reverse=False):
        ordered = list(reversed(refs)) if reverse else refs
        roads.append(Road(len(roads), ordered[0], ordered[-1], [coordinates[r] for r in ordered],
                          _speed_kph(tags.get("maxspeed"), highway)))
    for refs, tags, highway in ways:
        split = [0] + [i for i in range(1, len(refs)-1) if usage[refs[i]] > 1] + [len(refs)-1]
        oneway = tags.get("oneway", "").lower()
        for start, end in zip(split, split[1:]):
            segment = refs[start:end+1]
            if oneway == "-1":
                add(segment, tags, highway, True)
            else:
                add(segment, tags, highway)
                if oneway not in {"yes", "true", "1"}:
                    add(segment, tags, highway, True)
    return DirectedRoadNetwork(roads)


def write_release_road_file(network, path):
    lines = []
    for road_id in sorted(network.roads):
        road = network.roads[road_id]
        geometry = ",".join(f"{lng} {lat}" for lat, lng in road.points)
        neighbors = ";".join(f"{n},0,0" for n in sorted(road.outgoing))
        lines.append(f"{road.road_id}\t{road.start_node}\t{road.end_node}\t2\t{road.speed_kph:g}\t"
                     f"{len(road.points)}\t{geometry}|{neighbors}\n")
    Path(path).write_text("".join(lines))
