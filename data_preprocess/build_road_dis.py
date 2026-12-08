import re
from typing import Dict, Tuple
from math import radians, cos, sin, sqrt, atan2
import pickle
import sys
from tqdm import tqdm


def haversine(coord1: Tuple[float, float], coord2: Tuple[float, float]) -> float:
    lat1, lon1 = coord1
    lat2, lon2 = coord2
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 6371 * 2 * atan2(sqrt(a), sqrt(1 - a))


def get_road_mid(path: str) -> Dict[int, Tuple[float, float]]:
    cr = re.compile(r"(\d*)\t(.*?)\t(.*?)\t(.*?)\t(.*?)\t(.*?)\t(.*?)\|(.*)")
    road_dict = {}
    with open(path, 'r') as f:
        for line in f.readlines():
            data = cr.findall(line)
            if data:
                link_id, _, _, _, _, _, points, _ = data[0]
                points = [list(map(float, point.split(' '))) for point in points.split(',')]
                if len(points) > 1:
                    mid_lat = (points[0][0] + points[-1][0]) / 2
                    mid_lon = (points[0][1] + points[-1][1]) / 2
                    road_dict[int(link_id)] = (mid_lat, mid_lon)
    return road_dict


def calculate_distances(road_dict: Dict[int, Tuple[float, float]], city: str) -> Dict[Tuple[int, int], float]:
    distance_dict = {}
    link_ids = list(road_dict.keys())
    link_cnt = max(link_ids) + 1 if link_ids else 0
    for i in tqdm(range(len(link_ids))):
        for j in range(len(link_ids)):
            link_id1, link_id2 = link_ids[i], link_ids[j]
            distance_dict[(link_id1, link_id2)] = haversine(road_dict[link_id1], road_dict[link_id2])
    for link_id2 in link_ids:
        distance_dict[(link_cnt, link_id2)] = 100
    return distance_dict


if __name__ == '__main__':
    city = sys.argv[1]
    data_path = '../data/' + city + '/'
    road_dict = get_road_mid('../data/' + city + "_road.txt")
    pickle.dump(calculate_distances(road_dict, city), open(data_path + 'real_distances.pkl', 'wb'))
