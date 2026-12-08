import json
import os.path as osp
import pickle
from torch.utils.data import Dataset
import torch
import data_preprocess.utils as utils
import time
import numpy as np


class MyDataset(Dataset):
    def __init__(self, path, name, city, road_count=None, subset_ratio=1.0):
        if not path.endswith('/'):
            path += '/'
        self.data_path = osp.join(path, f"{name}_data/{name}.json")
        self.MIN_LAT, self.MIN_LNG, self.MAX_LAT, self.MAX_LNG = utils.get_border('data/' + city + '_road.txt')
        self.map_path = osp.join(path, "used_pkl/grid2traceid_dict.pkl")
        self.buildingDataset(self.data_path, subset_ratio=subset_ratio)
        if road_count is None:
            with open(osp.join('data', city, 'road_graph.pkl'), 'rb') as f:
                road_count = pickle.load(f).number_of_nodes()
        self.link_cnt = road_count

    def buildingDataset(self, data_path, subset_ratio=1.0):
        grid2traceid_dict = pickle.load(open(self.map_path, 'rb'))
        self.traces_ls = []
        with open(data_path, "r") as fp:
            data = json.load(fp)
            total_data_points = len(data[0::4])
            subset_size = min(int(total_data_points * subset_ratio), total_data_points)
            if subset_size <= 0:
                raise ValueError("subset_ratio produced an empty dataset")
            subset_step = max(1, total_data_points // subset_size)
            subset_indices = list(range(0, total_data_points, subset_step))[:subset_size]
            for idx in subset_indices:
                traces = []
                for gps in data[0::4][idx]:
                    gridx, gridy = utils.gps2grid(gps[0], gps[1], MIN_LAT=self.MIN_LAT, MIN_LNG=self.MIN_LNG)
                    traces.append(grid2traceid_dict[(gridx, gridy)] + 1)
                self.traces_ls.append(traces)
            self.time_stamps = [data[1::4][idx] for idx in subset_indices]
            self.tgt_roads_ls = [data[2::4][idx] for idx in subset_indices]
            self.candidates_id = [data[3::4][idx] for idx in subset_indices]
        self.length = len(self.traces_ls)
        self.time_stamps = [self.normalize_time_stamps(ts) for ts in self.time_stamps]
        self.cnt = self.count_point()
        assert len(self.traces_ls) == len(self.tgt_roads_ls)
        assert len(self.traces_ls) == len(self.candidates_id)
        assert len(self.traces_ls) == len(self.time_stamps)

    def count_point(self):
        return sum(len(trace) for trace in self.traces_ls)

    def normalize_traces(self, trace):
        return [[(lat - self.MIN_LAT) / (self.MAX_LAT - self.MIN_LAT),
                 (lng - self.MIN_LNG) / (self.MAX_LNG - self.MIN_LNG)] for lat, lng in trace]

    def trace_gps2grid(self, trace):
        return [list(utils.gps2grid(lat, lng, MIN_LAT=self.MIN_LAT, MIN_LNG=self.MIN_LNG)) for lat, lng in trace]

    def normalize_time_stamps(self, time_stamps):
        normalized = [0]
        for i in range(1, len(time_stamps)):
            current = time.mktime(time.strptime(time_stamps[i], '%Y/%m/%d %H:%M:%S'))
            previous = time.mktime(time.strptime(time_stamps[i - 1], '%Y/%m/%d %H:%M:%S'))
            normalized.append(current - previous)
        return normalized

    def __getitem__(self, index):
        return self.traces_ls[index], self.time_stamps[index], self.tgt_roads_ls[index], self.candidates_id[index]

    def __len__(self):
        return self.length

    def padding(self, batch):
        trace_lens = [len(sample[0]) for sample in batch]
        candidates_lens = [len(candidates) for sample in batch for candidates in sample[3]]
        max_tlen, max_clen = max(trace_lens), max(candidates_lens)
        traces, time_stamp, tgt_roads, candidates_id = [], [], [], []
        for sample in batch:
            traces.append(sample[0] + [0] * (max_tlen - len(sample[0])))
            time_stamp.append(sample[1] + [-1] * (max_tlen - len(sample[1])))
            tgt_roads.append(sample[2] + [0] * (max_tlen - len(sample[2])))
            candidates_id.append(
                [candidate + [self.link_cnt] * (max_clen - len(candidate)) for candidate in sample[3]]
                + [[self.link_cnt] * max_clen] * (max_tlen - len(sample[3])))
        traces_tensor = torch.FloatTensor(np.array(traces)).unsqueeze(-1)
        time_stamp_tensor = torch.FloatTensor(np.array(time_stamp)).unsqueeze(-1)
        traces = torch.cat((traces_tensor, time_stamp_tensor), dim=-1)
        return traces, torch.LongTensor(tgt_roads), torch.LongTensor(candidates_id), trace_lens
