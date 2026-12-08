from __future__ import annotations
from dataclasses import dataclass
import torch


@dataclass
class OnlineStep:
    raw_path: list
    corrected_path: list
    committed_path: list
    pending_path: list
    decode: object


class FixedLagOnlineMatcher:
    def __init__(self, decoder, lag=3):
        if lag < 0:
            raise ValueError("lag must be nonnegative")
        self.decoder, self.lag = decoder, lag
        self.pending_scores, self.pending_timestamps = [], []
        self.committed_path, self.committed_timestamps = [], []
        self.raw_path = []

    def push(self, scores, timestamp):
        if not scores:
            raise ValueError("At least one candidate is required")
        self.raw_path.append(max(scores, key=scores.get))
        self.pending_scores.append(dict(scores))
        self.pending_timestamps.append(float(timestamp))
        initial_road = self.committed_path[-1] if self.committed_path else None
        initial_time = self.committed_timestamps[-1] if self.committed_timestamps else None
        result = self.decoder.decode(self.pending_scores, self.pending_timestamps, initial_road, initial_time)
        commit_count = max(0, len(self.pending_scores)-self.lag)
        if commit_count:
            self.committed_path.extend(result.path[:commit_count])
            self.committed_timestamps.extend(self.pending_timestamps[:commit_count])
            self.pending_scores = self.pending_scores[commit_count:]
            self.pending_timestamps = self.pending_timestamps[commit_count:]
        pending_path = result.path[commit_count:]
        return OnlineStep(list(self.raw_path), self.committed_path+pending_path,
                          list(self.committed_path), pending_path, result)


def replay_corrected_road_history(rnn, hidden_state, road_embeddings, corrected_road_ids):
    if not corrected_road_ids:
        return None, hidden_state
    indices = torch.tensor(corrected_road_ids, dtype=torch.long, device=road_embeddings.device)
    return rnn(road_embeddings[indices].unsqueeze(0), hidden_state)
