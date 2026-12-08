import torch


def rlomm_scores(action_values, candidates):
    if action_values.shape != candidates.shape:
        raise ValueError("Action values and candidate IDs must have identical shapes")
    if action_values.ndim == 2:
        values, ids = action_values.detach().cpu(), candidates.detach().cpu()
        return [_unique_scores(values[t].tolist(), ids[t].tolist()) for t in range(values.shape[0])]
    if action_values.ndim == 3:
        return [rlomm_scores(action_values[i], candidates[i]) for i in range(action_values.shape[0])]
    raise ValueError("Expected [T,K] or [B,T,K] tensors")


def _unique_scores(values, ids):
    scores = {}
    for road_id, value in zip(ids, values):
        road_id = int(road_id)
        scores[road_id] = max(scores.get(road_id, float("-inf")), float(value))
    return scores
