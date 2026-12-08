from pathlib import Path
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.mm_agent import MMAgent


def test_detour_penalty_is_applied_on_a_b_a():
    agent = MMAgent(0.5, 0.0, 0.01, 0.02, 0.05)
    agent.reset_continuous_successes(1)
    graph = type("Graph", (), {"connectivity_distances": {(9, 0): 0, (0, 1): 0, (1, 0): 0}})()
    candidates = torch.tensor([[[0, 9], [1, 9], [0, 9]]])
    rewards = agent.step(torch.tensor([[9]]), graph, torch.zeros((1, 3), dtype=torch.long),
                         candidates, torch.ones((1, 3), dtype=torch.long), [4], point_idx=2)
    assert rewards[0, 0].item() == -0.5
    assert rewards[0, 1].item() == -0.5
    assert abs(rewards[0, 2].item()+0.55) < 1e-6
