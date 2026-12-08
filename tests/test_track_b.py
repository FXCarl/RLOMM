from pathlib import Path
import sys
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from map_matching.candidates import GnssCandidateProvider, candidate_recall_at_k
from map_matching.decoder import ConnectedPathDecoder
from map_matching.metrics import true_candidate_rejection_rate
from map_matching.online import FixedLagOnlineMatcher, replay_corrected_road_history
from map_matching.osm_adapter import load_osm_xml, write_release_road_file
from map_matching.road_network import DirectedRoadNetwork, Road
from map_matching.scorers import rlomm_scores

OSM = """<?xml version='1.0' encoding='UTF-8'?>
<osm version='0.6'>
 <node id='1' lat='30.0' lon='120.000'/><node id='2' lat='30.0' lon='120.001'/>
 <node id='3' lat='30.0' lon='120.002'/><node id='4' lat='30.001' lon='120.001'/>
 <way id='100'><nd ref='1'/><nd ref='2'/><nd ref='3'/><tag k='highway' v='residential'/></way>
 <way id='101'><nd ref='2'/><nd ref='4'/><tag k='highway' v='residential'/><tag k='oneway' v='yes'/></way>
</osm>"""


def test_osm_round_trip_and_directed_connectivity(tmp_path):
    osm = tmp_path/"fixture.osm"
    output = tmp_path/"fixture_road.txt"
    osm.write_text(OSM)
    network = load_osm_xml(osm)
    assert len(network.roads) == 5
    assert network.roads[0].outgoing == {1, 2, 4}
    write_release_road_file(network, output)
    restored = DirectedRoadNetwork.from_release_file(output)
    assert len(restored.roads) == 5
    assert restored.roads[0].points == network.roads[0].points


def test_gnss_candidates_have_recall_without_target_input(tmp_path):
    osm = tmp_path/"fixture.osm"
    osm.write_text(OSM)
    candidates = GnssCandidateProvider(load_osm_xml(osm), k=2).candidates(30.0, 120.0015)
    assert candidates and candidate_recall_at_k([candidates], [2]) in {0.0, 1.0}


def parallel_network():
    return DirectedRoadNetwork([
        Road(0, "A", "B", [(30, 120), (30, 120.001)]),
        Road(1, "B", "D", [(30, 120.001), (30, 120.002)]),
        Road(2, "A", "C", [(30.001, 120), (30.001, 120.001)]),
        Road(3, "C", "D", [(30.001, 120.001), (30, 120.002)]),
        Road(4, "D", "E", [(30, 120.002), (30, 120.003)]),
        Road(5, "X", "Y", [(31, 121), (31, 121.001)])])


def test_viterbi_and_max_marginal_fpr():
    scores = [{0: 10.0, 2: 9.0}, {1: 10.0, 3: 9.0}, {4: 10.0}]
    result = ConnectedPathDecoder(parallel_network(), rejection_margin=5.0).decode(scores, [0.0, 10.0, 20.0])
    assert result.path == [0, 1, 4] and result.connectivity_violations == 0
    assert true_candidate_rejection_rate(result.kept_candidates, [2, 3, 4]) == 0.0
    strict = ConnectedPathDecoder(parallel_network(), rejection_margin=0.5).decode(scores, [0.0, 10.0, 20.0])
    assert 2 not in strict.kept_candidates[0] and 3 not in strict.kept_candidates[1]


def test_unreachable_candidate_is_rejected():
    result = ConnectedPathDecoder(parallel_network(), rejection_margin=100.0).decode(
        [{0: 10.0, 5: 20.0}, {1: 10.0}], [0.0, 10.0])
    assert result.path == [0, 1] and 5 not in result.kept_candidates[0]


def test_fixed_lag_commits_corrected_history_and_replays_rnn():
    online = FixedLagOnlineMatcher(ConnectedPathDecoder(parallel_network(), rejection_margin=5.0), lag=1)
    online.push({5: 20.0, 0: 10.0}, 0.0)
    step = online.push({1: 10.0}, 10.0)
    assert step.raw_path == [5, 1] and step.committed_path == [0] and step.corrected_path == [0, 1]
    output, hidden = replay_corrected_road_history(torch.nn.RNN(4, 4, batch_first=True), None,
                                                   torch.randn(6, 4), step.corrected_path)
    assert output.shape == (1, 2, 4) and hidden.shape == (1, 1, 4)


def test_rlomm_tensor_adapter_matches_decoder_input():
    scores = rlomm_scores(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[0, 2], [1, 3]]))
    assert ConnectedPathDecoder(parallel_network()).decode(scores, [0.0, 10.0]).path == [2, 3]
