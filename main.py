import argparse
import json
import os
import time
import math
from datetime import datetime
import torch
import numpy as np
import torch.optim as optim
import torch.nn as nn
import random
import os.path as osp
from copy import deepcopy
from tqdm import tqdm
from torch.utils.data import DataLoader
from model.mm_agent import MMAgent
from data_loader import MyDataset
from road_graph import RoadGraph
from trace_graph import TraceGraph
from environment import Environment

args = None
config = None
device = None


def configure():
    global args, config, device
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpus", default="")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--train-batch-size", type=int)
    parser.add_argument("--test-batch-size", type=int)
    parser.add_argument("--optimize-batch-size", type=int)
    parser.add_argument("--checkpoint-dir", default="checkpoint")
    args = parser.parse_args()
    with open(args.config) as f:
        config = json.loads(f.read())
    for cli_name, config_name in (("episodes", "training_episode"), ("train_batch_size", "train_batch_size"),
                                  ("test_batch_size", "test_batch_size"), ("optimize_batch_size", "optimize_batch_size")):
        value = getattr(args, cli_name)
        if value is not None:
            config[config_name] = value
    print(json.dumps(config, sort_keys=True, indent=4))
    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if config['seed'] is not None:
        seed = config['seed']
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(seed)
        random.seed(seed)


def loadConfig(config):
    return (config['city'], config['training_episode'], config['train_batch_size'], config['test_batch_size'],
            config['learning_rate'], config['gamma'], config['target_update_interval'], config['downsample_rate'],
            config['optimize_batch_size'], config['match_interval'], config['correct_reward'], config['mask_reward'],
            config['continuous_success_reward'], config['connectivity_reward'], config['detour_penalty'])


def contrastive_loss(features, positive_samples, negative_samples, temperature=0.5, eps=1e-8):
    batch_size, match_interval, feature_dim = features.shape
    features = features.view(batch_size * match_interval, 1, feature_dim)
    positive_samples = positive_samples.view(batch_size * match_interval, feature_dim)
    negative_samples = negative_samples.view(batch_size * match_interval, -1, feature_dim)
    positive_similarity = torch.sum(features * positive_samples.unsqueeze(1), dim=-1) / temperature
    negative_similarity = torch.bmm(negative_samples, features.transpose(1, 2)) / temperature
    max_similarity = torch.max(positive_similarity, torch.max(negative_similarity, dim=1).values)
    positive_similarity = positive_similarity - max_similarity
    negative_similarity = negative_similarity - max_similarity.unsqueeze(1)
    positive_exp = torch.exp(positive_similarity)
    negative_exp = torch.exp(negative_similarity).sum(dim=1)
    return (-torch.log((positive_exp + eps) / (positive_exp + negative_exp + eps))).mean()


def train_agent(train_env, valid_env, eval_env, agent, optimizer, road_graph, trace_graph, training_episode, gamma,
                target_update_interval, optimize_batch, match_interval, correct_reward, mask_reward, device):
    steps_done = 0
    best_acc = 0
    best_model = None
    early_stop_counter = 0
    for episode in range(training_episode):
        train_env.reset()
        episode_reward = 0.0
        total_loss = total_rl_loss = total_ctr_loss = 0.0
        update_steps = 0
        for _ in tqdm(range(train_env.num_of_batches)):
            data, done = train_env.step()
            if done:
                break
            agent.reset_continuous_successes(data[0].size(0))
            traces, tgt_roads, candidates_id, trace_lens = data
            traces, tgt_roads, candidates_id = traces.to(device), tgt_roads.to(device), candidates_id.to(device)
            matched_road_segments_id = torch.full((traces.size(0), match_interval, 1), -1).to(device)
            last_traces_encoding = None
            last_matched_road_segments_encoding = None
            for point_idx in range(match_interval - 1, traces.size(1) - match_interval, match_interval):
                sub_traces = traces[:, point_idx + 1 - match_interval:point_idx + 1, :]
                sub_candidates = candidates_id[:, point_idx + 1 - match_interval:point_idx + 1, :]
                traces_encoding, matched_encoding, action = agent.select_action(
                    last_traces_encoding, last_matched_road_segments_encoding, sub_traces,
                    matched_road_segments_id, sub_candidates, road_graph, trace_graph)
                reward = agent.step(matched_road_segments_id[:, -1, :], road_graph, action,
                                    candidates_id[:, point_idx + 1 - match_interval:point_idx + 1, :],
                                    tgt_roads[:, point_idx + 1 - match_interval:point_idx + 1], trace_lens, point_idx)
                episode_reward += reward.sum()
                current = candidates_id[:, point_idx + 1 - match_interval, :].gather(
                    -1, action[:, 0].unsqueeze(1)).unsqueeze(-1)
                for i in range(1, match_interval):
                    current = torch.cat((current, candidates_id[:, point_idx + 1 - match_interval + i, :].gather(
                        -1, action[:, i].unsqueeze(1)).unsqueeze(-1)), dim=1)
                positive, negative = get_positive_negative_samples(
                    tgt_roads[:, point_idx + 1 - match_interval:point_idx + 1],
                    candidates_id[:, point_idx + 1 - match_interval:point_idx + 1, :])
                agent.memory.push(
                    last_traces_encoding, last_matched_road_segments_encoding, sub_traces,
                    matched_road_segments_id, sub_candidates, positive, negative, traces_encoding, matched_encoding,
                    traces[:, point_idx + 1:point_idx + 1 + match_interval, :], current,
                    candidates_id[:, point_idx + 1:point_idx + 1 + match_interval, :], None, None, action, reward)
                matched_road_segments_id = current
                last_traces_encoding = traces_encoding
                last_matched_road_segments_encoding = matched_encoding
            loss, rl_loss, ctr_loss = optimize_model(agent.memory, agent, optimizer, road_graph, trace_graph, gamma,
                                                     optimize_batch, match_interval, mask_reward, 0.1)
            steps_done += 1
            if steps_done % target_update_interval == 0:
                agent.update_target_net()
            if loss is not None:
                total_loss += loss
                total_rl_loss += rl_loss
                total_ctr_loss += ctr_loss
                update_steps += 1
        if update_steps == 0:
            continue
        print(f"Episode {episode}: Total Reward: {episode_reward}, Average Loss: {total_loss/update_steps}, "
              f"Average RL Loss: {total_rl_loss/update_steps}, Average CTR Loss: {total_ctr_loss/update_steps}")
        acc, _ = evaluate_agent(valid_env, agent, road_graph, trace_graph, match_interval, correct_reward,
                                mask_reward, device, False)
        if best_acc < acc:
            best_model = deepcopy(agent.state_dict())
            best_acc = acc
            early_stop_counter = 0
        else:
            early_stop_counter += 1
        if early_stop_counter >= 20:
            break
    if best_model is None:
        raise RuntimeError("Training produced no valid checkpoint")
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    filename = os.path.join(args.checkpoint_dir, f"best_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt")
    torch.save(best_model, filename)
    saved_state = torch.load(filename, map_location=device, weights_only=True)
    test_agent = MMAgent(correct_reward, mask_reward, config['continuous_success_reward'],
                         config['connectivity_reward'], config['detour_penalty'])
    test_agent.load_state_dict(saved_state)
    test_agent = test_agent.to(device)
    acc, rlcs = evaluate_agent(eval_env, test_agent, road_graph, trace_graph, match_interval, correct_reward,
                               mask_reward, device, True)
    print(f"Best Accuracy: {acc} Best R-LCS: {rlcs}")


def optimize_model(memory, dqn_agent, optimizer, road_graph, trace_graph, gamma, optimize_batch, match_interval,
                   mask_reward, lambda_ctr):
    if len(memory) < optimize_batch:
        return None, None, None
    transitions = memory.sample(optimize_batch)
    total_loss = rl_loss_sum = ctr_loss_sum = 0.0
    for transition in transitions:
        state, action, next_state, reward = transition
        reward = reward.to(device)
        mask = (reward != mask_reward).float()
        traces_encoding, matched_encoding, trace, matched_ids, candidate, positive, negative = state
        _, _, q_values, road_emb, full_grid_emb = dqn_agent.main_net(
            traces_encoding, matched_encoding, trace, matched_ids, candidate, road_graph, trace_graph)
        state_action_values = q_values[:, 0, :].gather(-1, action[:, 0].unsqueeze(1))
        for i in range(1, match_interval):
            state_action_values = torch.cat((state_action_values, q_values[:, i, :].gather(
                -1, action[:, i].unsqueeze(1))), dim=1)
        next_te, next_me, next_trace, next_ids, next_candidate, _, _ = next_state
        _, _, q_next_main, _, _ = dqn_agent.main_net(next_te, next_me, next_trace, next_ids,
                                                     next_candidate, road_graph, trace_graph)
        max_next_action = q_next_main.max(-1)[1]
        _, _, q_next_target, _, _ = dqn_agent.target_net(next_te, next_me, next_trace, next_ids,
                                                         next_candidate, road_graph, trace_graph)
        next_values = q_next_target[:, 0, :].gather(-1, max_next_action[:, 0].unsqueeze(1)).detach()
        for i in range(1, match_interval):
            next_values = torch.cat((next_values, q_next_target[:, i, :].gather(
                -1, max_next_action[:, i].unsqueeze(1)).detach()), dim=1)
        expected = next_values * gamma + reward
        rl_loss = nn.SmoothL1Loss()(state_action_values * mask, expected * mask)
        positive, negative = positive.to(device), negative.to(device)
        features = full_grid_emb[trace[:, :, 0].to(torch.long)]
        ctr_loss = contrastive_loss(features * mask.unsqueeze(-1), road_emb[positive] * mask.unsqueeze(-1),
                                    road_emb[negative] * mask.unsqueeze(-1).unsqueeze(-1))
        loss = rl_loss + lambda_ctr * ctr_loss
        total_loss += loss.item()
        rl_loss_sum += rl_loss.item()
        ctr_loss_sum += lambda_ctr * ctr_loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return total_loss/len(transitions), rl_loss_sum/len(transitions), ctr_loss_sum/len(transitions)


def get_positive_negative_samples(roads_slice, candidates_slice):
    batch_size, seq_len, _ = candidates_slice.shape
    positive = torch.gather(candidates_slice, 2, roads_slice.unsqueeze(-1)).squeeze(-1)
    all_indices = torch.arange(candidates_slice.shape[2], device=candidates_slice.device).expand(batch_size, seq_len, -1)
    negative = torch.masked_select(candidates_slice, all_indices != roads_slice.unsqueeze(-1)).view(batch_size, seq_len, -1)
    return positive, negative


def longest_common_subsequence(seq1, seq2):
    matrix = [[0 for _ in range(len(seq2) + 1)] for _ in range(len(seq1) + 1)]
    for i in range(1, len(seq1) + 1):
        for j in range(1, len(seq2) + 1):
            matrix[i][j] = matrix[i-1][j-1] + 1 if seq1[i-1] == seq2[j-1] else max(matrix[i-1][j], matrix[i][j-1])
    return matrix[-1][-1]


def evaluate_agent(env, agent, road_graph, trace_graph, match_interval, correct_reward, mask_reward, device, is_rlcs):
    env.reset()
    eval_acc_sum = eval_rlcs_sum = cnt = 0
    for _ in tqdm(range(env.num_of_batches)):
        data, done = env.step()
        agent.reset_continuous_successes(data[0].size(0))
        traces, roads, candidates_id, trace_lens = data
        traces, roads, candidates_id = traces.to(device), roads.to(device), candidates_id.to(device)
        matched_ids = torch.full((traces.size(0), match_interval, 1), -1).to(device)
        last_te = last_me = None
        trace_matched, trace_truth = [], []
        for point_idx in range(match_interval - 1, traces.size(1) - match_interval, match_interval):
            sub_traces = traces[:, point_idx + 1 - match_interval:point_idx + 1, :]
            sub_candidates = candidates_id[:, point_idx + 1 - match_interval:point_idx + 1, :]
            te, me, action = agent.select_action(last_te, last_me, sub_traces, matched_ids,
                                                  sub_candidates, road_graph, trace_graph)
            current = sub_candidates[:, 0, :].gather(-1, action[:, 0].unsqueeze(1)).unsqueeze(-1)
            truth = sub_candidates[:, 0, :].gather(
                -1, roads[:, point_idx + 1 - match_interval].unsqueeze(1)).unsqueeze(-1)
            for i in range(1, match_interval):
                current = torch.cat((current, sub_candidates[:, i, :].gather(
                    -1, action[:, i].unsqueeze(1)).unsqueeze(-1)), dim=1)
                truth = torch.cat((truth, sub_candidates[:, i, :].gather(
                    -1, roads[:, point_idx + 1 - match_interval + i].unsqueeze(1)).unsqueeze(-1)), dim=1)
            trace_matched.append(current)
            trace_truth.append(truth)
            matched_ids = current
            last_te, last_me = te, me
        trace_matched = torch.cat(trace_matched, dim=1).squeeze(-1)
        trace_truth = torch.cat(trace_truth, dim=1).squeeze(-1)
        masks = torch.zeros_like(trace_matched, dtype=torch.bool)
        for batch_idx, trace_len in enumerate(trace_lens):
            masks[batch_idx, :min(trace_len, masks.size(1))] = True
        r_lcs_values, acc_values = [], []
        for matched, truth, mask in zip(trace_matched, trace_truth, masks):
            matched, truth = matched[mask], truth[mask]
            lcs = longest_common_subsequence(matched, truth) if is_rlcs else 0
            r_lcs_values.append(lcs / len(matched))
            acc_values.append((matched == truth).sum() / len(matched))
        eval_rlcs_sum += sum(r_lcs_values) / len(r_lcs_values)
        eval_acc_sum += sum(acc_values) / len(acc_values)
        cnt += 1
    average_accuracy = eval_acc_sum / cnt
    average_r_lcs = eval_rlcs_sum / cnt
    print(f"Average Accuracy: {average_accuracy} Average R-LCS: {average_r_lcs}")
    return average_accuracy, average_r_lcs


if __name__ == '__main__':
    configure()
    (city, training_episode, train_batch_size, test_batch_size, learning_rate, gamma, target_update_interval,
     downsample_rate, optimize_batch_size, match_interval, correct_reward, mask_reward, continuous_success_reward,
     connectivity_reward, detour_penalty) = loadConfig(config)
    data_path = osp.join('./data/' + city + '/data' + str(downsample_rate) + '_0.1' + '/')
    road_graph = RoadGraph(root_path='./data/' + city, device=device)
    trace_graph = TraceGraph(data_path=data_path, device=device)
    train_set = MyDataset(data_path, "train", city, road_graph.num_roads)
    valid_set = MyDataset(data_path, "val", city, road_graph.num_roads)
    test_set = MyDataset(data_path, "test", city, road_graph.num_roads)
    train_loader = DataLoader(train_set, batch_size=train_batch_size, shuffle=True, collate_fn=train_set.padding)
    valid_loader = DataLoader(valid_set, batch_size=test_batch_size, collate_fn=valid_set.padding)
    test_loader = DataLoader(test_set, batch_size=test_batch_size, collate_fn=test_set.padding)
    train_env = Environment(train_loader, math.ceil(len(train_set) / train_batch_size))
    valid_env = Environment(valid_loader, math.ceil(len(valid_set) / test_batch_size))
    eval_env = Environment(test_loader, math.ceil(len(test_set) / test_batch_size))
    agent = MMAgent(correct_reward, mask_reward, continuous_success_reward, connectivity_reward, detour_penalty).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=learning_rate)
    print("Number of Parameters: {}".format(sum(np.prod(p.shape) for p in agent.parameters())))
    train_agent(train_env, valid_env, eval_env, agent, optimizer, road_graph, trace_graph, training_episode, gamma,
                target_update_interval, optimize_batch_size, match_interval, correct_reward, mask_reward, device)
