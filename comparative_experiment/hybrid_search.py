"""
hybrid_search.py
Hybrid RL-RH-PP + Hierarchical Search for Multi-Agent Rolling-Horizon Planning (5 agents).

This module implements a two-tier hybrid architecture:
1. Primary RL Layer (PPO):
   - Generates the base global priority permutation π_rl using the trained Encoder-Decoder
     Transformer Actor network from the verified checkpoint.
2. Hierarchical Search Layer:
   - Takes π_rl as the guided root/anchor.
   - Searches local priority permutations (e.g. adjacent transpositions, priority inversion
     resolution for bottleneck/conflicting agent pairs) to generate an optimized group of candidate orders.
3. Low-Level Planning Layer (SIPP / PPBest):
   - Multi-agent simulator evaluates the candidate group concurrently via SIPP and executes the
     lowest-cost collision-free path.
"""

import os
import sys
import time
import copy
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "build/python"))

from RL.agent import PPO_Agent
from RL.utils import Config
from RL.gym_env import WarehouseEnv


class HybridRLHierarchicalPlanner:
    def __init__(self, agent_model, agent_num=5, search_depth="medium", beam_width=3):
        """
        agent_model: Trained PPO_Agent instance
        search_depth: 'shallow', 'medium', 'deep'
        beam_width: number of candidate orders to submit to PPBest
        """
        self.agent = agent_model
        self.agent_num = agent_num
        self.search_depth = search_depth.lower()
        if self.search_depth == "shallow":
            self.beam_width = 1
        elif self.search_depth == "medium":
            self.beam_width = beam_width or 3
        elif self.search_depth == "deep":
            self.beam_width = max(beam_width or 5, 5)
        else:
            self.beam_width = beam_width

    def plan_priority_order_group(self, obs, info=None):
        """
        1. Query PPO Actor for base priority order
        2. Expand hierarchical neighborhood around PPO order
        """
        # Step 1: PPO inference
        obs_tensor = torch.tensor(obs).unsqueeze(0).long().to(self.agent.opts.device)
        with torch.no_grad():
            action_tensor, _ = self.agent.actor(obs_tensor, self.agent.map_in)

        ppo_order = action_tensor.squeeze(0).cpu().numpy().tolist()

        if self.search_depth == "shallow" or self.beam_width <= 1:
            return np.array([ppo_order], dtype=np.int32)

        candidates = [ppo_order]

        # Step 2: Hierarchical search around PPO order
        # Medium: Explore adjacent agent swaps on highest-congestion agents
        # Identify bottleneck agents by observation length (distance to goal)
        pad_val = 1287
        path_lens = [np.sum(obs[a] != pad_val) for a in range(self.agent_num)]

        # Swaps involving the agent with greatest remaining distance (most vulnerable to blockage)
        longest_agent = int(np.argmax(path_lens))
        pos_longest = ppo_order.index(longest_agent)

        # Candidate 1: Promote longest agent by 1 rank
        if pos_longest > 0:
            swapped1 = list(ppo_order)
            swapped1[pos_longest], swapped1[pos_longest - 1] = swapped1[pos_longest - 1], swapped1[pos_longest]
            if swapped1 not in candidates:
                candidates.append(swapped1)

        # Candidate 2: Promote shortest distance agent (quick task completion / throughput boost)
        shortest_agent = int(np.argmin(path_lens))
        pos_shortest = ppo_order.index(shortest_agent)
        if pos_shortest > 0:
            swapped2 = list(ppo_order)
            swapped2[pos_shortest], swapped2[pos_shortest - 1] = swapped2[pos_shortest - 1], swapped2[pos_shortest]
            if swapped2 not in candidates:
                candidates.append(swapped2)

        # Step 3: Deep search additions (if depth == 'deep')
        if self.search_depth == "deep":
            # Add pairwise inversion on front-two agents
            inv_front = list(ppo_order)
            inv_front[0], inv_front[1] = inv_front[1], inv_front[0]
            if inv_front not in candidates:
                candidates.append(inv_front)

            # Move longest agent to top priority
            if pos_longest != 0:
                top_promoted = [longest_agent] + [a for a in ppo_order if a != longest_agent]
                if top_promoted not in candidates:
                    candidates.append(top_promoted)

        # Ensure return matches beam_width
        candidates = candidates[: self.beam_width]
        return np.array(candidates, dtype=np.int32)


def run_hybrid_evaluation(env_config, checkpoint_dir="./checkpoints", search_depth="medium", num_steps=160, seed=42):
    print(f"\n--- Running Hybrid RL-RH-PP + Hierarchical Search [{search_depth.upper()}] ---")
    cfg = copy.deepcopy(env_config)
    cfg["seed"] = seed
    cfg["checkpoint_dir"] = checkpoint_dir
    cfg["eval_only"] = False # Keep full architecture intact for checkpoint loader

    opts = Config(cfg)
    opts.device = torch.device("cpu")
    opts.use_cuda = False
    agent = PPO_Agent(opts)
    latest_ckpt = agent.load_latest_checkpoint(checkpoint_dir)
    print("Loaded trained PPO checkpoint:", latest_ckpt)

    env = WarehouseEnv(**cfg)
    obs, info = env.reset(options={"eval": True, "num_orders": 1})

    planner = HybridRLHierarchicalPlanner(agent, agent_num=cfg["agent_num"], search_depth=search_depth)

    total_reward = 0.0
    total_tasks = 0
    total_failed_calls = 0
    total_planning_time = 0.0
    total_path_length = 0
    total_conflicts = 0
    step_count = 0

    start_wall_time = time.time()
    for step_idx in range(num_steps):
        t0 = time.time()
        order_group = planner.plan_priority_order_group(obs, info)
        plan_time = time.time() - t0
        total_planning_time += plan_time

        obs, reward, done, truncated, info = env.step(order_group)
        total_reward += reward
        total_tasks = info.get("num_task_acc", 0)
        total_failed_calls += info.get("num_failed_calls", 0)

        executed_paths = info.get("executed_paths", [])
        for p in executed_paths:
            total_path_length += len(p)

        min_len = min(len(p) for p in executed_paths) if len(executed_paths) > 0 else 0
        check_len = min(min_len, cfg.get("simulation_window", 5))
        for t in range(check_len):
            locs_at_t = [executed_paths[a][t][0] for a in range(len(executed_paths))]
            if len(locs_at_t) != len(set(locs_at_t)):
                total_conflicts += 1

        step_count += 1
        if done:
            break

    elapsed_wall = time.time() - start_wall_time
    env.close()

    result = {
        "mode": f"hybrid_{search_depth}",
        "steps": step_count,
        "tasks_completed": int(total_tasks),
        "total_reward": float(total_reward),
        "total_failed_calls": int(total_failed_calls),
        "avg_planning_time_ms": float((total_planning_time / step_count) * 1000.0),
        "total_wall_time_s": float(elapsed_wall),
        "total_path_length": int(total_path_length),
        "total_conflicts": int(total_conflicts),
        "throughput_per_step": float(total_tasks / max(1, step_count)),
    }
    print(f"Results for Hybrid [{search_depth}]: Tasks={total_tasks}, Failures={total_failed_calls}, "
          f"PlanningTime={result['avg_planning_time_ms']:.2f}ms/step, Conflicts={total_conflicts}")
    return result


if __name__ == "__main__":
    defaults = {
        "solver": "PPBest", "num_orders": 1, "screen": 0, "output": "cpp_logs", "log": False,
        "cutoff_time": 1, "rotation": False, "robust": 0, "hold_endpoints": False,
        "dummy_paths": False, "single_agent_solver": "SIPP", "starting_epoch": 0,
        "global_step_start": 0, "plot_grad_flow": False, "prioritize_start": False,
        "CAT": False, "lazyP": False, "travel_time_window": 0, "observation_window": 40,
        "save": False, "save_visialization": False, "potential_function": "None",
        "potential_threshold": 0, "suboptimal_bound": 1, "use_cuda": False,
        "lr_decay": 0.999, "constant_lr": True, "hidden_dims": [32, 32],
        "n_GNN": 2, "gamma": 0.99, "lam": 0.95, "eps_clip": 0.2, "eval_epoch": 20,
        "rollout_freq": 1, "saving": False, "checkpoint_epochs": 10, "num_reuse_rollout": 3,
        "distributed": False, "eval_only": False, "no_progress_bar": True, "resume": None,
        "max_grad_norm": 0.5, "rollout_segement_length": 10, "num_heads": 4, "ff_factor": 2,
        "mask_inner": True, "mask_logits": True, "tanh_clipping": 10,
        "lr_model": 0.001, "lr_critic": 0.001, "batch_size": 32, "seed": 0, "save_dir": "./exp/test",
        "scenario": "SYMBOTIC", "map": "maps/symbotic.map", "agent_num": 5, "kappa": 1000,
        "simulation_time": 800, "simulation_window": 5, "planning_window": 20,
        "low_level_planning_window": 20, "num_cpus": 1, "map_rows": 33, "map_cols": 39
    }
    res = run_hybrid_evaluation(defaults, search_depth="medium", num_steps=30)
    print("\nHybrid Summary:", res)
