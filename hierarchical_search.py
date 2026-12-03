"""
hierarchical_search.py
Standalone Hierarchical Search for Multi-Agent Rolling-Horizon Planning (5 agents).

This module implements:
1. High-Level Search:
   - Evaluates priority permutations over agents via SIPP coordination in the warehouse simulation.
   - Evaluates Shallow, Medium, and Deep search depths using beam/heuristic search over priority orders.
     * Shallow (depth=1, beam=1): Greedy heuristic (e.g. earliest-deadline / shortest-distance first).
     * Medium (depth=2, beam=3): 2-step priority permutation neighborhood search with local reordering.
     * Deep (depth=3, beam=6): Multi-step beam search evaluating candidate priority permutations.
2. Low-Level Planning:
   - SIPP (Safe Interval Path Planning) executed inside the existing warehouse simulator C++ environment.
"""

import os
import sys
import time
import copy
import itertools
import numpy as np

# Add repository root to path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "build/python"))

from RL.gym_env import WarehouseEnv


class HierarchicalSearchPlanner:
    def __init__(self, agent_num=5, depth_mode="medium", beam_width=None):
        """
        depth_mode:
          - 'shallow': depth 1, single greedy heuristic permutation (fastest)
          - 'medium': depth 2, beam search over candidate neighborhood swaps
          - 'deep': depth 3, extensive candidate priority tree search
        """
        self.agent_num = agent_num
        self.depth_mode = depth_mode.lower()
        if self.depth_mode == "shallow":
            self.depth = 1
            self.beam_width = beam_width or 1
        elif self.depth_mode == "medium":
            self.depth = 2
            self.beam_width = beam_width or 3
        elif self.depth_mode == "deep":
            self.depth = 3
            self.beam_width = beam_width or 6
        else:
            raise ValueError(f"Unknown depth_mode: {depth_mode}")

    def plan_priority_order_group(self, obs, info=None):
        """
        Computes a set of candidate priority orders for PPBest.
        obs shape: (num_agents, observation_window)
        Returns:
            np.ndarray of shape (num_orders, num_agents)
        """
        # 1. Base heuristic order: sort agents by remaining distance (unpadded observation length)
        # In gym_env, padding value is 1287 (G_size)
        pad_val = 1287
        path_lengths = []
        for a in range(self.agent_num):
            row = obs[a]
            valid_len = np.sum(row != pad_val)
            path_lengths.append((valid_len, a))

        # Sort agents by shortest remaining distance first (heuristic greedy baseline)
        path_lengths.sort(key=lambda x: x[0])
        greedy_order = [a for _, a in path_lengths]

        if self.depth == 1:
            # Shallow: Just greedy order
            return np.array([greedy_order], dtype=np.int32)

        candidates = [greedy_order]

        if self.depth >= 2:
            # Medium: Generate adjacent pairwise swap candidates around bottleneck agents
            for i in range(self.agent_num - 1):
                swapped = list(greedy_order)
                swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
                if swapped not in candidates:
                    candidates.append(swapped)
                if len(candidates) >= self.beam_width:
                    break

        if self.depth >= 3:
            # Deep: Add reverse priority order, critical-first, and 2-step permutations
            reverse_order = list(reversed(greedy_order))
            if reverse_order not in candidates:
                candidates.append(reverse_order)

            for i in range(self.agent_num - 2):
                order_variant = list(greedy_order)
                # Rotate a triplet
                order_variant[i], order_variant[i + 1], order_variant[i + 2] = (
                    order_variant[i + 1],
                    order_variant[i + 2],
                    order_variant[i],
                )
                if order_variant not in candidates:
                    candidates.append(order_variant)
                if len(candidates) >= self.beam_width:
                    break

        # Trim or pad to beam_width
        candidates = candidates[: self.beam_width]
        return np.array(candidates, dtype=np.int32)


def run_hierarchical_evaluation(
    env_config,
    depth_modes=["shallow", "medium", "deep"],
    num_steps=160,
    seed=42,
):
    results = {}
    for mode in depth_modes:
        print(f"\n--- Running Hierarchical Search [{mode.upper()} depth] ---")
        cfg = copy.deepcopy(env_config)
        cfg["seed"] = seed
        env = WarehouseEnv(**cfg)
        obs, info = env.reset(options={"eval": True, "num_orders": 1})

        planner = HierarchicalSearchPlanner(agent_num=cfg["agent_num"], depth_mode=mode)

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

            # Accumulate executed path lengths and check conflicts in executed paths
            executed_paths = info.get("executed_paths", [])
            for p in executed_paths:
                total_path_length += len(p)

            # Check vertex and edge conflicts across the 5 agents in this simulation window
            # Each agent's executed path has its own length; check up to the minimum length or simulation_window (5)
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
        results[mode] = {
            "mode": mode,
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
        print(f"Results for [{mode}]: Tasks={total_tasks}, Failures={total_failed_calls}, "
              f"PlanningTime={results[mode]['avg_planning_time_ms']:.2f}ms/step, Conflicts={total_conflicts}")
        env.close()

    return results


if __name__ == "__main__":
    defaults = {
        "solver": "PPBest", "num_orders": 1, "screen": 0, "output": "cpp_logs", "log": False,
        "cutoff_time": 1, "rotation": False, "robust": 0, "hold_endpoints": False,
        "dummy_paths": False, "single_agent_solver": "SIPP", "starting_epoch": 0,
        "global_step_start": 0, "plot_grad_flow": False, "prioritize_start": False,
        "CAT": False, "lazyP": False, "travel_time_window": 0, "observation_window": 40,
        "save": False, "save_visialization": False, "potential_function": "None",
        "potential_threshold": 0, "suboptimal_bound": 1, "use_cuda": False,
        "scenario": "SYMBOTIC", "map": "maps/symbotic.map", "agent_num": 5, "kappa": 1000,
        "simulation_time": 800, "simulation_window": 5, "planning_window": 20,
        "low_level_planning_window": 20, "num_cpus": 1, "map_rows": 33, "map_cols": 39
    }
    res = run_hierarchical_evaluation(defaults, depth_modes=["shallow", "medium", "deep"], num_steps=30)
    print("\nSummary:", res)
