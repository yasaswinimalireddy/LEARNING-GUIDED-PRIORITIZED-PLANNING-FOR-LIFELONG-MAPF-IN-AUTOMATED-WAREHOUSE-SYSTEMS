"""
comparative_experiment/run_comparison.py
Comprehensive Comparative Experiment Runner for Multi-Agent Path Finding (5, 10, 20 agents):
1. RL-RH-PP (Trained PPO Actor Checkpoint)
2. Standalone Hierarchical Search (Shallow, Medium, Deep)
3. Hybrid RL-RH-PP + Hierarchical Search (Medium, Deep)

Evaluates all approaches under IDENTICAL initial conditions:
- Same scenario: SYMBOTIC (33x39 warehouse map)
- Agent count: Configurable (5, 10, 20)
- Same random seed (42) and initial conditions
- Same simulation step horizon (40 steps)
- Same low-level SIPP collision-avoidance solver (PPBest)
- Measures:
    * Completion Rate / Throughput (finished tasks)
    * Total Simulation Steps / Makespan
    * Total Executed Path Length
    * Planning Time per Step (mean & std ms)
    * Total Planning Time (s)
    * Vertex and Edge Conflicts
"""

import os
import sys
import time
import copy
import json
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Ensure paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "build/python"))

from RL.agent import PPO_Agent
from RL.utils import Config
from RL.gym_env import WarehouseEnv
from comparative_experiment.hierarchical_search import HierarchicalSearchPlanner
from comparative_experiment.hybrid_search import HybridRLHierarchicalPlanner


BASE_CONFIG = {
    "scenario": "SYMBOTIC",
    "map": "maps/symbotic.map",
    "agent_num": 5,
    "kappa": 1000,
    "simulation_time": 800,
    "simulation_window": 5,
    "planning_window": 20,
    "low_level_planning_window": 20,
    "num_epochs": 30,
    "num_cpus": 1,
    "num_traj": 1,
    "lr_model": 0.001,
    "lr_critic": 0.001,
    "batch_size": 32,
    "seed": 42,
    "save_dir": "./exp/eval_comparative",
    "checkpoint_dir": "./checkpoints",
    "use_tb": False,
    "map_rows": 33,
    "map_cols": 39,
    "solver": "PPBest",
    "num_orders": 1,
    "screen": 0,
    "output": "cpp_logs",
    "log": False,
    "cutoff_time": 1,
    "rotation": False,
    "robust": 0,
    "hold_endpoints": False,
    "dummy_paths": False,
    "single_agent_solver": "SIPP",
    "starting_epoch": 0,
    "global_step_start": 0,
    "plot_grad_flow": False,
    "prioritize_start": False,
    "CAT": False,
    "lazyP": False,
    "travel_time_window": 0,
    "observation_window": 40,
    "save": False,
    "save_visialization": False,
    "potential_function": "None",
    "potential_threshold": 0,
    "suboptimal_bound": 1,
    "use_cuda": False,
    "lr_decay": 0.999,
    "constant_lr": True,
    "hidden_dims": [32, 32],
    "n_GNN": 2,
    "gamma": 0.99,
    "lam": 0.95,
    "eps_clip": 0.2,
    "eval_epoch": 20,
    "rollout_freq": 1,
    "saving": False,
    "checkpoint_epochs": 10,
    "num_reuse_rollout": 3,
    "distributed": False,
    "eval_only": False,
    "no_progress_bar": False,
    "resume": None,
    "max_grad_norm": 0.5,
    "rollout_segement_length": 10,
    "num_heads": 4,
    "ff_factor": 2,
    "mask_inner": True,
    "mask_logits": True,
    "tanh_clipping": 10,
}


def find_latest_checkpoint(ckpt_dir):
    ckpts = [os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
    ckpts.sort()
    return ckpts[-1]


def run_single_evaluation(method_name, planner_fn, agent_num=5, max_steps=40, seed=42):
    """
    Runs an evaluation episode for a specific planner function under identical settings.
    planner_fn(obs, info) -> order_group: np.ndarray shape (num_orders, agent_num)
    """
    print(f"\n==================================================")
    print(f"  Starting Evaluation: {method_name} ({agent_num} agents)")
    print(f"==================================================")
    
    cfg = copy.deepcopy(BASE_CONFIG)
    cfg["agent_num"] = agent_num
    cfg["seed"] = seed
    
    env = WarehouseEnv(**cfg)
    obs, info = env.reset(options={"eval": True, "num_orders": 1})
    
    step_planning_times = []
    total_vertex_conflicts = 0
    total_edge_conflicts = 0
    total_path_length = 0
    total_failed_calls = 0
    
    start_sim_time = time.time()
    
    for step in range(max_steps):
        # Time the high-level priority order computation
        t0 = time.perf_counter()
        order_group = planner_fn(obs, info)
        t_plan = (time.perf_counter() - t0) * 1000.0  # ms
        step_planning_times.append(t_plan)
        
        # Step the environment
        obs, reward, done, truncated, info = env.step(order_group)
        
        total_tasks = info.get("num_task_acc", 0)
        total_failed_calls += info.get("num_failed_calls", 0)
        
        # Check conflicts in low-level executed paths
        executed_paths = info.get("executed_paths", [])
        for p in executed_paths:
            total_path_length += len(p)
            
        min_len = min(len(p) for p in executed_paths) if len(executed_paths) > 0 else 0
        valid_len = min(min_len, cfg.get("simulation_window", 5))
        for t in range(valid_len):
            positions = [executed_paths[a][t][0] for a in range(len(executed_paths))]
            if len(positions) != len(set(positions)):
                total_vertex_conflicts += 1
            if t > 0:
                for a1 in range(len(executed_paths)):
                    for a2 in range(a1 + 1, len(executed_paths)):
                        if (executed_paths[a1][t][0] == executed_paths[a2][t - 1][0] and
                            executed_paths[a1][t - 1][0] == executed_paths[a2][t][0]):
                            total_edge_conflicts += 1
                            
        if (step + 1) % 10 == 0 or step == max_steps - 1:
            print(f"  Step {step+1:02d}/{max_steps} | Completed Tasks: {total_tasks} | PathLen: {total_path_length} | PlanTime: {t_plan:.2f} ms")
            
        if done:
            break
            
    total_sim_wall_time = time.time() - start_sim_time
    env.close()
    
    final_throughput = int(total_tasks)
    total_conflicts = total_vertex_conflicts + total_edge_conflicts
    avg_plan_time_ms = float(np.mean(step_planning_times))
    std_plan_time_ms = float(np.std(step_planning_times))
    total_plan_time_s = float(np.sum(step_planning_times) / 1000.0)
    throughput_per_100_steps = float(final_throughput / (step + 1) * 100)
    
    results = {
        "method": method_name,
        "agent_num": agent_num,
        "completed_steps": step + 1,
        "final_throughput": final_throughput,
        "throughput_per_100_steps": round(throughput_per_100_steps, 2),
        "cumulative_path_length": total_path_length,
        "avg_path_length_per_task": round(total_path_length / max(1, final_throughput), 2),
        "mean_planning_time_ms": round(avg_plan_time_ms, 3),
        "std_planning_time_ms": round(std_plan_time_ms, 3),
        "total_planning_time_s": round(total_plan_time_s, 4),
        "total_wall_time_s": round(total_sim_wall_time, 2),
        "vertex_conflicts": total_vertex_conflicts,
        "edge_conflicts": total_edge_conflicts,
        "total_conflicts": total_conflicts,
        "failed_calls": total_failed_calls
    }
    
    print(f"--- Finished {method_name} ({agent_num} agents) ---")
    print(f"  Tasks Finished: {final_throughput}")
    print(f"  Total Path Length: {total_path_length}")
    print(f"  Avg Planning Time: {avg_plan_time_ms:.2f} ± {std_plan_time_ms:.2f} ms/step")
    print(f"  Total Conflicts: {total_conflicts}")
    return results


def run_experiment_for_agents(agent_num=10, eval_steps=40, seed=42):
    print(f"\n################################################################")
    print(f"  RUNNING COMPARATIVE EXPERIMENT FOR {agent_num} AGENTS (SEED={seed})")
    print(f"################################################################")
    
    ckpt_dir = os.path.join(ROOT_DIR, "checkpoints")
    latest_ckpt = find_latest_checkpoint(ckpt_dir)
    
    # Setup PPO agent
    ppo_cfg = copy.deepcopy(BASE_CONFIG)
    ppo_cfg["checkpoint_dir"] = ckpt_dir
    ppo_opts = Config(ppo_cfg)
    ppo_opts.device = torch.device("cpu")
    ppo_opts.use_cuda = False
    
    ppo_agent = PPO_Agent(ppo_opts)
    checkpoint_data = torch.load(latest_ckpt, map_location=ppo_opts.device, weights_only=False)
    ppo_agent.actor.load_state_dict(checkpoint_data['actor'])
    ppo_agent.actor.eval()
    
    # Define Planners for this agent count
    def ppo_planner_fn(obs, info):
        obs_tensor = torch.tensor(obs).unsqueeze(0).long().to(ppo_opts.device)
        with torch.no_grad():
            action, _ = ppo_agent.actor(obs_tensor, ppo_agent.map_in)
        order = action.squeeze(0).cpu().numpy().tolist()
        return np.array([order], dtype=np.int32)
        
    hs_shallow = HierarchicalSearchPlanner(agent_num=agent_num, depth_mode="shallow")
    hs_medium = HierarchicalSearchPlanner(agent_num=agent_num, depth_mode="medium", beam_width=3)
    hs_deep = HierarchicalSearchPlanner(agent_num=agent_num, depth_mode="deep", beam_width=6)
    
    hybrid_medium = HybridRLHierarchicalPlanner(ppo_agent, agent_num=agent_num, search_depth="medium", beam_width=3)
    hybrid_deep = HybridRLHierarchicalPlanner(ppo_agent, agent_num=agent_num, search_depth="deep", beam_width=5)
    
    methods = [
        ("RL-RH-PP (Trained PPO)", ppo_planner_fn),
        ("Hierarchical (Shallow: depth 1, beam 1)", hs_shallow.plan_priority_order_group),
        ("Hierarchical (Medium: depth 2, beam 3)", hs_medium.plan_priority_order_group),
        ("Hierarchical (Deep: depth 3, beam 6)", hs_deep.plan_priority_order_group),
        ("Hybrid RL + Hierarchical (Medium)", hybrid_medium.plan_priority_order_group),
        ("Hybrid RL + Hierarchical (Deep)", hybrid_deep.plan_priority_order_group),
    ]
    
    results = []
    for name, planner_fn in methods:
        res = run_single_evaluation(name, planner_fn, agent_num=agent_num, max_steps=eval_steps, seed=seed)
        results.append(res)
        
    # Save results to agent-specific JSON and CSV
    res_dir = os.path.join(SCRIPT_DIR, "results")
    os.makedirs(res_dir, exist_ok=True)
    
    json_path = os.path.join(res_dir, f"comparison_metrics_{agent_num}_agents.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {agent_num}-agent JSON metrics to: {json_path}")
    
    csv_path = os.path.join(res_dir, f"comparison_metrics_{agent_num}_agents.csv")
    headers = [
        "Method", "Agents", "Completed Steps", "Final Throughput", "Throughput/100 Steps",
        "Path Length", "Avg Path Length/Task", "Mean Plan Time (ms)", "Std Plan Time (ms)",
        "Total Plan Time (s)", "Total Conflicts"
    ]
    with open(csv_path, "w") as f:
        f.write(",".join(headers) + "\n")
        for r in results:
            row = [
                f'"{r["method"]}"',
                str(r["agent_num"]),
                str(r["completed_steps"]),
                str(r["final_throughput"]),
                str(r["throughput_per_100_steps"]),
                str(r["cumulative_path_length"]),
                str(r["avg_path_length_per_task"]),
                str(r["mean_planning_time_ms"]),
                str(r["std_planning_time_ms"]),
                str(r["total_planning_time_s"]),
                str(r["total_conflicts"])
            ]
            f.write(",".join(row) + "\n")
    print(f"Saved {agent_num}-agent CSV metrics to: {csv_path}")
    
    # Generate Agent-Specific Charts
    generate_agent_charts(results, agent_num, res_dir)
    return results


def generate_agent_charts(results, agent_num, output_dir):
    labels = [r["method"].replace("Hierarchical", "Hier.").replace(" (Trained PPO)", "") for r in results]
    throughputs = [r["final_throughput"] for r in results]
    path_lengths = [r["cumulative_path_length"] for r in results]
    plan_times = [r["mean_planning_time_ms"] for r in results]
    plan_errs = [r["std_planning_time_ms"] for r in results]
    
    x = np.arange(len(labels))
    width = 0.55
    
    # 1. Throughput Comparison Plot
    plt.figure(figsize=(10, 5))
    bars = plt.bar(x, throughputs, width, color=['#4285F4', '#EA4335', '#FBBC05', '#34A853', '#9C27B0', '#009688'])
    plt.ylabel('Tasks Completed (Throughput)', fontsize=12)
    plt.title(f'Throughput Comparison ({agent_num} Agents, Identical 40-Step Horizon)', fontsize=13, fontweight='bold')
    plt.xticks(x, labels, rotation=20, ha='right', fontsize=10)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., h + 0.1, f'{int(h)}', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"throughput_comparison_{agent_num}_agents.png"), dpi=300)
    plt.close()
    
    # 2. Planning Time Comparison Plot
    plt.figure(figsize=(10, 5))
    bars = plt.bar(x, plan_times, width, yerr=plan_errs, capsize=4, color='#3F51B5')
    plt.ylabel('Mean Planning Time per Step (ms)', fontsize=12)
    plt.title(f'High-Level Priority Decision Time per Step ({agent_num} Agents)', fontsize=13, fontweight='bold')
    plt.xticks(x, labels, rotation=20, ha='right', fontsize=10)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., h + 0.1, f'{h:.2f}ms', ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"planning_time_comparison_{agent_num}_agents.png"), dpi=300)
    plt.close()
    
    # 3. Path Length / Travel Cost Plot
    plt.figure(figsize=(10, 5))
    bars = plt.bar(x, path_lengths, width, color='#00897B')
    plt.ylabel('Cumulative Executed Path Length (steps)', fontsize=12)
    plt.title(f'Total Executed Path Length ({agent_num} Agents)', fontsize=13, fontweight='bold')
    plt.xticks(x, labels, rotation=20, ha='right', fontsize=10)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., h + 1.0, f'{int(h)}', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"path_length_comparison_{agent_num}_agents.png"), dpi=300)
    plt.close()


def generate_combined_cross_agent_charts(output_dir):
    """
    Generates combined charts comparing 5, 10, and 20 agents across all methods.
    """
    agent_counts = [5, 10, 20]
    all_data = {}
    for ac in agent_counts:
        json_path = os.path.join(output_dir, f"comparison_metrics_{ac}_agents.json")
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                all_data[ac] = json.load(f)
                
    if len(all_data) == 0:
        return
        
    methods = [r["method"] for r in list(all_data.values())[0]]
    short_labels = [m.replace("Hierarchical", "Hier.").replace(" (Trained PPO)", "") for m in methods]
    
    x = np.arange(len(short_labels))
    total_bars = len(all_data)
    width = 0.8 / total_bars
    
    # Combined Throughput
    plt.figure(figsize=(12, 6))
    colors = ['#4285F4', '#EA4335', '#34A853']
    for idx, (ac, results) in enumerate(all_data.items()):
        throughputs = [r["final_throughput"] for r in results]
        offset = (idx - total_bars / 2 + 0.5) * width
        rects = plt.bar(x + offset, throughputs, width, label=f"{ac} Agents", color=colors[idx % len(colors)], alpha=0.85)
        for rect in rects:
            h = rect.get_height()
            plt.text(rect.get_x() + rect.get_width()/2., h + 0.1, f'{int(h)}', ha='center', va='bottom', fontsize=8)
            
    plt.ylabel('Tasks Completed (Throughput)', fontsize=12)
    plt.title('Throughput Across 5, 10, and 20 Agents (40 Steps)', fontsize=14, fontweight='bold')
    plt.xticks(x, short_labels, rotation=20, ha='right', fontsize=10)
    plt.legend(fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "combined_throughput_5_10_20_agents.png"), dpi=300)
    plt.close()
    
    # Combined Planning Time
    plt.figure(figsize=(12, 6))
    for idx, (ac, results) in enumerate(all_data.items()):
        times = [r["mean_planning_time_ms"] for r in results]
        offset = (idx - total_bars / 2 + 0.5) * width
        rects = plt.bar(x + offset, times, width, label=f"{ac} Agents", color=colors[idx % len(colors)], alpha=0.85)
        for rect in rects:
            h = rect.get_height()
            plt.text(rect.get_x() + rect.get_width()/2., h + 0.1, f'{h:.2f}', ha='center', va='bottom', fontsize=8)
            
    plt.ylabel('Mean Planning Time per Step (ms)', fontsize=12)
    plt.title('High-Level Planning Time per Step Across 5, 10, and 20 Agents (ms)', fontsize=14, fontweight='bold')
    plt.xticks(x, short_labels, rotation=20, ha='right', fontsize=10)
    plt.legend(fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "combined_planning_time_5_10_20_agents.png"), dpi=300)
    plt.close()
    
    # Combined Path Length
    plt.figure(figsize=(12, 6))
    for idx, (ac, results) in enumerate(all_data.items()):
        lengths = [r["cumulative_path_length"] for r in results]
        offset = (idx - total_bars / 2 + 0.5) * width
        rects = plt.bar(x + offset, lengths, width, label=f"{ac} Agents", color=colors[idx % len(colors)], alpha=0.85)
        for rect in rects:
            h = rect.get_height()
            plt.text(rect.get_x() + rect.get_width()/2., h + 50, f'{int(h)}', ha='center', va='bottom', fontsize=8)
            
    plt.ylabel('Cumulative Executed Path Length (steps)', fontsize=12)
    plt.title('Total Executed Path Length Across 5, 10, and 20 Agents', fontsize=14, fontweight='bold')
    plt.xticks(x, short_labels, rotation=20, ha='right', fontsize=10)
    plt.legend(fontsize=11)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "combined_path_length_5_10_20_agents.png"), dpi=300)
    plt.close()
    print("Generated combined cross-agent comparison charts in:", output_dir)


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Rolling-Horizon Comparative Experiment")
    parser.add_argument("--agents", type=int, default=10, choices=[5, 10, 20], help="Number of agents to evaluate")
    parser.add_argument("--steps", type=int, default=40, help="Number of simulation steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--combined_plots", action="store_true", help="Generate cross-agent summary plots")
    args = parser.parse_args()
    
    if args.combined_plots:
        res_dir = os.path.join(SCRIPT_DIR, "results")
        generate_combined_cross_agent_charts(res_dir)
        return
        
    results = run_experiment_for_agents(agent_num=args.agents, eval_steps=args.steps, seed=args.seed)
    
    print("\n" + "="*95)
    print(f"               FINAL EVALUATION SUMMARY ({args.agents} AGENTS, 40 STEPS)")
    print("="*95)
    print(f"{'Method':<42} | {'Throughput':<10} | {'Path Len':<10} | {'Plan Time (ms)':<18} | {'Conflicts':<9}")
    print("-" * 95)
    for r in results:
        plan_str = f"{r['mean_planning_time_ms']:.2f} ± {r['std_planning_time_ms']:.1f}"
        print(f"{r['method']:<42} | {r['final_throughput']:<10} | {r['cumulative_path_length']:<10} | {plan_str:<18} | {r['total_conflicts']:<9}")
    print("="*95)


if __name__ == "__main__":
    main()
