"""
run_meta_validation.py
Benchmark Runner for Contribution 4 (Meta-Controller) alongside all six existing planners:
1. RL-RH-PP (PPO)
2. Hybrid (Deep)
3. Adaptive Hierarchical
4. Learning-Guided Pruning
5. Experience Search Memory
6. Unified Planner
7. Meta-Controller Planner (LinUCB Online Selection)

Evaluated across:
- 5 seeds: [42, 123, 456, 789, 1011]
- 3 agent densities: [5, 10, 20]
- 500 steps per episode
- Preserves all prior results and saves separately in results/meta_controller_validation/
"""

import os
import sys
import copy
import json
import random
import argparse
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "build/python"))

from RL.agent import PPO_Agent
from RL.utils import Config
from comparative_experiment.run_comparison import BASE_CONFIG, find_latest_checkpoint
from comparative_experiment.run_rigorous_validation import set_seed, run_single_rigorous_eval
from comparative_experiment.hierarchical_search import HierarchicalSearchPlanner
from comparative_experiment.hybrid_search import HybridRLHierarchicalPlanner
from comparative_experiment.adaptive_hierarchical_search import AdaptiveHierarchicalSearchPlanner
from comparative_experiment.learning_guided_search_pruning import LearningGuidedPruningPlanner
from comparative_experiment.experience_guided_search_memory import ExperienceGuidedMemoryPlanner
from comparative_experiment.combined_advanced_planner import UnifiedAdvancedPlanner
from comparative_experiment.meta_controller_planner import MetaControllerPlanner


def evaluate_suite_with_meta(agent_num=5, max_steps=500, seed=42):
    ckpt_dir = os.path.join(ROOT_DIR, "checkpoints")
    latest_ckpt = find_latest_checkpoint(ckpt_dir)

    ppo_cfg = copy.deepcopy(BASE_CONFIG)
    ppo_cfg["checkpoint_dir"] = ckpt_dir
    ppo_cfg["agent_num"] = agent_num
    ppo_cfg["seed"] = seed
    ppo_opts = Config(ppo_cfg)
    ppo_opts.device = torch.device("cpu")
    ppo_opts.use_cuda = False

    set_seed(seed)
    ppo_agent = PPO_Agent(ppo_opts)
    checkpoint_data = torch.load(latest_ckpt, map_location=ppo_opts.device, weights_only=False)
    ppo_agent.actor.load_state_dict(checkpoint_data['actor'])
    ppo_agent.actor.eval()

    def ppo_planner_fn(obs, info):
        obs_tensor = torch.tensor(obs).unsqueeze(0).long().to(ppo_opts.device)
        with torch.no_grad():
            action, _ = ppo_agent.actor(obs_tensor, ppo_agent.map_in)
        order = action.squeeze(0).cpu().numpy().tolist()
        return np.array([order], dtype=np.int32)

    baseline_hybrid_deep = HybridRLHierarchicalPlanner(ppo_agent, agent_num=agent_num, search_depth="deep", beam_width=5)
    contrib1_adaptive = AdaptiveHierarchicalSearchPlanner(agent_num=agent_num)
    contrib2_pruning = LearningGuidedPruningPlanner(ppo_agent, agent_num=agent_num, max_candidates=3, beam_width=6)
    contrib3_memory = ExperienceGuidedMemoryPlanner(
        fallback_planner=baseline_hybrid_deep,
        agent_num=agent_num,
        capacity=200,
        similarity_threshold=0.65
    )
    contrib4_unified = UnifiedAdvancedPlanner(ppo_agent, agent_num=agent_num, similarity_threshold=0.65)

    # Dictionary of planners for Meta-Controller
    planners_pool = {
        0: ppo_planner_fn,
        1: baseline_hybrid_deep.plan_priority_order_group,
        2: contrib1_adaptive.plan_priority_order_group,
        3: contrib2_pruning.plan_priority_order_group,
        4: contrib3_memory.plan_priority_order_group,
        5: contrib4_unified.plan_priority_order_group
    }

    meta_controller = MetaControllerPlanner(
        planners_dict=planners_pool,
        agent_num=agent_num,
        alpha=1.0,
        lambda_reg=1.0
    )

    methods = [
        ("RL-RH-PP (PPO)", ppo_planner_fn),
        ("Hybrid (Deep)", baseline_hybrid_deep.plan_priority_order_group),
        ("Adaptive Hierarchical", contrib1_adaptive.plan_priority_order_group),
        ("Learning-Guided Pruning", contrib2_pruning.plan_priority_order_group),
        ("Experience Search Memory", contrib3_memory.plan_priority_order_group),
        ("Unified Planner", contrib4_unified.plan_priority_order_group),
        ("Meta-Controller Planner", meta_controller.plan_priority_order_group),
    ]

    results = []
    for name, planner_fn in methods:
        res = run_single_rigorous_eval(name, planner_fn, agent_num=agent_num, max_steps=max_steps, seed=seed)
        if "Experience" in name:
            res["memory_hits"] = contrib3_memory.hits
            res["memory_hit_rate"] = round(contrib3_memory.hit_rate, 3)
        elif "Unified" in name:
            res["memory_hits"] = contrib4_unified.memory.hits
            res["memory_hit_rate"] = round(contrib4_unified.memory.hit_rate, 3)
        elif "Meta-Controller" in name:
            res["arm_distribution"] = meta_controller.arm_selection_distribution
            res["arm_counts"] = meta_controller.selection_counts
        results.append(res)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 1011])
    parser.add_argument("--agents", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()

    res_dir = os.path.join(SCRIPT_DIR, "results", "meta_controller_validation")
    os.makedirs(res_dir, exist_ok=True)

    all_results = []
    for agent_n in args.agents:
        for seed in args.seeds:
            print(f"\n=======================================================")
            print(f"  RUNNING META EVAL: {agent_n} Agents | Seed {seed} | Steps {args.steps}")
            print(f"=======================================================")
            seed_results = evaluate_suite_with_meta(agent_num=agent_n, max_steps=args.steps, seed=seed)
            out_file = os.path.join(res_dir, f"meta_eval_steps{args.steps}_seed{seed}_{agent_n}agents.json")
            with open(out_file, "w") as f:
                json.dump(seed_results, f, indent=2)
            all_results.extend(seed_results)

    summary_file = os.path.join(res_dir, "meta_validation_500steps_complete_summary.json")
    with open(summary_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nALL META-CONTROLLER EXPERIMENTS COMPLETED! Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()
