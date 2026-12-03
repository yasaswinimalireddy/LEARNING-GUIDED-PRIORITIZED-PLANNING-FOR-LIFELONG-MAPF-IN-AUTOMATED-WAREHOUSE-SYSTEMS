"""
run_contributions_eval_v2.py
Verified Evaluation Runner for Contributions 1, 2, 3 and Unified Architecture.
Ensures:
1. Deterministic seeding (torch.manual_seed, np.random.seed)
2. Correct ppo_cfg["agent_num"] = agent_num propagation
3. Genuine PPO decoder sequence log-likelihood pruning
4. Coarse region-density similarity with validated safe caching
5. Preserves all earlier result files by writing to contributions_v2_metrics_<n>_agents.json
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
from comparative_experiment.run_comparison import BASE_CONFIG, find_latest_checkpoint, run_single_evaluation
from comparative_experiment.hierarchical_search import HierarchicalSearchPlanner
from comparative_experiment.hybrid_search import HybridRLHierarchicalPlanner

from comparative_experiment.adaptive_hierarchical_search import AdaptiveHierarchicalSearchPlanner
from comparative_experiment.learning_guided_search_pruning import LearningGuidedPruningPlanner
from comparative_experiment.experience_guided_search_memory import ExperienceGuidedMemoryPlanner
from comparative_experiment.combined_advanced_planner import UnifiedAdvancedPlanner


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_contributions_for_agents(agent_num=10, eval_steps=40, seed=42):
    print(f"\n================================================================================")
    print(f"  RUNNING VERIFIED RESEARCH CONTRIBUTIONS EVALUATION FOR {agent_num} AGENTS (SEED={seed})")
    print(f"================================================================================")
    set_seed(seed)

    ckpt_dir = os.path.join(ROOT_DIR, "checkpoints")
    latest_ckpt = find_latest_checkpoint(ckpt_dir)

    # Initialize PPO Agent with explicit agent_num
    ppo_cfg = copy.deepcopy(BASE_CONFIG)
    ppo_cfg["checkpoint_dir"] = ckpt_dir
    ppo_cfg["agent_num"] = agent_num
    ppo_cfg["seed"] = seed
    ppo_opts = Config(ppo_cfg)
    ppo_opts.device = torch.device("cpu")
    ppo_opts.use_cuda = False

    ppo_agent = PPO_Agent(ppo_opts)
    checkpoint_data = torch.load(latest_ckpt, map_location=ppo_opts.device, weights_only=False)
    ppo_agent.actor.load_state_dict(checkpoint_data['actor'])
    ppo_agent.actor.eval()

    # Base PPO Planner
    def ppo_planner_fn(obs, info):
        obs_tensor = torch.tensor(obs).unsqueeze(0).long().to(ppo_opts.device)
        with torch.no_grad():
            action, _ = ppo_agent.actor(obs_tensor, ppo_agent.map_in)
        order = action.squeeze(0).cpu().numpy().tolist()
        return np.array([order], dtype=np.int32)

    # Baseline: Existing Hybrid Deep
    baseline_hybrid_deep = HybridRLHierarchicalPlanner(ppo_agent, agent_num=agent_num, search_depth="deep", beam_width=5)

    # 1. Contribution 1: Adaptive Hierarchical Search
    contrib1_adaptive = AdaptiveHierarchicalSearchPlanner(agent_num=agent_num)

    # 2. Contribution 2: Learning-Guided Search Pruning (Neural Logit Likelihood)
    contrib2_pruning = LearningGuidedPruningPlanner(ppo_agent, agent_num=agent_num, max_candidates=3, beam_width=6)

    # 3. Contribution 3: Experience-Guided Search Memory (Region density + SIPP safe-validation)
    contrib3_memory = ExperienceGuidedMemoryPlanner(
        fallback_planner=baseline_hybrid_deep,
        agent_num=agent_num,
        capacity=200,
        similarity_threshold=0.65
    )

    # 4. Synergistic Combination: Unified Advanced Planner (1 + 2 + 3)
    contrib4_unified = UnifiedAdvancedPlanner(ppo_agent, agent_num=agent_num, similarity_threshold=0.65)

    methods = [
        ("Baseline: RL-RH-PP (PPO)", ppo_planner_fn),
        ("Baseline: Hybrid (Deep)", baseline_hybrid_deep.plan_priority_order_group),
        ("Contrib 1: Adaptive Hierarchical", contrib1_adaptive.plan_priority_order_group),
        ("Contrib 2: Learning-Guided Pruning", contrib2_pruning.plan_priority_order_group),
        ("Contrib 3: Experience Search Memory", contrib3_memory.plan_priority_order_group),
        ("Unified: Adaptive + Pruning + Memory", contrib4_unified.plan_priority_order_group),
    ]

    results = []
    for name, planner_fn in methods:
        set_seed(seed)  # ensure identical seed reset for each method evaluation
        res = run_single_evaluation(name, planner_fn, agent_num=agent_num, max_steps=eval_steps, seed=seed)
        if "Contrib 3" in name:
            res["memory_hit_rate"] = round(contrib3_memory.hit_rate, 3)
            res["memory_hits"] = contrib3_memory.hits
            res["memory_size"] = len(contrib3_memory.memory)
        elif "Unified" in name:
            res["memory_hit_rate"] = round(contrib4_unified.memory.hit_rate, 3)
            res["memory_hits"] = contrib4_unified.memory.hits
            res["memory_size"] = len(contrib4_unified.memory.memory)
        results.append(res)

    res_dir = os.path.join(SCRIPT_DIR, "results")
    os.makedirs(res_dir, exist_ok=True)
    json_path = os.path.join(res_dir, f"contributions_v2_metrics_{agent_num}_agents.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved verified contributions results to: {json_path}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", type=int, default=5, choices=[5, 10, 20])
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--all", action="store_true", help="Run 5, 10, and 20 agents sequentially")
    args = parser.parse_args()

    if args.all:
        for n in [5, 10, 20]:
            run_contributions_for_agents(agent_num=n, eval_steps=args.steps, seed=args.seed)
    else:
        run_contributions_for_agents(agent_num=args.agents, eval_steps=args.steps, seed=args.seed)


if __name__ == "__main__":
    main()
