"""
Planner Bridge: Loads the real trained PPO checkpoint and wraps the actual
RL-RH-PP baseline & novelty modules from comparative_experiment/ with full
internal telemetry capture.
"""

import os
import sys
import time
import glob
import types
import numpy as np
import torch

# Ensure RL-RH-PP-main is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Avoid importing TensorFlow/Keras via tensorboard_logger during inference
if "tensorboard_logger" not in sys.modules:
    sys.modules["tensorboard_logger"] = types.SimpleNamespace(Logger=lambda *a, **kw: None)
if "warehouse_sim" not in sys.modules:
    sys.modules["warehouse_sim"] = types.SimpleNamespace(RLEnvironment=object)

from RL.agent import PPO_Agent
from RL.utils import Config
from comparative_experiment.adaptive_hierarchical_search import AdaptiveHierarchicalSearchPlanner
from comparative_experiment.experience_guided_search_memory import ExperienceGuidedMemoryPlanner
from comparative_experiment.hierarchical_search import HierarchicalSearchPlanner
from comparative_experiment.hybrid_search import HybridRLHierarchicalPlanner as HybridSearchPlanner
from comparative_experiment.combined_advanced_planner import UnifiedAdvancedPlanner


def load_trained_ppo_agent(agent_num: int = 5, map_path: str = "maps/symbotic.map"):
    """Loads the latest trained PPO checkpoint (epoch-0030) on CPU."""
    opts = Config({
        "device": torch.device("cpu"),
        "map": os.path.join(REPO_ROOT, map_path),
        "map_rows": 33,
        "map_cols": 39,
        "agent_num": agent_num,
        "use_cuda": False,
        "hidden_dims": [32, 32, 32],
        "num_heads": 8,
        "ff_factor": 2,
        "observation_window": 40,
        "simulation_window": 5,
        "planning_window": 20,
        "lr_model": 0.001,
        "lr_critic": 0.001,
        "lr_decay": 0.99,
        "encoder_head": 8,
        "decoder_head": 8,
        "node_dim": 32,
        "embed_dim": 32,
        "n_layers": 3,
        "tanh_clipping": 10.0,
        "n_encode_layers": 3,
        "n_GNN": 2,
        "mask_inner": True,
        "mask_logits": True,
        "eval_only": True,
        "distributed": False,
        "world_size": 1,
        "rank": 0,
    })

    agent = PPO_Agent(opts)

    ckpt_dir = os.path.join(REPO_ROOT, "checkpoints")
    ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "epoch-*.pt")))
    loaded_ckpt = None
    if ckpts:
        latest = ckpts[-1]
        try:
            state = torch.load(latest, map_location="cpu", weights_only=False)
            if "actor" in state:
                agent.actor.load_state_dict(state["actor"])
            elif "model_state_dict" in state:
                agent.actor.load_state_dict(state["model_state_dict"])
            loaded_ckpt = os.path.basename(latest)
        except Exception as e:
            print(f"[PlannerBridge] Warning loading checkpoint {latest}: {e}")

    agent.actor.eval()
    return agent, loaded_ckpt


class PlannerBridge:
    """
    Unified interface for all supported planning modes:
      - ppo_baseline: Trained PPO_Agent
      - hierarchical_baseline: HierarchicalSearchPlanner (depth=2, beam=3)
      - hybrid_search: HybridSearchPlanner (PPO + Hierarchical)
      - unified_proposed: UnifiedAdvancedPlanner (C1 + C2 + C3 + Memory-First)
      - c1_adaptive: AdaptiveHierarchicalSearchPlanner (ablation)
      - c3_memory: ExperienceGuidedMemoryPlanner (ablation)
    """

    MODES = {
        "unified_proposed": "Proposed: Unified RL-RH-PP (C1+C2+C3+Memory)",
        "ppo_baseline": "Baseline: PPO (Trained Checkpoint)",
        "hierarchical_baseline": "Baseline: Hierarchical Search (d=2, b=3)",
        "hybrid_search": "Baseline: Hybrid (PPO + Hierarchical)",
        "c1_adaptive": "Ablation: C1 Adaptive Hierarchical Only",
        "c3_memory": "Ablation: C3 Spatial Memory Only",
    }

    def __init__(self, agent_num: int = 5, map_path: str = "maps/symbotic.map"):
        self.agent_num = agent_num
        self.map_path = map_path
        self.ppo_agent, self.checkpoint_name = load_trained_ppo_agent(agent_num, map_path)
        self.mode = "unified_proposed"

        self._init_planners()

    def _init_planners(self):
        self.hier_planner = HierarchicalSearchPlanner(agent_num=self.agent_num)
        self.hybrid_planner = HybridSearchPlanner(
            self.ppo_agent, agent_num=self.agent_num
        )
        self.c1_planner = AdaptiveHierarchicalSearchPlanner(
            agent_num=self.agent_num, min_depth=1, max_depth=3, congestion_threshold=0.30
        )
        self.unified_planner = UnifiedAdvancedPlanner(
            ppo_agent=self.ppo_agent,
            agent_num=self.agent_num,
            memory_capacity=200,
            similarity_threshold=0.65,
        )
        self.c3_planner = ExperienceGuidedMemoryPlanner(
            fallback_planner=self.hier_planner,
            agent_num=self.agent_num,
            capacity=200,
            similarity_threshold=0.65,
        )

    def reset(self):
        self._init_planners()

    def set_mode(self, mode: str):
        if mode in self.MODES:
            self.mode = mode

    def _run_ppo_with_telemetry(self, obs: np.ndarray):
        device = self.ppo_agent.opts.device
        obs_tensor = torch.tensor(obs).unsqueeze(0).long().to(device)
        with torch.no_grad():
            h = self.ppo_agent.actor.encoder(obs_tensor, self.ppo_agent.map_in)
            action_tensor, log_ps = self.ppo_agent.actor.decoder(h)
            order = action_tensor.squeeze(0).cpu().numpy().tolist()
            log_prob = float(log_ps.sum().item())
        return np.array([order], dtype=np.int32), {
            "ppo_order": [int(x) for x in order],
            "ppo_log_likelihood": round(log_prob, 4),
        }

    def plan(self, obs: np.ndarray, info: dict) -> tuple:
        """
        Runs the active planner and returns (order_group, telemetry_dict).
        """
        t0 = time.perf_counter()
        telemetry = {
            "mode": self.mode,
            "mode_label": self.MODES[self.mode],
            "checkpoint": self.checkpoint_name or "uninitialized",
            "ppo": None,
            "c1_adaptive": None,
            "c2_nco_decoder": None,
            "c3_memory": None,
        }

        if self.mode == "ppo_baseline":
            order_group, ppo_tel = self._run_ppo_with_telemetry(obs)
            telemetry["ppo"] = ppo_tel

        elif self.mode == "hierarchical_baseline":
            order_group = self.hier_planner.plan_priority_order_group(obs)
            telemetry["c1_adaptive"] = {
                "depth": 2,
                "beam_width": 3,
                "overlap_ratio": 0.0,
                "reason": "Fixed Hierarchical (depth=2, beam=3)",
            }

        elif self.mode == "hybrid_search":
            order_group = self.hybrid_planner.plan_priority_order_group(obs)
            _, ppo_tel = self._run_ppo_with_telemetry(obs)
            telemetry["ppo"] = ppo_tel
            telemetry["c1_adaptive"] = {
                "depth": 2,
                "beam_width": 3,
                "overlap_ratio": 0.0,
                "reason": "Hybrid PPO + Fixed Hierarchical (depth=2, beam=3)",
            }

        elif self.mode == "c1_adaptive":
            depth, beam, reason = self.c1_planner.assess_congestion_and_difficulty(obs, info)
            order_group = self.c1_planner.plan_priority_order_group(obs, info)
            telemetry["c1_adaptive"] = {
                "depth": int(depth),
                "beam_width": int(beam),
                "consecutive_conflicts": int(self.c1_planner.consecutive_conflicts),
                "reason": reason,
            }

        elif self.mode == "c3_memory":
            sig = self.c3_planner._compute_state_signature(obs)
            best_sim = 0.0
            for entry in self.c3_planner.memory:
                sim = self.c3_planner._signature_similarity(sig, entry["key"])
                if sim > best_sim:
                    best_sim = sim
            hits_before = self.c3_planner.hits
            order_group = self.c3_planner.plan_priority_order_group(obs, info)
            is_hit = self.c3_planner.hits > hits_before
            total_q = self.c3_planner.hits + self.c3_planner.misses
            telemetry["c3_memory"] = {
                "signature_4x4": [round(float(x), 3) for x in sig.tolist()],
                "best_similarity": round(float(best_sim), 3),
                "threshold": 0.65,
                "hit": is_hit,
                "hits": self.c3_planner.hits,
                "misses": self.c3_planner.misses,
                "hit_rate": round(self.c3_planner.hits / max(1, total_q), 3),
                "memory_size": len(self.c3_planner.memory),
            }

        elif self.mode == "unified_proposed":
            # 1. C3 Spatial Density Signature & Memory-First check
            sig = self.unified_planner.memory._compute_state_signature(obs)
            best_sim = 0.0
            for entry in self.unified_planner.memory.memory:
                sim = self.unified_planner.memory._signature_similarity(sig, entry["key"])
                if sim > best_sim:
                    best_sim = sim

            hits_before = self.unified_planner.memory.hits
            order_group = self.unified_planner.plan_priority_order_group(obs, info)
            is_hit = self.unified_planner.memory.hits > hits_before
            total_q = self.unified_planner.memory.hits + self.unified_planner.memory.misses

            telemetry["c3_memory"] = {
                "signature_4x4": [round(float(x), 3) for x in sig.tolist()],
                "best_similarity": round(float(best_sim), 3),
                "threshold": 0.65,
                "hit": is_hit,
                "hits": self.unified_planner.memory.hits,
                "misses": self.unified_planner.memory.misses,
                "hit_rate": round(self.unified_planner.memory.hits / max(1, total_q), 3),
                "memory_size": len(self.unified_planner.memory.memory),
            }

            # 2. C1 Adaptive Hierarchical Search state
            depth, beam, reason = self.unified_planner.adaptive_engine.assess_congestion_and_difficulty(
                obs, info
            )
            telemetry["c1_adaptive"] = {
                "depth": int(depth),
                "beam_width": int(beam),
                "consecutive_conflicts": int(self.unified_planner.adaptive_engine.consecutive_conflicts),
                "reason": reason if not is_hit else f"Memory Hit (bypassed search; would be {reason})",
            }

            # 3. C2 PPO NCODecoder scoring
            _, ppo_tel = self._run_ppo_with_telemetry(obs)
            telemetry["ppo"] = ppo_tel
            telemetry["c2_nco_decoder"] = {
                "top_k": 3,
                "candidates_retained": [[int(x) for x in row] for row in order_group[:3]],
                "ppo_log_likelihood": ppo_tel["ppo_log_likelihood"],
            }

        planning_time_ms = (time.perf_counter() - t0) * 1000.0
        telemetry["planning_time_ms"] = round(planning_time_ms, 3)
        telemetry["selected_orders"] = [[int(x) for x in row] for row in np.atleast_2d(order_group)]
        return np.atleast_2d(order_group), telemetry
