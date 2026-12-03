"""
combined_advanced_planner.py
Synergistic Integration: Unifies Contributions 1, 2, and 3:
1. Experience-Guided Memory Cache: Checks coarse region-density signatures for verified safe orders.
2. Adaptive Hierarchical Modulator: Determines dynamic depth & beam budget on memory miss.
3. Learning-Guided Pruner: Evaluates and prunes generated candidates using genuine PPO log-probabilities.
Only caches orders that pass SIPP collision-avoidance verification.
"""

import numpy as np
import torch
from comparative_experiment.adaptive_hierarchical_search import AdaptiveHierarchicalSearchPlanner
from comparative_experiment.experience_guided_search_memory import ExperienceGuidedMemoryPlanner


class UnifiedAdvancedPlanner:
    def __init__(self, ppo_agent, agent_num=5, memory_capacity=200, similarity_threshold=0.65):
        self.ppo_agent = ppo_agent
        self.agent_num = agent_num
        self.adaptive_engine = AdaptiveHierarchicalSearchPlanner(agent_num=agent_num)
        self.pad_val = 1287
        
        # Memory wrap
        self.memory = ExperienceGuidedMemoryPlanner(
            fallback_planner=self,
            agent_num=agent_num,
            capacity=memory_capacity,
            similarity_threshold=similarity_threshold
        )
        self._staged_entry = None
        self._last_failed_calls = 0

    def _generate_and_prune_candidates(self, obs, depth, beam_width):
        device = self.ppo_agent.opts.device
        obs_tensor = torch.tensor(obs).unsqueeze(0).long().to(device)
        
        with torch.no_grad():
            h = self.ppo_agent.actor.encoder(obs_tensor, self.ppo_agent.map_in)
            action_tensor, _ = self.ppo_agent.actor.decoder(h)
            ppo_order = action_tensor.squeeze(0).cpu().numpy().tolist()

            if depth == 1 or beam_width <= 1:
                return np.array([ppo_order], dtype=np.int32)

            candidates = [list(ppo_order)]
            path_lens = [np.sum(obs[a] != self.pad_val) for a in range(self.agent_num)]
            longest_agent = int(np.argmax(path_lens))
            shortest_agent = int(np.argmin(path_lens))

            # Longest agent swap
            pos_long = ppo_order.index(longest_agent)
            if pos_long > 0:
                s1 = list(ppo_order)
                s1[pos_long], s1[pos_long - 1] = s1[pos_long - 1], s1[pos_long]
                if s1 not in candidates:
                    candidates.append(s1)

            # Shortest agent swap
            pos_short = ppo_order.index(shortest_agent)
            if pos_short > 0:
                s2 = list(ppo_order)
                s2[pos_short], s2[pos_short - 1] = s2[pos_short - 1], s2[pos_short]
                if s2 not in candidates:
                    candidates.append(s2)

            if depth >= 3:
                for i in range(min(self.agent_num - 1, beam_width)):
                    s = list(ppo_order)
                    s[i], s[i + 1] = s[i + 1], s[i]
                    if s not in candidates:
                        candidates.append(s)

            # Score candidates via genuine PPO decoder log-probabilities
            scored = []
            for cand in candidates:
                cand_tensor = torch.tensor([cand], dtype=torch.long, device=device)
                _, log_ps = self.ppo_agent.actor.decoder(h, old_action=cand_tensor)
                seq_log_likelihood = float(log_ps.sum().item())
                scored.append((seq_log_likelihood, cand))

        scored.sort(key=lambda x: x[0], reverse=True)
        retained = [c for _, c in scored[:beam_width]]
        return np.array(retained, dtype=np.int32)

    def plan_priority_order_group(self, obs, info=None):
        # 1. Update feedback for previous step
        if self._staged_entry is not None and info is not None:
            cur_failed = info.get("num_failed_calls", 0)
            if (cur_failed - self._last_failed_calls) == 0:
                # Validated safe -> commit to memory
                if len(self.memory.memory) >= self.memory.capacity:
                    self.memory.memory.sort(key=lambda x: x['success_count'])
                    self.memory.memory.pop(0)
                self.memory.memory.append(self._staged_entry)
            self._last_failed_calls = cur_failed
            self._staged_entry = None

        # 2. Check Memory first
        sig = self.memory._compute_state_signature(obs)
        best_match = None
        best_sim = -1.0
        for entry in self.memory.memory:
            sim = self.memory._signature_similarity(sig, entry['key'])
            if sim > best_sim:
                best_sim = sim
                best_match = entry

        if best_match is not None and best_sim >= self.memory.similarity_threshold:
            self.memory.hits += 1
            best_match['success_count'] += 1
            return best_match['order_group']

        # 3. Memory miss: Adaptive evaluation of depth & beam
        self.memory.misses += 1
        depth, beam, _ = self.adaptive_engine.assess_congestion_and_difficulty(obs, info)

        # 4. Generate & Prune
        order_group = self._generate_and_prune_candidates(obs, depth, beam)

        # 5. Stage for validation
        self._staged_entry = {
            'key': sig,
            'order_group': order_group,
            'success_count': 1
        }
        return order_group
