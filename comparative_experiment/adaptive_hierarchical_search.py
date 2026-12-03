"""
adaptive_hierarchical_search.py
Contribution 1: Adaptive Hierarchical Search for Multi-Agent Rolling-Horizon Planning.

Dynamically modulates search depth and candidate branch budgets based on real-time
system feedback (spatial congestion, low-level conflict history, and planning difficulty).
Preserves existing baseline algorithms without alteration.
"""

import numpy as np


class AdaptiveHierarchicalSearchPlanner:
    def __init__(self, agent_num=5, min_depth=1, max_depth=3, congestion_threshold=0.3):
        """
        agent_num: number of agents
        min_depth: minimum search depth (1 = shallow)
        max_depth: maximum search depth (3 = deep)
        congestion_threshold: ratio of overlapping agent trajectories to trigger deep search
        """
        self.agent_num = agent_num
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.congestion_threshold = congestion_threshold
        
        # State tracking for adaptive feedback
        self.last_failed_calls = 0
        self.consecutive_conflicts = 0
        self.adaptation_history = []  # records (step, chosen_depth, chosen_beam, reason)
        self.pad_val = 1287

    def assess_congestion_and_difficulty(self, obs, info=None):
        """
        Evaluates real-time warehouse situation:
        1. Spatial congestion: agent location proximity from unpadded observations.
        2. Solver difficulty: recent failed_calls / conflict signals from simulator info.
        Returns:
            recommended_depth (int): 1 (shallow), 2 (medium), or 3 (deep)
            recommended_beam (int): candidate branching limit
            reason (str): diagnostic logging explanation
        """
        # 1. Check low-level solver conflict feedback
        current_failed = 0
        if info is not None:
            current_failed = info.get("num_failed_calls", 0)

        # Track failure surge
        new_failures = current_failed - self.last_failed_calls
        self.last_failed_calls = current_failed
        
        if new_failures > 0:
            self.consecutive_conflicts += new_failures
        else:
            self.consecutive_conflicts = max(0, self.consecutive_conflicts - 1)

        # 2. Compute spatial overlap from unpadded observation trajectories
        current_locs = []
        projected_locs = []
        for a in range(self.agent_num):
            row = obs[a]
            valid = row[row != self.pad_val]
            if len(valid) > 0:
                current_locs.append(valid[0])
                # Consider first 5 time-steps in the horizon
                projected_locs.extend(valid[:min(5, len(valid))])

        # Proximity overlap metric
        overlap_count = len(projected_locs) - len(set(projected_locs)) if projected_locs else 0
        overlap_ratio = overlap_count / max(1, len(projected_locs))

        # 3. Dynamic adaptation policy
        if self.consecutive_conflicts > 0 or overlap_ratio >= self.congestion_threshold:
            # High difficulty / severe congestion -> Deep search
            depth = 3
            beam = 6 if self.agent_num <= 10 else 8
            reason = f"High congestion (overlap={overlap_ratio:.2f}, conflicts={self.consecutive_conflicts})"
        elif overlap_ratio > (self.congestion_threshold * 0.5):
            # Moderate congestion -> Medium search
            depth = 2
            beam = 3 if self.agent_num <= 10 else 4
            reason = f"Moderate congestion (overlap={overlap_ratio:.2f})"
        else:
            # Low congestion / clear paths -> Shallow fast search
            depth = 1
            beam = 1
            reason = f"Low congestion (overlap={overlap_ratio:.2f})"

        return depth, beam, reason

    def plan_priority_order_group(self, obs, info=None):
        """
        Generates candidate priority permutation group using adaptive depth & beam width.
        Returns:
            np.ndarray of shape (num_orders, num_agents)
        """
        depth, beam_width, reason = self.assess_congestion_and_difficulty(obs, info)
        self.adaptation_history.append((len(self.adaptation_history), depth, beam_width, reason))

        # Base heuristic order: sort agents by remaining distance (unpadded observation length)
        path_lengths = []
        for a in range(self.agent_num):
            row = obs[a]
            valid_len = np.sum(row != self.pad_val)
            path_lengths.append((valid_len, a))

        path_lengths.sort(key=lambda x: x[0])
        greedy_order = [a for _, a in path_lengths]

        if depth == 1:
            return np.array([greedy_order], dtype=np.int32)

        candidates = [greedy_order]

        # Medium expansion: adjacent pairwise swaps
        if depth >= 2:
            for i in range(self.agent_num - 1):
                swapped = list(greedy_order)
                swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
                if swapped not in candidates:
                    candidates.append(swapped)
                if len(candidates) >= beam_width:
                    break

        # Deep expansion: rotation and inversion
        if depth >= 3:
            reverse_order = list(reversed(greedy_order))
            if reverse_order not in candidates:
                candidates.append(reverse_order)

            for i in range(self.agent_num - 2):
                order_variant = list(greedy_order)
                order_variant[i], order_variant[i + 1], order_variant[i + 2] = (
                    order_variant[i + 1],
                    order_variant[i + 2],
                    order_variant[i],
                )
                if order_variant not in candidates:
                    candidates.append(order_variant)
                if len(candidates) >= beam_width:
                    break

        candidates = candidates[:beam_width]
        return np.array(candidates, dtype=np.int32)
