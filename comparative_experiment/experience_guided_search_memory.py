"""
experience_guided_search_memory.py
Contribution 3: Experience-Guided Search Memory for Multi-Agent Rolling-Horizon Planning.

Maintains a bounded memory of validated, successful priority configurations keyed by
warehouse spatial region-density signatures. When a similar congestion layout is
encountered, recalls proven priority permutations from memory, bypassing redundant
combinatorial search.
Preserves existing baseline algorithms without alteration.
"""

import numpy as np


class ExperienceGuidedMemoryPlanner:
    def __init__(self, fallback_planner, agent_num=5, capacity=200, similarity_threshold=0.65,
                 grid_rows=33, grid_cols=39, zone_rows=4, zone_cols=4):
        """
        fallback_planner: underlying planner instance called on memory misses.
        agent_num: number of agents.
        capacity: maximum number of experiences in FIFO/LRU cache.
        similarity_threshold: cosine / correlation similarity threshold for key retrieval.
        grid_rows, grid_cols: dimensions of Symbotic warehouse map.
        zone_rows, zone_cols: coarse spatial partitioning grid (e.g. 4x4 zones).
        """
        self.fallback_planner = fallback_planner
        self.agent_num = agent_num
        self.capacity = capacity
        self.similarity_threshold = similarity_threshold
        
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.zone_rows = zone_rows
        self.zone_cols = zone_cols
        self.num_zones = zone_rows * zone_cols
        
        # Memory stores: list of dicts:
        # {'key': region_density_vec, 'order_group': np.ndarray, 'success_count': int}
        self.memory = []
        self.hits = 0
        self.misses = 0
        self.pad_val = 1287
        
        # Staging for validation: record last proposed order until environment confirms success
        self._staged_entry = None
        self._last_failed_calls = 0

    def _compute_state_signature(self, obs):
        """
        Computes a coarse region-density vector:
        Partitions the warehouse map into zone_rows x zone_cols spatial bins.
        Counts how many agents are in each zone and computes distance-weighted density.
        Returns:
            np.ndarray of shape (num_zones,) normalized to sum to 1.
        """
        zone_counts = np.zeros(self.num_zones, dtype=np.float32)
        
        row_bin_size = max(1, self.grid_rows // self.zone_rows + 1)
        col_bin_size = max(1, self.grid_cols // self.zone_cols + 1)

        for a in range(self.agent_num):
            row = obs[a]
            valid = row[row != self.pad_val]
            if len(valid) > 0:
                loc = int(valid[0])
                r = loc // self.grid_cols
                c = loc % self.grid_cols
                zr = min(self.zone_rows - 1, r // row_bin_size)
                zc = min(self.zone_cols - 1, c // col_bin_size)
                z_idx = zr * self.zone_cols + zc
                zone_counts[z_idx] += 1.0

        total = np.sum(zone_counts)
        if total > 0:
            zone_counts /= total
        return zone_counts

    def _signature_similarity(self, sig1, sig2):
        """
        Computes cosine similarity between two normalized region-density vectors.
        """
        dot = np.dot(sig1, sig2)
        norm1 = np.linalg.norm(sig1)
        norm2 = np.linalg.norm(sig2)
        if norm1 == 0 or norm2 == 0:
            return 1.0 if np.array_equal(sig1, sig2) else 0.0
        return float(dot / (norm1 * norm2))

    def update_feedback(self, info):
        """
        Post-execution SIPP validation check:
        Only stores the staged candidate into memory if no new SIPP fallback failures occurred!
        """
        if self._staged_entry is None or info is None:
            return

        current_failed = info.get("num_failed_calls", 0)
        new_failures = current_failed - self._last_failed_calls
        self._last_failed_calls = current_failed

        if new_failures == 0:
            # Validated SIPP collision-free priority order -> Commit to memory
            if len(self.memory) >= self.capacity:
                self.memory.sort(key=lambda x: x['success_count'])
                self.memory.pop(0)
            self.memory.append(self._staged_entry)

        self._staged_entry = None

    def plan_priority_order_group(self, obs, info=None):
        """
        1. Validate any previously staged entry using current info feedback.
        2. Query memory for spatial region-density match.
        3. On Hit: return proven cached priority candidate group.
        4. On Miss: query fallback planner and stage entry for SIPP validation.
        """
        # Validate prior step's execution
        self.update_feedback(info)

        sig = self._compute_state_signature(obs)
        
        # Search memory for best match
        best_match = None
        best_sim = -1.0
        for entry in self.memory:
            sim = self._signature_similarity(sig, entry['key'])
            if sim > best_sim:
                best_sim = sim
                best_match = entry

        if best_match is not None and best_sim >= self.similarity_threshold:
            # Memory HIT
            self.hits += 1
            best_match['success_count'] += 1
            return best_match['order_group']

        # Memory MISS: Invoke underlying planner
        self.misses += 1
        order_group = self.fallback_planner.plan_priority_order_group(obs, info)

        # Stage for post-step SIPP validation
        self._staged_entry = {
            'key': sig,
            'order_group': order_group,
            'success_count': 1
        }
        return order_group

    @property
    def hit_rate(self):
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
