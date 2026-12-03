"""
meta_controller_planner.py
Contribution 4: Performance-Aware Meta-Controller for Lifelong MAPF.

Implements an online contextual bandit (LinUCB with Ridge regression and UCB exploration)
that dynamically selects among the six existing planners at each planning step:
  0: Baseline RL-RH-PP (Trained PPO)
  1: Baseline Hybrid (Deep)
  2: Contrib 1: Adaptive Hierarchical Search
  3: Contrib 2: Learning-Guided Search Pruning
  4: Contrib 3: Experience-Guided Search Memory
  5: Unified Planner (Adaptive + Pruning + Memory)

Context vector x_t captures real-time warehouse dynamics:
  1. Normalized spatial congestion / trajectory overlap ratio in next 5 steps
  2. Normalized agent density (agent_num / 1287)
  3. Recent SIPP failure surge rate
  4. Experience memory match confidence (similarity to best memory key)
  5. Rolling exponential moving average (EMA) of throughput
  6. Rolling EMA of SIPP conflicts
  7. Bias term (1.0)

Reward function R balances delivery throughput, safety (penalizing SIPP fallback failures),
and planning latency:
  R_t = w_tp * num_tasks_delivered - w_cf * new_conflicts - w_lat * log(1 + latency_ms)

Preserves existing baselines and planners without alteration.
"""

import numpy as np


class MetaControllerPlanner:
    def __init__(
        self,
        planners_dict,
        agent_num=5,
        alpha=1.0,
        lambda_reg=1.0,
        grid_cells=1287,
        w_tp=1.0,
        w_cf=2.0,
        w_lat=0.1
    ):
        """
        planners_dict: dictionary mapping planner_id (0..5) to planner instance.
        agent_num: number of agents.
        alpha: UCB exploration parameter (controls optimism in face of uncertainty).
        lambda_reg: L2 ridge regularization parameter for LinUCB.
        grid_cells: total warehouse cells (33x39 = 1287 for Symbotic).
        w_tp: reward weight for delivered tasks.
        w_cf: penalty weight for SIPP conflicts / fallback failures.
        w_lat: penalty weight for decision latency.
        """
        self.planners = planners_dict
        self.planner_names = [
            "RL-RH-PP (PPO)",
            "Hybrid (Deep)",
            "Adaptive Hierarchical",
            "Learning-Guided Pruning",
            "Experience Search Memory",
            "Unified Planner"
        ]
        self.K = len(self.planners)  # 6 arms
        self.d = 7                  # Context dimensionality
        self.agent_num = agent_num
        self.alpha = alpha
        self.lambda_reg = lambda_reg
        self.grid_cells = grid_cells
        self.w_tp = w_tp
        self.w_cf = w_cf
        self.w_lat = w_lat
        self.pad_val = 1287

        # LinUCB state per arm: A_a = d x d matrix, b_a = d x 1 vector
        self.A = [self.lambda_reg * np.identity(self.d) for _ in range(self.K)]
        self.b = [np.zeros((self.d, 1)) for _ in range(self.K)]

        # Rolling performance metrics for context & logging
        self.ema_throughput = 0.0
        self.ema_conflicts = 0.0
        self.last_failed_calls = 0
        self.selection_counts = [0] * self.K
        self.selection_history = []  # records (step, chosen_arm, context, reward, plan_time)

        # Staged decision for post-step feedback update
        self._staged_arm = None
        self._staged_context = None
        self._staged_latency = 0.0

    def compute_context(self, obs, info=None):
        """
        Extracts 7-dimensional normalized feature vector x_t:
        x_0: Spatial congestion (trajectory overlap ratio across first 5 steps)
        x_1: Normalized agent density (agent_num / 1287)
        x_2: Recent SIPP failure surge rate
        x_3: Memory confidence (similarity to best memory key)
        x_4: Normalized rolling throughput EMA
        x_5: Normalized rolling conflict EMA
        x_6: Bias constant (1.0)
        """
        # 1. Trajectory overlap ratio
        projected_locs = []
        for a in range(self.agent_num):
            row = obs[a]
            valid = row[row != self.pad_val]
            if len(valid) > 0:
                projected_locs.extend(valid[:min(5, len(valid))])
        
        overlap_count = len(projected_locs) - len(set(projected_locs)) if projected_locs else 0
        overlap_ratio = overlap_count / max(1.0, len(projected_locs))

        # 2. Agent density
        density = self.agent_num / float(self.grid_cells)

        # 3. Recent SIPP failures
        cur_failed = info.get("num_failed_calls", 0) if info is not None else 0
        failure_surge = max(0, cur_failed - self.last_failed_calls)
        norm_failures = min(1.0, failure_surge / max(1.0, float(self.agent_num)))

        # 4. Memory confidence
        mem_conf = 0.0
        # Check memory confidence from Contrib 3 or Unified planner if available
        if 4 in self.planners and hasattr(self.planners[4], "_compute_state_signature"):
            mem_planner = self.planners[4]
            sig = mem_planner._compute_state_signature(obs)
            best_sim = 0.0
            for entry in mem_planner.memory:
                sim = mem_planner._signature_similarity(sig, entry['key'])
                if sim > best_sim:
                    best_sim = sim
            mem_conf = best_sim

        # 5. EMA metrics
        norm_ema_tp = min(1.0, self.ema_throughput / max(1.0, float(self.agent_num)))
        norm_ema_cf = min(1.0, self.ema_conflicts / max(1.0, float(self.agent_num)))

        x = np.array([
            overlap_ratio,
            density,
            norm_failures,
            mem_conf,
            norm_ema_tp,
            norm_ema_cf,
            1.0
        ], dtype=np.float64).reshape((self.d, 1))

        return x

    def select_arm(self, x):
        """
        LinUCB arm selection:
        theta_a = A_a^(-1) * b_a
        p_a = theta_a^T * x + alpha * sqrt(x^T * A_a^(-1) * x)
        Returns:
            chosen_arm (int 0..K-1), p_values list
        """
        p_vals = np.zeros(self.K)
        for a in range(self.K):
            A_inv = np.linalg.inv(self.A[a])
            theta_a = np.dot(A_inv, self.b[a])
            mean_est = float(np.dot(theta_a.T, x))
            var_est = float(np.dot(np.dot(x.T, A_inv), x))
            var_est = max(0.0, var_est)
            ucb_bonus = self.alpha * np.sqrt(var_est)
            p_vals[a] = mean_est + ucb_bonus

        chosen_arm = int(np.argmax(p_vals))
        return chosen_arm, p_vals

    def update_bandit(self, reward):
        """
        Updates LinUCB parameters for the staged arm:
        A_a <- A_a + x * x^T
        b_a <- b_a + r * x
        """
        if self._staged_arm is None or self._staged_context is None:
            return

        a = self._staged_arm
        x = self._staged_context
        self.A[a] += np.dot(x, x.T)
        self.b[a] += reward * x

        self.selection_counts[a] += 1
        self.selection_history.append((a, float(reward), self._staged_latency))

        self._staged_arm = None
        self._staged_context = None

    def update_feedback(self, info, reward_raw=0):
        """
        Receives post-execution environment feedback:
        Calculates multi-objective scalar reward R and triggers LinUCB parameter update.
        """
        if self._staged_arm is None:
            return

        # Delivered tasks
        cur_tasks = int(reward_raw) if reward_raw is not None else 0
        if cur_tasks == 0 and info is not None:
            cur_tasks = int(info.get("num_task_acc", 0))

        # SIPP conflicts / failed calls
        cur_failed = info.get("num_failed_calls", 0) if info is not None else 0
        new_conflicts = max(0, cur_failed - self.last_failed_calls)
        self.last_failed_calls = cur_failed

        # EMAs
        self.ema_throughput = 0.8 * self.ema_throughput + 0.2 * cur_tasks
        self.ema_conflicts = 0.8 * self.ema_conflicts + 0.2 * new_conflicts

        # Compute composite reward
        lat_penalty = np.log1p(max(0.0, self._staged_latency))
        reward = (
            self.w_tp * cur_tasks
            - self.w_cf * new_conflicts
            - self.w_lat * lat_penalty
        )

        self.update_bandit(reward)

    def plan_priority_order_group(self, obs, info=None):
        """
        1. Context extraction from current state.
        2. LinUCB arm selection.
        3. Delegate permutation planning to chosen planner.
        4. Stage context and decision for post-step feedback.
        Returns:
            np.ndarray of candidate priority permutations.
        """
        # If previous step was not updated via explicit call, update with prior info
        if self._staged_arm is not None:
            self.update_feedback(info)

        x = self.compute_context(obs, info)
        chosen_arm, _ = self.select_arm(x)

        planner = self.planners[chosen_arm]
        
        # Time the planner execution
        import time
        t0 = time.perf_counter()
        order_group = planner(obs, info)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Stage decision for reward update
        self._staged_arm = chosen_arm
        self._staged_context = x
        self._staged_latency = latency_ms

        return order_group

    @property
    def arm_selection_distribution(self):
        total = sum(self.selection_counts)
        if total == 0:
            return {name: 0.0 for name in self.planner_names}
        return {name: self.selection_counts[i] / float(total) for i, name in enumerate(self.planner_names)}
