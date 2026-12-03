"""
Pure-Python Warehouse & SIPP (Safe Interval Path Planning) Engine
Faithful to symbotic.map (33x39) and RL-RH-PP rolling-horizon lifelong MAPF.
"""

import heapq
import time
import random
from collections import deque
from typing import List, Tuple, Dict, Optional, Any
import numpy as np


class WarehouseMap:
    def __init__(self, map_path: str):
        with open(map_path, "r") as f:
            lines = [line.rstrip("\r\n") for line in f.readlines() if line.strip()]

        dims = lines[0].split(",")
        self.rows = int(dims[0])
        self.cols = int(dims[1])
        self.grid_size = self.rows * self.cols
        # Lines 1..3 are metadata (e.g. 60, 40, 5000)
        self.grid_chars = [list(row) for row in lines[4 : 4 + self.rows]]

        # Walkable cells: '.', 'o', 'i', 'r' (obstacles are '@', 'a')
        self.walkable = np.zeros((self.rows, self.cols), dtype=bool)
        self.pickup_cells: List[int] = []   # 'i' inbound
        self.dropoff_cells: List[int] = []  # 'o' outbound
        self.free_cells: List[int] = []     # '.' free
        self.rest_cells: List[int] = []     # 'r' rest/staging

        for r in range(self.rows):
            for c in range(self.cols):
                ch = self.grid_chars[r][c]
                idx = r * self.cols + c
                if ch in (".", "o", "i", "r"):
                    self.walkable[r, c] = True
                    if ch == "i":
                        self.pickup_cells.append(idx)
                    elif ch == "o":
                        self.dropoff_cells.append(idx)
                    elif ch == ".":
                        self.free_cells.append(idx)
                    elif ch == "r":
                        self.rest_cells.append(idx)

        self.all_walkable = (
            self.free_cells + self.pickup_cells + self.dropoff_cells + self.rest_cells
        )

    def to_rc(self, idx: int) -> Tuple[int, int]:
        return idx // self.cols, idx % self.cols

    def to_idx(self, r: int, c: int) -> int:
        return r * self.cols + c

    def neighbors(self, idx: int) -> List[int]:
        r, c = self.to_rc(idx)
        res = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and self.walkable[nr, nc]:
                res.append(nr * self.cols + nc)
        return res

    def manhattan(self, a: int, b: int) -> int:
        ra, ca = self.to_rc(a)
        rb, cb = self.to_rc(b)
        return abs(ra - rb) + abs(ca - cb)

    def bfs_shortest_path(self, start: int, goal: int, max_len: int = 40) -> List[int]:
        if start == goal:
            return [start]
        q = deque([(start, [start])])
        visited = {start}
        while q:
            curr, path = q.popleft()
            if len(path) >= max_len:
                return path
            for nxt in self.neighbors(curr):
                if nxt == goal:
                    return path + [nxt]
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, path + [nxt]))
        return [start]


class ReservationTable:
    """Time-space reservation table for vertex and edge collision avoidance."""

    def __init__(self):
        self.vertex_res: Dict[int, Dict[int, int]] = {}  # cell -> {t: agent_id}
        self.edge_res: Dict[Tuple[int, int, int], int] = {}  # (u, v, t) -> agent_id
        self.max_t = 0

    def reserve_path(self, agent_id: int, path: List[int], min_hold_t: int = 6):
        for t, cell in enumerate(path):
            self.vertex_res.setdefault(cell, {})[t] = agent_id
            if t > 0:
                prev = path[t - 1]
                if prev != cell:
                    self.edge_res[(prev, cell, t)] = agent_id
            if t > self.max_t:
                self.max_t = t
        # Reserve final cell through simulation_window so arriving agents aren't overwritten
        if path:
            last_cell = path[-1]
            for t in range(len(path), min_hold_t + 1):
                self.vertex_res.setdefault(last_cell, {})[t] = agent_id
            if min_hold_t > self.max_t:
                self.max_t = min_hold_t

    def get_safe_intervals(self, cell: int, horizon: int = 60) -> List[Tuple[int, int]]:
        """Returns list of [start_t, end_t] safe intervals for a cell."""
        occupied = sorted(self.vertex_res.get(cell, {}).keys())
        if not occupied:
            return [(0, horizon)]
        intervals = []
        curr = 0
        for t in occupied:
            if t > curr:
                intervals.append((curr, t - 1))
            curr = t + 1
        if curr <= horizon:
            intervals.append((curr, horizon))
        return intervals

    def has_edge_conflict(self, u: int, v: int, t_arrive: int) -> bool:
        # Swapping conflict: another agent moved v -> u at t_arrive
        return (v, u, t_arrive) in self.edge_res


class SIPPSolver:
    """Safe Interval Path Planning (SIPP) with telemetry."""

    def __init__(self, wmap: WarehouseMap):
        self.wmap = wmap

    def plan(
        self,
        start: int,
        goal: int,
        res_table: ReservationTable,
        horizon: int = 100,
        max_expansions: int = 5000,
    ) -> Tuple[Optional[List[int]], Dict[str, Any]]:
        telemetry = {
            "expanded_nodes": 0,
            "collision_checks": 0,
            "safe_intervals_inspected": 0,
            "success": False,
        }

        if start == goal:
            telemetry["success"] = True
            return [start], telemetry

        start_intervals = res_table.get_safe_intervals(start, horizon)
        telemetry["safe_intervals_inspected"] += len(start_intervals)
        if not start_intervals or start_intervals[0][0] > 0:
            return None, telemetry

        # Priority queue: (f, g, cell, interval_idx, path)
        h0 = self.wmap.manhattan(start, goal)
        pq = [(h0, 0, start, 0, [start])]
        visited: Dict[Tuple[int, int], int] = {(start, 0): 0}

        while pq:
            f, g, curr, iv_idx, path = heapq.heappop(pq)
            telemetry["expanded_nodes"] += 1

            if telemetry["expanded_nodes"] > max_expansions:
                return None, telemetry

            if curr == goal:
                telemetry["success"] = True
                return path, telemetry

            curr_intervals = res_table.get_safe_intervals(curr, horizon)
            if iv_idx >= len(curr_intervals):
                continue
            _, curr_end = curr_intervals[iv_idx]

            # Try moving to neighbors (or waiting in place if needed via next interval)
            for nxt in self.wmap.neighbors(curr):
                nxt_intervals = res_table.get_safe_intervals(nxt, horizon)
                telemetry["safe_intervals_inspected"] += len(nxt_intervals)

                for n_idx, (n_start, n_end) in enumerate(nxt_intervals):
                    telemetry["collision_checks"] += 1
                    # Earliest arrival at nxt from curr
                    earliest_dep = max(g, n_start - 1)
                    if earliest_dep > curr_end:
                        continue
                    t_arrive = earliest_dep + 1
                    if t_arrive > n_end or t_arrive > horizon:
                        continue
                    if res_table.has_edge_conflict(curr, nxt, t_arrive):
                        continue

                    state = (nxt, n_idx)
                    if state not in visited or t_arrive < visited[state]:
                        visited[state] = t_arrive
                        wait_steps = earliest_dep - g
                        new_path = path + [curr] * wait_steps + [nxt]
                        h = self.wmap.manhattan(nxt, goal)
                        heapq.heappush(pq, (t_arrive + h, t_arrive, nxt, n_idx, new_path))

        return None, telemetry


class LifelongWarehouseSim:
    """
    Pure-Python Lifelong MAPF Warehouse Simulator.
    Compatible with RL-RH-PP observations (agent_num x 40, padded with 1287).
    """

    def __init__(
        self,
        map_path: str,
        agent_num: int = 5,
        simulation_window: int = 5,
        planning_window: int = 20,
        obs_window: int = 40,
        seed: int = 42,
    ):
        self.wmap = WarehouseMap(map_path)
        self.agent_num = agent_num
        self.simulation_window = simulation_window
        self.planning_window = planning_window
        self.obs_window = obs_window
        self.pad_val = self.wmap.grid_size  # 1287 for symbotic.map
        self.seed = seed
        self.rng = random.Random(seed)
        self.sipp = SIPPSolver(self.wmap)

        self.step_count = 0
        self.tasks_completed = 0
        self.total_path_length = 0
        self.total_conflicts = 0
        self.sipp_failures = 0
        self.replanning_count = 0

        self.agents: List[Dict[str, Any]] = []
        self.last_paths: List[List[int]] = []
        self.last_sipp_telemetry: Dict[str, Any] = {}
        self.reset(seed)

    def _assign_new_task(self, agent: Dict[str, Any]):
        """Lifelong task assignment: alternate pickup ('i') <-> dropoff ('o')."""
        curr = agent["pos"]
        if agent["task_type"] == "pickup" and self.wmap.dropoff_cells:
            pool = self.wmap.dropoff_cells
            agent["task_type"] = "dropoff"
        elif self.wmap.pickup_cells:
            pool = self.wmap.pickup_cells
            agent["task_type"] = "pickup"
        else:
            pool = self.wmap.all_walkable

        goal = self.rng.choice(pool)
        while goal == curr and len(pool) > 1:
            goal = self.rng.choice(pool)
        agent["start"] = curr
        agent["goal"] = goal

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.step_count = 0
        self.tasks_completed = 0
        self.total_path_length = 0
        self.total_conflicts = 0
        self.sipp_failures = 0
        self.replanning_count = 0

        # Place agents on distinct walkable cells
        starts = self.rng.sample(self.wmap.all_walkable, self.agent_num)
        self.agents = []
        for i in range(self.agent_num):
            task_type = "pickup" if i % 2 == 0 else "dropoff"
            ag = {
                "id": i,
                "pos": starts[i],
                "start": starts[i],
                "goal": starts[i],
                "task_type": task_type,
                "planned_path": [starts[i]],
            }
            self._assign_new_task(ag)
            self.agents.append(ag)

        self.last_paths = [[ag["pos"]] for ag in self.agents]
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        """
        Returns (agent_num, obs_window) observation matrix padded with pad_val (1287),
        where each row is the single-agent shortest path from current pos to goal.
        """
        obs = np.full((self.agent_num, self.obs_window), self.pad_val, dtype=np.int64)
        for i, ag in enumerate(self.agents):
            sp = self.wmap.bfs_shortest_path(ag["pos"], ag["goal"], max_len=self.obs_window)
            length = min(len(sp), self.obs_window)
            obs[i, :length] = sp[:length]
        return obs

    def evaluate_priority_orders(self, order_group: np.ndarray) -> Tuple[List[int], List[List[int]], Dict[str, Any]]:
        """
        Given candidate priority orders (K x agent_num), runs SIPP for each order
        and selects the best collision-free order. Returns (best_order, paths, telemetry).
        """
        if order_group.ndim == 1:
            order_group = order_group.reshape(1, -1)

        best_order = None
        best_paths = None
        best_cost = float("inf")
        rejected_orders = []
        search_branches = []
        total_expanded = 0
        total_collisions = 0
        total_safe_iv = 0
        failures = 0

        for idx, order in enumerate(order_group):
            res_table = ReservationTable()
            paths: Dict[int, List[int]] = {}
            order_failed = False
            order_cost = 0
            branch_expanded = 0
            branch_collisions = 0

            for aid in order:
                aid = int(aid)
                ag = self.agents[aid]
                path, tel = self.sipp.plan(ag["pos"], ag["goal"], res_table, horizon=60)
                total_expanded += tel["expanded_nodes"]
                total_collisions += tel["collision_checks"]
                total_safe_iv += tel["safe_intervals_inspected"]
                branch_expanded += tel["expanded_nodes"]
                branch_collisions += tel["collision_checks"]

                if path is None:
                    order_failed = True
                    failures += 1
                    rejected_orders.append({
                        "order": [int(x) for x in order],
                        "failed_agent": aid,
                        "reason": "SIPP no safe interval path",
                    })
                    break
                res_table.reserve_path(aid, path)
                paths[aid] = path
                order_cost += len(path)

            search_branches.append({
                "branch_id": idx,
                "order": [int(x) for x in order],
                "expanded_nodes": branch_expanded,
                "collision_checks": branch_collisions,
                "cost": None if order_failed else order_cost,
                "status": "rejected" if order_failed else "evaluated",
            })

            if not order_failed and order_cost < best_cost:
                best_cost = order_cost
                best_order = [int(x) for x in order]
                best_paths = [paths[i] for i in range(self.agent_num)]

        for b in search_branches:
            if b["status"] == "evaluated" and b["order"] == best_order:
                b["status"] = "selected"
                break

        if best_paths is None:
            # Valid SIPP recovery: try reversed order, and if any agent still fails,
            # allow it to yield/stay collision-free while other agents keep moving.
            self.replanning_count += 1
            rev_order = list(reversed([int(x) for x in order_group[0]]))
            res_table = ReservationTable()
            rec_paths: Dict[int, List[int]] = {}
            for aid in rev_order:
                ag = self.agents[aid]
                path, tel = self.sipp.plan(ag["pos"], ag["goal"], res_table, horizon=100)
                total_expanded += tel["expanded_nodes"]
                total_collisions += tel["collision_checks"]
                total_safe_iv += tel["safe_intervals_inspected"]
                if path is None:
                    # Try moving to any safe neighbor to yield, or stay at pos
                    yield_path = [ag["pos"], ag["pos"]]
                    for nxt in self.wmap.neighbors(ag["pos"]):
                        p_nxt, _ = self.sipp.plan(ag["pos"], nxt, res_table, horizon=20, max_expansions=200)
                        if p_nxt is not None:
                            yield_path = p_nxt
                            break
                    path = yield_path
                res_table.reserve_path(aid, path)
                rec_paths[aid] = path
            best_order = rev_order
            best_paths = [rec_paths[i] for i in range(self.agent_num)]

        self.sipp_failures += failures
        telemetry = {
            "expanded_nodes": total_expanded,
            "collision_checks": total_collisions,
            "safe_intervals_inspected": total_safe_iv,
            "rejected_orders": rejected_orders,
            "search_branches": search_branches,
            "sipp_failures_this_step": failures,
            "best_order": best_order,
        }
        return best_order, best_paths, telemetry

    def step(self, order_group: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Executes one rolling-horizon step:
        1. Plan paths using SIPP for candidate priority orders.
        2. Advance agents along their planned paths up to simulation_window steps.
        3. Reassign tasks for agents that reached their goals.
        """
        t0 = time.perf_counter()
        best_order, paths, sipp_tel = self.evaluate_priority_orders(order_group)
        sipp_time_ms = (time.perf_counter() - t0) * 1000.0

        self.last_paths = paths
        step_path_len = 0
        completed_this_step = 0
        occupied_next = set()

        for i, ag in enumerate(self.agents):
            p = paths[i]
            ag["planned_path"] = p
            # Advance up to simulation_window steps, ensuring no vertex collision
            advance = min(self.simulation_window, len(p) - 1)
            candidate_pos = p[advance] if advance > 0 else ag["pos"]
            if candidate_pos in occupied_next:
                candidate_pos = ag["pos"]
                advance = 0
            occupied_next.add(candidate_pos)
            if advance > 0:
                ag["pos"] = candidate_pos
                step_path_len += advance
            if ag["pos"] == ag["goal"]:
                self.tasks_completed += 1
                completed_this_step += 1
                self._assign_new_task(ag)

        self.total_path_length += step_path_len
        self.step_count += 1
        self.last_sipp_telemetry = sipp_tel
        self.last_sipp_telemetry["sipp_time_ms"] = round(sipp_time_ms, 3)

        info = {
            "step": self.step_count,
            "tasks_completed": self.tasks_completed,
            "completed_this_step": completed_this_step,
            "num_failed_calls": self.sipp_failures,
            "sipp_telemetry": self.last_sipp_telemetry,
        }
        return self.get_obs(), info
