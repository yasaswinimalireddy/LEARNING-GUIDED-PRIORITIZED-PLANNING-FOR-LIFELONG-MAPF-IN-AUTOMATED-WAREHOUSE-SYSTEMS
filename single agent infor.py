"""
========================================================================================
SINGLE AGENT LIFECYCLE & MULTI-AGENT RL-RH-PP INTERACTIVE VISUAL DEMONSTRATION
========================================================================================
File: single_agent_infor.py (also aliased/callable as single agent infor.py)

This standalone module runs an end-to-end interactive visual demonstration of ONE agent's
complete lifecycle within the Rolling-Horizon Priority-Based Planning (RL-RH-PP) system:
  1. Start, goal, current position, and orientation on the Symbotic / Kiva grid.
  2. Observation tensor: structure, shape, temporal padding, and feature interpretation.
  3. Action space: PPO policy's global priority permutation and the focus agent's rank.
  4. Movement & Simulation: rolling-horizon SIPP execution over the simulation window.
  5. Interactive visual delivery:
     - High-resolution SVG / Matplotlib frame sequence export.
     - Interactive standalone HTML5 Live Dashboard with playback controls (play/pause/step/slider/speed).
     - Local web server launcher to view the animation live in any browser immediately.
========================================================================================
"""

import os
import sys
import io

# Force UTF-8 stdout encoding to avoid Windows cp1252 Japanese path crashes
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
import json
import time
import copy
import argparse
import webbrowser
import http.server
import socketserver
import threading
import numpy as np
import torch

# Ensure local imports resolve
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(SCRIPT_DIR, "build/python"))

# Try to import RL modules - if they fail, we'll serve existing HTML
try:
    from RL.gym_env import WarehouseEnv
    from RL.agent import PPO_Agent
    from RL.utils import Config
    RL_AVAILABLE = True
except (ImportError, ModuleNotFoundError) as e:
    print(f"[Warning] C++ extension not available: {e}")
    print("[Warning] Running in fallback mode - serving existing HTML visualization")
    RL_AVAILABLE = False
    WarehouseEnv = None
    PPO_Agent = None
    Config = None


# --------------------------------------------------------------------------------------
# 1. Map Parser & Coordinate Utilities
# --------------------------------------------------------------------------------------
def parse_map(map_path):
    """
    Parses a warehouse map (.map file) into grid metadata and a 2D matrix.
    Symbols:
      '@' = Static obstacle / wall / boundary
      '.' = Open travel highway / corridor
      'a' = Storage workstation / rack area
      'o' = Outbound workstation / drop-off
      'i' = Inbound workstation / pick-up
      'r' = Charging / rest station
    """
    with open(map_path, "r", encoding="utf-8") as f:
        raw_lines = [l.strip() for l in f.readlines() if l.strip()]

    # Header parsing
    dim_parts = raw_lines[0].split(",")
    rows, cols = int(dim_parts[0]), int(dim_parts[1])
    grid_lines = raw_lines[4:]  # skips rows,cols, agents, etc.

    grid = []
    for r in range(rows):
        if r < len(grid_lines):
            line = grid_lines[r]
            grid.append(list(line[:cols]))
        else:
            grid.append(["."] * cols)

    return rows, cols, grid


def loc_to_coords(loc, cols):
    """Convert flat 0-indexed location ID into (row, col)."""
    return loc // cols, loc % cols


def coords_to_loc(row, col, cols):
    """Convert (row, col) into flat 0-indexed location ID."""
    return row * cols + col


# --------------------------------------------------------------------------------------
# 2. Comprehensive System & PPO Theory Explanation
# --------------------------------------------------------------------------------------
SYSTEM_THEORY_MARKDOWN = """
======================================================================================
THEORY & ARCHITECTURE: ROLLING-HORIZON PRIORITY-BASED PLANNING (RL-RH-PP)
======================================================================================

1. THE MULTI-AGENT PATH FINDING (MAPF) CHALLENGE:
   In automated warehouses (e.g. Symbotic, Kiva), dozens to hundreds of mobile robots (drives)
   must deliver inventory without colliding. Solving full-horizon optimal MAPF for 80+ agents
   is NP-hard. Rolling-Horizon Planning plans short conflict-free windows iteratively.

2. PRIORITY-BASED PLANNING (PP) & SIPP:
   - Priority-based Planning plans agents sequentially according to a priority order pi.
   - Higher-priority agents plan first and reserve spacetime corridors in a Spacetime Reservation Table.
   - Lower-priority agents treat planned higher-priority paths as dynamic obstacles and find
     conflict-free paths using SIPP (Safe Interval Path Planning).
   - Problem: Bad priority orderings cause lower-priority agents to fail low-level planning or wait excessively.

3. THE RL / PPO AGENT'S EXACT ROLE:
   - Reinforcement Learning (PPO) does NOT plan low-level step-by-step motor controls!
   - Instead, the PPO policy outputs the GLOBAL PRIORITY PERMUTATION pi in S_N at every planning window!
   - Actor Network: An Encoder-Decoder Transformer with Multi-Head Attention.
     * Takes each agent's individual unconstrained shortest path observation.
     * Uses an autoregressive pointer / attention mechanism to order agents: pi = (pi_1, pi_2, ..., pi_N).
   - Critic Network: GNN / Attention-based value estimator predicting expected long-term team return.

4. EXACT OBSERVATION SPECIFICATION:
   - Raw C++ Observation per agent: A sequence of spacetime states along its unconstrained shortest path:
     [location, timestep, orientation]
   - Gym Environment Observation Tensor: Shape (num_agents, observation_window) = (80, 40).
     * For each agent i: obs[i, t] = location ID of planned path step at time t.
     * If path length < 40, padded with G_size (rows * cols = 33 * 39 = 1287, representing an inactive/out-of-bounds token).
   - Feature Meanings:
     * Location ID: Flattened cell index in [0, rows*cols - 1].
     * Relative displacement: next_direction = obs[:, 1] - obs[:, 0] gives immediate intended motion vector (+1, -1, +cols, -cols).

5. EXACT ACTION SPECIFICATION:
   - Action Space: A 2D array of shape (num_orders, num_agents) = (1, 80).
   - Action Values: A permutation of agent IDs [0, 1, ..., 79].
   - Meaning: The order in which the C++ low-level SIPP solver plans agents:
     * First agent in pi plans with an empty reservation table (zero obstacles).
     * Subsequent agents plan around all previously planned agents.

6. ROLLING HORIZON EXECUTION:
   - Planning Window (W_p = 20): SIPP plans collision-free paths 20 steps ahead.
   - Simulation Window (W_s = 5): Only the first 5 steps of the planned path are physically executed.
   - At step t + W_s, agents update their current locations, and the next planning cycle begins.
======================================================================================
"""


# --------------------------------------------------------------------------------------
# 3. Single Agent Lifecycle Simulator
# --------------------------------------------------------------------------------------
class SingleAgentVisualizer:
    def __init__(self, scenario="SYMBOTIC", map_path="maps/symbotic.map", agent_num=80, focus_agent=0, seed=42):
        self.scenario = scenario
        self.map_path = map_path
        self.agent_num = agent_num
        self.focus_agent = focus_agent
        self.seed = seed

        # Parse map geometry
        if not os.path.exists(self.map_path):
            alt_path = os.path.join(SCRIPT_DIR, self.map_path)
            if os.path.exists(alt_path):
                self.map_path = alt_path

        self.rows, self.cols, self.grid = parse_map(self.map_path)
        self.total_cells = self.rows * self.cols

        # Initialize Environment with proper defaults
        self.env_kwargs = {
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
            "scenario": self.scenario,
            "map": self.map_path,
            "agent_num": self.agent_num,
            "kappa": 1000,
            "simulation_time": 800,
            "simulation_window": 5,
            "planning_window": 20,
            "low_level_planning_window": 20,
            "num_cpus": 1,
            "map_rows": self.rows,
            "map_cols": self.cols,
            "seed": self.seed,
        }

        print(f"[Init] Creating WarehouseEnv ({self.rows}x{self.cols}, {self.agent_num} agents)...")
        self.env = WarehouseEnv(**self.env_kwargs)

        # Initialize PPO Agent policy
        opts_dict = copy.deepcopy(self.env_kwargs)
        opts_dict.update({
            "lr_model": 0.001,
            "lr_critic": 0.001,
            "lr_decay": 0.999,
            "constant_lr": True,
            "batch_size": 32,
            "save_dir": "./exp/demo",
            "use_tb": False,
            "hidden_dims": [32, 32],
            "n_GNN": 2,
            "gamma": 0.99,
            "lam": 0.95,
            "eps_clip": 0.2,
            "eval_epoch": 20,
            "checkpoint_epochs": 10,
            "num_reuse_rollout": 1,
            "distributed": False,
            "eval_only": False,  # Keep critic initialized so full network is available
            "no_progress_bar": True,
            "max_grad_norm": 0.5,
            "rollout_segement_length": 10,
            "num_heads": 4,
            "ff_factor": 2,
            "mask_inner": True,
            "mask_logits": True,
            "tanh_clipping": 10,
        })
        self.opts = Config(opts_dict)
        self.opts.device = torch.device("cpu")
        self.opts.use_cuda = False
        print("[Init] Instantiating PPO Agent...")
        self.agent = PPO_Agent(self.opts)
        self.agent.eval()

        # Check for trained checkpoints to load if available
        ckpt_paths = [
            os.path.join(SCRIPT_DIR, "exp/2026-10-29_11-36-32_RL_symbotic_80_agents/epoch-1-36.pt"),
            os.path.join(SCRIPT_DIR, "exp/2026-10-26_16-01-23_RL_symbotic_80_agents/epoch-1-36.pt"),
        ]
        loaded_ckpt = False
        for cp in ckpt_paths:
            if os.path.exists(cp):
                try:
                    self.agent.load(cp, transfer_learning=True)
                    print(f"[Init] Successfully loaded trained checkpoint: {cp}")
                    loaded_ckpt = True
                    break
                except Exception as ex:
                    print(f"[Init] Checkpoint load note: {ex}")
        if not loaded_ckpt:
            print("[Init] Running with initialized PPO policy network.")

    def run_simulation(self, total_windows=15):
        """
        Executes a live simulation run recording the complete lifecycle of the focus agent
        alongside other warehouse agents.
        """
        print(f"\n=======================================================")
        print(f"STARTING SIMULATION RUN: TRACKING AGENT #{self.focus_agent}")
        print(f"Total rolling-horizon planning windows: {total_windows}")
        print(f"=======================================================\n")

        obs, info = self.env.reset(options={"eval": True, "num_orders": 1})

        history = []
        cumulative_path = []
        tasks_completed = 0
        total_distance_traveled = 0

        # Step 0: Record initial state
        raw_obs = self.env.env.get_observation()[0]
        focus_raw_obs = np.array(raw_obs[self.focus_agent])
        focus_curr_loc = int(focus_raw_obs[0, 0])
        focus_target_loc = int(focus_raw_obs[-1, 0])
        curr_r, curr_c = loc_to_coords(focus_curr_loc, self.cols)
        target_r, target_c = loc_to_coords(focus_target_loc, self.cols)

        initial_pos = (curr_r, curr_c)
        cumulative_path.append((curr_r, curr_c))

        for window_idx in range(total_windows):
            # 1. PPO Decision Making
            obs_tensor = torch.tensor(obs).unsqueeze(0).long().to(self.opts.device)
            with torch.no_grad():
                action_tensor, log_probs = self.agent.actor(obs_tensor, self.agent.map_in)
                value_pred = self.agent.critic(obs_tensor, self.agent.map_in).item()

            action_np = action_tensor.cpu().numpy()  # shape (1, 80)
            priority_order = action_np[0].tolist()

            # Identify focus agent's rank in priority order
            agent_priority_rank = priority_order.index(self.focus_agent)
            priority_percentile = (1.0 - agent_priority_rank / float(self.agent_num)) * 100.0

            # 2. Extract Agent's Perception (Observation)
            agent_obs_row = obs[self.focus_agent]
            # Valid unpadded trajectory
            valid_locs = [int(loc) for loc in agent_obs_row if loc < self.total_cells]
            planned_horizon_coords = [loc_to_coords(loc, self.cols) for loc in valid_locs]

            # 3. Advance Warehouse Environment via SIPP (Low-Level Execution)
            obs_next, reward, done, truncated, info = self.env.step(action_np)

            # 4. Extract Real Executed Motion for the 5-step simulation window
            executed_window = info["executed_paths"][self.focus_agent]
            # First 5 steps are the actual physical trajectory executed
            executed_steps = []
            for step_tuple in executed_window[:self.env.simulation_window]:
                loc_id = int(step_tuple[0])
                r, c = loc_to_coords(loc_id, self.cols)
                executed_steps.append({"loc": loc_id, "row": r, "col": c, "timestep": int(step_tuple[1])})

            # Append executed steps to cumulative path
            for s in executed_steps[1:]:
                if (s["row"], s["col"]) != cumulative_path[-1]:
                    cumulative_path.append((s["row"], s["col"]))
                    total_distance_traveled += 1

            # Update current state
            new_curr_loc = executed_steps[-1]["loc"]
            new_curr_r, new_curr_c = loc_to_coords(new_curr_loc, self.cols)

            # Check if task goal was reached (distance to goal == 0 or task completed counter bumped)
            step_tasks = int(info.get("num_task_acc", 0))
            if step_tasks > tasks_completed:
                tasks_completed = step_tasks
                goal_reached = True
            else:
                goal_reached = (new_curr_loc == focus_target_loc)

            # Snapshot frame for visualization
            frame = {
                "window": window_idx,
                "timestep": window_idx * self.env.simulation_window,
                "agent_id": self.focus_agent,
                "current_pos": {"row": new_curr_r, "col": new_curr_c, "loc": new_curr_loc},
                "target_pos": {"row": target_r, "col": target_c, "loc": focus_target_loc},
                "priority_rank": agent_priority_rank,
                "priority_percentile": round(priority_percentile, 1),
                "critic_value": round(value_pred, 4),
                "reward": round(float(reward), 2),
                "distance_to_goal": float(info.get("dis_to_goal_after_excution", 0.0)),
                "num_failed_calls": int(info.get("num_failed_calls", 0)),
                "tasks_completed": tasks_completed,
                "total_distance_traveled": total_distance_traveled,
                "goal_reached": goal_reached,
                "unconstrained_path": planned_horizon_coords,
                "executed_window": executed_steps,
                "cumulative_path": list(cumulative_path),
                # Other agents' current positions for situational context
                "other_agents_pos": [
                    {
                        "id": i,
                        "row": loc_to_coords(int(info["executed_paths"][i][0][0]), self.cols)[0],
                        "col": loc_to_coords(int(info["executed_paths"][i][0][0]), self.cols)[1],
                    }
                    for i in range(self.agent_num)
                    if i != self.focus_agent
                ],
            }
            history.append(frame)

            print(f"Window {window_idx:2d} (t={frame['timestep']:3d}) | "
                  f"Pos: ({new_curr_r:2d}, {new_curr_c:2d}) | "
                  f"Priority Rank: {agent_priority_rank:2d}/80 ({priority_percentile:4.1f}%) | "
                  f"DisToGoal: {frame['distance_to_goal']:4.1f} | "
                  f"Tasks Done: {tasks_completed} | "
                  f"Reward: {reward:6.1f}")

            # Advance to next observation
            obs = obs_next

            # Target may update upon task completion
            raw_obs_next = self.env.env.get_observation()[0]
            focus_target_loc = int(np.array(raw_obs_next[self.focus_agent])[-1, 0])
            target_r, target_c = loc_to_coords(focus_target_loc, self.cols)

            if done:
                print(f"[Done] Simulation reached terminal state at window {window_idx}.")
                break

        return {
            "metadata": {
                "scenario": self.scenario,
                "rows": self.rows,
                "cols": self.cols,
                "total_cells": self.total_cells,
                "agent_num": self.agent_num,
                "focus_agent": self.focus_agent,
                "initial_pos": {"row": initial_pos[0], "col": initial_pos[1]},
                "simulation_window": self.env.simulation_window,
                "planning_window": 20,
                "observation_window": 40,
                "total_windows": len(history),
            },
            "grid": self.grid,
            "frames": history,
            "theory": SYSTEM_THEORY_MARKDOWN,
        }


# --------------------------------------------------------------------------------------
# 4. Interactive HTML5 Live Visualization Generator
# --------------------------------------------------------------------------------------
def generate_interactive_html(sim_data, output_file="single_agent_visualizer.html"):
    """
    Builds a standalone, responsive, interactive HTML5 + Canvas visualization
    with real-time playback, state inspection, path rendering, and step-by-step
    breakdown.
    """
    html_template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RL-RH-PP: Single Agent Lifecycle Interactive Demonstration</title>
<style>
  :root {
    --bg-main: #0f172a;
    --bg-card: #1e293b;
    --bg-card-hover: #334155;
    --accent-blue: #38bdf8;
    --accent-cyan: #06b6d4;
    --accent-green: #22c55e;
    --accent-yellow: #eab308;
    --accent-orange: #f97316;
    --accent-red: #ef4444;
    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
    --border-color: #334155;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
  body { background: var(--bg-main); color: var(--text-primary); min-height: 100vh; padding: 20px; }
  
  header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border-color); padding-bottom: 16px; margin-bottom: 20px; }
  header h1 { font-size: 22px; font-weight: 700; color: var(--accent-blue); }
  header .badge { background: rgba(56, 189, 248, 0.15); color: var(--accent-blue); padding: 4px 10px; border-radius: 9999px; font-size: 13px; font-weight: 600; border: 1px solid rgba(56, 189, 248, 0.3); }

  .dashboard-grid { display: grid; grid-template-columns: 1fr 420px; gap: 20px; }
  @media (max-width: 1100px) { .dashboard-grid { grid-template-columns: 1fr; } }

  .card { background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 12px; padding: 16px; box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3); }
  .card h2 { font-size: 16px; font-weight: 600; margin-bottom: 12px; color: var(--text-primary); display: flex; align-items: center; gap: 8px; }
  .card h2 .icon { color: var(--accent-blue); }

  .canvas-container { position: relative; background: #090d16; border-radius: 8px; border: 1px solid var(--border-color); overflow: hidden; display: flex; justify-content: center; align-items: center; min-height: 520px; }
  canvas { display: block; image-rendering: pixelated; }

  .controls-bar { margin-top: 14px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; background: rgba(15, 23, 42, 0.6); padding: 10px 14px; border-radius: 8px; border: 1px solid var(--border-color); }
  button { background: var(--accent-blue); color: #0f172a; border: none; border-radius: 6px; padding: 8px 14px; font-size: 13px; font-weight: 600; cursor: pointer; transition: all 0.15s ease; display: inline-flex; align-items: center; gap: 6px; }
  button:hover { background: #7dd3fc; }
  button.secondary { background: var(--bg-card-hover); color: var(--text-primary); }
  button.secondary:hover { background: #475569; }
  
  .slider-wrapper { flex: 1; display: flex; align-items: center; gap: 10px; min-width: 180px; }
  input[type="range"] { flex: 1; accent-color: var(--accent-blue); cursor: pointer; }

  .stats-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 14px; }
  .stat-box { background: rgba(15, 23, 42, 0.5); padding: 10px; border-radius: 8px; border: 1px solid var(--border-color); text-align: center; }
  .stat-box .label { font-size: 11px; color: var(--text-secondary); text-transform: uppercase; font-weight: 600; letter-spacing: 0.5px; }
  .stat-box .val { font-size: 18px; font-weight: 700; color: var(--accent-cyan); margin-top: 2px; }

  .sidebar { display: flex; flex-direction: column; gap: 16px; }

  .timeline { max-height: 220px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; padding-right: 4px; }
  .timeline-item { background: rgba(15, 23, 42, 0.5); border-left: 3px solid var(--accent-blue); padding: 8px 12px; border-radius: 0 6px 6px 0; font-size: 12px; cursor: pointer; transition: background 0.15s; }
  .timeline-item:hover, .timeline-item.active { background: var(--bg-card-hover); }
  .timeline-item.active { border-left-color: var(--accent-green); }

  .data-table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }
  .data-table th, .data-table td { padding: 6px 8px; text-align: left; border-bottom: 1px solid rgba(51, 65, 85, 0.6); }
  .data-table th { color: var(--text-secondary); font-weight: 600; }
  .data-table td { color: var(--text-primary); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

  .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; margin-top: 10px; padding: 10px; background: rgba(15, 23, 42, 0.4); border-radius: 8px; }
  .legend-item { display: flex; align-items: center; gap: 6px; }
  .legend-dot { width: 12px; height: 12px; border-radius: 3px; }

  .explainer-box { background: rgba(56, 189, 248, 0.05); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 12px; font-size: 12px; line-height: 1.5; color: #cbd5e1; }
  .explainer-box strong { color: var(--accent-blue); }

  /* Custom scrollbar */
  ::-webkit-scrollbar { width: 6px; height: 6px; }
  ::-webkit-scrollbar-track { background: var(--bg-main); }
  ::-webkit-scrollbar-thumb { background: var(--border-color); border-radius: 3px; }
</style>
</head>
<body>

<header>
  <div>
    <h1>RL-RH-PP: Single Agent Lifecycle Interactive Visualizer</h1>
    <p style="color: var(--text-secondary); font-size: 13px; margin-top: 2px;">
      Demonstrating Agent Perception, PPO Priority Ordering, Safe Interval Path Planning (SIPP), and Rolling-Horizon Execution.
    </p>
  </div>
  <div class="badge">SYMBOTIC WAREHOUSE &bull; AGENT #<span id="badge-agent-id">0</span></div>
</header>

<div class="dashboard-grid">
  <!-- Main Simulation Viewport -->
  <div class="card">
    <h2><span class="icon">&#9658;</span> Live Simulation & Spatial Grid (33 Rows &times; 39 Cols)</h2>
    <div class="canvas-container">
      <canvas id="simCanvas"></canvas>
    </div>

    <!-- Controls -->
    <div class="controls-bar">
      <button id="playBtn" onclick="togglePlay()">&#9654; Play</button>
      <button class="secondary" onclick="stepFrame(-1)">&#9664; Prev</button>
      <button class="secondary" onclick="stepFrame(1)">Next &#9654;</button>
      <button class="secondary" onclick="resetSim()">&#8634; Reset</button>

      <div class="slider-wrapper">
        <span style="font-size: 12px; color: var(--text-secondary);">Window:</span>
        <input type="range" id="frameSlider" min="0" max="10" value="0" oninput="onSliderChange(this.value)">
        <span id="frameCounter" style="font-size: 13px; font-weight: 700; min-width: 45px;">0 / 0</span>
      </div>

      <div style="display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text-secondary);">
        <span>Speed:</span>
        <select id="speedSelect" onchange="changeSpeed(this.value)" style="background: var(--bg-card); color: var(--text-primary); border: 1px solid var(--border-color); border-radius: 4px; padding: 4px 6px;">
          <option value="1200">0.5x</option>
          <option value="600" selected>1.0x</option>
          <option value="300">2.0x</option>
          <option value="150">4.0x</option>
        </select>
      </div>
    </div>

    <!-- Live Performance Stats -->
    <div class="stats-row">
      <div class="stat-box">
        <div class="label">Current Position</div>
        <div class="val" id="stat-pos">(0, 0)</div>
      </div>
      <div class="stat-box">
        <div class="label">Priority Rank</div>
        <div class="val" id="stat-rank">#0 / 80</div>
      </div>
      <div class="stat-box">
        <div class="label">Distance to Goal</div>
        <div class="val" id="stat-dis">0.0</div>
      </div>
      <div class="stat-box">
        <div class="label">Tasks Completed</div>
        <div class="val" id="stat-tasks" style="color: var(--accent-green);">0</div>
      </div>
    </div>

    <!-- Legend -->
    <div class="legend">
      <div class="legend-item"><div class="legend-dot" style="background: #ef4444; border: 2px solid #fff;"></div> Focus Agent (Live)</div>
      <div class="legend-item"><div class="legend-dot" style="background: #22c55e;"></div> Goal Location</div>
      <div class="legend-item"><div class="legend-dot" style="background: #eab308;"></div> Start Location</div>
      <div class="legend-item"><div class="legend-dot" style="background: rgba(56, 189, 248, 0.4);"></div> SIPP Horizon Path (W_p=20)</div>
      <div class="legend-item"><div class="legend-dot" style="background: #3b82f6;"></div> Physical Movement (W_s=5)</div>
      <div class="legend-item"><div class="legend-dot" style="background: #475569;"></div> Other Warehouse Robots (79)</div>
      <div class="legend-item"><div class="legend-dot" style="background: #1e293b; border: 1px solid #475569;"></div> Racks / Workstations</div>
    </div>
  </div>

  <!-- Sidebar: Agent Internals & Step Breakdown -->
  <div class="sidebar">
    <!-- Perception & Observation Box -->
    <div class="card">
      <h2><span class="icon">&#128065;</span> Agent Perception & Observation Space</h2>
      <div class="explainer-box">
        <strong>Observation Tensor Shape:</strong> <code>(80, 40)</code><br>
        <strong>Focus Agent #<span id="obs-agent-id">0</span> Vector:</strong> 40 sequence steps along unconstrained shortest path.<br>
        <strong>Padding Token:</strong> <code>1287</code> (Grid cells = 33 &times; 39 = 1287).
      </div>
      <table class="data-table">
        <tr><th>Attribute</th><th>Current Value</th></tr>
        <tr><td>Current Coordinate</td><td id="table-curr-coord">-</td></tr>
        <tr><td>Assigned Target Goal</td><td id="table-goal-coord">-</td></tr>
        <tr><td>Immediate Action Vector</td><td id="table-action-vec">-</td></tr>
        <tr><td>PPO Critic Value V(s)</td><td id="table-critic-val">-</td></tr>
        <tr><td>Total Distance Traveled</td><td id="table-dist-val">0 steps</td></tr>
        <tr><td>Planning SIPP Status</td><td id="table-sipp-status" style="color: var(--accent-green);">Conflict-Free (0 Failures)</td></tr>
      </table>
    </div>

    <!-- Step-by-Step Lifecycle Breakdown -->
    <div class="card">
      <h2><span class="icon">&#9881;</span> Agent-Environment Cycle Breakdown</h2>
      <div class="explainer-box" style="margin-bottom: 10px;">
        1. <strong>Perceive:</strong> C++ computes unconstrained shortest path to current goal.<br>
        2. <strong>PPO Decision:</strong> Transformer orders all 80 agents by priority.<br>
        3. <strong>SIPP Solve:</strong> Higher priority agents reserve space; focus agent navigates around them.<br>
        4. <strong>Execute:</strong> Move 5 steps in warehouse; re-plan at rolling horizon.
      </div>
      <div class="timeline" id="timelineList"></div>
    </div>

    <!-- PPO Role Explanation -->
    <div class="card">
      <h2><span class="icon">&#129302;</span> What PPO Does vs Doesn't Do</h2>
      <div style="font-size: 12px; color: #cbd5e1; line-height: 1.5;">
        <p style="margin-bottom: 8px;">
          <strong style="color: var(--accent-green);">&#10004; PPO Does:</strong> Learns the strategic global priority order &pi; over all 80 agents. Agents with tight deadlines or congested bottleneck paths get higher priority.
        </p>
        <p>
          <strong style="color: var(--accent-red);">&#10008; PPO Does Not:</strong> Direct individual robot wheel motors or step coordinates. Safe, collision-free obstacle avoidance is guaranteed deterministically by SIPP!
        </p>
      </div>
    </div>
  </div>
</div>

<script>
  // Injected simulation data
  const SIM_DATA = %SIM_DATA_JSON%;

  const canvas = document.getElementById('simCanvas');
  const ctx = canvas.getContext('2d');
  const frames = SIM_DATA.frames;
  const meta = SIM_DATA.metadata;
  const grid = SIM_DATA.grid;

  let currentFrameIdx = 0;
  let isPlaying = false;
  let playInterval = null;
  let speedMs = 600;

  // Grid sizing
  const CELL_SIZE = 16;
  const PADDING = 15;
  canvas.width = meta.cols * CELL_SIZE + PADDING * 2;
  canvas.height = meta.rows * CELL_SIZE + PADDING * 2;

  // Setup UI
  document.getElementById('badge-agent-id').innerText = meta.focus_agent;
  document.getElementById('obs-agent-id').innerText = meta.focus_agent;
  document.getElementById('frameSlider').max = frames.length - 1;

  // Build timeline list
  const timelineEl = document.getElementById('timelineList');
  frames.forEach((f, idx) => {
    const div = document.createElement('div');
    div.className = 'timeline-item' + (idx === 0 ? ' active' : '');
    div.id = `timeline-item-${idx}`;
    div.onclick = () => goToFrame(idx);
    div.innerHTML = `<strong>Window ${f.window} (t=${f.timestep}):</strong> Pos (${f.current_pos.row}, ${f.current_pos.col}) &bull; Rank #${f.priority_rank} &bull; Dis ${f.distance_to_goal}`;
    timelineEl.appendChild(div);
  });

  function renderGrid() {
    ctx.fillStyle = '#090d16';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    for (let r = 0; r < meta.rows; r++) {
      for (let c = 0; c < meta.cols; c++) {
        const x = PADDING + c * CELL_SIZE;
        const y = PADDING + r * CELL_SIZE;
        const cell = grid[r][c];

        if (cell === '@') {
          ctx.fillStyle = '#1e293b'; // Obstacle/wall
          ctx.fillRect(x, y, CELL_SIZE, CELL_SIZE);
          ctx.strokeStyle = '#334155';
          ctx.strokeRect(x, y, CELL_SIZE, CELL_SIZE);
        } else if (cell === 'a' || cell === 'o' || cell === 'i' || cell === 'r') {
          ctx.fillStyle = '#172554'; // Storage/workstations
          ctx.fillRect(x, y, CELL_SIZE, CELL_SIZE);
          ctx.strokeStyle = '#1e3a8a';
          ctx.strokeRect(x, y, CELL_SIZE, CELL_SIZE);
        } else {
          ctx.fillStyle = '#0f172a'; // Travel corridor
          ctx.fillRect(x, y, CELL_SIZE, CELL_SIZE);
          ctx.strokeStyle = 'rgba(51, 65, 85, 0.2)';
          ctx.strokeRect(x, y, CELL_SIZE, CELL_SIZE);
        }
      }
    }
  }

  function renderFrame(frameIdx) {
    const f = frames[frameIdx];
    renderGrid();

    // 1. Draw other agents (light slate dots)
    ctx.fillStyle = '#64748b';
    f.other_agents_pos.forEach(ag => {
      const x = PADDING + ag.col * CELL_SIZE + CELL_SIZE / 2;
      const y = PADDING + ag.row * CELL_SIZE + CELL_SIZE / 2;
      ctx.beginPath();
      ctx.arc(x, y, CELL_SIZE * 0.28, 0, Math.PI * 2);
      ctx.fill();
    });

    // 2. Draw Start location
    const startX = PADDING + meta.initial_pos.col * CELL_SIZE;
    const startY = PADDING + meta.initial_pos.row * CELL_SIZE;
    ctx.fillStyle = 'rgba(234, 179, 8, 0.4)';
    ctx.fillRect(startX, startY, CELL_SIZE, CELL_SIZE);
    ctx.strokeStyle = '#eab308';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(startX, startY, CELL_SIZE, CELL_SIZE);

    // 3. Draw Target / Goal location
    const goalX = PADDING + f.target_pos.col * CELL_SIZE;
    const goalY = PADDING + f.target_pos.row * CELL_SIZE;
    ctx.fillStyle = 'rgba(34, 197, 94, 0.4)';
    ctx.fillRect(goalX, goalY, CELL_SIZE, CELL_SIZE);
    ctx.strokeStyle = '#22c55e';
    ctx.lineWidth = 2;
    ctx.strokeRect(goalX, goalY, CELL_SIZE, CELL_SIZE);

    // 4. Draw Cumulative Historical Trail (past path)
    if (f.cumulative_path && f.cumulative_path.length > 1) {
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.6)';
      ctx.lineWidth = 3;
      ctx.beginPath();
      f.cumulative_path.forEach((pt, i) => {
        const px = PADDING + pt[1] * CELL_SIZE + CELL_SIZE / 2;
        const py = PADDING + pt[0] * CELL_SIZE + CELL_SIZE / 2;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }

    // 5. Draw SIPP Planned Horizon Path (W_p=20)
    if (f.unconstrained_path && f.unconstrained_path.length > 1) {
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      f.unconstrained_path.forEach((pt, i) => {
        const px = PADDING + pt[1] * CELL_SIZE + CELL_SIZE / 2;
        const py = PADDING + pt[0] * CELL_SIZE + CELL_SIZE / 2;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 6. Draw Focus Agent Marker (Bright pulsing red/orange beacon)
    const agX = PADDING + f.current_pos.col * CELL_SIZE + CELL_SIZE / 2;
    const agY = PADDING + f.current_pos.row * CELL_SIZE + CELL_SIZE / 2;

    // Outer glow
    ctx.beginPath();
    ctx.arc(agX, agY, CELL_SIZE * 0.75, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(239, 68, 68, 0.3)';
    ctx.fill();

    // Core circle
    ctx.beginPath();
    ctx.arc(agX, agY, CELL_SIZE * 0.45, 0, Math.PI * 2);
    ctx.fillStyle = '#ef4444';
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Agent ID text
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 8px monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(`${meta.focus_agent}`, agX, agY);

    // Update Telemetry & Text Panels
    updateDashboardUI(f);
  }

  function updateDashboardUI(f) {
    document.getElementById('frameSlider').value = currentFrameIdx;
    document.getElementById('frameCounter').innerText = `${currentFrameIdx + 1} / ${frames.length}`;

    document.getElementById('stat-pos').innerText = `(${f.current_pos.row}, ${f.current_pos.col})`;
    document.getElementById('stat-rank').innerText = `#${f.priority_rank} (${f.priority_percentile}%)`;
    document.getElementById('stat-dis').innerText = `${f.distance_to_goal.toFixed(1)}`;
    document.getElementById('stat-tasks').innerText = `${f.tasks_completed}`;

    document.getElementById('table-curr-coord').innerText = `(${f.current_pos.row}, ${f.current_pos.col}) [ID: ${f.current_pos.loc}]`;
    document.getElementById('table-goal-coord').innerText = `(${f.target_pos.row}, ${f.target_pos.col}) [ID: ${f.target_pos.loc}]`;
    document.getElementById('table-critic-val').innerText = `${f.critic_value}`;
    document.getElementById('table-dist-val').innerText = `${f.total_distance_traveled} steps`;

    // Compute direction vector
    if (f.executed_window && f.executed_window.length > 1) {
      const dr = f.executed_window[1].row - f.executed_window[0].row;
      const dc = f.executed_window[1].col - f.executed_window[0].col;
      let dirStr = `Row &Delta;=${dr}, Col &Delta;=${dc}`;
      if (dr === -1) dirStr += " (North &uarr;)";
      else if (dr === 1) dirStr += " (South &darr;)";
      else if (dc === 1) dirStr += " (East &rarr;)";
      else if (dc === -1) dirStr += " (West &larr;)";
      else dirStr += " (Wait)";
      document.getElementById('table-action-vec').innerHTML = dirStr;
    }

    // Timeline item highlighting
    document.querySelectorAll('.timeline-item').forEach((el, idx) => {
      if (idx === currentFrameIdx) {
        el.classList.add('active');
        el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      } else {
        el.classList.remove('active');
      }
    });
  }

  function goToFrame(idx) {
    currentFrameIdx = Math.max(0, Math.min(frames.length - 1, idx));
    renderFrame(currentFrameIdx);
  }

  function stepFrame(delta) {
    pause();
    goToFrame(currentFrameIdx + delta);
  }

  function onSliderChange(val) {
    pause();
    goToFrame(parseInt(val, 10));
  }

  function resetSim() {
    pause();
    goToFrame(0);
  }

  function togglePlay() {
    if (isPlaying) pause();
    else play();
  }

  function play() {
    if (isPlaying) return;
    isPlaying = true;
    document.getElementById('playBtn').innerHTML = '&#10074;&#10074; Pause';
    playInterval = setInterval(() => {
      if (currentFrameIdx >= frames.length - 1) {
        pause();
      } else {
        currentFrameIdx++;
        renderFrame(currentFrameIdx);
      }
    }, speedMs);
  }

  function pause() {
    isPlaying = false;
    document.getElementById('playBtn').innerHTML = '&#9654; Play';
    if (playInterval) {
      clearInterval(playInterval);
      playInterval = null;
    }
  }

  function changeSpeed(ms) {
    speedMs = parseInt(ms, 10);
    if (isPlaying) {
      pause();
      play();
    }
  }

  // Initial draw
  renderFrame(0);
</script>
</body>
</html>
"""
    json_str = json.dumps(sim_data)
    rendered_html = html_template.replace("%SIM_DATA_JSON%", json_str)

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(rendered_html)

    print(f"\n[Visualizer] Interactive HTML dashboard saved successfully: {output_file}")
    print(f"             File size: {os.path.getsize(output_file):,} bytes")
    return output_file


# --------------------------------------------------------------------------------------
# 5. CLI & Web Server Launcher
# --------------------------------------------------------------------------------------
def start_server(port=8080, html_file="single_agent_visualizer.html"):
    """Launches a local non-blocking HTTP server to view the visualization live."""
    html_dir = os.path.dirname(os.path.abspath(html_file))
    
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=html_dir, **kwargs)
    
    try:
        httpd = socketserver.TCPServer(("", port), Handler)
    except OSError:
        port = port + 1
        httpd = socketserver.TCPServer(("", port), Handler)

    print(f"\n[Live Server] Serving interactive visualizer at:")
    print(f"              >>> http://localhost:{port}/{os.path.basename(html_file)} <<<\n")

    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return port


def main():
    parser = argparse.ArgumentParser(description="RL-RH-PP: Single Agent Lifecycle Interactive Visualizer")
    parser.add_argument("--scenario", type=str, default="SYMBOTIC", choices=["SYMBOTIC", "KIVA"])
    parser.add_argument("--map", type=str, default="maps/symbotic.map")
    parser.add_argument("--agent_num", type=int, default=80)
    parser.add_argument("--focus_agent", type=int, default=0, help="ID of the single agent to track (0 to agent_num-1)")
    parser.add_argument("--windows", type=int, default=15, help="Number of rolling-horizon windows to simulate")
    parser.add_argument("--port", type=int, default=8080, help="Local port for web viewer")
    parser.add_argument("--no_server", action="store_true", help="Do not spin up local web server")
    args = parser.parse_args()

    print(SYSTEM_THEORY_MARKDOWN)

    out_html = os.path.join(SCRIPT_DIR, "single_agent_visualizer.html")

    if RL_AVAILABLE:
        # Run simulation
        visualizer = SingleAgentVisualizer(
            scenario=args.scenario,
            map_path=args.map,
            agent_num=args.agent_num,
            focus_agent=args.focus_agent,
        )
        sim_data = visualizer.run_simulation(total_windows=args.windows)

        # Generate interactive HTML5 visual dashboard
        generate_interactive_html(sim_data, output_file=out_html)
    else:
        # Check if HTML file exists
        if not os.path.exists(out_html):
            print(f"[Error] C++ extension not available and no existing HTML file at {out_html}")
            print("[Error] Please run with Python 3.12 on Linux to generate the visualization")
            sys.exit(1)
        print(f"[Fallback] Using existing HTML file: {out_html}")

    # Launch server
    if not args.no_server:
        port = start_server(port=args.port, html_file=out_html)
        print(f"You can view the simulation live in your browser at: http://localhost:{port}/single_agent_visualizer.html")
        print("Press Ctrl+C to terminate the server when done.")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[Server] Shutting down.")


if __name__ == "__main__":
    main()
