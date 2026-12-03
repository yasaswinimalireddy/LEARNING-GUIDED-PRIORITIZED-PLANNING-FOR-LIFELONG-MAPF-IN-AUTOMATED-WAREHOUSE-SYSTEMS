# RL-RH-PP Interactive Research Demonstration

This standalone demonstration showcases **RL-RH-PP** (*Learning-Guided Prioritized Planning for Lifelong Multi-Agent Path Finding in Automated Warehouse Systems*) using the real trained PPO checkpoint, actual novelty modules (`C1`, `C2`, `C3`, and Unified Memory-First Planning), and a pure-Python **SIPP** (Safe Interval Path Planning) + Symbotic 33×39 warehouse engine.

All original files, checkpoints, and recorded experiment results are preserved untouched.

---

## Exact Run Commands (100% Local & Offline)

From the `RL-RH-PP-main/demo` directory:

```powershell
cd RL-RH-PP-main\demo
python server.py
```

Then open your browser to:
**http://127.0.0.1:8000**

---

## 5–10 Minute Presentation Script

### 1. Problem & Motivation (0:00 – 1:15)
- **Visual:** Tab 1 (*Live Simulation & Internals*), Mode: `PPO Baseline`.
- **Talking Points:**
  - In automated warehouses (Symbotic 33×39 map), robots continuously pick up (`i`) and drop off (`o`) items in a lifelong loop.
  - Prioritized Planning (PP) scales well, but agent priority ordering determines whether robots deadlock or flow smoothly.
  - Rolling-horizon execution plans over a 20-step window and executes 5 steps before replanning.

### 2. Baseline: PPO + SIPP Interaction (1:15 – 2:30)
- **Visual:** Click **Step** or **Play** in Tab 1.
- **Talking Points:**
  - `PPO_Agent` encodes `N × 40` shortest-path observations via a GNN encoder and proposes a priority ordering.
  - `SIPP` plans collision-free time-space paths sequentially using safe intervals and reservation tables.
  - Point out the live **SIPP Safe Intervals Checked**, **Collision Checks**, and **Expanded Nodes** in the Internals panel.

### 3. C1: Adaptive Hierarchical Search (2:30 – 4:00)
- **Visual:** Switch to Tab 2 (*Novelty Modules*) and Mode: `Ablation: C1 Adaptive Hierarchical Only`.
- **Talking Points:**
  - **Problem:** Fixed deep search wastes compute in sparse regions; shallow search fails in bottlenecks.
  - **Mechanism:** Monitors 5-step trajectory overlap (threshold `0.30`) and SIPP failures.
  - **Impact:** Dynamically scales search depth (`1 → 3`) and beam width (`1 → 6`) only when congestion spikes.

### 4. C2: PPO-Based NCODecoder Pruning (4:00 – 5:15)
- **Visual:** Switch Mode to `Proposed: Unified RL-RH-PP (C1+C2+C3+Memory)`.
- **Talking Points:**
  - **Problem:** Combinatorial priority permutations overwhelm SIPP.
  - **Mechanism:** Scores candidate orderings using genuine PPO `NCODecoder` log-probabilities.
  - **Impact:** Retains top-`K=3` highest-likelihood orderings, pruning low-value branches.

### 5. C3 & Unified Memory-First Planning (5:15 – 6:45)
- **Visual:** Stay in Tab 2, observe the **4×4 Spatial Density Heatmap** and **HIT/MISS** badge.
- **Talking Points:**
  - **Problem:** Re-running search on recurring warehouse layouts.
  - **Mechanism:** Computes a 4×4 spatial density signature (16-dim normalized vector) and checks bounded experience memory via cosine similarity (`τ = 0.65`) **before** running search.
  - **Impact:** On **HIT**, recalls verified safe orders; on **MISS**, falls back to C1 + C2 and caches verified results.

### 6. Architecture & Benchmarks (6:45 – 8:30)
- **Visual:** Tab 3 (*Architecture & Pipeline*) → Tab 4 (*Live Metrics & Benchmarks*).
- **Talking Points:**
  - Walk through the end-to-end pipeline: `Environment → Observations → PPO → Adaptive Search → NCODecoder → Spatial Memory → SIPP → Collision-Free Paths → Environment Update`.
  - Compare live simulation telemetry against recorded offline benchmarks (`contributions_v2_metrics_5_agents.json`).
