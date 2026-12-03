# RL-RH-PP: Learning-Guided Prioritized Planning for Lifelong Multi-Agent Path Finding in Automated Warehouse Systems

An end-to-end research implementation and interactive demonstration of **RL-RH-PP** for Lifelong Multi-Agent Path Finding (MAPF) in automated warehouses (Symbotic 33×39 & Kiva layouts), combining **PPO (GNN + Attention)**, **Adaptive Hierarchical Search**, **SIPP (Safe Interval Path Planning)**, and **Experience-Guided Spatial Memory**.

---

## Architecture

```text
Environment (Symbotic 33×39)
  → Observations (N × 40 Shortest-Path Matrix)
  → PPO (GNN Encoder + Attention NCODecoder)
  → C1: Adaptive Hierarchical Search (5-step overlap ≥ 0.30 / SIPP failures)
  → C2: NCODecoder Log-Likelihood Pruning (Top-K = 3)
  → C3: Spatial Density Memory-First Lookup (4×4 signature, τ = 0.65)
  → SIPP (Time-Space Reservation Table & Safe Intervals)
  → Collision-Free Paths → Rolling-Horizon Environment Update
```

---

## Research Contributions

- **C1 — Adaptive Hierarchical Search** (`comparative_experiment/adaptive_hierarchical_search.py`): Dynamically modulates search depth (`1 → 3`) and beam width (`1 → 6`) based on 5-step trajectory overlap (`threshold = 0.30`) and recent SIPP failures.
- **C2 — Learning-Guided Candidate Pruning** (`comparative_experiment/combined_advanced_planner.py`): Scores candidate priority permutations using genuine PPO `NCODecoder` log-probabilities and retains the top-`K=3` branches before invoking SIPP.
- **C3 — Experience-Guided Spatial Memory** (`comparative_experiment/experience_guided_search_memory.py`): Computes a 4×4 spatial density signature and recalls verified safe priority orders via cosine similarity (`τ = 0.65`) before falling back to search.
- **Unified Memory-First Planning**: Integrates C1, C2, and C3, caching only priority orders verified collision-free by SIPP.

---

## Project Structure

```text
RL-RH-PP-main/
├── src/                        # C++ MAPF solvers (SIPP, PBS, ECBS, WHCA*, pybind11)
├── inc/                        # C++ headers
├── RL/                         # PPO agent, GNN encoder, NCODecoder, Gym wrapper
├── comparative_experiment/     # C1, C2, C3, baselines, evaluation scripts & results
├── demo/                       # Interactive web dashboard (5, 10, 20 agents + SIPP)
│   ├── server.py               # FastAPI backend
│   ├── sim_engine.py           # Pure-Python Symbotic warehouse & SIPP engine
│   ├── planner_bridge.py       # Loads trained PPO checkpoint & novelty modules
│   └── static/                 # Light-theme dashboard UI & search tree visualizer
├── maps/                       # Warehouse maps (symbotic.map, kiva.map)
├── checkpoints/                # Trained PPO checkpoint (epoch-0030)
├── train.py                    # PPO training entry point
├── config.yaml                 # Default training configuration
└── CMakeLists.txt              # C++ pybind11 build configuration
```

---

## Technologies

- **Python 3.10+**, **PyTorch**, **NumPy**, **Gym / Gymnasium**
- **C++17 / pybind11 / CMake / Boost** (for native `warehouse_sim` solver)
- **FastAPI / Uvicorn / HTML5 Canvas** (for the interactive 20-agent warehouse & search-tree demo)

---

## Environment Setup

```bash
pip install torch numpy pyyaml gym gymnasium fastapi uvicorn pydantic matplotlib
```

*(Optional, Linux)* Build the C++ `warehouse_sim` module:
```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
cd ..
```

---

## Running the Interactive Demo (5, 10, and 20 Agents)

The demo runs **100% locally offline** using the trained PPO checkpoint (`epoch-0030`), actual novelty modules, and a pure-Python SIPP + Symbotic 33×39 warehouse engine:

```bash
cd demo
python server.py
```

Open **http://127.0.0.1:8000** in your browser to:
- Switch between **5, 10, and 20 agents** with distinct colors, IDs, goals, and animated paths.
- Inspect the real **Hierarchical Search Tree** (root, candidate branches, SIPP expanded nodes, selected/rejected paths).
- Compare **Proposed Unified RL-RH-PP**, **PPO Baseline**, **Hierarchical Search**, **Hybrid**, and **C1/C3 Ablations** with live metrics.

---

## Training & Evaluation Commands

```bash
# Train PPO on Symbotic warehouse
python train.py --config config.yaml

# Run comparative experiments
python comparative_experiment/run_comparison.py
python comparative_experiment/run_contributions_eval_v2.py
```
