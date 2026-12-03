"""
FastAPI Backend Server for RL-RH-PP Interactive Research Demonstration.
Runs 100% locally offline.
"""

import os
import json
from typing import Optional
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn

from sim_engine import LifelongWarehouseSim
from planner_bridge import PlannerBridge

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(DEMO_DIR, ".."))
MAP_PATH = os.path.join(REPO_ROOT, "maps", "symbotic.map")
RESULTS_DIR = os.path.join(REPO_ROOT, "comparative_experiment", "results")

app = FastAPI(title="RL-RH-PP Interactive Research Demo")

static_dir = os.path.join(DEMO_DIR, "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


class ControlRequest(BaseModel):
    action: str
    mode: Optional[str] = None
    speed: Optional[float] = None
    seed: Optional[int] = None
    agent_num: Optional[int] = None


class SimController:
    def __init__(self):
        self.agent_num = 5
        self.sim = LifelongWarehouseSim(MAP_PATH, agent_num=self.agent_num, seed=42)
        self.bridge = PlannerBridge(agent_num=self.agent_num, map_path="maps/symbotic.map")
        self.obs = self.sim.get_obs()
        self.info = {"num_failed_calls": 0}
        self.last_telemetry = {}
        self.metrics_history = []
        self.running = False
        self.speed = 2.0  # steps per second

    def step_once(self):
        order_group, plan_tel = self.bridge.plan(self.obs, self.info)
        self.obs, sim_info = self.sim.step(order_group)
        self.info = sim_info

        sipp_tel = sim_info.get("sipp_telemetry", {})
        c1 = plan_tel.get("c1_adaptive") or {}
        c3 = plan_tel.get("c3_memory") or {}

        self.last_telemetry = {
            "planner": plan_tel,
            "sipp": sipp_tel,
        }

        self.metrics_history.append({
            "step": self.sim.step_count,
            "tasks_completed": self.sim.tasks_completed,
            "total_path_length": self.sim.total_path_length,
            "planning_time_ms": plan_tel.get("planning_time_ms", 0.0),
            "sipp_time_ms": sipp_tel.get("sipp_time_ms", 0.0),
            "expanded_nodes": sipp_tel.get("expanded_nodes", 0),
            "collision_checks": sipp_tel.get("collision_checks", 0),
            "memory_hit_rate": c3.get("hit_rate", 0.0),
            "search_depth": c1.get("depth", 1),
            "sipp_failures": self.sim.sipp_failures,
            "replanning_count": self.sim.replanning_count,
        })
        if len(self.metrics_history) > 200:
            self.metrics_history.pop(0)

    def reset(self, seed: Optional[int] = None):
        self.running = False
        self.obs = self.sim.reset(seed=seed)
        self.bridge.reset()
        self.info = {"num_failed_calls": 0}
        self.last_telemetry = {}
        self.metrics_history = []

    def set_agent_num(self, agent_num: int):
        agent_num = max(2, min(20, int(agent_num)))
        if agent_num == self.agent_num:
            return
        self.running = False
        self.agent_num = agent_num
        mode = self.bridge.mode
        self.sim = LifelongWarehouseSim(MAP_PATH, agent_num=self.agent_num, seed=42)
        self.bridge = PlannerBridge(agent_num=self.agent_num, map_path="maps/symbotic.map")
        self.bridge.set_mode(mode)
        self.obs = self.sim.get_obs()
        self.info = {"num_failed_calls": 0}
        self.last_telemetry = {}
        self.metrics_history = []

    def get_state(self):
        return {
            "running": self.running,
            "speed": self.speed,
            "agent_num": self.agent_num,
            "mode": self.bridge.mode,
            "modes": self.bridge.MODES,
            "checkpoint": self.bridge.checkpoint_name,
            "map": {
                "rows": self.sim.wmap.rows,
                "cols": self.sim.wmap.cols,
                "grid": self.sim.wmap.grid_chars,
            },
            "agents": [
                {
                    "id": ag["id"],
                    "pos": ag["pos"],
                    "start": ag["start"],
                    "goal": ag["goal"],
                    "task_type": ag["task_type"],
                    "planned_path": ag["planned_path"],
                }
                for ag in self.sim.agents
            ],
            "metrics": {
                "step": self.sim.step_count,
                "tasks_completed": self.sim.tasks_completed,
                "total_path_length": self.sim.total_path_length,
                "total_conflicts": self.sim.total_conflicts,
                "sipp_failures": self.sim.sipp_failures,
                "replanning_count": self.sim.replanning_count,
            },
            "telemetry": self.last_telemetry,
            "history": self.metrics_history[-60:],
        }


controller = SimController()


@app.get("/")
def index():
    return FileResponse(os.path.join(static_dir, "index.html"))


@app.get("/api/state")
def get_state():
    return controller.get_state()


@app.post("/api/control")
def control(req: ControlRequest):
    if req.action == "step":
        controller.step_once()
    elif req.action == "play":
        controller.running = True
    elif req.action == "pause":
        controller.running = False
    elif req.action == "reset":
        controller.reset(seed=req.seed)
    elif req.action == "set_mode" and req.mode:
        controller.bridge.set_mode(req.mode)
    elif req.action == "set_agents" and req.agent_num is not None:
        controller.set_agent_num(req.agent_num)
    elif req.action == "set_speed" and req.speed is not None:
        controller.speed = max(0.5, min(10.0, float(req.speed)))
    return controller.get_state()


@app.get("/api/recorded_results")
def recorded_results():
    data = {}
    for fname in [
        "comparison_metrics_5_agents.json",
        "contributions_v2_metrics_5_agents.json",
        "comparison_metrics_10_agents.json",
        "comparison_metrics_20_agents.json",
    ]:
        fpath = os.path.join(RESULTS_DIR, fname)
        if os.path.exists(fpath):
            with open(fpath, "r") as f:
                data[fname] = json.load(f)
    return data


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
