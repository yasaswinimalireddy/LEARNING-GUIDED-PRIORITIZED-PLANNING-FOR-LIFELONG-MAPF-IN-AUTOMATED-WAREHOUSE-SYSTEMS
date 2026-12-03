const AGENT_COLORS = [
  "#2563eb", "#db2777", "#16a34a", "#d97706", "#7c3aed",
  "#e11d48", "#0d9488", "#ea580c", "#4f46e5", "#059669",
  "#b91c1c", "#0284c7", "#9333ea", "#65a30d", "#c026d3",
  "#0f766e", "#b45309", "#1d4ed8", "#be123c", "#4338ca"
];

let currentState = null;
let playTimer = null;

async function apiControl(payload) {
  const res = await fetch("/api/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  currentState = await res.json();
  renderAll();
}

async function fetchState() {
  const res = await fetch("/api/state");
  currentState = await res.json();
  populateModes();
  renderAll();
}

function populateModes() {
  const sel = document.getElementById("modeSelect");
  if (sel.options.length > 0) return;
  for (const [k, label] of Object.entries(currentState.modes)) {
    const opt = document.createElement("option");
    opt.value = k;
    opt.textContent = label;
    if (k === currentState.mode) opt.selected = true;
    sel.appendChild(opt);
  }
}

function renderAll() {
  if (!currentState) return;
  document.getElementById("modeSelect").value = currentState.mode;
  if (currentState.agent_num) {
    document.getElementById("agentSelect").value = String(currentState.agent_num);
  }

  const m = currentState.metrics;
  const tel = currentState.telemetry || {};
  const ptel = tel.planner || {};
  const stel = tel.sipp || {};
  const c1 = ptel.c1_adaptive || {};
  const c3 = ptel.c3_memory || {};

  document.getElementById("mStep").textContent = m.step;
  document.getElementById("mTasks").textContent = m.tasks_completed;
  document.getElementById("mPathLen").textContent = m.total_path_length;
  document.getElementById("mPlanMs").textContent = (ptel.planning_time_ms ?? 0).toFixed(2);
  document.getElementById("mNodes").textContent = stel.expanded_nodes ?? 0;
  document.getElementById("mHitRate").textContent = c3.hit_rate !== undefined ? `${Math.round(c3.hit_rate * 100)}%` : "0%";
  document.getElementById("mDepth").textContent = c1.depth ?? 1;
  document.getElementById("mFailures").textContent = m.sipp_failures;

  // Agents table
  const cols = currentState.map.cols;
  document.getElementById("agentsTable").innerHTML = currentState.agents.map(ag => {
    const pr = Math.floor(ag.pos / cols), pc = ag.pos % cols;
    const gr = Math.floor(ag.goal / cols), gc = ag.goal % cols;
    return `<tr>
      <td><span style="color:${AGENT_COLORS[ag.id % AGENT_COLORS.length]};font-weight:700;">A${ag.id}</span></td>
      <td>(${pr}, ${pc})</td>
      <td>(${gr}, ${gc})</td>
      <td>${ag.task_type}</td>
      <td>${ag.planned_path.length}</td>
    </tr>`;
  }).join("");

  drawWarehouse();
  drawSearchTree(ptel, stel);
}

function drawWarehouse() {
  const canvas = document.getElementById("warehouseCanvas");
  const ctx = canvas.getContext("2d");
  const { rows, cols, grid } = currentState.map;
  const cw = canvas.width / cols;
  const ch = canvas.height / rows;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const cell = grid[r][c];
      if (cell === "@" || cell === "a") ctx.fillStyle = "#cbd5e1";
      else if (cell === "i") ctx.fillStyle = "#bbf7d0";
      else if (cell === "o") ctx.fillStyle = "#fed7aa";
      else if (cell === "r") ctx.fillStyle = "#e0e7ff";
      else ctx.fillStyle = "#f8fafc";
      ctx.fillRect(c * cw, r * ch, cw - 0.5, ch - 0.5);
    }
  }

  currentState.agents.forEach(ag => {
    const color = AGENT_COLORS[ag.id % AGENT_COLORS.length];
    if (ag.planned_path && ag.planned_path.length > 1) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ag.planned_path.forEach((idx, i) => {
        const r = Math.floor(idx / cols), c = idx % cols;
        const x = c * cw + cw / 2, y = r * ch + ch / 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    const gr = Math.floor(ag.goal / cols), gc = ag.goal % cols;
    ctx.strokeStyle = "#d97706";
    ctx.lineWidth = 2;
    ctx.strokeRect(gc * cw + 2, gr * ch + 2, cw - 4, ch - 4);

    const pr = Math.floor(ag.pos / cols), pc = ag.pos % cols;
    const x = pc * cw + cw / 2, y = pr * ch + ch / 2;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, Math.min(cw, ch) * 0.38, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 10px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`A${ag.id}`, x, y);
  });
}

function drawSearchTree(ptel, stel) {
  const canvas = document.getElementById("searchTreeCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const branches = stel.search_branches || [];
  const depth = (ptel.c1_adaptive && ptel.c1_adaptive.depth) || 1;
  document.getElementById("treeSummary").textContent =
    branches.length > 0
      ? `Depth ${depth} | ${branches.length} Branch(es) | ${stel.expanded_nodes ?? 0} SIPP Nodes`
      : "Step or Play to inspect search tree";

  if (branches.length === 0) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Click Step or Play to run planner & expand search tree", W / 2, H / 2);
    return;
  }

  // Root node
  const rootX = W / 2, rootY = 38;
  const leafY = 175;
  const sippY = 258;

  // Draw edges & branch nodes
  const n = branches.length;
  const spacing = Math.min(145, (W - 40) / Math.max(1, n));
  const startX = W / 2 - ((n - 1) * spacing) / 2;

  branches.forEach((b, i) => {
    const bx = startX + i * spacing;
    const isSel = b.status === "selected";
    const isRej = b.status === "rejected";
    const stroke = isSel ? "#16a34a" : isRej ? "#dc2626" : "#2563eb";
    const fill = isSel ? "#dcfce7" : isRej ? "#fee2e2" : "#eff6ff";

    // Edge Root -> Branch
    ctx.strokeStyle = stroke;
    ctx.lineWidth = isSel ? 2.5 : 1.5;
    ctx.beginPath();
    ctx.moveTo(rootX, rootY + 18);
    ctx.lineTo(bx, leafY - 22);
    ctx.stroke();

    // Branch box
    const bw = Math.min(130, spacing - 10);
    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = isSel ? 2 : 1.2;
    ctx.beginPath();
    ctx.roundRect(bx - bw / 2, leafY - 22, bw, 44, 6);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 11px monospace";
    ctx.textAlign = "center";
    ctx.fillText(`[${b.order.join(",")}]`, bx, leafY - 5);

    ctx.fillStyle = "#475569";
    ctx.font = "10px sans-serif";
    const costTxt = b.cost !== null ? `cost=${b.cost}` : "FAIL";
    ctx.fillText(`${costTxt} | ${b.expanded_nodes}n`, bx, leafY + 12);

    // Edge Branch -> SIPP Result
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(bx, leafY + 22);
    ctx.lineTo(bx, sippY - 14);
    ctx.stroke();

    ctx.fillStyle = stroke;
    ctx.font = "bold 10px sans-serif";
    ctx.fillText(b.status.toUpperCase(), bx, sippY);
  });

  // Draw Root Node on top
  ctx.fillStyle = "#eff6ff";
  ctx.strokeStyle = "#2563eb";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.roundRect(rootX - 95, rootY - 18, 190, 36, 6);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#0f172a";
  ctx.font = "bold 11px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`Root (${ptel.mode || "planner"})`, rootX, rootY - 2);
  ctx.fillStyle = "#475569";
  ctx.font = "10px sans-serif";
  ctx.fillText(`Depth=${depth}, Beam=${n}`, rootX, rootY + 11);
}

function startPlayLoop() {
  if (playTimer) clearInterval(playTimer);
  const intervalMs = Math.max(120, Math.round(1000 / currentState.speed));
  playTimer = setInterval(() => apiControl({ action: "step" }), intervalMs);
}

function stopPlayLoop() {
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
  }
}

document.getElementById("btnPlay").addEventListener("click", async () => {
  await apiControl({ action: "play" });
  startPlayLoop();
});
document.getElementById("btnPause").addEventListener("click", async () => {
  stopPlayLoop();
  await apiControl({ action: "pause" });
});
document.getElementById("btnStep").addEventListener("click", () => apiControl({ action: "step" }));
document.getElementById("btnReset").addEventListener("click", () => {
  stopPlayLoop();
  apiControl({ action: "reset" });
});
document.getElementById("speedSlider").addEventListener("input", async (e) => {
  const spd = parseFloat(e.target.value);
  document.getElementById("speedVal").textContent = spd.toFixed(1);
  await apiControl({ action: "set_speed", speed: spd });
  if (playTimer) startPlayLoop();
});
document.getElementById("modeSelect").addEventListener("change", (e) => {
  apiControl({ action: "set_mode", mode: e.target.value });
});
document.getElementById("agentSelect").addEventListener("change", (e) => {
  stopPlayLoop();
  apiControl({ action: "set_agents", agent_num: parseInt(e.target.value, 10) });
});

fetchState();
