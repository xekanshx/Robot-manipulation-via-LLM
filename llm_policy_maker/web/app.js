// LLM as Policy Maker: robot picker + three.js view of the MuJoCo scene.
// The server builds and compiles the MuJoCo model, then sends its geoms,
// meshes and body poses (format: server/scene_export.py). This file only
// draws that data.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const $ = (id) => document.getElementById(id);
const els = {
  list: $("robot-list"), sceneList: $("scene-list"), sceneLabel: $("scene-label"),
  viewport: $("viewport"), overlay: $("overlay"), status: $("status"),
  reset: $("reset-view"), resetScene: $("reset-scene"), info: $("info-section"), stats: $("stats"),
  jointCount: $("joint-count"), jointList: $("joint-list"),
  actCount: $("act-count"), actList: $("act-list"),
  chatLog: $("chat-log"), chatForm: $("chat-form"), chatInput: $("chat-input"), chatSend: $("chat-send"),
  uploadSection: $("upload-section"), uploadForm: $("upload-form"), uploadFile: $("upload-file"),
  uploadName: $("upload-name"), uploadSize: $("upload-size"), uploadMass: $("upload-mass"),
  uploadSubmit: $("upload-submit"), uploadStatus: $("upload-status"), objectList: $("object-list"),
  importToggle: $("import-toggle"), selectorHint: $("selector-hint"),
  placementName: $("placement-name"), objectClose: $("object-close"),
  panelCollapse: $("panel-collapse"), panelExpand: $("panel-expand"),
  learnSkill: $("learn-skill"), startInference: $("start-inference"),
  inferPanel: $("infer-panel"), inferClose: $("infer-close"), inferAgent: $("infer-agent"),
  inferTitle: $("infer-title"), agentSwitch: $("agent-switch"), agentOffline: $("agent-offline"), agentApi: $("agent-api"),
  apiToggle: $("api-toggle"), apiValue: $("api-value"), apiDot: $("api-dot"), apiPanel: $("api-panel"),
  apiConnected: $("api-connected"), apiSummary: $("api-summary"), apiDisconnect: $("api-disconnect"),
  apiForm: $("api-form"), apiProvider: $("api-provider"), apiKeyField: $("api-key-field"), apiKey: $("api-key"),
  apiAwsFields: $("api-aws-fields"), apiAwsId: $("api-aws-id"), apiAwsSecret: $("api-aws-secret"),
  apiAwsToken: $("api-aws-token"), apiAwsRegion: $("api-aws-region"), apiAwsProfile: $("api-aws-profile"),
  apiModel: $("api-model"), apiEffort: $("api-effort"), apiCap: $("api-cap"),
  apiSubmit: $("api-submit"), apiStatus: $("api-status"),
  learnLog: $("learn-log"), skillList: $("skill-list"),
  placementEditor: $("placement-editor"), placeStatus: $("place-status"),
  placeDrop: $("place-drop"), placeReset: $("place-reset"),
  modeRotate: $("mode-rotate"), modeMove: $("mode-move"),
  placeAutoMass: $("place-auto-mass"), placeMass: $("place-mass"),
  placeMassOverride: $("place-mass-override"),
};
const placeFields = Object.fromEntries(["roll", "pitch", "yaw", "x", "y", "size"].map((k) => [k, $(`place-${k}`)]));

// ---------------------------------------------------------------- renderer
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
els.viewport.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f1115);

// MuJoCo is Z-up; keep the scene in MuJoCo's own frame and make the camera Z-up.
const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
const transform = new TransformControls(camera, renderer.domElement);
transform.setMode("rotate");
transform.showZ = false;
transform.addEventListener("dragging-changed", (e) => { controls.enabled = !e.value; });
scene.add(transform);

scene.add(new THREE.HemisphereLight(0xdfe7ff, 0x30343c, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(2, -2.5, 4);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.bias = -0.0005;
scene.add(sun, sun.target);

let robotRoot = null;
let homeView = null;
// Per-body THREE.Group handles for the currently loaded model (index = MuJoCo
// body id), plus the pose it loaded with -- reused both for "Reset scene" and
// to apply a skill's recorded pose trajectory (chat task execution, below).
let currentBodies = null;
let initialPoses = null;
let uploadedBody = null;
let loadedSize = null;
let placementBusy = false;
let importBusy = false;
let dropToken = 0;

let canvasWidth = -1;
let canvasHeight = -1;
function resize() {
  const { clientWidth: w, clientHeight: h } = els.viewport;
  if (w === canvasWidth && h === canvasHeight) return;
  canvasWidth = w;
  canvasHeight = h;
  renderer.setSize(w, h);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
  renderer.render(scene, camera);
}
window.addEventListener("resize", resize);
new ResizeObserver(resize).observe(els.viewport);
resize();

// ------------------------------------------------------ sidebar collapse
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
};
function setPanelCollapsed(collapsed) {
  // Make the destination focusable before handing focus off from the other button.
  els.panelExpand.inert = !collapsed;
  els.panelExpand.setAttribute("aria-hidden", String(!collapsed));
  if (!collapsed) $("panel").inert = false;
  document.body.classList.toggle("panel-collapsed", collapsed);
  store.set("lpm.panelCollapsed", collapsed ? "1" : "");
  (collapsed ? els.panelExpand : els.panelCollapse).focus({ preventScroll: true });
  if (collapsed) $("panel").inert = true;
}
els.panelCollapse.addEventListener("click", () => setPanelCollapsed(true));
els.panelExpand.addEventListener("click", () => setPanelCollapsed(false));
if (store.get("lpm.panelCollapsed")) {
  document.body.classList.add("panel-collapsed");
  $("panel").inert = true;
  els.panelExpand.inert = false;
  els.panelExpand.setAttribute("aria-hidden", "false");
}
// Wait until the restored layout has painted before enabling transitions.
requestAnimationFrame(() => requestAnimationFrame(() => document.body.classList.add("sidebar-ready")));

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

// ------------------------------------------------------- scene decoding
function b64ToBuffer(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

function meshGeometry(m) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(b64ToBuffer(m.v)), 3));
  const idx = m.f32 ? new Uint32Array(b64ToBuffer(m.f)) : new Uint16Array(b64ToBuffer(m.f));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeVertexNormals();
  return g;
}

// Textured mesh: one vertex per (position, uv) pair, uint32 indices.
function texturedMeshGeometry(m) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(b64ToBuffer(m.v)), 3));
  g.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(b64ToBuffer(m.uv)), 2));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(b64ToBuffer(m.f)), 1));
  g.computeVertexNormals();
  return g;
}

const textureLoader = new THREE.TextureLoader();
const textureCache = new Map();
function getTexture(name) {
  if (!textureCache.has(name)) {
    const t = textureLoader.load(`/api/textures/${encodeURIComponent(name)}`);
    t.colorSpace = THREE.SRGBColorSpace;
    t.flipY = false; // MuJoCo already flips OBJ texcoords to image-row order
    t.anisotropy = renderer.capabilities.getMaxAnisotropy();
    textureCache.set(name, t);
  }
  return textureCache.get(name);
}

// Three's capsule/cylinder run along +Y; MuJoCo's run along +Z.
const Y_TO_Z = new THREE.Matrix4().makeRotationX(Math.PI / 2);

function primitiveGeometry(type, s) {
  switch (type) {
    case "sphere": return new THREE.SphereGeometry(s[0], 24, 16);
    case "ellipsoid": return new THREE.SphereGeometry(1, 24, 16).scale(s[0], s[1], s[2]);
    case "box": return new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
    case "capsule": return new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 20).applyMatrix4(Y_TO_Z);
    case "cylinder": return new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 28).applyMatrix4(Y_TO_Z);
    default: return null;
  }
}

const setQuat = (obj, q) => obj.quaternion.set(q[1], q[2], q[3], q[0]); // MuJoCo wxyz -> three xyzw

// poses: nbody-length array of [x, y, z, qw, qx, qy, qz] (export()'s "poses",
// and a skill run's recorded frames use the same per-body shape).
function applyPoses(bodies, poses) {
  for (let b = 0; b < bodies.length; b++) {
    const p = poses[b];
    bodies[b].position.set(p[0], p[1], p[2]);
    setQuat(bodies[b], p.slice(3));
  }
}

function buildRobot(data) {
  const root = new THREE.Group();
  const bodies = [];
  for (let b = 0; b < data.nbody; b++) {
    root.add(new THREE.Group());
    bodies.push(root.children[b]);
  }
  applyPoses(bodies, data.poses);

  const meshCache = new Map();
  for (const geom of data.geoms) {
    if (geom.type === "plane") {
      addFloor(root);
      continue;
    }
    let geometry;
    if (geom.tmesh !== undefined) {
      const key = `t${geom.tmesh}`;
      if (!meshCache.has(key)) meshCache.set(key, texturedMeshGeometry(data.tmeshes[String(geom.tmesh)]));
      geometry = meshCache.get(key);
    } else if (geom.type === "mesh") {
      if (!meshCache.has(geom.mesh)) meshCache.set(geom.mesh, meshGeometry(data.meshes[String(geom.mesh)]));
      geometry = meshCache.get(geom.mesh);
    } else {
      geometry = primitiveGeometry(geom.type, geom.size);
    }
    if (!geometry) continue;

    const [r, g, b, a] = geom.rgba;
    const material = new THREE.MeshStandardMaterial({
      color: new THREE.Color(r, g, b), roughness: 0.55, metalness: 0.1,
      transparent: a < 1, opacity: a,
      map: geom.tex ? getTexture(geom.tex) : null,
    });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(...geom.pos);
    setQuat(mesh, geom.quat);
    mesh.castShadow = mesh.receiveShadow = true;
    bodies[geom.body].add(mesh);
  }
  return { root, bodies };
}

function addFloor(root) {
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(20, 20),
    new THREE.MeshStandardMaterial({ color: 0x2a2e37, roughness: 0.95 }),
  );
  floor.receiveShadow = true;
  root.add(floor);
  const grid = new THREE.GridHelper(20, 80, 0x4a5163, 0x353a46);
  grid.rotation.x = Math.PI / 2; // GridHelper lies in XZ; MuJoCo floor is XY
  grid.position.z = 0.0005;
  root.add(grid);
}

// Frame the robot: bounding box of everything except the floor.
function frameRobot(root) {
  root.updateMatrixWorld(true); // not yet rendered, so world matrices are stale
  const box = new THREE.Box3();
  root.traverse((o) => {
    if (o.isMesh && !(o.geometry instanceof THREE.PlaneGeometry)) box.expandByObject(o);
  });
  const center = box.getCenter(new THREE.Vector3());
  const radius = Math.max(box.getSize(new THREE.Vector3()).length() / 2, 0.15);
  const dist = radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.1;
  const dir = new THREE.Vector3(1.0, -1.2, 0.7).normalize();
  homeView = { target: center.clone(), position: center.clone().addScaledVector(dir, dist) };

  sun.target.position.copy(center);
  const shadowCam = sun.shadow.camera;
  shadowCam.left = shadowCam.bottom = -radius * 2;
  shadowCam.right = shadowCam.top = radius * 2;
  shadowCam.updateProjectionMatrix();
  resetView();
}

function resetView() {
  if (!homeView) return;
  controls.target.copy(homeView.target);
  camera.position.copy(homeView.position);
  controls.update();
}
els.reset.addEventListener("click", resetView);

function disposeRobot() {
  if (!robotRoot) return;
  transform.detach();
  hideCtxMenu();
  uploadedBody = null;
  els.placementEditor.hidden = true;
  scene.remove(robotRoot);
  robotRoot.traverse((o) => {
    if (o.isMesh || o.isLine) { o.geometry.dispose(); o.material.dispose(); }
  });
  robotRoot = null;
  currentBodies = null;
  initialPoses = null;
}

// ------------------------------------------------------ skill playback
// A skill run returns a recorded pose trajectory (no live physics in the
// browser); this just steps through it on a timer, same shape as the
// static load's own poses so it reuses applyPoses().
let playTimer = null;

function stopPlayback() {
  if (playTimer !== null) { clearInterval(playTimer); playTimer = null; }
}

function playFrames(frames, fps, finished = null) {
  stopPlayback();
  if (!currentBodies || !frames.length) return;
  let i = 0;
  playTimer = setInterval(() => {
    applyPoses(currentBodies, frames[i]);
    i++;
    if (i >= frames.length) { stopPlayback(); if (finished) finished(); }
  }, 1000 / (fps || 20));
}

async function resetScene() {
  if (activeCommand || placementBusy) return;
  if (state.scene === "upload_bench" && hasSnapshot) {
    try {
      const res = await fetch("/api/bench/restore", { method: "POST" });
      if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
      hasSnapshot = false;
      await load();
      addChatMessage("system", "Scene reset to the table from before the robot's runs.");
    } catch (err) {
      addChatMessage("system", `Scene reset failed: ${err.message}`);
    }
    return;
  }
  stopPlayback();
  if (currentBodies && initialPoses) applyPoses(currentBodies, initialPoses);
  chainFrom = null;
  selectedOrigin = null; // a selected body now sits at its loaded pose; restore that on deselect
  addChatMessage("system", "Scene reset. The next command starts from the saved table.");
}
els.resetScene.addEventListener("click", resetScene);

// ------------------------------------------------------------------ chat
// The right panel has two modes sharing one input: "infer" (Start
// Inference) and "learn" (Learn new skill); each keeps its own log.
let panelMode = "infer";
const logFor = (mode) => (mode === "learn" ? els.learnLog : els.chatLog);

function addChatMessage(role, text, mode = panelMode) {
  const log = logFor(mode);
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function setChatBusy(busy, label = "Running skill…") {
  els.chatInput.disabled = busy;
  els.chatSend.disabled = busy;
  els.status.textContent = busy ? label : "Loaded";
}

// On the Upload bench a command goes to the coding agent (a Claude Code
// session watching the queue: llm_policy_maker/inference.py). Elsewhere it
// is matched to a scripted skill, as before.
els.chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const task = els.chatInput.value.trim();
  if (!task || !state.robot) return;
  const mode = panelMode;
  addChatMessage("user", task, mode);
  els.chatInput.value = "";
  if (state.scene === "upload_bench") { sendInference(task, mode); return; }
  if (mode === "learn") {
    addChatMessage("assistant", "Skills are learned on the Upload bench scene; switch to it first.", mode);
    return;
  }
  setChatBusy(true);
  try {
    const res = await fetch("/api/run_task", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scene: state.scene, robot: state.robot, task }),
    });
    if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
    const out = await res.json();
    if (!out.matched) {
      addChatMessage("assistant", out.reply);
    } else {
      addChatMessage("assistant", `${out.success ? "✅" : "⚠️"} ${out.reply}`);
      if (out.frames?.length) playFrames(out.frames, out.fps);
    }
  } catch (err) {
    addChatMessage("assistant", `Couldn't run that: ${err.message}`);
  } finally {
    setChatBusy(false);
  }
});

// ------------------------------------------------------------ inference
let activeCommand = null; // { id, seen } while a command is queued or running
// The last finished command in this chat. The next command continues from
// where it left the objects; Reset scene or any table reload clears it.
let chainFrom = null;
let hasSnapshot = false;
const INFER_POLL_MS = 1000;

// Who runs a command, chosen per panel with the switch under its header:
// "offline" (Inference only: the server runs a saved skill, no LLM),
// "claude_code" (a Claude Code session watching the queue) or "api" (the
// server, through the LLM connected in the sidebar; only when connected).
let llm = { connected: false }; // GET /api/llm; never holds the key
const AGENTS = ["offline", "claude_code", "api"];
const agentChoice = {
  infer: store.get("lpm.agent.infer") ?? (localStorage.getItem("lpm.offline") === "1" ? "offline" : "claude_code"),
  learn: store.get("lpm.agent.learn") ?? "claude_code",
};
function currentAgent(mode = panelMode) {
  let agent = AGENTS.includes(agentChoice[mode]) ? agentChoice[mode] : "claude_code";
  if (agent === "offline" && mode === "learn") agent = "claude_code";
  if (agent === "api" && !llm.connected) agent = "claude_code";
  return agent;
}
const apiLabel = () => `${llm.provider_label} · ${llm.model}`;

function syncAgentSwitch() {
  const agent = activeCommand?.agent ?? currentAgent();
  els.agentOffline.hidden = panelMode === "learn";
  els.agentApi.title = llm.connected ? `${apiLabel()} (billed; stops at $${llm.max_cost_usd})`
    : "Connect via API in the sidebar first";
  for (const input of els.agentSwitch.querySelectorAll("input")) {
    input.checked = input.value === agent;
    // Locked while a command runs; API only once connected.
    input.disabled = !!activeCommand || (input.value === "api" && !llm.connected);
  }
}
els.agentSwitch.addEventListener("change", (e) => {
  agentChoice[panelMode] = e.target.value;
  store.set(`lpm.agent.${panelMode}`, e.target.value);
  syncAgentSwitch();
  refreshWatcher();
});

const BUSY_LABEL = { offline: "Running offline…", claude_code: "Waiting for Claude Code…", api: "Running via API…" };

async function sendInference(text, mode) {
  const agent = currentAgent(mode);
  const offline = agent === "offline";
  setChatBusy(true, BUSY_LABEL[agent]);
  try {
    const res = await fetch("/api/inference/commands", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, robot: state.robot, scene: state.scene,
        mode: offline ? "offline" : mode, agent: offline ? "claude_code" : agent, continue_from: chainFrom }),
    });
    const out = await res.json();
    if (res.status === 409 && agent === "claude_code") {
      // No queuing: nothing is sent unless a Claude Code session is watching.
      addChatMessage("assistant", out.detail, mode);
      showWatcher(false);
      setChatBusy(false);
      return;
    }
    if (!res.ok) throw new Error(typeof out.detail === "string" ? out.detail : res.status);
    activeCommand = { id: out.id, seen: 0, mode, offline, agent };
    syncAgentSwitch();
    showWatcher(out.watcher);
    addChatMessage("system", offline ? "Running offline with the saved skills…"
      : agent === "api" ? `Sent to ${apiLabel()}. Billed per token; stops at $${llm.max_cost_usd}.`
      : "Sent to Claude Code.", mode);
    pollCommand(out.id);
  } catch (err) {
    addChatMessage("assistant", `Couldn't send that: ${err.message}`, mode);
    setChatBusy(false);
  }
}

async function pollCommand(id) {
  while (activeCommand?.id === id) {
    let cmd;
    try {
      const res = await fetch(`/api/inference/commands/${id}`);
      if (!res.ok) throw new Error(res.status);
      cmd = await res.json();
    } catch {
      await sleep(INFER_POLL_MS * 3);
      continue;
    }
    const mode = activeCommand.mode;
    for (const m of cmd.messages.slice(activeCommand.seen)) addChatMessage(m.role, m.text, mode);
    activeCommand.seen = cmd.messages.length;
    showWatcher(cmd.watcher);
    const p = cmd.progress;
    // A plan of saved skills (planner.py) reports which step is running.
    const step = p && p.steps ? ` step ${p.step} of ${p.steps}` : "";
    const spent = p && p.turns != null ? ` turn ${p.turns}, $${(p.cost_usd ?? 0).toFixed(2)}` : "";
    els.status.textContent = activeCommand.offline ? "Running offline…"
      : activeCommand.agent === "api" ? `API agent is working…${spent}${step ? `,${step}` : ""}`
      : cmd.status === "queued" ? "Waiting for Claude Code…" : `Claude Code is working…${step}`;
    if (cmd.status === "done" || cmd.status === "failed") {
      activeCommand = null;
      setChatBusy(false);
      syncAgentSwitch();
      if (cmd.saved_skill) loadSkills();
      await playCommand(cmd, mode);
      return;
    }
    await sleep(INFER_POLL_MS);
  }
}

async function playCommand(cmd, mode) {
  if (!cmd.result?.frames) return;
  const res = await fetch(`/api/inference/commands/${cmd.id}/frames`);
  if (!res.ok) return;
  const rec = await res.json();
  // Frames are per body index of the table as it was when the command was sent.
  const sameTable = currentBodies && rec.bodies.length === currentBodies.length
    && cmd.objects.length === bench.size && cmd.objects.every((o) => bench.has(o.iid));
  if (!sameTable) {
    addChatMessage("system", "The table changed since this command was sent, so the run can't be replayed here.", mode);
    return;
  }
  chainFrom = cmd.id;
  selectInstance(null);
  addChatMessage("system", "Playing the run… The next command continues from here; Reset scene puts the table back.", mode);
  playFrames(rec.frames, rec.fps);
}

function showWatcher(alive) {
  const agent = activeCommand?.agent ?? currentAgent();
  els.inferAgent.hidden = state.scene !== "upload_bench" || agent === "offline";
  if (agent === "api") {
    els.inferAgent.textContent = llm.connected ? `API: ${llm.provider_label}` : "API: not connected";
    els.inferAgent.title = llm.connected ? apiLabel() : "";
    els.inferAgent.classList.toggle("live", !!llm.connected);
    return;
  }
  els.inferAgent.title = "";
  els.inferAgent.textContent = alive ? "Claude Code: watching" : "Claude Code: not watching";
  els.inferAgent.classList.toggle("live", !!alive);
}

async function refreshWatcher() {
  if (els.inferPanel.hidden || state.scene !== "upload_bench" || activeCommand) return;
  if (currentAgent() !== "claude_code") { showWatcher(false); return; }
  try {
    const res = await fetch("/api/inference/watcher");
    if (res.ok) showWatcher((await res.json()).alive);
  } catch { /* server restarting */ }
}
setInterval(refreshWatcher, 3000);

// Skills are per robot: list only the selected robot's, by name; clicking a
// name opens its description.
async function loadSkills() {
  const robot = state.robot;
  const head = document.createElement("div");
  head.className = "skills-head";
  const empty = (text) => {
    const div = document.createElement("div");
    div.className = "skills-empty";
    div.textContent = text;
    return div;
  };
  if (!robot) {
    head.textContent = "Saved skills";
    els.skillList.replaceChildren(head, empty("Choose a robot to see its skills."));
    return;
  }
  try {
    const res = await fetch(`/api/skills?${new URLSearchParams({ robot })}`);
    if (!res.ok || robot !== state.robot) return;
    const skills = await res.json();
    const label = els.list.querySelector(`.dd-option[data-id="${CSS.escape(robot)}"] .name`)?.textContent;
    head.textContent = label ? `Saved skills · ${label}` : "Saved skills";
    const items = skills.map((s) => {
      const item = document.createElement("details");
      item.className = "skill";
      const name = document.createElement("summary");
      name.textContent = s.name;
      const doc = document.createElement("p");
      doc.className = "skill-doc";
      doc.textContent = s.doc + (s.accepts ? ` Only for objects with ${s.accepts}.` : "");
      const meta = document.createElement("div");
      meta.className = "skill-meta";
      const code = document.createElement("code");
      code.textContent = s.call;
      meta.append(code, ` · verified ${s.passed}/${s.trials}`);
      item.append(name, doc, meta);
      return item;
    });
    if (!items.length) items.push(empty("None yet for this robot. Describe a skill below, e.g. \"pick up the cube\"."));
    els.skillList.replaceChildren(head, ...items);
  } catch { /* server restarting */ }
}

// Learn new skill and Start Inference open the same right panel in their
// own mode; clicking the active one again closes it.
function setPanel(mode) {
  const open = mode !== null;
  els.inferPanel.hidden = !open;  // CSS slides it shut instead of display:none
  els.inferPanel.inert = !open;
  els.startInference.setAttribute("aria-expanded", String(mode === "infer"));
  els.learnSkill.setAttribute("aria-expanded", String(mode === "learn"));
  if (!open) return;
  panelMode = mode;
  const learn = mode === "learn";
  els.inferTitle.textContent = learn ? "Learn new skill" : "Inference";
  els.inferPanel.setAttribute("aria-label", learn ? "Learn new skill" : "Inference");
  els.chatLog.hidden = learn;
  els.learnLog.hidden = !learn;
  els.skillList.hidden = !learn;
  syncAgentSwitch();
  els.chatInput.placeholder = learn ? "Describe the skill to learn.." : "Type command..";
  if (learn) loadSkills();
  refreshWatcher();
  els.chatInput.focus({ preventScroll: true });
}
const panelOpen = (mode) => !els.inferPanel.hidden && panelMode === mode;
els.startInference.addEventListener("click", () => setPanel(panelOpen("infer") ? null : "infer"));
els.learnSkill.addEventListener("click", () => setPanel(panelOpen("learn") ? null : "learn"));
els.inferClose.addEventListener("click", () => {
  const opener = panelMode === "learn" ? els.learnSkill : els.startInference;
  setPanel(null);
  opener.focus();
});

// ---------------------------------------------------------------- UI
function showInfo(robot) {
  const i = robot.info;
  els.stats.innerHTML = "";
  for (const [k, v] of [["Bodies", i.nbody], ["Joints", i.njoint], ["qpos size", i.nq], ["Actuators", i.nu]]) {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    els.stats.append(dt, dd);
  }
  fillList(els.jointList, els.jointCount, i.joints);
  fillList(els.actList, els.actCount, i.actuators);
  els.info.hidden = false;
}

function fillList(ul, countEl, names) {
  ul.replaceChildren(...names.map((n) => Object.assign(document.createElement("li"), { textContent: n })));
  countEl.textContent = names.length;
}

const state = { scene: "empty", robot: null, selected: null }; // selected = bench instance id
const objectMeta = new Map();
// Bench instances in the loaded scene: iid -> {iid, object_id, name, body
// (MuJoCo body index), placement, settled}. Copies of one object are separate.
const bench = new Map();
const selectedEntry = () => (state.selected ? bench.get(state.selected) : null);

function placementValues() {
  const p = {};
  for (const [key, field] of Object.entries(placeFields)) {
    p[`${key}${["roll", "pitch", "yaw"].includes(key) ? "_deg" : "_mm"}`] = Number(field.value);
  }
  p.mass_g = els.placeMassOverride.checked ? Number(els.placeMass.value) : null;
  return p;
}

function autoMass() {
  const meta = objectMeta.get(selectedEntry()?.object_id);
  if (!meta) return;
  const mass = meta.mass_g * (Number(placeFields.size.value) / meta.longest_mm) ** 3;
  els.placeAutoMass.value = mass.toFixed(3);
  if (!els.placeMassOverride.checked) els.placeMass.value = mass.toFixed(3);
  els.placeMass.disabled = !els.placeMassOverride.checked;
}

function bounds() {
  uploadedBody.updateMatrixWorld(true);
  const box = new THREE.Box3();
  uploadedBody.traverse((item) => { if (item.isMesh) box.expandByObject(item); });
  return box;
}

function previewPlacement() {
  if (!uploadedBody || placementBusy) return;
  const p = placementValues();
  if (Object.values(p).some((v) => v !== null && !Number.isFinite(v))) return;
  uploadedBody.scale.setScalar(p.size_mm / loadedSize);
  uploadedBody.quaternion.setFromEuler(new THREE.Euler(
    THREE.MathUtils.degToRad(p.roll_deg), THREE.MathUtils.degToRad(p.pitch_deg),
    THREE.MathUtils.degToRad(p.yaw_deg), "ZYX"));
  const box = bounds();
  const center = box.getCenter(new THREE.Vector3());
  uploadedBody.position.x += p.x_mm / 1000 - center.x;
  uploadedBody.position.y += p.y_mm / 1000 - center.y;
  uploadedBody.position.z += .755 - box.min.z;
  autoMass();
  transform.updateMatrixWorld(true);
}

for (const field of Object.values(placeFields)) field.addEventListener("input", previewPlacement);
els.placeMassOverride.addEventListener("change", autoMass);

function setMode(mode) {
  transform.setMode(mode);
  transform.showX = true; transform.showY = true; transform.showZ = mode === "rotate";
  els.modeRotate.setAttribute("aria-pressed", String(mode === "rotate"));
  els.modeMove.setAttribute("aria-pressed", String(mode === "translate"));
}
els.modeRotate.addEventListener("click", () => setMode("rotate"));
els.modeMove.addEventListener("click", () => setMode("translate"));
setMode("rotate");

transform.addEventListener("objectChange", () => {
  if (!uploadedBody || placementBusy) return;
  const e = new THREE.Euler().setFromQuaternion(uploadedBody.quaternion, "ZYX");
  for (const [key, value] of [["roll", e.x], ["pitch", e.y], ["yaw", e.z]]) {
    placeFields[key].value = THREE.MathUtils.radToDeg(value).toFixed(2);
  }
  const center = bounds().getCenter(new THREE.Vector3());
  placeFields.x.value = (center.x * 1000).toFixed(2);
  placeFields.y.value = (center.y * 1000).toFixed(2);
  previewPlacement();
});

const pickRay = new THREE.Raycaster();
// The bench instance under the cursor, or null.
function pickInstance(event) {
  if (!currentBodies || !bench.size) return null;
  const rect = renderer.domElement.getBoundingClientRect();
  pickRay.setFromCamera(new THREE.Vector2(
    (event.clientX - rect.left) / rect.width * 2 - 1,
    -(event.clientY - rect.top) / rect.height * 2 + 1), camera);
  let best = null;
  for (const entry of bench.values()) {
    const hit = pickRay.intersectObject(currentBodies[entry.body], true)[0];
    if (hit && (!best || hit.distance < best.distance)) best = { entry, distance: hit.distance };
  }
  return best?.entry ?? null;
}

// Where the selected body was shown when it was selected. After a command's
// replay that is where the robot left it, not the loaded pose.
let selectedOrigin = null; // { iid, position, quaternion, scale }

// Put a body back where it was before selection (undo an unsaved preview).
function restoreBody(entry) {
  const group = currentBodies?.[entry.body];
  if (!group) return;
  if (selectedOrigin?.iid === entry.iid) {
    group.position.copy(selectedOrigin.position);
    group.quaternion.copy(selectedOrigin.quaternion);
    group.scale.copy(selectedOrigin.scale);
    return;
  }
  if (!initialPoses) return;
  group.scale.setScalar(1);
  const p = initialPoses[entry.body];
  group.position.set(p[0], p[1], p[2]);
  setQuat(group, p.slice(3));
}

els.objectClose.addEventListener("click", () => { if (!placementBusy) selectInstance(null); });

function selectInstance(iid) {
  const previous = selectedEntry();
  if (previous && previous.iid !== iid) { restoreBody(previous); selectedOrigin = null; }
  state.selected = iid;
  const entry = selectedEntry();
  uploadedBody = entry ? currentBodies[entry.body] : null;
  // Re-capture on a new selection or after a reload rebuilt the body.
  if (uploadedBody && (selectedOrigin?.iid !== iid || selectedOrigin.group !== uploadedBody)) {
    selectedOrigin = { iid, group: uploadedBody, position: uploadedBody.position.clone(),
                       quaternion: uploadedBody.quaternion.clone(), scale: uploadedBody.scale.clone() };
  }
  transform.detach();
  els.placementEditor.hidden = !entry;
  syncBenchHint();
  if (!entry) return;
  // Bench meshes are compiled at the placement's size, so preview scale is relative to it.
  loadedSize = entry.placement.size_mm;
  const p = entry.placement;
  for (const [key, value] of [["roll", p.roll_deg], ["pitch", p.pitch_deg], ["yaw", p.yaw_deg],
                               ["x", p.x_mm], ["y", p.y_mm], ["size", p.size_mm]]) {
    placeFields[key].value = value;
  }
  els.placeMassOverride.checked = p.mass_g !== null;
  autoMass();
  if (p.mass_g !== null) els.placeMass.value = p.mass_g;
  els.placementName.textContent = entry.name;
  els.placeStatus.textContent = "";
  transform.attach(uploadedBody);
}

let rightDown = null;
let leftDown = null;
renderer.domElement.addEventListener("pointerdown", (event) => {
  if (event.button === 2) rightDown = { x: event.clientX, y: event.clientY };
  // transform.axis is set while the cursor is over a gizmo handle.
  if (event.button !== 0 || placementBusy || transform.axis) return;
  const entry = pickInstance(event);
  if (entry) {
    leftDown = null;
    if (entry.iid !== state.selected) selectInstance(entry.iid);
  } else {
    leftDown = { x: event.clientX, y: event.clientY };
  }
});
// A still left-click on empty space (not an orbit drag) deselects.
renderer.domElement.addEventListener("pointerup", (event) => {
  if (event.button !== 0 || !leftDown) return;
  const still = Math.hypot(event.clientX - leftDown.x, event.clientY - leftDown.y) <= 5;
  leftDown = null;
  if (still && state.selected && !placementBusy) selectInstance(null);
});

// ---------------------------------------------- right-click: remove object
const ctxMenu = document.createElement("div");
ctxMenu.id = "ctx-menu";
ctxMenu.setAttribute("role", "menu");
ctxMenu.hidden = true;
document.body.appendChild(ctxMenu);
const hideCtxMenu = () => { ctxMenu.hidden = true; };

renderer.domElement.addEventListener("contextmenu", (event) => {
  event.preventDefault();
  // A right-drag pans the camera; only a still right-click opens the menu.
  const moved = rightDown && Math.hypot(event.clientX - rightDown.x, event.clientY - rightDown.y) > 5;
  rightDown = null;
  if (moved || placementBusy) return;
  const entry = pickInstance(event);
  if (!entry) { hideCtxMenu(); return; }
  const item = document.createElement("button");
  item.type = "button";
  item.setAttribute("role", "menuitem");
  item.textContent = `Remove ${entry.name}`;
  item.addEventListener("click", () => { hideCtxMenu(); removeInstance(entry); });
  ctxMenu.replaceChildren(item);
  ctxMenu.hidden = false;
  const { innerWidth: w, innerHeight: h } = window;
  const box = ctxMenu.getBoundingClientRect();
  ctxMenu.style.left = `${Math.min(event.clientX, w - box.width - 4)}px`;
  ctxMenu.style.top = `${Math.min(event.clientY, h - box.height - 4)}px`;
  item.focus();
});
document.addEventListener("pointerdown", (e) => { if (!ctxMenu.contains(e.target)) hideCtxMenu(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") hideCtxMenu(); });
renderer.domElement.addEventListener("wheel", hideCtxMenu, { passive: true });

async function removeInstance(entry) {
  const res = await fetch(`/api/bench/instances/${entry.iid}`, { method: "DELETE" });
  if (!res.ok) { els.uploadStatus.textContent = `Couldn't remove ${entry.name}: ${res.status}`; return; }
  if (state.selected === entry.iid) state.selected = null;
  await load();
}

async function addInstance(objectId) {
  const res = await fetch("/api/bench/instances", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ object_id: objectId }),
  });
  const out = await res.json();
  if (!res.ok) throw new Error(typeof out.detail === "string" ? out.detail : res.status);
  state.selected = out.iid;
  await load();
}

function syncBenchHint() {
  const n = bench.size;
  ddOf(els.objectList).querySelector(".dd-value").textContent =
    n ? `${n} on table` : "Table is empty";
}

els.placeDrop.addEventListener("click", async () => {
  const entry = selectedEntry();
  if (!entry || !uploadedBody || placementBusy) return;
  const placement = placementValues();
  if (Object.values(placement).some((v) => v !== null && !Number.isFinite(v))) {
    els.placeStatus.textContent = "Enter finite placement values."; return;
  }
  placementBusy = true;
  const token = ++dropToken;
  els.placeDrop.disabled = true;
  transform.detach();
  els.placeStatus.textContent = bench.size > 1 ? "Settling all objects…" : "Running gravity settle…";
  try {
    const res = await fetch(`/api/bench/instances/${entry.iid}/drop`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ robot: state.robot, placement, continue_from: chainFrom }),
    });
    const out = await res.json();
    if (token !== dropToken) return;
    if (!res.ok) throw new Error(JSON.stringify(out.detail));
    const report = out.settle_report;
    const fell = (report.fell_off_table || []).map((iid) => bench.get(iid)?.name ?? iid);
    const moving = (report.still_moving || []).map((iid) => bench.get(iid)?.name ?? iid);
    // Plausibility warnings (llm_policy_maker/sanity.py): density, payload, reach.
    const warn = (out.warnings || []).map((w) => ` · ⚠ ${w}`).join("");
    els.placeStatus.textContent = `${out.status} · ${report.sim_seconds.toFixed(2)} s · robot touched: ${report.robot_touched ? "yes" : "no"}${report.contacting_geoms.length ? ` · ${report.contacting_geoms.join(", ")}` : ""}${fell.length ? ` · fell: ${fell.join(", ")}` : ""}${moving.length ? ` · still moving: ${moving.join(", ")}` : ""}${warn}${out.chain_note ? ` · ${out.chain_note}` : ""}`;
    playFrames(out.frames, out.fps, async () => {
      if (out.status === "settled") {
        // Reload the compiled visual scale and saved free-joint pose.
        await load();
        els.placeStatus.textContent = `settled · ${report.sim_seconds.toFixed(2)} s · robot touched: ${report.robot_touched ? "yes" : "no"}${warn}${out.chain_note ? ` · ${out.chain_note}` : ""}`;
      } else {
        transform.attach(uploadedBody);
      }
      placementBusy = false;
      els.placeDrop.disabled = false;
    });
  } catch (err) {
    els.placeStatus.textContent = `Drop failed: ${err.message}`;
    placementBusy = false;
    els.placeDrop.disabled = false;
    transform.attach(uploadedBody);
  }
});

els.placeReset.addEventListener("click", async () => {
  if (!state.selected || placementBusy) return;
  const res = await fetch(`/api/bench/instances/${state.selected}/reset`, { method: "POST" });
  if (!res.ok) { els.placeStatus.textContent = `Reset failed: ${res.status}`; return; }
  await load();
  els.placeStatus.textContent = "Reset to upright.";
});

async function refreshObjects() {
  const res = await fetch("/api/objects");
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  const objects = await res.json();
  objectMeta.clear();
  for (const meta of objects) objectMeta.set(meta.id, meta);
  // Picking an object adds a copy to the table; failed uploads can't be placed.
  fillDropdown(els.objectList, objects.filter((m) => m.placeable).map((m) => ({ id: m.id, label: m.name })),
    "object", async (id) => {
      try { await addInstance(id); } catch (err) { els.uploadStatus.textContent = `Couldn't add object: ${err.message}`; }
    }, deleteObject);
  syncBenchHint();
}

// Delete an uploaded object from the library (and every copy on the table).
// Two-step inline confirm instead of window.confirm: the first click arms the
// button ("Delete?"), a second click within 4 s deletes.
const DELETE_ARM_MS = 4000;

function deleteButton(item, onDelete) {
  const del = document.createElement("button");
  del.type = "button";
  del.className = "dd-delete";
  del.setAttribute("aria-label", `Delete ${item.label}`);
  del.title = `Delete ${item.label}`;
  const idle = () => {
    del.classList.remove("armed");
    del.textContent = "";
    del.setAttribute("aria-label", `Delete ${item.label}`);
  };
  idle();
  let timer = null;
  del.addEventListener("click", async (e) => {
    e.stopPropagation();
    if (!del.classList.contains("armed")) {
      del.classList.add("armed");
      del.textContent = "Delete?";
      del.setAttribute("aria-label", `Confirm delete ${item.label}`);
      timer = setTimeout(idle, DELETE_ARM_MS);
      return;
    }
    clearTimeout(timer);
    del.disabled = true;
    await onDelete(item.id, item.label);
  });
  del.addEventListener("blur", () => { clearTimeout(timer); idle(); });
  return del;
}

async function deleteObject(id, name) {
  try {
    const res = await fetch(`/api/objects/${id}`, { method: "DELETE" });
    const out = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(typeof out.detail === "string" ? out.detail : res.status);
    thumbCache.delete(id);
    const hadCopies = [...bench.values()].some((entry) => entry.object_id === id);
    if (hadCopies) {
      if (state.selected && bench.get(state.selected)?.object_id === id) state.selected = null;
      await load();
    }
    await refreshObjects();
    els.uploadStatus.textContent = `Deleted ${name}.`;
  } catch (err) {
    els.uploadStatus.textContent = `Couldn't delete ${name}: ${err.message}`;
    await refreshObjects().catch(() => {});
  }
}

// ------------------------------------------------------ Connect via API
// The key goes to the server once (POST /api/llm/connect), which checks it
// with a free call and keeps it in memory only; the browser never stores it.
let llmOptions = null;

function renderLlm() {
  const on = !!llm.connected;
  els.apiValue.textContent = on ? apiLabel() : "Not connected";
  els.apiDot.classList.toggle("live", on);
  els.apiConnected.hidden = !on;
  els.apiForm.hidden = on;
  if (on) {
    els.apiSummary.textContent = `${apiLabel()} · effort ${llm.effort} · stops at $${llm.max_cost_usd} per command`
      + (llm.key_hint ? ` · key ${llm.key_hint}` : "");
  }
  syncAgentSwitch();
  showWatcher(false);
  refreshWatcher();
}

function providerOptions() {
  return llmOptions?.providers.find((p) => p.id === els.apiProvider.value);
}

// Show the key or AWS fields and list this provider's models (the server
// knows each one's price, which the cost cap uses).
function syncProviderFields() {
  const aws = els.apiProvider.value === "bedrock";
  els.apiKeyField.hidden = aws;
  els.apiAwsFields.hidden = !aws;
  const p = providerOptions();
  els.apiModel.replaceChildren(...(p?.models ?? []).map((m) =>
    Object.assign(document.createElement("option"), { value: m.id, textContent: m.label })));
  if (p) els.apiModel.value = p.default_model;
  els.apiSubmit.disabled = !p;
}

async function loadLlm() {
  try {
    const res = await fetch("/api/llm");
    if (!res.ok) throw new Error(`error ${res.status}`);
    const out = await res.json();
    if (!llmOptions) {
      llmOptions = out.options;
      els.apiCap.value = llmOptions.default_max_cost_usd;
      syncProviderFields();
    }
    delete out.options;
    llm = out;
    renderLlm();
  } catch {
    if (!llmOptions) {
      syncProviderFields();
      els.apiStatus.textContent = "The server doesn't offer Connect via API yet: restart the app, then reload this page.";
    }
  }
}

els.apiToggle.addEventListener("click", () => {
  const open = els.apiPanel.hidden;
  closeDropdowns();
  els.apiPanel.hidden = !open;
  els.apiToggle.setAttribute("aria-expanded", String(open));
  if (open) loadLlm();
});
els.apiProvider.addEventListener("change", () => { syncProviderFields(); if (llmOptions) els.apiStatus.textContent = ""; });

els.apiForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const num = (el) => (el.value === "" ? null : Number(el.value));
  const body = { provider: els.apiProvider.value, model: els.apiModel.value, effort: els.apiEffort.value,
    max_cost_usd: num(els.apiCap) };
  if (body.provider === "bedrock") {
    Object.assign(body, { aws_access_key_id: els.apiAwsId.value, aws_secret_access_key: els.apiAwsSecret.value,
      aws_session_token: els.apiAwsToken.value, aws_region: els.apiAwsRegion.value, aws_profile: els.apiAwsProfile.value });
  } else {
    body.api_key = els.apiKey.value;
  }
  els.apiSubmit.disabled = true;
  els.apiStatus.textContent = "Checking the credentials…";
  try {
    const res = await fetch("/api/llm/connect", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const out = await res.json();
    if (!res.ok) throw new Error(typeof out.detail === "string" ? out.detail : `error ${res.status}`);
    // Clear the secrets from the page once the server holds them.
    for (const el of [els.apiKey, els.apiAwsId, els.apiAwsSecret, els.apiAwsToken]) el.value = "";
    llm = out;
    els.apiStatus.textContent = "Connected. Pick API in the Inference or Learn panel to use it.";
    renderLlm();
  } catch (err) {
    els.apiStatus.textContent = `Couldn't connect: ${err.message}`;
  } finally {
    els.apiSubmit.disabled = false;
  }
});

els.apiDisconnect.addEventListener("click", async () => {
  try {
    const res = await fetch("/api/llm/disconnect", { method: "POST" });
    if (res.ok) llm = await res.json();
  } catch { /* server gone: it forgot the key anyway */ llm = { connected: false }; }
  els.apiStatus.textContent = "Disconnected. The server no longer holds the key.";
  renderLlm();
});

els.importToggle.addEventListener("click", () => {
  const open = els.uploadForm.hidden;
  closeDropdowns();
  els.uploadForm.hidden = !open;
  els.importToggle.setAttribute("aria-expanded", String(open));
});

els.uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = new FormData();
  body.append("file", els.uploadFile.files[0]);
  body.append("name", els.uploadName.value);
  body.append("longest_dimension_mm", els.uploadSize.value);
  body.append("mass_g", els.uploadMass.value);
  els.uploadSubmit.disabled = true;
  importBusy = true;
  els.importToggle.disabled = true;
  els.uploadForm.hidden = true;
  els.importToggle.setAttribute("aria-expanded", "false");
  try {
    const result = await runUploadJob(body);
    await refreshObjects();
    els.uploadForm.reset();
    showUploadDone(!result.placeable ? "Load or decomposition failed; object was not placed."
      : result.cache_hit ? "Already imported — added another copy to the table." : "Imported and added to the table.", result.placeable);
    if (result.placeable) await addInstance(result.object_id);
  } catch (err) {
    showUploadDone(`Import failed: ${err.message}`, false);
    els.uploadForm.hidden = false; // keep the entered values for a retry
    els.importToggle.setAttribute("aria-expanded", "true");
  } finally {
    els.uploadSubmit.disabled = false;
    importBusy = false;
    els.importToggle.disabled = state.scene !== "upload_bench";
  }
});

// ------------------------------------------------------- import progress
// Bytes go up with XHR (fetch has no upload progress), then the server runs
// the pipeline as a background job that this polls for its current stage.
const IMPORT_STEPS = [
  ["upload", "Uploading file"],
  ["load", "Reading mesh"],
  ["decomposition", "Building collision shape"],
  ["geometry", "Checking fit"],
  ["checks", "Physics checks"],
];
const STAGE_STEP = { queued: "load", load: "load", decomposition: "decomposition",
                     geometry: "geometry", cavity: "checks", physics: "checks", interaction: "checks" };

function renderImportProgress(step, detail, fraction = null) {
  const idx = IMPORT_STEPS.findIndex(([k]) => k === step);
  const wrap = document.createElement("div");
  wrap.className = "import-progress";
  const bar = document.createElement("div");
  bar.className = `import-bar${fraction === null ? " indeterminate" : ""}`;
  const fill = document.createElement("span");
  if (fraction !== null) fill.style.width = `${Math.round(fraction * 100)}%`;
  bar.appendChild(fill);
  const list = document.createElement("ol");
  IMPORT_STEPS.forEach(([, label], i) => {
    const li = document.createElement("li");
    li.className = i < idx ? "done" : i === idx ? "active" : "";
    li.textContent = label;
    if (i === idx && detail) {
      const d = document.createElement("span");
      d.className = "step-detail";
      d.textContent = detail;
      li.appendChild(d);
    }
    list.appendChild(li);
  });
  wrap.append(bar, list);
  els.uploadStatus.replaceChildren(wrap);
}

function showUploadDone(text, ok) {
  const p = document.createElement("p");
  p.className = ok ? "import-ok" : "import-fail";
  p.textContent = text;
  els.uploadStatus.replaceChildren(p);
}

function postWithProgress(url, body, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      const out = xhr.response || {};
      if (xhr.status >= 200 && xhr.status < 300) resolve(out);
      else reject(new Error(typeof out.detail === "string" ? out.detail : `${xhr.status} ${JSON.stringify(out.detail ?? "")}`));
    };
    xhr.onerror = () => reject(new Error("network error"));
    xhr.send(body);
  });
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function runUploadJob(body) {
  renderImportProgress("upload", "0%", 0);
  const { job_id } = await postWithProgress("/api/upload_jobs", body,
    (f) => renderImportProgress("upload", `${Math.round(f * 100)}%`, f));
  for (;;) {
    const res = await fetch(`/api/upload_jobs/${job_id}`);
    if (!res.ok) throw new Error(`lost track of the import (${res.status})`);
    const job = await res.json();
    if (job.done) {
      if (job.error) throw new Error(job.error);
      return job.result;
    }
    const step = STAGE_STEP[job.stage] || "load";
    const detail = step === "decomposition"
      ? `${Math.round(job.stage_elapsed_s)} s · complex meshes can take a few minutes`
      : `${Math.round(job.stage_elapsed_s)} s`;
    renderImportProgress(step, detail);
    await sleep(700);
  }
}

let loadToken = 0;
let lastLoadKey = null; // scene|robot of the last load; same pair -> keep the camera
async function load() {
  ++dropToken;
  placementBusy = false;
  els.placeDrop.disabled = false;
  stopPlayback();
  if (!state.robot) {
    els.overlay.textContent = "Choose a robot to load it.";
    return;
  }
  const token = ++loadToken;
  els.status.textContent = "Loading…";
  els.overlay.textContent = "Building MuJoCo scene…";
  els.overlay.hidden = false;
  try {
    const q = new URLSearchParams({ scene: state.scene, robot: state.robot });
    if (state.scene === "upload_bench") q.set("bench_layout", "true");
    const res = await fetch(`/api/load?${q}`);
    if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
    const loaded = await res.json();
    if (token !== loadToken) return; // a newer selection superseded this one
    if (state.scene === "upload_bench") {
      const benchRes = await fetch("/api/bench");
      if (!benchRes.ok) throw new Error(`${benchRes.status} ${await benchRes.text()}`);
      hasSnapshot = (await benchRes.json()).has_snapshot;
    }
    if (token !== loadToken) return;
    stopPlayback();
    chainFrom = null; // the view shows the saved table again
    const keepView = robotRoot && lastLoadKey === `${state.scene}|${state.robot}`;
    disposeRobot();
    const built = buildRobot(loaded.scene);
    robotRoot = built.root;
    currentBodies = built.bodies;
    initialPoses = loaded.scene.poses;
    bench.clear();
    for (const entry of loaded.bench || []) bench.set(entry.iid, entry);
    if (!bench.has(state.selected)) state.selected = null;
    selectInstance(state.selected);
    scene.add(robotRoot);
    if (keepView) {
      robotRoot.updateMatrixWorld(true);
    } else {
      frameRobot(robotRoot);
    }
    lastLoadKey = `${state.scene}|${state.robot}`;
    showInfo(loaded);
    els.overlay.hidden = true;
    els.sceneLabel.textContent = loaded.label;
    els.sceneLabel.hidden = false;
    els.reset.disabled = false;
    els.resetScene.disabled = false;
    els.status.textContent = activeCommand ? els.status.textContent : "Loaded";
    if (!keepView) {
      els.chatLog.replaceChildren();
      addChatMessage("system", `Loaded ${loaded.label}.`);
    }
  } catch (err) {
    if (token !== loadToken) return;
    els.overlay.textContent = `Couldn't load: ${err.message}`;
    els.status.textContent = "Load failed";
  }
}

// ------------------------------------------------------------ dropdowns
// Robot / Scene / Object selectors: a trigger button that opens a listbox
// of options. The trigger's second line shows the current choice.
const ddOf = (menu) => menu.closest(".dd");

function closeDropdowns(except = null) {
  for (const dd of document.querySelectorAll(".dd")) {
    if (dd === except) continue;
    dd.querySelector(".dd-menu").hidden = true;
    dd.querySelector(".dd-trigger").setAttribute("aria-expanded", "false");
  }
}

// onPick, if given, makes the dropdown an action list (Object: add a copy)
// rather than a single-choice selector.
function fillDropdown(menu, items, key, onPick = null, onDelete = null) {
  thumbObservers.get(menu)?.disconnect();
  menu.replaceChildren();
  if (key === "object" && items.length) menu.appendChild(makeSearch(menu));
  for (const item of items) {
    const b = document.createElement("button");
    b.className = "dd-option";
    b.type = "button";
    b.setAttribute("role", "option");
    b.dataset.id = item.id;
    b.innerHTML = key === "object"
      ? `<span class="thumb" aria-hidden="true"><img alt="" draggable="false" /></span><span class="name"></span>`
      : `<span class="name"></span>`;
    b.querySelector(".name").textContent = item.label;
    if (key === "object") thumbObserver(menu).observe(b);
    b.addEventListener("click", () => {
      closeDropdowns();
      if (onPick) onPick(item.id); else select(menu, key, item.id || null);
    });
    if (onDelete) {
      // A button can't contain a button: the option and its delete control are siblings.
      const row = document.createElement("div");
      row.className = "dd-row";
      row.append(b, deleteButton(item, onDelete));
      menu.appendChild(row);
    } else {
      menu.appendChild(b);
    }
  }
  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "dd-empty";
    empty.textContent = "No objects yet. Import one below.";
    menu.appendChild(empty);
  }
  if (!onPick) syncDropdown(menu, key);
}

// ------------------------------------------------------------ object thumbnails
// Each Object option shows a small render of the uploaded GLB. Thumbnails
// are drawn in the browser by one offscreen three.js renderer, one at a time,
// only once an option scrolls into view; object ids are content hashes, so a
// thumbnail is cached for the page's lifetime.
const THUMB_PX = 128;
const thumbCache = new Map(); // object id -> Promise<data URL | null>
let thumbQueue = Promise.resolve();
let thumbKit = null;

function thumbSetup() {
  if (thumbKit) return thumbKit;
  const r = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  r.setPixelRatio(1);
  r.setSize(THUMB_PX, THUMB_PX, false);
  r.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x3a4152, 2.0));
  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(2, 4, 3);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xffffff, 0.6);
  fill.position.set(-3, 1, -2);
  scene.add(fill);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
  thumbKit = { r, scene, camera, loader: new GLTFLoader() };
  return thumbKit;
}

function disposeTree(root) {
  root.traverse((o) => {
    o.geometry?.dispose();
    for (const m of [].concat(o.material || [])) {
      for (const v of Object.values(m)) if (v?.isTexture) v.dispose();
      m.dispose();
    }
  });
}

async function renderThumb(id) {
  const { r, scene, camera, loader } = thumbSetup();
  const gltf = await loader.loadAsync(`/api/objects/${id}/model.glb`);
  const root = gltf.scene;
  try {
    const sphere = new THREE.Box3().setFromObject(root).getBoundingSphere(new THREE.Sphere());
    if (!(sphere.radius > 0) || !Number.isFinite(sphere.radius)) return null;
    root.position.sub(sphere.center);
    scene.add(root);
    // glTF is Y-up: look from front-right, slightly above.
    const dist = (sphere.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2))) * 1.02;
    camera.position.set(1, 0.75, 1.3).normalize().multiplyScalar(dist);
    camera.near = dist / 100;
    camera.far = dist * 10;
    camera.lookAt(0, 0, 0);
    camera.updateProjectionMatrix();
    r.render(scene, camera);
    return r.domElement.toDataURL("image/png");
  } finally {
    scene.remove(root);
    disposeTree(root);
  }
}

function objectThumb(id) {
  if (!thumbCache.has(id)) {
    const job = thumbQueue.then(() => renderThumb(id)).catch(() => null);
    thumbQueue = job;
    thumbCache.set(id, job);
  }
  return thumbCache.get(id);
}

// One observer per menu: fill an option's thumbnail when it first scrolls into view.
const thumbObservers = new WeakMap();
function thumbObserver(menu) {
  let obs = thumbObservers.get(menu);
  if (!obs) {
    obs = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        obs.unobserve(e.target);
        const holder = e.target.querySelector(".thumb");
        objectThumb(e.target.dataset.id).then((url) => {
          if (url) { holder.querySelector("img").src = url; holder.classList.add("ready"); }
          else holder.classList.add("missing");
        });
      }
    }, { root: menu, rootMargin: "120px 0px" });
    thumbObservers.set(menu, obs);
  }
  return obs;
}

// Type-to-filter box for long lists. Enter picks the first match.
function makeSearch(menu) {
  const input = document.createElement("input");
  input.type = "search";
  input.className = "dd-search";
  input.placeholder = "Search objects…";
  input.setAttribute("aria-label", "Search objects");
  input.autocomplete = "off";
  const none = document.createElement("p");
  none.className = "dd-empty";
  none.textContent = "No matches.";
  none.hidden = true;
  input.addEventListener("input", () => {
    const q = input.value.trim().toLowerCase();
    let shown = 0;
    for (const b of menu.querySelectorAll(".dd-option")) {
      const hide = !!q && !b.textContent.toLowerCase().includes(q);
      b.hidden = hide;
      const row = b.closest(".dd-row");
      if (row) row.hidden = hide;
      if (!hide) shown++;
    }
    none.hidden = shown > 0;
  });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      menu.querySelector(".dd-option:not([hidden])")?.click();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      menu.querySelector(".dd-option:not([hidden])")?.focus();
    }
  });
  queueMicrotask(() => menu.appendChild(none));
  return input;
}

function syncDropdown(menu, key) {
  const id = state[key] ?? "";
  let label = "";
  for (const b of menu.children) {
    const on = b.dataset.id === id;
    b.setAttribute("aria-selected", String(on));
    if (on) label = b.querySelector(".name").textContent;
  }
  ddOf(menu).querySelector(".dd-value").textContent = label || "None selected";
}

for (const dd of document.querySelectorAll(".dd")) {
  const trigger = dd.querySelector(".dd-trigger");
  trigger.addEventListener("click", () => {
    const menu = dd.querySelector(".dd-menu");
    const open = menu.hidden;
    closeDropdowns(dd);
    menu.hidden = !open;
    trigger.setAttribute("aria-expanded", String(open));
    const search = menu.querySelector(".dd-search");
    if (open && search) {
      search.value = "";
      search.dispatchEvent(new Event("input"));
      search.focus();
    }
  });
}
document.addEventListener("click", (e) => { if (!e.target.closest(".dd")) closeDropdowns(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDropdowns(); });

// Objects only load on the Upload bench scene, so the object selector and
// import are disabled elsewhere.
function syncSceneUi() {
  const onBench = state.scene === "upload_bench";
  els.uploadSection.hidden = !onBench;
  els.inferAgent.hidden = !onBench;
  ddOf(els.objectList).querySelector(".dd-trigger").disabled = !onBench;
  els.importToggle.disabled = !onBench || importBusy;
  els.selectorHint.hidden = onBench;
  syncBenchHint();
  if (!onBench) {
    closeDropdowns();
    els.uploadForm.hidden = true;
    els.importToggle.setAttribute("aria-expanded", "false");
  }
}

function select(menu, key, id) {
  state[key] = id;
  store.set(`lpm.${key}`, id);
  syncDropdown(menu, key);
  if (key === "scene") { bench.clear(); state.selected = null; }
  if (key === "robot" && panelOpen("learn")) loadSkills();
  syncSceneUi();
  load();
}

async function init() {
  let scenes, robots;
  try {
    [scenes, robots] = await Promise.all([
      fetch("/api/scenes").then((r) => r.json()),
      fetch("/api/robots").then((r) => r.json()),
    ]);
  } catch (err) {
    els.overlay.textContent = `Couldn't reach the server: ${err.message}`;
    return;
  }
  const savedScene = store.get("lpm.scene");
  const savedRobot = store.get("lpm.robot");
  if (scenes.some((s) => s.id === savedScene)) state.scene = savedScene;
  if (robots.some((r) => r.id === savedRobot)) state.robot = savedRobot;
  fillDropdown(els.sceneList, scenes, "scene");
  fillDropdown(els.list, robots, "robot");
  try { await refreshObjects(); } catch (err) { els.uploadStatus.textContent = `Couldn't list objects: ${err.message}`; }
  syncSceneUi();
  load();
  loadLlm();
}

init();
