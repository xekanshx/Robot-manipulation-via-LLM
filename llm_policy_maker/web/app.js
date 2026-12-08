// LLM as Policy Maker: robot picker + three.js view of the MuJoCo scene.
// The server builds and compiles the MuJoCo model, then sends its geoms,
// meshes and body poses (format: server/scene_export.py). This file only
// draws that data.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";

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
  uploadSubmit: $("upload-submit"), uploadStatus: $("upload-status"), savedObjects: $("saved-objects"),
  qaSection: $("qa-section"), qaOverall: $("qa-overall"), qaList: $("qa-list"), qaNote: $("qa-note"),
  chatSection: $("chat-section"),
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
let dropToken = 0;

function resize() {
  const { clientWidth: w, clientHeight: h } = els.viewport;
  renderer.setSize(w, h);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();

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

function resetScene() {
  stopPlayback();
  if (currentBodies && initialPoses) applyPoses(currentBodies, initialPoses);
  addChatMessage("system", "Scene reset.");
}
els.resetScene.addEventListener("click", resetScene);

// ------------------------------------------------------------------ chat
function addChatMessage(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  els.chatLog.appendChild(div);
  els.chatLog.scrollTop = els.chatLog.scrollHeight;
}

function setChatBusy(busy) {
  els.chatInput.disabled = busy;
  els.chatSend.disabled = busy;
  els.status.textContent = busy ? "Running skill…" : "Loaded";
}

els.chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const task = els.chatInput.value.trim();
  if (!task || !state.robot) return;
  addChatMessage("user", task);
  els.chatInput.value = "";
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

const state = { scene: "empty", robot: null, object: null };
const objectMeta = new Map();

function placementValues() {
  const p = {};
  for (const [key, field] of Object.entries(placeFields)) {
    p[`${key}${["roll", "pitch", "yaw"].includes(key) ? "_deg" : "_mm"}`] = Number(field.value);
  }
  p.mass_g = els.placeMassOverride.checked ? Number(els.placeMass.value) : null;
  return p;
}

function autoMass() {
  const meta = objectMeta.get(state.object);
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
renderer.domElement.addEventListener("pointerdown", (event) => {
  if (!uploadedBody || placementBusy) return;
  const rect = renderer.domElement.getBoundingClientRect();
  pickRay.setFromCamera(new THREE.Vector2(
    (event.clientX - rect.left) / rect.width * 2 - 1,
    -(event.clientY - rect.top) / rect.height * 2 + 1), camera);
  if (pickRay.intersectObject(uploadedBody, true).length) transform.attach(uploadedBody);
});

els.placeDrop.addEventListener("click", async () => {
  if (!state.object || !uploadedBody || placementBusy) return;
  const placement = placementValues();
  if (Object.values(placement).some((v) => v !== null && !Number.isFinite(v))) {
    els.placeStatus.textContent = "Enter finite placement values."; return;
  }
  placementBusy = true;
  const token = ++dropToken;
  const objectId = state.object;
  els.placeDrop.disabled = true;
  transform.detach();
  els.placeStatus.textContent = "Running gravity settle…";
  try {
    const res = await fetch(`/api/objects/${objectId}/drop`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scene: state.scene, robot: state.robot, placement }),
    });
    const out = await res.json();
    if (token !== dropToken) return;
    if (!res.ok) throw new Error(JSON.stringify(out.detail));
    const report = out.settle_report;
    els.placeStatus.textContent = `${out.status} · ${report.sim_seconds.toFixed(2)} s · robot touched: ${report.robot_touched ? "yes" : "no"}${report.contacting_geoms.length ? ` · ${report.contacting_geoms.join(", ")}` : ""}`;
    playFrames(out.frames, out.fps, async () => {
      if (out.status === "settled") {
        // Reload the compiled visual scale and saved free-joint pose.
        await load();
        els.placeStatus.textContent = `settled · ${report.sim_seconds.toFixed(2)} s · robot touched: ${report.robot_touched ? "yes" : "no"}`;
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
  if (!state.object || placementBusy) return;
  const res = await fetch(`/api/objects/${state.object}/placement`, { method: "DELETE" });
  if (!res.ok) { els.placeStatus.textContent = `Reset failed: ${res.status}`; return; }
  await load();
  els.placeStatus.textContent = "Reset to upright.";
});

function showQa(meta) {
  els.qaSection.hidden = !meta;
  if (!meta) return;
  els.qaOverall.textContent = `Overall: ${meta.qa.status.toUpperCase()} · ${meta.piece_count} collision piece(s)`;
  els.qaOverall.className = `qa-${meta.qa.status}`;
  els.qaList.replaceChildren();
  for (const key of ["load", "decomposition", "geometry", "cavity", "physics", "interaction"]) {
    const item = document.createElement("li");
    const result = meta.qa.categories[key];
    item.className = `qa-${result.status}`;
    item.textContent = `${key}: ${result.status.toUpperCase()} — ${result.detail}`;
    els.qaList.appendChild(item);
  }
  els.qaNote.textContent = (meta.qa.notes || []).join(" ");
}

async function refreshObjects() {
  const res = await fetch("/api/objects");
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  const objects = await res.json();
  objectMeta.clear();
  els.savedObjects.replaceChildren(new Option("Clean table", ""));
  for (const meta of objects) {
    objectMeta.set(meta.id, meta);
    els.savedObjects.add(new Option(meta.name, meta.id));
  }
  if (state.object && !objectMeta.has(state.object)) state.object = null;
  els.savedObjects.value = state.object || "";
  showQa(state.object ? objectMeta.get(state.object) : null);
}

els.savedObjects.addEventListener("change", () => {
  state.object = els.savedObjects.value || null;
  showQa(state.object ? objectMeta.get(state.object) : null);
  load();
});

els.uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = new FormData();
  body.append("file", els.uploadFile.files[0]);
  body.append("name", els.uploadName.value);
  body.append("longest_dimension_mm", els.uploadSize.value);
  body.append("mass_g", els.uploadMass.value);
  els.uploadSubmit.disabled = true;
  els.uploadStatus.textContent = "Generating collision pieces and checking QA…";
  try {
    const res = await fetch("/api/upload", { method: "POST", body });
    const result = await res.json();
    if (!res.ok) throw new Error(typeof result.detail === "string" ? result.detail : JSON.stringify(result.detail));
    await refreshObjects();
    state.object = result.object_id;
    els.savedObjects.value = state.object;
    showQa(objectMeta.get(state.object));
    els.uploadStatus.textContent = !result.placeable ? "Load or decomposition failed; object was not placed."
      : result.cache_hit ? "Reused saved object." : "Upload checked.";
    load();
  } catch (err) {
    els.uploadStatus.textContent = `Upload failed: ${err.message}`;
  } finally {
    els.uploadSubmit.disabled = false;
  }
});
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
};

let loadToken = 0;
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
    if (state.scene === "upload_bench" && state.object && objectMeta.get(state.object)?.placeable) {
      q.set("object", state.object);
    }
    const res = await fetch(`/api/load?${q}`);
    if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
    const loaded = await res.json();
    if (token !== loadToken) return; // a newer selection superseded this one
    stopPlayback();
    disposeRobot();
    const built = buildRobot(loaded.scene);
    robotRoot = built.root;
    currentBodies = built.bodies;
    initialPoses = loaded.scene.poses;
    if (loaded.object_body !== null) {
      const placementResponse = await fetch(`/api/objects/${loaded.object_id}/placement`);
      if (!placementResponse.ok) throw new Error(`placement ${placementResponse.status}`);
      const saved = await placementResponse.json();
      if (token !== loadToken) return;
      uploadedBody = currentBodies[loaded.object_body];
      loadedSize = saved.settled ? saved.placement.size_mm : objectMeta.get(loaded.object_id).longest_mm;
      const p = saved.placement;
      for (const [key, value] of [["roll", p.roll_deg], ["pitch", p.pitch_deg], ["yaw", p.yaw_deg],
                                   ["x", p.x_mm], ["y", p.y_mm], ["size", p.size_mm]]) {
        placeFields[key].value = value;
      }
      els.placeMassOverride.checked = p.mass_g !== null;
      autoMass();
      if (p.mass_g !== null) els.placeMass.value = p.mass_g;
      els.placementEditor.hidden = false;
      transform.attach(uploadedBody);
      els.placeStatus.textContent = saved.status === "settled" ? "Saved settled pose loaded." : "Upright default loaded.";
    }
    scene.add(robotRoot);
    frameRobot(robotRoot);
    showInfo(loaded);
    els.overlay.hidden = true;
    els.sceneLabel.textContent = loaded.label;
    els.sceneLabel.hidden = false;
    els.reset.disabled = false;
    els.resetScene.disabled = false;
    els.status.textContent = "Loaded";
    els.chatLog.replaceChildren();
    addChatMessage("system", `Loaded ${loaded.label}.`);
  } catch (err) {
    if (token !== loadToken) return;
    els.overlay.textContent = `Couldn't load: ${err.message}`;
    els.status.textContent = "Load failed";
  }
}

function makePicker(container, items, key) {
  for (const item of items) {
    const b = document.createElement("button");
    b.className = "robot";
    b.type = "button";
    b.setAttribute("role", "radio");
    b.dataset.id = item.id;
    b.innerHTML = `<span class="name"></span><span class="desc"></span>`;
    b.querySelector(".name").textContent = item.label;
    b.querySelector(".desc").textContent = item.description;
    b.addEventListener("click", () => select(container, key, item.id));
    container.appendChild(b);
  }
  markSelected(container, state[key]);
}

function markSelected(container, id) {
  for (const b of container.children) b.setAttribute("aria-checked", String(b.dataset.id === id));
}

function select(container, key, id) {
  state[key] = id;
  store.set(`lpm.${key}`, id);
  markSelected(container, id);
  els.uploadSection.hidden = state.scene !== "upload_bench";
  els.chatSection.hidden = state.scene === "upload_bench";
  els.qaSection.hidden = state.scene !== "upload_bench" || !state.object;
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
  makePicker(els.sceneList, scenes, "scene");
  makePicker(els.list, robots, "robot");
  els.uploadSection.hidden = state.scene !== "upload_bench";
  els.chatSection.hidden = state.scene === "upload_bench";
  try { await refreshObjects(); } catch (err) { els.uploadStatus.textContent = `Couldn't list objects: ${err.message}`; }
  els.qaSection.hidden = state.scene !== "upload_bench" || !state.object;
  load();
}

init();
