import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { buildBodies, applyPose } from "./sceneBuilder.js";

const DEFAULT_VIEW = { pos: [1.1, -1.1, 0.9], target: [0.3, 0, 0.1] };

const viewportEl = document.getElementById("viewport");
const overlayEl = document.getElementById("overlay");
const statusEl = document.getElementById("status");
const selectEl = document.getElementById("scene-select");
const runBtn = document.getElementById("run-btn");
const resetViewBtn = document.getElementById("reset-view-btn");

const canvas = document.createElement("canvas");
canvas.style.position = "absolute";
canvas.style.inset = "0";
viewportEl.prepend(canvas);

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x14151a);
scene.add(new THREE.HemisphereLight(0xffffff, 0x3a4252, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(1.2, -1.0, 2.6);
sun.castShadow = true;
scene.add(sun);

const camera = new THREE.PerspectiveCamera(42, 1, 0.03, 30);
camera.up.set(0, 0, 1); // MuJoCo world: z up
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.49;

function resetView() {
  camera.position.set(...DEFAULT_VIEW.pos);
  controls.target.set(...DEFAULT_VIEW.target);
  controls.update();
}
resetView();

function resize() {
  const w = viewportEl.clientWidth;
  const h = viewportEl.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(viewportEl);
resize();

let world = null;
let bodies = [];
let frames = null; // number[][] of flat (nbody*7,) poses
let dt = 0.002;
let playStart = 0;
let playing = false;

function clearWorld() {
  if (world) scene.remove(world);
  world = null;
  bodies = [];
  frames = null;
  playing = false;
}

async function loadScene(id) {
  clearWorld();
  overlayEl.textContent = `loading ${id}...`;
  overlayEl.style.display = "flex";
  statusEl.textContent = "";
  runBtn.disabled = true;
  try {
    const res = await fetch(`/api/scene/${id}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const sceneData = await res.json();
    dt = sceneData.dt ?? 0.002;
    const built = buildBodies(scene, sceneData);
    world = built.world;
    bodies = built.bodies;
    overlayEl.style.display = "none";
    runBtn.disabled = false;
  } catch (e) {
    overlayEl.textContent = `failed to load ${id}: ${e.message}`;
  }
}

async function runScene(id) {
  runBtn.disabled = true;
  statusEl.textContent = "running skill on the server...";
  try {
    const res = await fetch(`/api/run/${id}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    frames = data.frames;
    dt = data.dt ?? dt;
    statusEl.textContent = `${data.ok ? "OK" : "FAILED"} -- ${data.detail}\n${frames.length} frames @ ${(1 / dt).toFixed(0)} fps`;
    playStart = performance.now();
    playing = true;
  } catch (e) {
    statusEl.textContent = `run failed: ${e.message}`;
  } finally {
    runBtn.disabled = false;
  }
}

async function populateScenes() {
  const res = await fetch("/api/scenes");
  const list = await res.json();
  selectEl.innerHTML = "";
  for (const s of list) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.label;
    selectEl.appendChild(opt);
  }
  if (list.length) await loadScene(list[0].id);
}

selectEl.addEventListener("change", () => loadScene(selectEl.value));
runBtn.addEventListener("click", () => runScene(selectEl.value));
resetViewBtn.addEventListener("click", resetView);

function loop() {
  requestAnimationFrame(loop);
  if (playing && frames && frames.length) {
    const elapsed = (performance.now() - playStart) / 1000;
    const i = Math.min(frames.length - 1, Math.floor(elapsed / dt));
    applyPose(bodies, frames[i]);
    if (i >= frames.length - 1) {
      // loop the trajectory so a run keeps playing until "Run" is pressed again
      playStart = performance.now();
    }
  }
  controls.update();
  renderer.render(scene, camera);
}
loop();

populateScenes();
