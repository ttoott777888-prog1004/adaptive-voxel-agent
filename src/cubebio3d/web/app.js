import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// === DOM Elements ===
const elCanvas = document.getElementById("canvas");
const elStart = document.getElementById("btnStart");
const elStop = document.getElementById("btnStop");
const elReset = document.getElementById("btnReset");
const elZoomReset = document.getElementById("btnZoomReset");
const elAdapt = document.getElementById("btnAdapt");
const elStatus = document.getElementById("status");
const elMeta = document.getElementById("meta");
const elLog = document.getElementById("log");

const kvTick = document.getElementById("kvTick");
const kvCubes = document.getElementById("kvCubes");
const kvScore = document.getElementById("kvScore");
const kvTrend = document.getElementById("kvTrend");
const kvBest = document.getElementById("kvBest");
const kvSpawn = document.getElementById("kvSpawn");
const kvRadius = document.getElementById("kvRadius");
const kvPull = document.getElementById("kvPull");
const kvTaper = document.getElementById("kvTaper");

// === Helpers ===
function logLine(s) {
  if (!elLog) return;
  const t = new Date().toLocaleTimeString();
  elLog.innerText = `[${t}] ${s}\n` + elLog.innerText;
}

function setAdaptButton(on) {
  if (on) {
    elAdapt.innerText = "적응 ON";
    elAdapt.classList.remove("off");
  } else {
    elAdapt.innerText = "적응 OFF";
    elAdapt.classList.add("off");
  }
}

function clamp(v, lo, hi) { return (v < lo) ? lo : (v > hi) ? hi : v; }

function safeHex(hex, fallback) {
  if (typeof hex !== "string") return fallback;
  const h = hex.trim();
  if (!h) return fallback;
  if (/^#([0-9a-fA-F]{6})$/.test(h)) return h;
  return fallback;
}

// === State ===
let ws = null;
let adaptOn = true;

// === Colors ===
const CUBE_COLOR_HEX = "#ff4fd8";   
const PROBE_COLOR_FALLBACK = "#00ff66";

// === Three.js Setup ===
const renderer = new THREE.WebGLRenderer({ canvas: elCanvas, antialias: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x182233);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.05, 500);
camera.position.set(8, 9, 11);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 3;
controls.maxDistance = 80;
controls.target.set(0, 4, 0);

elZoomReset.addEventListener("click", () => {
  camera.position.set(8, 9, 11);
  controls.target.set(0, 4, 0);
  controls.update();
});

// === Lights ===
scene.add(new THREE.AmbientLight(0xffffff, 0.90));
const hemi = new THREE.HemisphereLight(0xffffff, 0x2a3a55, 0.55);
hemi.position.set(0, 30, 0);
scene.add(hemi);

const dir = new THREE.DirectionalLight(0xffffff, 1.35);
dir.position.set(10, 22, 10);
scene.add(dir);

// === Grid ===
const grid = new THREE.GridHelper(40, 40, 0x3a5275, 0x233248);
grid.position.y = 0;
scene.add(grid);
if (Array.isArray(grid.material)) {
  for (const m of grid.material) {
    m.transparent = true;
    m.opacity = 0.90;
    m.needsUpdate = true;
  }
} else if (grid.material) {
  grid.material.transparent = true;
  grid.material.opacity = 0.90;
  grid.material.needsUpdate = true;
}

// === InstancedMesh Logic (Cubes) ===
const MAX_INST = 4096;
const geom = new THREE.BoxGeometry(1, 1, 1);
const mat = new THREE.MeshStandardMaterial({
  // vertexColors: true, // 제거됨 (색상 오류 원인)
  roughness: 0.55,
  metalness: 0.08,
  emissive: new THREE.Color(0x111111),
  emissiveIntensity: 0.35,
});
const inst = new THREE.InstancedMesh(geom, mat, MAX_INST);
inst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
inst.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(MAX_INST * 3), 3);
inst.frustumCulled = false;
scene.add(inst);

// === InstancedMesh Logic (Probes) ===
const MAX_PROBES = 1024;
const probeGeom = new THREE.BoxGeometry(1, 1, 1);
const probeMat = new THREE.MeshBasicMaterial({
  // vertexColors: true, // 제거됨
  transparent: true,
  opacity: 0.22,
  depthWrite: false,
  depthTest: false,
  wireframe: true,
});
const probeInst = new THREE.InstancedMesh(probeGeom, probeMat, MAX_PROBES);
probeInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
probeInst.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(MAX_PROBES * 3), 3);
probeInst.renderOrder = 10;
probeInst.frustumCulled = false;
scene.add(probeInst);

const _m = new THREE.Matrix4();
const _p = new THREE.Vector3();
const _q = new THREE.Quaternion();
const _s = new THREE.Vector3();
const _cubeColor = new THREE.Color(CUBE_COLOR_HEX);
const _probeColor = new THREE.Color();

function hideInstances(mesh, fromIdx, toIdx) {
  for (let i = fromIdx; i < toIdx; i++) {
    _m.identity(); _m.makeScale(0, 0, 0);
    mesh.setMatrixAt(i, _m);
  }
}

function applySnapshot(payload) {
  const cubes = payload.cubes || [];
  const n = Math.min(cubes.length, MAX_INST);

  for (let i = 0; i < n; i++) {
    const c = cubes[i];
    _p.set(c.pos[0], c.pos[1], c.pos[2]);
    _q.set(c.rot[0], c.rot[1], c.rot[2], c.rot[3]);
    _s.set(c.scale[0], c.scale[1], c.scale[2]);
    _m.compose(_p, _q, _s);
    inst.setMatrixAt(i, _m);
    
    // 핑크 고정
    inst.setColorAt(i, _cubeColor);
  }

  hideInstances(inst, n, MAX_INST);
  inst.instanceMatrix.needsUpdate = true;
  if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
}

function applyProbes(probes) {
  const arr = Array.isArray(probes) ? probes : [];
  const n = Math.min(arr.length, MAX_PROBES);

  if (n > 0 && arr[0] && typeof arr[0].alpha === "number") {
    probeMat.opacity = clamp(arr[0].alpha, 0.06, 0.70);
  } else {
    probeMat.opacity = 0.22;
  }

  for (let i = 0; i < n; i++) {
    const p = arr[i] || {};
    let x = 0, y = 0, z = 0;
    if (Array.isArray(p.pos) && p.pos.length >= 3) {
      x = Number(p.pos[0]) || 0;
      y = Number(p.pos[1]) || 0;
      z = Number(p.pos[2]) || 0;
    } else {
      x = Number(p.x) || 0;
      y = Number(p.y) || 0;
      z = Number(p.z) || 0;
    }

    let sx = 1.04, sy = 1.04, sz = 1.04;
    if (Array.isArray(p.scale) && p.scale.length >= 3) {
      sx = (Number(p.scale[0]) || 1) * 1.04;
      sy = (Number(p.scale[1]) || 1) * 1.04;
      sz = (Number(p.scale[2]) || 1) * 1.04;
    }

    _p.set(x, y, z);
    _q.set(0, 0, 0, 1);
    _s.set(sx, sy, sz);
    _m.compose(_p, _q, _s);
    probeInst.setMatrixAt(i, _m);

    const col = safeHex(p.color, PROBE_COLOR_FALLBACK);
    _probeColor.set(col);
    probeInst.setColorAt(i, _probeColor);
  }

  hideInstances(probeInst, n, MAX_PROBES);
  probeInst.instanceMatrix.needsUpdate = true;
  if (probeInst.instanceColor) probeInst.instanceColor.needsUpdate = true;
}

function updateStatus(status) {
  const run = status.running ? "RUN" : "STOP";
  elStatus.innerText = `${run} | tick=${status.tick} | cubes=${status.cube_count}`;
  elMeta.innerText = `session=${status.session_id} | max_cubes=${status.max_cubes} | memory=${status.memory_on ? "ON" : "OFF"}`;

  kvTick.innerText = String(status.tick ?? "-");
  kvCubes.innerText = String(status.cube_count ?? "-");

  const p = status.params || {};
  kvSpawn.innerText = (p.dup_prob ?? 0).toFixed(3);
  kvRadius.innerText = String(p.pick_top_k ?? "-");
  kvPull.innerText = String(status.policy?.arm_id ?? "-");
  kvTaper.innerText = String(((status.policy?.reward_ema ?? status.trend_ema ?? 0)).toFixed(3));

  kvBest.innerText = (status.best_score == null) ? "-" : Number(status.best_score).toFixed(3);
  kvTrend.innerText = Number(status.trend_ema ?? 0).toFixed(4);

  adaptOn = !!status.adapt_on;
  setAdaptButton(adaptOn);
}

function updateBatch(batch) {
  kvScore.innerText = Number(batch.score ?? 0).toFixed(3);
  kvTrend.innerText = Number(batch.trend_ema ?? 0).toFixed(4);
  kvBest.innerText = (batch.best_score == null) ? "-" : Number(batch.best_score).toFixed(3);

  const p = batch.params || {};
  kvSpawn.innerText = (p.dup_prob ?? 0).toFixed(3);
  kvRadius.innerText = String(p.pick_top_k ?? "-");
  kvPull.innerText = String(batch.policy?.arm_id ?? "-");
  kvTaper.innerText = String(((batch.policy?.reward_ema ?? batch.trend_ema ?? 0)).toFixed(3));

  applyProbes(batch.probes || []);

  const actions = batch.actions || [];
  if (actions.length > 0) {
    const head = actions[0];
    logLine(`tick=${batch.tick} score=${Number(batch.score).toFixed(2)} ema=${Number(batch.trend_ema).toFixed(3)} actions=${actions.length} head=${head.type}`);
  } else {
    logLine(`tick=${batch.tick} score=${Number(batch.score).toFixed(2)} ema=${Number(batch.trend_ema).toFixed(3)} actions=0`);
  }
}

// === WebSocket ===
function connectWS() {
  const proto = (location.protocol === "https:") ? "wss" : "ws";
  const url = `${proto}://${location.host}/ws`;
  ws = new WebSocket(url);

  ws.onopen = () => {
    elStatus.innerText = "연결됨";
    ws.send(JSON.stringify({ type: "HELLO", payload: { client: "web" } }));
    logLine("WebSocket 연결됨");
  };
  ws.onclose = () => {
    elStatus.innerText = "연결 끊김";
    logLine("WebSocket 연결 끊김");
    setTimeout(connectWS, 800);
  };
  ws.onerror = () => { elStatus.innerText = "오류"; };
  ws.onmessage = (ev) => {
    let msg = null;
    try { msg = JSON.parse(ev.data); } catch { return; }
    const type = msg.type;
    const payload = msg.payload || {};
    if (type === "SERVER_STATUS") updateStatus(payload);
    if (type === "STATE_SNAPSHOT") applySnapshot(payload);
    if (type === "ACTION_BATCH") updateBatch(payload);
  };
}

function send(type, payload) {
  if (!ws || ws.readyState !== 1) return;
  ws.send(JSON.stringify({ type, payload: payload || {} }));
}

// === Events ===
elStart.addEventListener("click", () => send("UI_START", {}));
elStop.addEventListener("click", () => send("UI_STOP", {}));
elReset.addEventListener("click", () => {
  applyProbes([]);
  send("RESET", {});
  logLine("RESET 요청");
});

elAdapt.addEventListener("click", () => {
  adaptOn = !adaptOn;
  setAdaptButton(adaptOn);
  send("UI_SET_FLAGS", { adapt_on: adaptOn });
});

// === Resize & Loop ===
function resize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}

// === Init ===
resize();
animate();
connectWS();