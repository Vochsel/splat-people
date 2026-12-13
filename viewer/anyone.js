import { Matrix4, PerspectiveCamera, Vector3 } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { portraitCamera } from "./motion/portrait.ts";
import { loadClip } from "./motion/load.ts";
import { createRenderer, samplesFromBuffer } from "./motion/render.ts";

const $ = selector => document.querySelector(selector);
const canvas = $("canvas");
const query = new URLSearchParams(location.search);
const demo = query.get("demo") === "curls";
const curls = demo || query.get("subject") === "curls";
const step = query.get("step");
const trial = demo ? "showcase" : curls && query.get("trial");
const names = new Map([
  ["control", "A · Control"], ["detail", "B · Detail"], ["motion", "C · Motion prediction"],
  ["moving", "Curls · Motion vectors"], ["surface", "Curls · Face refinement"],
  ["six", "Curls · Six cameras"], ["showcase", "Curls · 4D portrait"]
]);
const snapshot = curls && step && step !== "30000";
if (snapshot && !/^[1-9]\d{0,5}$/.test(step)) throw Error("Invalid Curls checkpoint");
if (trial && (!names.has(trial) || step)) throw Error("Choose a trial or a step");
const suffix = trial || (snapshot && step);
const root = curls ? (suffix ? `/out/curls360-${suffix}/` : "/out/curls360/") : "/out/anyone/";

// Leave and rejoin the moving portrait at precisely the same time and pose.
// For the sides and back, pass near the upper ring of fitted cameras. Compensate
// for the larger camera radius optically so the subject stays in frame.
function orbitAtPause(camera, target, unit, u) {
  const offset = camera.position.clone().sub(target);
  const radius = Math.hypot(offset.x, offset.z);
  const p = u * u * (3 - 2 * u);
  const arc = Math.sin(Math.PI * u) ** 2;
  const yaw = Math.atan2(offset.x, offset.z) + 2 * Math.PI * p + 0.32 * Math.sin(2 * Math.PI * u);
  const height = offset.y / radius + 0.12 * arc;
  const distance = radius + 0.24 * unit * arc;
  target.y += 0.007 * unit * arc;
  target.z -= 0.072 * unit * arc;
  camera.position.set(Math.sin(yaw), height, Math.cos(yaw)).multiplyScalar(distance).add(target);
  const v = Math.min(1, Math.min(p, 1 - p) / 0.16);
  const blend = v * v * (3 - 2 * v);
  const ring = new Vector3(-0.001 + 2.712 * Math.sin(yaw), 2.201, 0.098 + 2.712 * Math.cos(yaw));
  camera.position.lerp(ring.multiplyScalar(unit), blend);
  target.lerp(new Vector3(0.006, 1.470, 0.062).multiplyScalar(unit), blend);
  const scale = distance * Math.hypot(1, height) / camera.position.distanceTo(target);
  camera.fov = 360 / Math.PI * Math.atan(Math.tan(10 * Math.PI / 180) * scale);
  camera.lookAt(target);
}

async function load(file) {
  const res = await fetch(root + file);
  if (!res.ok) throw Error("Prepare a model with experiments/anim4d/pack_anyone.py");
  return file.endsWith(".json") ? res.json() : res.arrayBuffer();
}

async function start() {
  const web = demo || (trial === "showcase" && query.has("web"));
  const archive = "/out/curls-4d-v1";
  const manifest = archive + (demo ? "/scene.v2.json" : "/scene.json");
  const clip = web ? await loadClip(manifest, new AbortController().signal,
    pct => { $("#info").textContent = `Loading 4D · ${pct}%`; }) : null;
  const [scene, bytes, bands] = clip ? [clip.scene, clip.data.buffer, clip.bands.buffer] :
    await Promise.all(["scene.json", "motion.bin", "sh.bin"].map(load));
  const { count, config, times } = scene;
  if (curls && step && String(scene.step) !== step) throw Error("Curls checkpoint mismatch");
  const turn = curls && query.has("turn");
  const arc = scene.parentCount && query.has("arc");
  const audio = curls ? new Audio(demo ? archive + "/portrait.mp4" : "/out/lab/curls-speaks.mp4") : null;
  if (audio) {
    $("h1").textContent = trial ? names.get(trial) : `Curls · ${scene.step.toLocaleString()} steps`;
    document.title = $("h1").textContent;
    audio.loop = true;
  }
  // The source-color face is a rejected Curls experiment. Keep it opt-in
  // and avoid requesting a separate 77 MB stream for the native viewer.
  const compareFace = curls ? !suffix && query.has("detail") : scene.source === "pexels-fashion.npz";
  const showcase = trial === "showcase";
  const eyes = showcase || (trial === "six" && query.has("eyes"));
  const extra = web ? null : eyes ? await load("eyes.json") : compareFace ? await load("face.json").catch(() => null) : null;
  const points = extra?.samples ?? 0;
  const data = new Float32Array(bytes);
  if (scene.support && !query.has("raw")) {
    const weights = new Uint8Array(await load("support.bin"));
    if (weights.length !== count) throw Error("Mismatched silhouette weights");
    for (let i=0; i<count; i++) data[20*i+11] *= weights[i]/255;
  }
  let samples, dirty = true;
  if (scene.parentCount) {
    if ((points && !eyes) || !Number.isInteger(scene.parentCount) || scene.parentCount < 1 || scene.parentCount >= count)
      throw Error("Invalid comparison model");
    $("#detail").hidden = false;
    $("#detail").textContent = "Face refinement";
    $("#detail").title = "Toggle additional 4D Gaussians at this exact time and angle";
    $("#detail").setAttribute("aria-pressed", String(!query.has("baseline")));
  }
  if (web) {
    samples = clip.samples;
    $("#eyes").hidden = !samples;
  } else if (eyes) {
    const faceBytes = await load("eyes.bin");
    if (extra.views.join(",") !== "0,1,11,12" || !points || points % 2 ||
        extra.frames !== times.length || faceBytes.byteLength !== times.length*(12+19*points))
      throw Error("Invalid eye samples");
    samples = samplesFromBuffer(faceBytes, points, extra.sigma, times.length, true);
    $("#eyes").hidden = false;
  } else if (points) {
    $("#detail").hidden = false;
    if (curls) $("#detail").textContent = "Source face · comparison";
    $("#detail").setAttribute("aria-pressed", String(query.has("detail")));
    try {
      samples = samplesFromBuffer(await load("face.bin"), points, extra.sigma, times.length, false);
    } catch (e) { $("#detail").hidden = true; console.warn(e); }
  }
  const renderer = createRenderer(canvas, scene, data, new Uint16Array(bands), showcase || query.has("clean"), samples);
  $("#source").textContent = curls ? "24 generated views" : scene.source.replace(".npz", "");
  const camera = new PerspectiveCamera(27);
  const controls = new OrbitControls(camera, canvas);
  const unit = 1 / config.space_scale;
  controls.minDistance = 0.28 * unit;
  controls.maxDistance = 9 * unit;
  function reset(face) {
    $("#pose").value = "";
    // The close-up rig is tighter and translated relative to the full-body example.
    camera.fov = curls ? 20 : 27;
    const height = (curls ? (face ? 1.53 : 1.32) : (face ? 1.59 : 0.88)) * unit;
    const distance = (curls ? (face ? 1.15 : 2.78) : (face ? 1.25 : 4.9)) * unit;
    controls.target.set(curls && face ? 0.007 * unit : 0, height, curls ? (face ? 0.132 : 0.098) * unit : 0);
    camera.position.copy(controls.target);
    camera.position.z += distance;
    controls.update();
  }
  // Training poses are world-to-camera in OpenCV coordinates. The viewer uses y up, -z forward.
  const pose = $("#pose");
  if (scene.parentCount) {
    for (const i of [0, 1, 11, 12, 13, 23]) {
      pose.add(new Option("Face · camera " + scene.cameras[i].name, "face-" + i));
    }
  }
  if (!scene.cameras) pose.hidden = true;
  scene.cameras?.forEach((c,i) => pose.add(new Option("Camera " + c.name, i)));
  pose.onchange = () => {
    if (!pose.value) return;
    const close = pose.value.startsWith("face-");
    const c = scene.cameras[Number(pose.value.replace("face-", ""))];
    const world = new Matrix4().set(...c.w2c.flat()).invert();
    camera.position.setFromMatrixPosition(world).multiplyScalar(unit);
    camera.fov = 360 / Math.PI * Math.atan((close ? 500 : c.height) / (2*c.K[1][1]));
    const axis = new Vector3().setFromMatrixColumn(world, 2);
    if (close) {
      // Zoom optically from the original camera center. Aim at the face
      // instead of translating the camera toward the subject.
      axis.set((368-c.K[0][2])/c.K[0][0], (320-c.K[1][2])/c.K[1][1], 1).transformDirection(world);
    }
    const pivot = close ? new Vector3(0.007*unit, 1.53*unit, 0.132*unit) : new Vector3(0,unit,0);
    controls.target.copy(camera.position).addScaledVector(axis, camera.position.distanceTo(pivot));
    controls.update();
    dirty = true;
  };
  controls.addEventListener("start", () => { pose.value = ""; });
  reset(curls && query.has("face"));
  if (demo && !query.has("face")) {
    portraitCamera(camera, controls.target, 0, unit, Math.max(1.04, 0.69 * innerHeight / innerWidth));
    controls.update();
  }
  const time = $("#time");
  if (showcase) time.step = "0.5";
  time.max = times.length - 1;
  time.value = query.get("frame") || 0;
  let playing = !audio && !query.has("frame"), previous = performance.now();
  let cursor = +time.value;
  if (query.has("camera")) {
    pose.value = query.get("camera");
    pose.onchange();
  }
  const enabled = id => $(id).getAttribute("aria-pressed") === "true";
  function toggle(on) {
    playing = on;
    $("#play").textContent = playing ? "Pause" : audio ? "Play with sound" : "Play";
    if (!audio) return;
    if (on) {
      audio.currentTime = +time.value * (times[1] - times[0]);
      audio.play().catch(err => {
        if (err.name === "AbortError") return;
        toggle(false);
        $("#info").textContent = err.message;
      });
    } else audio.pause();
  }
  toggle(playing);
  $("#play").onclick = () => toggle(!playing);
  time.oninput = () => { toggle(false); cursor = +time.value; dirty = true; };
  $("#reset").onclick = () => reset(false);
  $("#face").onclick = () => reset(true);
  controls.addEventListener("change", () => { dirty = true; });
  window.addEventListener("resize", () => { dirty = true; });
  for (const id of ["#angular", "#quality", "#detail", "#eyes"]) {
    $(id).onclick = () => { $(id).setAttribute("aria-pressed", String(!enabled(id))); dirty = true; };
  }
  function draw(t) {
    const scale = Math.min(devicePixelRatio, 1.5) * (enabled("#quality") ? 2 : 1);
    const w = Math.round(canvas.clientWidth * scale), h = Math.round(canvas.clientHeight * scale);
    if (showcase && query.has("reel")) {
      camera.fov = 20;
      portraitCamera(camera, controls.target, 2 * Math.PI * t / times.at(-1), unit);
      const orbit = Number(time.dataset.orbit);
      if (orbit > 0 && orbit < 1) orbitAtPause(camera, controls.target, unit, orbit);
    } else if (arc) {
      const phase = 2*Math.PI*t/times.at(-1);
      const yaw = -0.45*Math.sin(phase);
      const d = unit*(1.02+0.15*Math.cos(phase));
      controls.target.set(0.007*unit, 1.535*unit, 0.132*unit);
      camera.position.copy(controls.target);
      camera.position.x += d*Math.sin(yaw);
      camera.position.z += d*Math.cos(yaw);
      camera.position.y += d*0.09*Math.sin(2*phase);
      camera.lookAt(controls.target);
    } else if (turn) {
      // Follow a single continuous camera path through the learned volume.
      const u = Math.min(1, Math.max(0, (t / times.at(-1) - 0.065) / 0.87));
      const yaw = 2 * Math.PI * u * u * (3 - 2 * u);
      const lift = (1 - Math.cos(yaw)) / 2;
      const distance = (2.12 + 0.18 * lift) * unit;
      camera.position.set(distance * Math.sin(yaw), (1.42 + lift * 0.28) * unit,
                          0.098 * unit + distance * Math.cos(yaw));
      camera.lookAt(0, (1.42 - 0.025 * lift) * unit, 0.098 * unit);
    }
    const baseline = scene.parentCount && !enabled("#detail");
    if (scene.parentCount) $("h1").textContent = baseline
      ? "Curls · " + scene.parentStep.toLocaleString() + " steps" : names.get(trial) || "Face refinement";
    const n = renderer.draw(camera, +time.value, w, h, {
      baseline, angular: enabled("#angular"), detailOn: (web || enabled("#detail")) && (!eyes || enabled("#eyes")),
    });
    $("output").textContent = (+time.value + 1) + " / " + times.length;
    canvas.dataset.frame = time.value;
    $("#info").textContent = n.toLocaleString() + " active · " + w + " × " + h;
  }
  function tick(now) {
    if (playing) {
      const interval = times[1] - times[0];
      if (audio) {
        if (audio.currentTime >= times.length * interval) audio.currentTime = 0;
        cursor = Math.min(times.length - 1, showcase ? Math.round(2 * audio.currentTime / interval) / 2 : Math.round(audio.currentTime / interval));
      } else {
        cursor = (cursor + Math.min(0.1, (now - previous)/1000) / interval) % times.length;
      }
      const frame = audio ? cursor : Math.floor(cursor);
      if (frame !== +time.value) { time.value = frame; dirty = true; }
    }
    previous = now;
    if (dirty) {
      const frame = +time.value, low = Math.floor(frame);
      draw(times[low] + (frame-low) * (times[Math.ceil(frame)] - times[low]));
      dirty = false;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

start().catch(e => {
  $("#info").textContent = e.message;
  if (demo) {
    $("#panel").hidden = true;
    $("#missing").hidden = false;
  }
  console.error(e);
});
