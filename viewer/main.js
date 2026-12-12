import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";

const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d0d0f);
const spark = new SparkRenderer({ renderer });
scene.add(spark);
const defaultBlur = [spark.preBlurAmount, spark.blurAmount];

const camera = new THREE.PerspectiveCamera(35, innerWidth / innerHeight, 0.01, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.autoRotate = true;
controls.autoRotateSpeed = 1.5;

const status = document.getElementById("status");
const list = document.getElementById("list");
let current;
let loadId = 0; // a newer click wins: a slow earlier load must not replace it

// meta (from modal_splat.py): world -> viewer is  v = R (x - center)
async function show(name) {
  const id = ++loadId;
  status.textContent = `Loading ${name}…`;
  for (const b of list.children) b.classList.toggle("on", b.textContent === name);
  const meta = await (await fetch(`/splats/${name}.json`)).json();
  const R = meta.rotation;
  const c = new THREE.Vector3(...meta.center);
  const rot = new THREE.Matrix4().set(
    R[0][0], R[0][1], R[0][2], 0,
    R[1][0], R[1][1], R[1][2], 0,
    R[2][0], R[2][1], R[2][2], 0,
    0, 0, 0, 1,
  );
  const holder = new THREE.Group();
  holder.quaternion.setFromRotationMatrix(rot);
  holder.scale.setScalar(1.7 / meta.height); // normalise to ~1.7 m tall

  const mesh = new SplatMesh({
    url: `/splats/${name}.ply`,
    ...(meta.portraitDetail ? { extSplats: true, enableLod: false } : {}),
    onProgress: (e) => {
      if (id !== loadId) return;
      const mb = (e.loaded / 1e6).toFixed(0);
      status.textContent = e.total ? `Loading ${name}… ${Math.round((100 * e.loaded) / e.total)}% of ${(e.total / 1e6).toFixed(0)} MB`
                                   : `Loading ${name}… ${mb} MB`;
    },
  });
  mesh.position.copy(c).negate();
  holder.add(mesh);
  try {
    await mesh.initialized;
  } catch (err) {
    if (id === loadId) status.textContent = `Could not load ${name}: ${err?.message || err}`;
    return;
  }
  if (id !== loadId) { mesh.dispose(); return; } // superseded while loading

  if (current) { scene.remove(current.holder); current.mesh.dispose(); }
  [spark.preBlurAmount, spark.blurAmount] = meta.portraitDetail ? [.3, 0] : defaultBlur;
  current = { holder, mesh };
  scene.add(holder);

  controls.target.set(0, 0, 0);
  camera.position.set(0, 0.1, 4.2);
  controls.update();
  status.textContent = `${name} · ${meta.splats.toLocaleString()} splats`;
  for (const b of list.children) b.classList.toggle("on", b.textContent === name);
}

const names = await fetch("/splats/manifest.json").then((r) => (r.ok ? r.json() : [])).catch(() => []);
for (const n of names) {
  const b = document.createElement("button");
  b.textContent = n;
  b.onclick = () => show(n);
  list.appendChild(b);
}
const params = new URLSearchParams(location.search);
if (params.has("embed")) { document.getElementById("ui").style.display = "none"; document.getElementById("status").style.fontSize = "11px"; }
const wanted = params.get("name");
if (wanted && names.includes(wanted)) show(wanted);
else if (names.length) show(names.at(-1));
else status.innerHTML = 'No splats yet. <a href="/runs.html" style="color:#f5d76e">See runs →</a>';

// Face: frame the head (the model is scaled to 1.7 tall and centred, so the face is near y = 0.73)
let face = false;
document.getElementById("face").onclick = (e) => {
  face = !face;
  e.target.classList.toggle("on", face);
  const y = face ? 0.73 : 0;
  controls.target.set(0, y, 0);
  const dir = camera.position.clone().sub(controls.target).setY(0).normalize();
  camera.position.copy(dir.multiplyScalar(face ? 0.9 : 4.2)).setY(y + 0.05);
  controls.update();
};
window.viewer = { camera, controls };

document.getElementById("spin").onclick = (e) => {
  controls.autoRotate = !controls.autoRotate;
  e.target.classList.toggle("on", controls.autoRotate);
};
addEventListener("resize", () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
