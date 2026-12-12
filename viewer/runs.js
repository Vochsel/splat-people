const STEPS = ["front", "orbit", "train", "merge", "detail", "done"];
// [file, label]: shown once they exist (front always)
const SLOTS = [
  ["front.png", "Front image", "core"],
  ["orbit.mp4", "HumanOrbit · full-body 360° orbit"],
  ["tile_head.png", "Close-up · head"],
];
const root = document.getElementById("runs");
const seen = new Map(); // keep DOM (and playing videos) stable between polls

function stepIndex(run) {
  const s = run.status?.step;
  if (s) return STEPS.indexOf(s);
  let i = -1;
  SLOTS.forEach(([f], k) => { if (run.files[f]) i = k; });
  return i + 1;
}

function render(run, i) {
  let el = seen.get(run.name);
  if (!el) {
    el = document.createElement("section");
    el.className = "run";
    el.innerHTML = `<div class="head"><h2></h2><span class="pill"></span><span class="v2v"></span></div><div class="msg"></div><div class="steps"></div><div class="grid"></div>`;
    el.querySelector("h2").textContent = run.name;
    seen.set(run.name, el);
  }
  // only move when out of order: moving a section reloads its splat iframe
  if (root.children[i] !== el) root.insertBefore(el, root.children[i] || null);

  const state = run.status?.state || (run.splat ? "done" : "live");
  const pill = el.querySelector(".pill");
  pill.className = `pill ${state}`;
  pill.textContent = state === "done" ? "complete" : state === "error" ? "error" : "in progress";
  el.querySelector(".msg").textContent = run.status?.message || "";
  const v2v = el.querySelector(".v2v");
  v2v.textContent = run.v2v ? `video-to-video: ${run.v2v.label}` : "";
  v2v.title = run.v2v?.model || "";

  const cur = run.splat ? STEPS.length : stepIndex(run);
  el.querySelector(".steps").innerHTML = STEPS.slice(0, -1).map((s, i) => s === "detail" && !run.status?.portraitDetail && run.status?.step !== s ? "" :
    `<span class="step ${i < cur ? "done" : i === cur && state !== "error" ? "live" : ""}">${s}</span>`).join("");

  const grid = el.querySelector(".grid");
  const want = [...SLOTS.filter(([f, , kind]) => run.files[f] || kind === "core"), ["__splat", "3D splat"]];
  while (grid.children.length > want.length) grid.lastChild.remove();
  want.forEach(([file, label], i) => {
    let fig = grid.children[i];
    if (!fig) { fig = document.createElement("figure"); grid.appendChild(fig); }
    const ready = file === "__splat" ? run.splat : run.files[file];
    fig.hidden = false;
    const key = `${file}:${ready || 0}:${label}`;
    if (fig.dataset.key === key) return;
    fig.dataset.key = key;
    let media;
    if (!ready) media = `<div class="placeholder">waiting</div>`;
    // nothing heavy loads until asked for: the splat on click, a video only while the pointer is over it
    else if (file === "__splat") media = `<button class="placeholder load3d" data-run="${encodeURIComponent(run.name)}">▶ Load 3D splat</button>`;
    else if (file.endsWith(".mp4")) media = `<video src="/out/${run.name}/${file}?v=${ready}" preload="metadata" loop muted playsinline controls></video>`;
    else media = `<a href="/out/${run.name}/${file}?v=${ready}" target="_blank"><img loading="lazy" decoding="async" src="/out/${run.name}/${file}?v=${ready}"></a>`;
    const link = file === "__splat" && ready ? `<a href="/?name=${encodeURIComponent(run.name)}">open</a>` : "";
    fig.innerHTML = `${media}<figcaption><span>${label}</span>${link}</figcaption>`;
  });
}

// one live splat at a time: loading another puts the previous one back to its button
let liveSplat = null;
root.addEventListener("click", (e) => {
  const btn = e.target.closest(".load3d");
  if (!btn) return;
  if (liveSplat?.isConnected) {
    const old = document.createElement("button");
    old.className = "placeholder load3d";
    old.dataset.run = liveSplat.dataset.run;
    old.textContent = "▶ Load 3D splat";
    liveSplat.replaceWith(old);
  }
  const frame = document.createElement("iframe");
  frame.dataset.run = btn.dataset.run;
  frame.src = `/?name=${btn.dataset.run}&embed=1`;
  btn.replaceWith(frame);
  liveSplat = frame;
});
// videos play only under the pointer
root.addEventListener("mouseover", (e) => { if (e.target.tagName === "VIDEO") e.target.play().catch(() => {}); });
root.addEventListener("mouseout", (e) => { if (e.target.tagName === "VIDEO") e.target.pause(); });

async function poll() {
  try {
    const runs = await (await fetch("/api/runs")).json();
    if (!runs.length) root.innerHTML = `<p class="dim">No runs yet. Start one with <code>uv run pipeline/make.py</code>.</p>`;
    runs.forEach((r, i) => render(r, i));
    document.getElementById("tick").textContent = `live · updated ${new Date().toLocaleTimeString()}`;
  } catch (e) {
    document.getElementById("tick").textContent = "dev server unreachable";
  }
}
poll();
setInterval(() => { if (!document.hidden) poll(); }, 5000);
