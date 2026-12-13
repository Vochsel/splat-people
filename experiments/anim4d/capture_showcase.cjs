// Capture the time-conditioned splats in Chrome at frame-locked timestamps.
// Vite must be running. There is no browser video recording or frame blending.
const { chromium } = require("playwright");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { resolve } = require("node:path");
const { existsSync, readFileSync } = require("node:fs");

const root = resolve(__dirname, "../../out");
const web = process.env.WEB === "1";
const scene = JSON.parse(readFileSync(root + (web ? "/curls-4d-v1/scene.v2.json" : "/curls360-showcase/scene.json")));
const frames = web ? scene.frames : scene.times.length;
const audio = root + (web ? "/curls-4d-v1/portrait.mp4" : "/lab/curls-speaks.mp4");
const output = resolve(process.argv[2] || root + "/curls-4d.mp4");
const port = process.env.PORT || "5197";
const samples = Number(process.env.SAMPLES || 2);
const width = Number(process.env.WIDTH || 1080);
const height = width * 5 / 4;
const fps = Number(scene.fps) * samples;
const freeze = process.env.VIEW === "freeze";
const hold = 47 * samples; // gap between the two sentences in Curls
const extra = freeze ? 3 * fps : 0;
const total = frames * samples + extra;
const duration = total / fps;
const proofs = process.env.PROOFS?.split(",").map(Number);
if (!proofs && existsSync(output)) throw Error("Refusing to replace " + output);
if (![1, 2].includes(samples) || width <= 0 || !Number.isInteger(width / 8)) throw Error("Invalid sampling settings");
const view = process.env.VIEW === "turn" ? "turn" : "reel";

function soundtrack() {
  if (!freeze) return ["-map", "1:a:0", "-af", `apad,afade=t=out:st=${duration-0.05}:d=0.05`];
  // Extend only the room tone. Speech stays at its original pitch and speed.
  const start = hold / fps, gap = extra / fps, end = frames / scene.fps;
  const graph = [
    "[1:a]aresample=48000,asplit=3[first][bed][last]",
    `[first]atrim=end=${start},asetpts=PTS-STARTPTS,afade=t=out:st=${start-0.015}:d=0.015[a]`,
    "[bed]atrim=start=6.3:end=6.8,asetpts=PTS-STARTPTS,aloop=loop=-1:size=24000," +
      `atrim=duration=${gap},volume=0.5,afade=t=in:d=0.022,afade=t=out:st=${gap-0.022}:d=0.022[b]`,
    `[last]atrim=start=${start}:end=${end},asetpts=PTS-STARTPTS,afade=t=in:d=0.015,` +
      `afade=t=out:st=${end-start-0.06}:d=0.06[c]`,
    "[a][b][c]concat=v=0:a=1:n=3[voice]",
  ];
  return ["-filter_complex", graph.join(";"), "-map", "[voice]"];
}

async function main() {
  const browser = await chromium.launch({ channel: "chrome" });
  let encoder;
  try {
    const page = await browser.newPage({ viewport: { width, height } });
    const errors = [];
    page.on("pageerror", e => errors.push(e));
    page.on("console", m => { if (m.type() === "error") errors.push(Error(m.text())); });
    const model = web ? "demo=curls" : "subject=curls&trial=showcase";
    await page.goto(`http://127.0.0.1:${port}/anyone.html?${model}&capture&${view}&frame=0`);
    await page.waitForSelector('canvas[data-frame="0"]');
    await page.addStyleTag({ content: "header,#panel{display:none} body{background:radial-gradient(ellipse at 50% 38%,#515052,#151617 84%)}" });
    if (process.env.SSAA !== "0") await page.evaluate(() => document.querySelector("#quality").click());
    async function shot(f, orbit = 0, label = f) {
      await page.evaluate(async ({frame, orbit}) => {
        const el = document.querySelector("#time");
        const canvas = document.querySelector("canvas");
        delete canvas.dataset.frame;
        el.value = frame;
        el.dataset.orbit = orbit;
        el.dispatchEvent(new Event("input"));
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        if (Number(canvas.dataset.frame) !== frame) throw Error("Missed frame " + frame);
      }, {frame: f, orbit});
      if (errors.length) throw errors[0];
      return page.screenshot({ path: proofs ? output + "-" + label + ".png" : undefined });
    }
    function outputFrame(i) {
      const paused = Math.max(0, Math.min(extra, i - hold));
      return shot(Math.min(frames - 1, (i - paused) / samples), extra ? paused / extra : 0, i);
    }
    if (proofs) {
      for (const f of proofs) await (freeze ? outputFrame(f) : shot(f));
      return;
    }
    const args = ["-loglevel", "error", "-nostdin", "-n",
      "-f", "image2pipe", "-framerate", String(fps), "-i", "pipe:0", "-i", audio,
      "-map","0:v", ...soundtrack(), "-t", String(duration), "-vf","scale=out_color_matrix=bt709,format=yuv420p",
      "-c:v","libx264", "-preset","slow", "-crf","14", "-maxrate","22M", "-bufsize","32M",
      "-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709",
      "-g", String(fps), "-c:a","aac","-ar","48000","-ac","2","-b:a","192k",
      "-movflags","+faststart",output];
    encoder = spawn("ffmpeg", args, { stdio: ["pipe", "inherit", "inherit"] });
    const finish = once(encoder, "close");
    for (let i = 0; i < total; i++) {
      const bytes = await outputFrame(i);
      if (!encoder.stdin.write(bytes)) await once(encoder.stdin, "drain");
      if (i % fps === 0) console.log(i, "of", total);
    }
    encoder.stdin.end();
    const [status] = await finish;
    if (status) throw Error("Encoding failed " + status);
    console.log(output);
  } finally {
    if (encoder?.exitCode === null) encoder.kill();
    await browser.close();
  }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
