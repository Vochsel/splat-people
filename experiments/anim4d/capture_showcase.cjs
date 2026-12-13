// Capture the time-conditioned splats in Chrome at frame-locked timestamps.
// Vite must be running. There is no browser video recording or frame blending.
const { chromium } = require("playwright");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { resolve } = require("node:path");
const { existsSync, readFileSync } = require("node:fs");

const root = resolve(__dirname, "../../out");
const scene = JSON.parse(readFileSync(root + "/curls360-showcase/scene.json"));
const output = resolve(process.argv[2] || root + "/lab/curls-4d.mp4");
const port = process.env.PORT || "5197";
const samples = Number(process.env.SAMPLES || 2);
const width = Number(process.env.WIDTH || 1080);
const height = width * 5 / 4;
const fps = Number(scene.fps) * samples;
const duration = scene.times.length / Number(scene.fps);
const proofs = process.env.PROOFS?.split(",").map(Number);
if (!proofs && existsSync(output)) throw Error("Refusing to replace " + output);
if (![1, 2].includes(samples) || !Number.isInteger(width / 8)) throw Error("Invalid sampling settings");
const view = process.env.VIEW === "turn" ? "turn" : "reel";

async function main() {
  const browser = await chromium.launch({ channel: "chrome" });
  let encoder;
  try {
    const page = await browser.newPage({ viewport: { width, height } });
    const errors = [];
    page.on("pageerror", e => errors.push(e));
    page.on("console", m => { if (m.type() === "error") errors.push(Error(m.text())); });
    await page.goto(`http://127.0.0.1:${port}/anyone.html?subject=curls&trial=showcase&capture&${process.env.WEB ? "web&" : ""}${view}&frame=0`);
    await page.waitForSelector('canvas[data-frame="0"]');
    await page.addStyleTag({ content: "header,#panel{display:none} body{background:radial-gradient(ellipse at 50% 38%,#515052,#151617 84%)}" });
    if (process.env.SSAA !== "0") await page.evaluate(() => document.querySelector("#quality").click());
    async function shot(f) {
      await page.evaluate(async frame => {
        const el = document.querySelector("#time");
        const canvas = document.querySelector("canvas");
        delete canvas.dataset.frame;
        el.value = frame;
        el.dispatchEvent(new Event("input"));
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        if (Number(canvas.dataset.frame) !== frame) throw Error("Missed frame " + frame);
      }, f);
      if (errors.length) throw errors[0];
      return page.screenshot({ path: proofs ? output + "-" + f + ".png" : undefined });
    }
    if (proofs) {
      for (const f of proofs) await shot(f);
      return;
    }
    const args = ["-loglevel", "error", "-nostdin", "-n",
      "-f", "image2pipe", "-framerate", String(fps), "-i", "pipe:0", "-i", root+"/lab/curls-speaks.mp4",
      "-map","0:v", "-map","1:a:0", "-t", String(duration), "-vf","scale=out_color_matrix=bt709,format=yuv420p",
      "-c:v","libx264", "-preset","slow", "-crf","14", "-maxrate","22M", "-bufsize","32M",
      "-color_primaries","bt709","-color_trc","bt709","-colorspace","bt709",
      "-g", String(fps), "-c:a","aac","-ar","48000","-ac","2","-b:a","192k",
      "-af",`apad,afade=t=out:st=${duration-0.05}:d=0.05`,
      "-movflags","+faststart",output];
    encoder = spawn("ffmpeg", args, { stdio: ["pipe", "inherit", "inherit"] });
    const finish = once(encoder, "close");
    for (let i = 0; i < scene.times.length * samples; i++) {
      const bytes = await shot(Math.min(scene.times.length-1, i/samples));
      if (!encoder.stdin.write(bytes)) await once(encoder.stdin, "drain");
      if (i % fps === 0) console.log(i, "of", scene.times.length * samples);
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
