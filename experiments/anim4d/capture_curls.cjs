// Render an audio-synchronized orbit through the same shader as the interactive viewer.
const { chromium } = require("playwright");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { existsSync, readFileSync } = require("node:fs");
const { resolve } = require("node:path");

const dir = resolve(__dirname, "../../out");
const dest = resolve(process.argv[2] || dir + "/lab/curls-turn.mp4");
const scene = JSON.parse(readFileSync(dir + "/curls360/scene.json"));
const detail = process.argv.includes("--detail");
const url = "http://localhost:5197/anyone.html?subject=curls&turn&frame=0" + (detail ? "&detail" : "");

async function capture() {
  if (existsSync(dest)) throw Error("Choose a new output file");
  const browser = await chromium.launch({ channel: "chrome" });
  let ff;
  try {
    const page = await browser.newPage({ viewport: { width: 864, height: 1080 } });
    const errors = [];
    page.on("pageerror", error => errors.push(error));
    await page.goto(url);
    await page.waitForSelector('canvas[data-frame="0"]');
    if (detail && !await page.locator("#detail").isVisible()) throw Error("Missing source detail");
    await page.addStyleTag({ content: "header,#panel{display:none}" });
    ff = spawn("ffmpeg", [
      "-loglevel", "error", "-n", "-f", "image2pipe", "-framerate", String(scene.fps), "-i", "pipe:0",
      "-i", dir + "/lab/curls-speaks.mp4", "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
      "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "13", "-c:a", "copy", "-shortest",
      "-movflags", "+faststart", dest
    ], { stdio: ["pipe", "inherit", "inherit"] });
    const finish = once(ff, "close");
    ff.stdin.on("error", error => errors.push(error));
    for (let frame = 0; frame < scene.times.length; frame++) {
      await page.locator("#time").evaluate((slider, index) => {
        slider.value = index;
        slider.dispatchEvent(new Event("input"));
      }, frame);
      await page.waitForSelector('canvas[data-frame="' + frame + '"]');
      const bytes = await page.screenshot();
      if (errors.length) throw errors[0];
      if (!ff.stdin.write(bytes)) await once(ff.stdin, "drain");
    }
    ff.stdin.end();
    const [status] = await finish;
    if (status) throw Error("ffmpeg exit " + status);
    console.log(dest);
  } finally {
    if (ff && ff.exitCode === null) ff.kill();
    await browser.close();
  }
}

capture().catch(error => { console.error(error); process.exitCode = 1; });
