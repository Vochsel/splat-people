// Capture three depth-sorted WebGL renders at matching frames with the same camera.
const { chromium } = require("playwright");
const { spawn, execFileSync } = require("node:child_process");
const { once } = require("node:events");
const { resolve } = require("node:path");
const { existsSync, readFileSync } = require("node:fs");

async function capture() {
  const root = resolve(__dirname, "../../out");
  const scene = JSON.parse(readFileSync(root + "/curls360-six/scene.json"));
  const prefix = root + "/lab/curls-eyes-";
  const paths = ["parent", "native", "tracked"].map(id => prefix + id + ".mp4");
  if (paths.some(path => existsSync(path))) throw Error("Capture files already exist");
  const browser = await chromium.launch({ channel: "chrome" });
  try {
    const page = await browser.newPage({ viewport: { width: 640, height: 640 } });
    const errors = [];
    page.on("pageerror", e => errors.push(e));
    await page.goto("http://localhost:5197/anyone.html?subject=curls&trial=six&eyes&clean&arc&frame=0");
    await page.waitForSelector('canvas[data-frame="0"]');
    await page.addStyleTag({ content: "header,#panel{opacity:0}" });
    for (const [index,path] of paths.entries()) {
      const ff = spawn("ffmpeg", ["-v","error","-n","-f","image2pipe","-framerate",String(scene.fps),
        "-i","pipe:0","-c:v","libx264rgb","-preset","fast","-crf","7",path],{stdio:["pipe","inherit","inherit"]});
      const finish = once(ff, "close");
      try {
        await page.evaluate(i => {
          for (const [id,on] of [["detail",i!==0],["eyes",i===2]]) {
            const el = document.getElementById(id);
            if ((el.getAttribute("aria-pressed")==="true") !== on) el.click();
          }
        },index);
        for (let t=0; t<scene.times.length; t++) {
          await page.evaluate(frame => {
            const time = document.querySelector("#time");
            delete document.querySelector("canvas").dataset.frame;
            time.value = frame;
            time.dispatchEvent(new Event("input"));
          },t);
          await page.waitForSelector('canvas[data-frame="' + t + '"]');
          const bytes = await page.screenshot();
          if (errors.length) throw errors[0];
          if (!ff.stdin.write(bytes)) await once(ff.stdin,"drain");
        }
        ff.stdin.end();
        const [status] = await finish;
        if (status) throw Error("Encoding failed " + status);
        console.log(path);
      } finally {
        if (ff.exitCode === null) ff.kill();
      }
    }
  } finally {
    await browser.close();
  }
  const labels = ["100k splats", "Six-camera fit", "Fit + tracked eye splats"];
  const titles=labels.map((s,i)=>`drawtext=fontfile=/System/Library/Fonts/Helvetica.ttc:text='${s}':x=${22+640*i}:y=24:fontsize=30:fontcolor=white`);
  const stack = "[0:v][1:v][2:v]hstack=inputs=3,pad=1920:720:0:80:color=0x121419,"+titles.join(",")+"[v]";
  execFileSync("ffmpeg",["-v","error","-n",...paths.flatMap(p=>["-i",p]),"-i",root+"/lab/curls-speaks.mp4",
    "-filter_complex",stack,"-map","[v]","-map","3:a","-shortest","-c:v","libx264","-crf","12","-pix_fmt","yuv420p",
    "-c:a","aac","-movflags","+faststart",prefix+"comparison.mp4"]);
}
capture().catch(e=>{console.error(e);process.exitCode=1});
