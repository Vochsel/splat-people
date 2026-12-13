import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";

const OUT = path.resolve(__dirname, "../out");
const SPLATS = path.resolve(__dirname, "public/splats");
const TYPES = { ".png": "image/png", ".jpg": "image/jpeg", ".mp4": "video/mp4", ".json": "application/json" };

// Live view of pipeline runs in ../out (dev server only)
function runsApi() {
  return {
    name: "runs-api",
    configureServer(server) {
      server.middlewares.use("/api/runs", (_req, res) => {
        const runs = fs.existsSync(OUT)
          ? fs.readdirSync(OUT, { withFileTypes: true }).filter((d) => d.isDirectory() && !d.name.startsWith("_")).map((d) => {
              const dir = path.join(OUT, d.name);
              const files = Object.fromEntries(
                fs.readdirSync(dir).filter((f) => !f.startsWith(".")).map((f) => [f, fs.statSync(path.join(dir, f)).mtimeMs]),
              );
              let status = null;
              try { status = JSON.parse(fs.readFileSync(path.join(dir, "status.json"), "utf8")); } catch {}
              let v2v = null; // which video-to-video model made the photoreal video
              try { v2v = JSON.parse(fs.readFileSync(path.join(dir, "v2v.json"), "utf8")); } catch {}
              const splat = fs.existsSync(path.join(SPLATS, `${d.name}.ply`));
              const updated = Math.max(0, ...Object.values(files));
              return { name: d.name, files, status, v2v, splat, updated };
            }).sort((a, b) => b.updated - a.updated)
          : [];
        res.setHeader("Content-Type", "application/json");
        res.end(JSON.stringify(runs));
      });
      // turntable.html posts its frames here -> ../out/_turntable/<name>/NNNN.png
      server.middlewares.use("/api/frame", (req, res) => {
        const u = new URL(req.url, "http://x");
        const name = u.searchParams.get("name").replace(/[^\w-]/g, "");
        const dir = path.join(OUT, "_turntable", name);
        fs.mkdirSync(dir, { recursive: true });
        const chunks = [];
        req.on("data", (c) => chunks.push(c));
        req.on("end", () => {
          fs.writeFileSync(path.join(dir, `${String(+u.searchParams.get("i")).padStart(4, "0")}.png`), Buffer.concat(chunks));
          res.end("ok");
        });
      });
      server.middlewares.use("/out", (req, res, next) => {
        const file = path.join(OUT, decodeURIComponent(req.url.split("?")[0]));
        if (!file.startsWith(OUT) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) return next();
        const size = fs.statSync(file).size;
        const type = TYPES[path.extname(file)] || "application/octet-stream";
        const range = req.headers.range?.match(/bytes=(\d+)-(\d*)/);
        if (range) { // videos need range requests to seek in Safari
          const start = +range[1], end = range[2] ? +range[2] : size - 1;
          res.writeHead(206, { "Content-Type": type, "Content-Range": `bytes ${start}-${end}/${size}`, "Accept-Ranges": "bytes", "Content-Length": end - start + 1 });
          fs.createReadStream(file, { start, end }).pipe(res);
        } else {
          res.writeHead(200, { "Content-Type": type, "Content-Length": size, "Accept-Ranges": "bytes", "Cache-Control": "no-cache" });
          fs.createReadStream(file).pipe(res);
        }
      });
    },
  };
}

export default defineConfig({
  plugins: [runsApi()],
  build: { rollupOptions: { input: { main: "index.html", runs: "runs.html", turntable: "turntable.html", anyone: "anyone.html", play4d: "play4d.html", curls: "curls.html" } } },
});
