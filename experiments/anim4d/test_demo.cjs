// Exercise the local, compact demo without contacting Modal or loading a model.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");

async function main() {
  const browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage({ viewport: { width: 640, height: 800 } });
  const errors = [], requests = [];
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", r => requests.push(r.url()));
  try {
    const base = "http://127.0.0.1:" + (process.env.PORT || "5197");
    await page.goto(base + "/");
    assert.equal(await page.locator("#spin").count(), 1);
    assert.equal(requests.some(url => /\.bin$|decode.worker|curls-4d-v1/.test(url)), false);
    await page.getByRole("link", { name: "4D demo" }).click();
    await page.waitForSelector('canvas[data-frame="0"]');
    assert(requests.some(url => url.endsWith("/curls-4d-v1/eyes.bin")));
    assert(!requests.some(url => url.endsWith(".npz")));
    assert.equal(await page.locator("#play").innerText(), "Play with sound");
    await page.locator("#play").click();
    await page.waitForFunction(() => Number(document.querySelector("#time").value) >= 2);
    await page.locator("#play").click();
    await page.locator("#time").evaluate(input => {
      input.value = "38";
      input.dispatchEvent(new Event("input"));
    });
    await page.waitForSelector('canvas[data-frame="38"]');
    await page.locator("#face").click();
    const face = () => page.screenshot({ clip: { x: 156, y: 160, width: 330, height: 340 } });
    const reference = await face();
    await page.locator("#eyes").click();
    assert(!reference.equals(await face()), "Eyes must change the rendered face");
    await page.locator("#eyes").click();
    assert(reference.equals(await face()), "Toggling eyes must be reversible");
    await page.locator("#angular").click();
    assert(!reference.equals(await face()), "SH must affect the render");
    await page.locator("#angular").click();
    await page.mouse.move(280,330);
    await page.mouse.down();
    await page.mouse.move(340,330,{ steps: 4 });
    await page.mouse.up();
    assert(!reference.equals(await face()), "Paused time should allow an independent orbit");
    assert.equal(await page.locator("#time").inputValue(), "38");
    assert.deepEqual(errors, []);
    console.log("Static entry, opt-in playback, synchronized frame controls and directional rendering passed");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
