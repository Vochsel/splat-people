// Check that the native comparison preserves the full baseline and changes the face.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const { mkdirSync } = require("node:fs");
const { resolve } = require("node:path");

async function check(trial) {
  const browser = await chromium.launch({ channel: "chrome" });
  try {
    const page = await browser.newPage({ viewport: { width: 840, height: 760 } });
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    const url = `http://127.0.0.1:${process.env.PORT || 5197}/anyone.html?subject=curls&frame=38&face&`;
    const proofs = resolve(__dirname, "../../out/review");
    mkdirSync(proofs, {recursive:true});
    const region = { x: 220, y: 120, width: 400, height: 450 };
    const shot = () => page.screenshot({ clip: region });
    const ready = () => page.getByText(/active ·/).waitFor();
    await page.goto(url + "step=100000&raw");
    await ready();
    const reference = await shot();
    await page.goto(url + "trial=" + trial);
    await ready();
    const button = page.getByRole("button", { name: "Face refinement" });
    assert.equal(await button.getAttribute("aria-pressed"), "true");
    assert.ok(!reference.equals(await shot()));
    await page.screenshot({ path: resolve(proofs, trial + "-viewer.png") });
    await button.click();
    await page.getByRole("heading", { name: /100,000 steps/ }).waitFor();
    assert.ok(reference.equals(await shot()), "Toggled baseline must match the original pixel for pixel");
    await button.click();
    await page.getByRole("heading", { name: /Curls · (Face refinement|Motion vectors|Six cameras)/ }).waitFor();
    assert.equal(await page.locator("#time").inputValue(), "38");
    for (const index of [0,12]) {
      await page.locator("#pose").selectOption("face-" + index);
      await page.screenshot({ path: resolve(proofs, trial + "-camera-" + index + ".png") });
    }
    assert.deepEqual(errors, []);
    console.log(trial, "passed");
  } finally {
    await browser.close();
  }
}
check(process.argv[2] || "surface").catch(e => { console.error(e); process.exitCode = 1; });
