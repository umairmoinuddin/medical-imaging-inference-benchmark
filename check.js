const fs = require("node:fs");
const assert = require("node:assert/strict");
const forward = require("./engine.js");

function verify(page, sizes) {
  const engine = fs.readFileSync(__dirname + "/engine.js", "utf8");
  assert.ok(page.includes(engine), "Stale browser engine. Rebuild with export.py.");
  const models = JSON.parse(page.split("const models=")[1].split(";\n")[0]);
  if (!sizes) {
    sizes = { breastmnist: 156, pneumoniamnist: 624 };
    if ("unique/breastmnist" in models) Object.assign(sizes, {"unique/breastmnist":155,"unique/pneumoniamnist":621});
    if ("screened/breastmnist" in models) Object.assign(sizes, {"screened/breastmnist":133,"screened/pneumoniamnist":621});
  }
  assert.deepEqual(Object.keys(models).sort(), Object.keys(sizes).sort());
  for (const [id, m] of Object.entries(models)) {
    assert.equal(m.samples.length, sizes[id], id);
    const t = m.metrics.cnn.threshold;
    assert.ok(Number.isFinite(t) && t >= 0 && t <= 1);
    let delta = 0, heatDelta = 0, mismatch = 0;
    for (const s of m.samples) {
      const pixels = Buffer.from(s.image, "base64");
      const heat = Buffer.from(s.heat, "base64");
      assert.equal(pixels.length, 4096);
      assert.equal(heat.length, 64);
      const r = forward(pixels, m);
      assert.ok(Number.isFinite(s.expected) && Number.isFinite(r.score));
      assert.equal(r.map.length, 64);
      assert.ok(r.map.every(v => Number.isFinite(v) && v >= 0 && v <= 1));
      delta = Math.max(delta, Math.abs(r.score - s.expected));
      heatDelta = Math.max(heatDelta, ...r.map.map((v,i) => Math.abs(Math.floor(v*255) - heat[i])));
      if ((r.score >= t) !== (s.expected >= t)) mismatch++;
    }
    console.log(id, m.samples.length, {delta, heatDelta, mismatch});
    assert.ok(!mismatch && delta <= 0.0001 && heatDelta <= 2, "Runtime mismatch");
  }
}
if (require.main === module) verify(fs.readFileSync(__dirname + "/Inference.html", "utf8"));
module.exports = verify;
