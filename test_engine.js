const test = require("node:test");
const assert = require("node:assert/strict");
const forward = require("./engine.js");
const verify = require("./check.js");
const engine = require("node:fs").readFileSync(__dirname + "/engine.js","utf8");
const layer = {weights:[0,0,0,0,1,0,0,0,0],bias:[0],pool:true};
const model = {layers:[layer,layer,layer],head:[1],bias:0};
test("max pooling retains the corner and produces one hot activation", () => {
  const x = new Uint8Array(4096);
  x[4095] = 255;
  const r = forward(x,model);
  assert.equal(r.map[63],1);
  assert.equal(r.map.reduce((a,b)=>a+b),1);
  assert.equal(r.score,1/(1+Math.exp(-2/64)));
});
test("no positive activation yields a zero map", () => {
  const r = forward(new Uint8Array(4096),model);
  assert.equal(r.score,.5);
  assert.deepEqual(r.map,Array(64).fill(0));
});
test("empty sample packs and stale runtimes fail validation", () => {
  assert.throws(()=>verify(""),/Stale/);
  assert.throws(()=>verify(engine+'const models={"breastmnist":{"samples":[]},"pneumoniamnist":{}};\n'),/breastmnist/);
});
