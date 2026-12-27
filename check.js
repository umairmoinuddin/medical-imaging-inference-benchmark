const source=require('fs').readFileSync(__dirname+'/Inference.html','utf8');
const forward=require('./engine.js');
const models=JSON.parse(source.split('const models=')[1].split(';\n')[0]);
for(const [id,m] of Object.entries(models)){
 let delta=0,heatDelta=0,mismatch=0;
 for(const s of m.samples){
  const r=forward(Buffer.from(s.image,'base64'),m),expected=Buffer.from(s.heat,'base64');
  delta=Math.max(delta,Math.abs(r.score-s.expected));
  heatDelta=Math.max(heatDelta,...r.map.map((v,i)=>Math.abs(Math.floor(v*255)-expected[i])));
  if((r.score>=m.metrics.cnn.threshold)!==(s.expected>=m.metrics.cnn.threshold))mismatch++;
 }
 console.log(id,m.samples.length,{delta,heatDelta,mismatch});
 if(mismatch||delta>0.0001||heatDelta>2)throw Error('Runtime mismatch')
}
