// Fused convolution + ReLU + optional 2x2 max pooling. Tensor order is CHW.
function forward(pixels,model){
 let x=Float32Array.from(pixels,p=>(p/255-.5)*4),n=64,channels=1;
 for(const layer of model.layers){
  const {weights,bias,pool}=layer, area=n*n, edge=n+2;
  const padded=new Float32Array(channels*edge*edge);
  for(let c=0;c<channels;c++)for(let y=0;y<n;y++){
   const j=c*area+y*n;
   padded.set(x.subarray(j,j+n),c*edge*edge+(y+1)*edge+1)
  }
  const next=pool?n/2:n,z=new Float32Array(next*next*bias.length);
  for(let f=0;f<bias.length;f++){
   const acc=new Float32Array(area).fill(bias[f]);
   for(let c=0;c<channels;c++){
    const base=(f*channels+c)*9;
    for(let dy=0;dy<3;dy++)for(let dx=0;dx<3;dx++){
     const w=weights[base+dy*3+dx];
     let j=c*edge*edge+(dy)*edge+dx;
     for(let y=0,k=0;y<n;y++,j+=2)
      for(let u=0;u<n;u++,k++,j++)acc[k]+=padded[j]*w;
    }
   }
   let dest=f*next*next;
   if(pool)for(let y=0;y<n;y+=2)for(let u=0;u<n;u+=2){
    const i=y*n+u;z[dest++]=Math.max(0,acc[i],acc[i+1],acc[i+n],acc[i+n+1])
   }else for(let i=0;i<area;i++)z[dest++]=Math.max(0,acc[i])
  }
  x=z;channels=bias.length;n=next
 }
 // For global average pooling and a linear head the logit gradient is w / area.
 const heat=new Float32Array(n*n);let logit=model.bias;
 for(let c=0;c<channels;c++)for(let i=0;i<n*n;i++){
  const v=x[c*n*n+i]*model.head[c]/(n*n);heat[i]+=v;logit+=v
 }
 const peak=Math.max(0,...heat);
 return {score:1/(1+Math.exp(-logit)),map:Array.from(heat,v=>peak?Math.max(0,v/peak):0)}
}
if(typeof module!=='undefined')module.exports=forward;
