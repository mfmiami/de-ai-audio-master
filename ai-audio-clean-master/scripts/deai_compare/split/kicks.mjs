// Look for a repeatable low drum attack under a sustained bass line.
// Only the shared low-frequency component is eligible for correction.
// Both the side signal and the four-stem sum stay unchanged.
const step=24,before=170,after=350,width=before+after;
const clamp=x=>Math.min(1,Math.max(0,x));
const vector=n=>new Float32Array(n);

function taper(sigma){
  const n=Math.ceil(4*sigma),kernel=vector(2*n+1);
  let sum=0;
  for(let j=-n;j<=n;j++)sum+=kernel[j+n]=Math.exp(-.5*(j/sigma)**2);
  for(let j=0;j<kernel.length;j++)kernel[j]/=sum;
  return kernel;
}
const low=taper(1.1*step),dc=taper(18);
function extract([l,r]){
  const n=Math.ceil(l.length/step),out=vector(n),base=vector(n);
  const h=low.length>>1,k=dc.length>>1;
  for(let i=0;i<n;i++){
    const a=i*step-h;
    let sum=0;
    for(let j=Math.max(0,-a),end=Math.min(low.length,l.length-a);j<end;j++){
      sum+=low[j]*(l[a+j]+r[a+j]);
    }
    base[i]=.5*sum;
  }
  for(let i=0;i<n;i++){
    const a=i-k;
    let sum=0;
    for(let j=Math.max(0,-a),end=Math.min(dc.length,n-a);j<end;j++)sum+=dc[j]*base[a+j];
    out[i]=base[i]-sum;
  }
  return out;
}
function dot(x,i,y,j,n){
  let sum=0;
  for(let k=0;k<n;k++)sum+=x[i+k]*y[j+k];
  return sum;
}
const power=(x,i,n)=>Math.sqrt(dot(x,i,x,i,n));
function hits(x){
  const p=vector(x.length);
  let sum=0;
  for(let k=0;k<68;k++)sum+=x[k]*x[k];
  for(let j=34;j<x.length-34;j++){
    p[j]=sum;
    sum+=x[j+34]**2-x[j-34]**2;
  }
  const threshold=Math.max(.00001,.1*p.slice().sort()[Math.floor(.996*p.length)]);
  const candidates=[];
  for(let j=351;j<x.length-750;j++){
    if(p[j]>threshold&&p[j]>=p[j-1]&&p[j]>p[j+1])candidates.push(j);
  }
  candidates.sort((a,b)=>p[b]-p[a]);
  const taken=new Uint8Array(x.length),centers=[];
  for(const j of candidates)if(!taken[j]){
    centers.push(j);taken.fill(1,j-309,j+310);
  }
  return centers;
}
function match(x,at){
  const count=at.length,n=258;
  const mag=at.map(i=>power(x,i-100,n));
  const tries=Math.min(20,count>>2);
  let best=0,found;
  // Try several of the largest hits. Choose the one that agrees with the
  // rest of the performance, allowing for 42.5 ms of onset uncertainty.
  for(let k=0;k<tries;k++){
    const starts=[],scores=[];
    let quality=0;
    for(let a=0;a<count;a++){
      let offset=0,top=-Infinity;
      for(let j=-85;j<=85;j++){
        const corr=dot(x,at[k]-100,x,at[a]+j-100,n);
        if(corr>top){top=corr;offset=j}
      }
      const score=top/(mag[k]*mag[a]+1e-7);
      scores.push(score);starts.push(at[a]+offset-before);
      quality+=score;
    }
    if(quality>best){best=quality;found={starts,scores}}
  }
  return found;
}
function pattern(d,b,starts,scores){
  const ref=vector(width),ratio=[],lengths=[];
  let sum=0;
  for(let j=0;j<starts.length;j++){
    const i=starts[j],x=power(d,i,width),y=power(b,i,width);
    const weight=clamp((scores[j]-.76)*6)*clamp(.8*x/(y+1e-6))**1.8;
    lengths.push(x);
    ratio.push(y/(x+1e-6));
    sum+=weight;
    for(let k=0;k<width;k++)ref[k]+=d[i+k]*weight;
  }
  if(sum<5)return {trust:0};
  for(let k=0;k<width;k++)ref[k]/=sum;
  const norm=power(ref,0,width);
  let agreement=0;
  const similarity=starts.map((i,j)=>{
    const value=clamp(dot(d,i,ref,0,width)/(lengths[j]*norm+1e-7));
    agreement+=value*value;
    return value;
  });
  const overlap=ratio.sort((a,b)=>a-b)[ratio.length>>1];
  const trust=clamp((agreement/starts.length-.57)/.24)*clamp((overlap-.19)/.32);
  return {ref,similarity,trust};
}
const shape=Float32Array.from({length:width},(_,k)=>k<260?.5-.5*Math.cos(k*Math.PI/257):k<300?1:(519-k)/219);
function correction(d,b,starts,{ref,similarity,trust}){
  const out=vector(d.length);
  const core=dot(ref,90,ref,90,80);
  if(core<1e-6)return out;
  const norm=power(ref,0,width);
  const change=vector(width);
  for(let j=0;j<starts.length;j++){
    const loc=starts[j];
    if(similarity[j]<.55)continue;
    const amp=dot(d,loc+90,ref,90,80)/core;
    const drum=power(d,loc,width),bass=power(b,loc,width);
    // A repeating variation can belong to the drummer. Closely matching
    // hits in a second group should keep their own shape and pitch.
    let matches=0;
    for(let k=0;k<starts.length;k++){
      if(k===j)continue;
      const y=power(d,starts[k],width);
      if(dot(d,starts[k],d,loc,width)>.994*drum*y&&++matches>=2)break;
    }
    if(matches>=2)continue;
    if(!(amp>0&&amp*norm<drum*1.45))continue;
    const amount=.40*trust*clamp((similarity[j]-.55)*3.5);
    for(let k=0;k<width;k++)change[k]=amount*shape[k]*(amp*ref[k]-d[loc+k]);
    // Limit any correction when a single hit is much less consistent or
    // the bass drops out during a break.
    const cap=clamp(Math.min(.18*drum,.32*bass)/(power(change,0,width)+1e-9));
    for(let k=0;k<width;k++)out[loc+k]+=cap*change[k];
  }
  return out;
}
const bank=Array.from({length:step},(_,p)=>{
  const fir=new Float64Array(17);
  let sum=0;
  for(let j=-8;j<=8;j++){
    const f=j-p/step;
    const signal=f?Math.sin(Math.PI*f)/(Math.PI*f):1;
    sum+=fir[j+8]=Math.abs(f)>8?0:signal*(.5+.5*Math.cos(Math.PI*f/8));
  }
  return fir.map(c=>c/sum);
});
export function kicks(bass,drums){
  if(drums[0].length<48000*10)return {count:0,trust:0};
  const d=extract(drums),centers=hits(d);
  const count=centers.length;
  if(count<16)return {count,trust:0};
  const found=match(d,centers);
  if(!found)return {count,trust:0};
  const b=extract(bass),fit=pattern(d,b,found.starts,found.scores);
  const {trust}=fit;
  if(trust<=.01)return {count,trust:0};
  const x=correction(d,b,found.starts,fit);
  let amount=0;
  for(let i=8;i<x.length-9;i++){
    if(!x[i]&&!x[i-7]&&!x[i+7])continue;
    for(let j=0;j<step;j++){
      const u=i*step+j,change=dot(x,i-8,bank[j],0,17);
      amount+=change*change;
      drums[0][u]+=change;drums[1][u]+=change;
      bass[0][u]-=change;bass[1][u]-=change;
    }
  }
  return {count,trust,rms:Math.sqrt(amount/drums[0].length)};
}
