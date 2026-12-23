// Look for repeated phrases using only the current recording. Similar
// sections can contribute confidence, never waveform samples or phase.
import {spectrum,frames,meanSeries,clamp,hz,bins} from './periodic.mjs';

const start=9,range=293,end=start+range,friends=8;
const edges=[...new Set(Array.from({length:64},(_,i)=>Math.round(288**(i/63))-1)),range];
const bands=edges.length-1;
const vector=n=>new Float32Array(n);

function neighbours(keys,n){
  const affinity=vector(n*friends),matches=new Uint16Array(n*friends);
  const weights=vector(n);
  function insert(i,j,a){
    let last=(i+1)*friends-1;
    if(affinity[last]>=a)return;
    while(last>i*friends&&affinity[last-1]<a){
      affinity[last]=affinity[last-1];matches[last]=matches[last-1];last--;
    }
    matches[last]=j;affinity[last]=a;
  }
  // Score a short sequence around a candidate. Walk the diagonals to
  // compute each dot product once without a square similarity matrix.
  for(let lag=113;lag<n;lag++){
    const length=n-lag;
    for(let i=0;i<length;i++){
      const a=i*bands,b=a+lag*bands;
      let s=0;
      for(let k=0;k<bands;k++)s+=keys[a+k]*keys[b+k];
      weights[i]=s;
    }
    for(let i=0;i<length;i++){
      const score=.20*(weights[Math.max(0,i-5)]+weights[Math.max(0,i-2)]+weights[i]+
        weights[Math.min(length-1,i+2)]+weights[Math.min(length-1,i+5)]);
      if(score<.865)continue;
      insert(i,i+lag,score);insert(i+lag,i,score);
    }
  }
  return {affinity,matches};
}

function features(vocals,other,n){
  const voice=spectrum(),bed=spectrum(),mag=vector(range);
  const keys=vector(n*bands),part=vector(n*range),prominent=vector(n*range),share=vector(n);
  const v=vector(range),o=vector(range);
  let lead=0,total=0;
  for(let t=0;t<n;t++){
    const frame=2*t+3;
    voice.analyze(vocals,frame);bed.analyze(other,frame);
    let a=0,b=0;
    for(let k=0;k<range;k++){
      const i=k+start,j=bins-i;
      const x=.5*(voice.re[i]+voice.im[j]),y=.5*(voice.im[i]+voice.re[j]);
      const w=.5*(bed.re[i]+bed.im[j]),z=.5*(bed.im[i]+bed.re[j]);
      a+=v[k]=x*x+y*y;
      b+=o[k]=w*w+z*z;
      mag[k]=(Math.sqrt(v[k])+Math.sqrt(o[k]));
    }
    lead+=a;total+=a+b;
    share[t]=a/(a+b+1e-8);
    for(let k=0;k<bands;k++){
      let value=0;
      for(let j=edges[k];j<edges[k+1];j++)value+=mag[j]*mag[j];
      keys[t*bands+k]=value**.26;
    }
    let sum=0;
    for(let k=-16;k<16;k++)sum+=mag[Math.max(k,0)];
    for(let k=0;k<range;k++){
      const i=t*range+k,l=Math.max(k-1,0),r=Math.min(k+1,range-1);
      const u=v[l]+v[k]+v[r];
      part[i]=u/(u+o[l]+o[k]+o[r]+1e-9);
      sum+=mag[Math.min(k+16,range-1)];
      const focus=11*(mag[l]+mag[k]+mag[r])/(sum+1e-9);
      prominent[i]=clamp((focus-.3)/1.4+.35);
      sum-=mag[Math.max(k-16,0)];
    }
  }
  const smooth=meanSeries(keys,bands,1);
  for(let t=0;t<n;t++){
    let d=.1;
    for(let k=0;k<bands;k++)d+=smooth[t*bands+k]**2;
    d=1/Math.sqrt(d);
    for(let k=0;k<bands;k++)smooth[t*bands+k]*=d;
  }
  return {keys:smooth,share,ratio:lead/(total+1e-9),part,prominent:meanSeries(prominent,range,1)};
}
function adjustments({keys,share,ratio,part,prominent},n){
  const {affinity,matches}=neighbours(keys,n);
  const short=meanSeries(share,1,23),long=meanSeries(share,1,84);
  let quiet=0;
  for(const power of short)if(power<.04)quiet++;
  const instrumental=clamp((quiet/n-.07)/.28);
  const trust=clamp((1-ratio)/.35)*clamp((ratio-.20)/.25)*(1-.88*instrumental);
  const forward=vector(n*range),back=vector(n*range),alpha=vector(friends);
  const curve=Float32Array.from({length:range},(_,k)=>clamp((k+start)*hz/130-1)*clamp((3550-(k+start)*hz)/850));
  for(let t=0;t<n;t++){
    const p=t*friends,off=t*range;
    const gate=clamp((affinity[p]-.87)/.075);
    if(!gate||affinity[p+2]===0)continue;
    let weight=0;
    for(let u=0;u<friends;u++)weight+=alpha[u]=Math.exp(45*(affinity[p+u]-affinity[p]));
    const ongoing=clamp(1.6*long[t]);
    for(let k=0;k<range;k++){
      const j=off+k;
      let a=0,b=0;
      for(let u=0;u<friends;u++){
        const v=part[matches[p+u]*range+k];
        a+=alpha[u]*v;b+=alpha[u]*v*v;
      }
      const mean=a/weight,cover=b/(a+.09*weight);
      const confidence=gate*prominent[j]*curve[k];
      forward[j]=confidence*Math.max(0,cover-part[j])*(.73+.27*ongoing)*trust;
      back[j]=confidence*clamp((part[j]-mean)*1.7)*(1-.85*ongoing)*(.55+.45*instrumental);
    }
  }
  return {ratio,quiet:quiet/n,trust,forward,back};
}
export function phrases(vocals,other,guide=null){
  const into=.64,away=.48;
  const size=vocals[0].length,n=Math.floor((size-bins)/2048)+1;
  if(n<235)return {active:0};
  const {forward,back,ratio,quiet,trust}=adjustments(features(vocals,other,n),n);
  const moved=[vector(size),vector(size)];
  const v=spectrum(),o=spectrum(),a=vector(end),b=vector(end);
  let active=0;
  for(let t=0;t<frames(size);t++){
    const row=Math.max(0,Math.min(n-1,(t-3)*.5));
    const lo=Math.floor(row)*range,hi=Math.ceil(row)*range;
    let strength=0;
    for(let k=0;k<range;k++){
      a[k+start]=.5*into*(forward[lo+k]+forward[hi+k]);
      b[k+start]=-.5*away*(back[lo+k]+back[hi+k]);
      strength+=a[k+start]-b[k+start];
    }
    if(strength<1e-4)continue;
    active++;
    v.analyze(vocals,t);o.analyze(other,t);
    o.accumulate(a,moved,t);v.accumulate(b,moved,t);
  }
  let power=0,change=0;
  for(let c=0;c<2;c++)for(let i=0;i<size;i++){
    power+=vocals[c][i]**2;
    const delta=moved[c][i];
    change+=delta*delta;
    vocals[c][i]+=delta;other[c][i]-=delta;
    if(guide)guide[c][i]-=delta;
  }
  return {active,ratio,quiet,trust,change:Math.sqrt(change/(power+1e-20))};
}
