// Count confident vocal bins from all three independent estimates on
// the original grid. Keep 100 ms summaries only. A high level or broad
// agreement can each protect a phrase when the other cue is weak.
const frames=512,bins=1024,plane=frames*bins,hop=1024;
const L=44100*11,left=Math.round(((frames-1)*hop+4096-L)/2);
const vector=n=>new Float64Array(n);
const clip=x=>Math.max(0,Math.min(1,x));
const db=x=>10*Math.log10(Math.max(1e-14,x));
export function activity(length){
  const n=Math.ceil(length/4410);
  return {all:vector(n),yes:vector(n),part:vector(n),count:vector(n)};
}
export function observe(row,pos,n,input,mask,consensus){
  for(let t=0;t<frames;t++){
    const offset=t*hop+2048-left;
    if(offset<0||offset>=n)continue;
    const i=Math.floor((pos+offset)/4410);
    let all=0,yes=0,part=0;
    for(let c=0;c<2;c++){
      const q=c*plane+t*bins;
      for(let j=q+6;j<q+714;j++){
        const e=input[j]**2;
        all+=e;part+=e*mask[j]**2;
        if(consensus[j])yes+=e;
      }
    }
    row.all[i]+=all;row.yes[i]+=yes;
    row.part[i]+=part;row.count[i]++;
  }
}
function rolling(x,r,max=false){
  const n=x.length,y=vector(n);
  for(let i=0;i<n;i++){
    let sum=0;
    for(let j=i-r;j<=i+r;j++){
      const k=j<0?-j-1:j>=n?2*n-j-1:j;
      sum=max?Math.max(sum,x[k]):sum+x[k];
    }
    y[i]=max?sum:sum/(2*r+1);
  }
  return y;
}
export function voiceEnvelope(row){
  const {all,yes,part,count}=row,n=all.length;
  if(n<180)return null;
  const x=part.map((a,i)=>a/Math.max(1,count[i]));
  const t=rolling(all.map((a,i)=>a/Math.max(1,count[i])),44);
  const v=rolling(yes.map((a,i)=>a/Math.max(1,count[i])),44);
  const p=rolling(x,44),peak=rolling(x,15).sort()[Math.floor(.9*n)];
  if(peak<=1e-9)return null;
  let absent=0,active=0;
  const confidence=vector(n);
  for(let i=0;i<n;i++){
    const evidence=db(v[i]/(t[i]+1e-10));
    const level=db(p[i]/peak);
    if(evidence< -45&&level< -8)absent++;
    if(evidence> -20&&level> -8)active++;
    confidence[i]=clip(Math.max((evidence+50)/18,(level+16)/10));
  }
  const trust=clip((absent/n-.025)/.11)*clip((active/n-.06)/.12);
  if(!trust)return null;
  const gain=rolling(rolling(confidence,5,true),3);
  // One bright instrument can look like a singer for a single frame.
  // Count recurring agreement over the same span. A strong isolated
  // syllable can also open the gain immediately. Keep the original floor.
  const strength=clip((trust-.25)/.70);
  const votes=rolling(yes.map((a,i)=>a>all[i]*1e-4?1:0),44);
  const support=votes.map((a,i)=>Math.max(clip((a-.0125)/.05),
    clip((db(yes[i]/(all[i]+1e-10))+15)/5)));
  const limit=rolling(rolling(support,5,true),3);
  for(let i=0;i<n;i++){
    gain[i]=1-.84*Math.max(trust*(1-gain[i]),strength*(1-limit[i]));
  }
  return gain;
}
export function applyEnvelope(vocals,row){
  if(!row)return null;
  const gain=voiceEnvelope(row);
  if(!gain)return {active:0,minimum:1};
  let active=0,minimum=1;
  const [l,r]=vocals;
  for(let i=0;i<gain.length;i++){
    const start=i*4800,a=gain[i],b=gain[Math.min(i+1,gain.length-1)];
    if(a===1&&b===1)continue;
    if(a<.98)active++;
    minimum=Math.min(a,minimum);
    for(let j=0;j<4800&&j+start<l.length;j++){
      const g=a+(b-a)*(j/4800);
      l[start+j]*=g;r[start+j]*=g;
    }
  }
  return {active,minimum};
}
