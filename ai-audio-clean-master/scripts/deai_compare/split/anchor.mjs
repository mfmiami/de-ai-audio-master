// A low voice may be mistaken for bass. Confirm a low register over
// several seconds, then follow the pitch by looking above the disputed band.
// Sustained bass and sub-bass limit the amount transferred in both channels.
import {frames,hz,spectrum,clamp,meanSeries} from './periodic.mjs';

const upper=212,lower=26,steps=53;
const profile=(x,k)=>(x[k-1]+x[k]+x[k+1])/3;
const sample=(x,p)=>x[Math.floor(p)]+(p%1)*(x[Math.floor(p)+1]-x[Math.floor(p)]);
function salience(v,level,table,at,edge,peaks){
  for(let k=1;k<upper-1;k++)edge[k]=profile(v,k);
  edge[0]=edge[1];edge[upper-1]=edge[upper-2];
  for(let k=1;k<upper-1;k++){
    let norm=0;
    for(let j=k-6;j<=k+6;j++)norm+=edge[Math.max(0,Math.min(upper-1,j))];
    peaks[k]=Math.sqrt(edge[k]/(level+1e-9))*clamp(1.3-.73*norm/(13*edge[k]+1e-9));
  }
  for(let j=0;j<steps;j++){
    const f=5+.25*j;
    let value=.4*sample(peaks,f);
    for(let m=2;m<=10;m++){
      const between=m<10?.62*sample(peaks,f*(m-.5)):0;
      value+=(sample(peaks,f*m)-between)/Math.sqrt(Math.sqrt(m));
    }
    table[at+j]=value;
  }
}
// Use continuity between adjacent frames for the second pass. The
// strongest harmonic by itself can jump between the singer and the bass.
const pathPitch=(table,T)=>{
 const best=new Float64Array(T),certainty=best.slice();
 const cost=new Float32Array(steps*steps), link=new Uint8Array(T*steps);
 let a=new Float64Array(steps),b=a.slice();
 for(let j=0;j<steps;j++)for(let k=0;k<steps;k++)cost[j*steps+k]=.65*Math.min(1.52,4.6*Math.abs(Math.log2((k+20)/(j+20))));
 for(let t=0;t<T;t++){
  for(let j=0;j<steps;j++){
   let top=-Infinity,choice=0;
   for(let k=0;k<steps;k++){
    const x=a[k]-cost[j*steps+k];
    if(x>top){top=x;choice=k}
   }
   b[j]=top+table[t*steps+j];
   link[t*steps+j]=choice;
  }
  [a,b]=[b,a];
 }
 let j=a.indexOf(Math.max(...a));
 for(let t=T-1;t>=0;t--){
  best[t]=5+.25*j;
  certainty[t]=clamp((table[t*steps+j]-.68)/.61);
  j=link[t*steps+j];
 }
 return {best,certainty};
};
function root(p,s){
  let j=2;
  for(let k=3;k<11;k++)if(s[p+k]>s[p+j])j=k;
  const a=s[p+j-1],b=s[p+j],c=s[p+j+1];
  const delta=(c-a)/(2*(2*b-a-c)+1e-6);
  return j+Math.max(-.5,Math.min(.5,delta));
}

function anchor(vocals,bass,follow=0){
  const n=vocals[0].length,T=frames(n),work=spectrum();
  const lo=new Float32Array(T),mid=lo.slice(),level=lo.slice();
  const v=new Float32Array(upper),edge=v.slice(),peaks=v.slice();
  const table=new Float32Array(T*steps),lead=new Float32Array(T*lower);
  let low=0,body=0;
  for(let t=0;t<T;t++){
    work.analyze(vocals,t);work.level(v,0,upper);
    for(let k=5;k<16;k++)lo[t]+=v[k]*v[k];
    for(let k=16;k<125;k++)mid[t]+=v[k]*v[k];
    level[t]=Math.sqrt(mid[t]);
    low+=lo[t];body+=mid[t];
    lead.set(v.subarray(0,lower),t*lower);
    salience(v,level[t],table,t*steps,edge,peaks);
  }
  const ratio=low/(low+body+1e-14);
  const trust=clamp((ratio-.023)/.056);
  if(!trust||!body)return {ratio,active:0,transfer:0};
  const energy=meanSeries(lo,1,84),upperBand=meanSeries(mid,1,84);
  const vocal=meanSeries(level,1,40),sub=new Float32Array(T);
  const base=new Float32Array(T*lower),soft=base.slice();
  for(let t=0;t<T;t++){
    work.analyze(bass,t);
    const p=t*lower;
    work.level(base,p,lower);
    for(let k=1;k<6;k++)sub[t]+=base[p+k]**2;
    sub[t]=Math.sqrt(sub[t]);
    for(let k=1;k<lower-1;k++)soft[p+k]=profile(base,p+k);
  }
  const sustain=meanSeries(soft,lower,10);
  // Protect steady bass, including the case where the singer is exactly
  // one octave higher. Pad this activity test with complete windows.
  const steady=base.slice();
  if(T>7)for(let j=0;j<3;j++){
    steady.set(base.subarray(3*lower,4*lower),j*lower);
    steady.set(base.subarray((T-4)*lower,(T-3)*lower),(T-1-j)*lower);
  }
  const first=meanSeries(steady,lower,7);
  for(let i=0;i<steady.length;i++)steady[i]*=steady[i];
  const second=meanSeries(steady,lower,7);
  const moved=[new Float32Array(n),new Float32Array(n)],gain=new Float32Array(lower);
  const path=follow?pathPitch(table,T):null;
  const short=follow?meanSeries(base,lower,2):null;
  let active=0;
  for(let t=0;t<T;t++){
    const p=t*lower,amp=level[t];
    const register=energy[t]/(energy[t]+upperBand[t]+1e-10);
    const gate=trust*clamp((register-.03)/.10)*clamp(2*amp/(vocal[t]+1e-8));
    if(gate<.001)continue;
    const u=t*steps,l=Math.max(0,u-steps),r=Math.min((T-1)*steps,u+steps);
    let top=-Infinity,best=0;
    for(let j=0;j<steps;j++){
      const score=.70*table[u+j]+.15*(table[l+j]+table[r+j]);
      if(score>top){top=score;best=5+.25*j}
    }
    const clear=clamp((top-.4)/.7);
    const freq=follow?root(p,short):0;
    const leadPitch=follow?path.best[t]:0,hint=follow?path.certainty[t]:0;
    const subWeight=clamp(sub[t]*2.3/(amp+1e-7));
    let useful=false;
    for(let k=1;k<lower-1;k++){
      if(follow){
        const band=clamp((k*hz-48)/26)*clamp((295-k*hz)/65);
        const focus=clamp(amp/(2.5*sustain[p+k]+.9*sub[t]+1e-8));
        const balance=clamp((1.2*amp+1.5*lead[p+k])/(1.8*base[p+k]+1e-8));
        const variation=clamp((.99-first[p+k]**2/(second[p+k]+1e-16))/.18);
        const common=clamp(1.8-Math.abs(k-Math.max(1,Math.round(k/freq))*freq)*.78);
        const voice=hint*clamp(2.1-.65*Math.abs(k-leadPitch));
        const body=hint*clamp(1.85-.65*Math.abs(k-2*leadPitch));
        const independent=1-.87*common*subWeight;
        const support=.70+.29*voice+.15*body;
        gain[k]=.90*follow*variation*gate*band*focus*balance*independent*support;
      }else{
        const band=clamp((k*hz-49)/30)*clamp((280-k*hz)/60);
        const focus=clamp(amp/(2.2*sustain[p+k]+.74*sub[t]+1e-8));
        const balance=clamp((1.4*amp+1.5*lead[p+k])/(1.6*base[p+k]+1e-8));
        const local=clamp((.2*amp+2.4*lead[p+k])/(.8*base[p+k]+.2*amp+1e-8));
        const tone=clear*clamp(1.9-.65*Math.abs(best-k));
        const variation=clamp((.995-first[p+k]**2/(second[p+k]+1e-16))/.08);
        gain[k]=.8*variation*gate*band*focus*balance*(.75+.25*local)*(.44+.56*tone);
      }
      if(gain[k]>.001)useful=true;
    }
    if(!useful)continue;
    active++;
    work.analyze(bass,t);work.accumulate(gain,moved,t);
  }
  let power=0,shift=0;
  for(let c=0;c<2;c++)for(let i=0;i<n;i++){
    const x=moved[c][i];
    power+=bass[c][i]**2;
    shift+=x*x;
    vocals[c][i]+=x;bass[c][i]-=x;
  }
  return {ratio,active,transfer:Math.sqrt(shift/(power+1e-20))};
}
export function lowVoice(vocals,bass){
  const initial=anchor(vocals,bass);
  // A very small first correction can be entirely due to window edges
  // on a steady note. Only follow up when the signal supports a transfer.
  const strength=clamp((initial.transfer-.01)/.025);
  if(initial.active>1&&strength)initial.path=anchor(vocals,bass,strength);
  return initial;
}
