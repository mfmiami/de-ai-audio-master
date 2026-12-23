// Recover low vocal notes still present in the backing instruments. Compare
// both channels as complex vectors. The transfer has to be in phase with
// the vocal estimate and cannot exceed one copy of either shared component.
import {spectrum,frames,bins,hz,clamp} from './periodic.mjs';

export function recover(vocals,other,ratio,guide=null){
  const upper=360,strength=.75*clamp((ratio-.025)/.095);
  if(!(strength>0))return {strength,active:0,transfer:0};
  const n=vocals[0].length,total=frames(n);
  const v=spectrum(),o=spectrum(),count=Math.ceil(upper/hz);
  const gain=new Float64Array(count),band=new Float64Array(count);
  for(let k=1;k<count;k++)band[k]=strength*clamp((k*hz-55)/32)*clamp((upper-k*hz)/(.18*upper));
  const moved=vocals.map(()=>new Float32Array(n));
  let active=0;
  for(let t=0;t<total;t++){
    v.analyze(vocals,t);o.analyze(other,t);
    // Require support above the transfer band as well. Leave low notes
    // by themselves and vocal rests untouched, even on a bass-heavy track.
    let high=0,low=0;
    for(let k=5;k<160;k++){
      const j=bins-k;
      const e=v.re[k]**2+v.im[k]**2+v.re[j]**2+v.im[j]**2;
      if(k<32)low+=e;
      if(k>=38)high+=e;
    }
    const support=clamp(7*Math.sqrt(high/(low+1e-7))-.07);
    if(!support)continue;
    let change=false;
    for(let k=1;k<count;k++){
      if(!band[k])continue;
      const j=bins-k;
      const dot=v.re[k]*o.re[k]+v.im[k]*o.im[k]+v.re[j]*o.re[j]+v.im[j]*o.im[j];
      const vv=v.re[k]**2+v.im[k]**2+v.re[j]**2+v.im[j]**2;
      const oo=o.re[k]**2+o.im[k]**2+o.re[j]**2+o.im[j]**2;
      gain[k]=band[k]*support*clamp(dot/(vv+.10*oo+1e-7));
      if(gain[k]>.001)change=true;
    }
    if(change){v.accumulate(gain,moved,t);active++;}
  }
  let energy=0,shift=0;
  for(let c=0;c<2;c++)for(let i=0;i<n;i++){
    const x=moved[c][i];
    energy+=other[c][i]**2;
    shift+=x*x;
    vocals[c][i]+=x;other[c][i]-=x;
    if(guide)guide[c][i]-=x;
  }
  return {strength,active,transfer:Math.sqrt(shift/(energy+1e-20))};
}
