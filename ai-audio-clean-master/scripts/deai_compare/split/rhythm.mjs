// Separate sustained bass from kick tails below 290 Hz. Use one gain for
// both channels and make equal, opposite changes to keep the mix intact.
import {spectrum,bins,frames,hz,clamp,meanSeries} from './periodic.mjs';

const K=26,limit=Float32Array.from({length:K},(_,i)=>clamp((290-i*hz)/95));
const make=n=>new Float32Array(n);
function capture(samples,T,work){
  const values=make(T*K*4),power=make(T*K);
  for(let t=0;t<T;t++){
    work.analyze(samples,t);
    const {re,im}=work;
    for(let k=1;k<K;k++){
      const j=bins-k,p=t*K+k,q=p*4;
      power[p]=Math.sqrt((re[k]**2+im[k]**2+re[j]**2+im[j]**2)*.5);
      values[q]=re[k];values[q+1]=im[k];values[q+2]=re[j];values[q+3]=im[j];
    }
  }
  return {values,power};
}
export function rhythm(bass,drums){
  const n=bass[0].length,T=frames(n);
  const work=spectrum(),b=capture(bass,T,work),d=capture(drums,T,work);
  const mean=meanSeries(d.power,K,4),ones=make(K).fill(1);
  const {re,im}=work;
  let transfer=0,base=0;
  for(let t=0;t<T;t++){
    for(let k=1;k<K;k++){
      const i=t*K+k,p=i*4;
      const B=b.power[i],D=d.power[i];
      const share=B/(B+D+1e-12);
      const emphasis=B*B/(B*B+D*D+1e-20)-share;
      const transient=clamp(D/(mean[i]+1e-9)-.65);
      const gain=.47*limit[k]*emphasis;
      const sustain=gain+.36*limit[k]*clamp(1.8*share)*(1-transient);
      const j=bins-k;
      const x=b.values,y=d.values;
      re[k]=x[p]*gain+y[p]*sustain;
      im[k]=x[p+1]*gain+y[p+1]*sustain;
      re[j]=x[p+2]*gain+y[p+2]*sustain;
      im[j]=x[p+3]*gain+y[p+3]*sustain;
      base+=2*(B*B+D*D);
      transfer+=re[k]**2+im[k]**2+re[j]**2+im[j]**2;
    }
    work.accumulate(ones,bass,t,drums);
  }
  return {bandChange:Math.sqrt(transfer/(base+1e-12))};
}
