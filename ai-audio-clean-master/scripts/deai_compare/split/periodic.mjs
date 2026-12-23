// Stereo STFT helpers for 48 kHz. The original samples are immutable
// during each transform. A second Hann window restores unity at 4x overlap.
import {transform} from './spectrum.mjs';

export const bins=4096,hop=bins/4,hz=48000/bins;
const reverse=new Uint16Array(bins),win=new Float64Array(bins);
for(let i=0;i<bins;i++){
  reverse[i]=(reverse[i>>1]>>1)|((i&1)*(bins/2));
  win[i]=.5-.5*Math.cos(2*Math.PI*i/bins);
}
export const clamp=x=>Math.min(1,Math.max(0,x));
export const frames=n=>3+Math.ceil(n/hop);
export function spectrum(){
  const re=new Float64Array(bins),im=new Float64Array(bins);
  const a=new Float64Array(bins),b=new Float64Array(bins);
  return {
    re,im,
    analyze([l,r],frame){
      const start=(frame-3)*hop,n=l.length;
      for(let j=0;j<bins;j++){
        const i=start+j,u=reverse[j];
        re[u]=i<0||i>=n?0:l[i]*win[j];
        im[u]=i<0||i>=n?0:r[i]*win[j];
      }
      transform(re,im);
    },
    level(target,offset,count){
      target[offset]=Math.hypot(re[0],im[0]);
      for(let j=1;j<count;j++){
        const k=bins-j;
        target[offset+j]=Math.sqrt((re[j]**2+im[j]**2+re[k]**2+im[k]**2)*.5);
      }
    },
    // Add a stereo correction. Optionally take it from another pair.
    accumulate(gain,[l,r],frame,subtract=null){
      const start=(frame-3)*hop;
      a.fill(0);b.fill(0);
      for(let j=1;j<gain.length;j++){
        const k=bins-j,g=gain[j];
        a[reverse[j]]=g*re[j];b[reverse[j]]=-g*im[j];
        a[reverse[k]]=g*re[k];b[reverse[k]]=-g*im[k];
      }
      transform(a,b);
      for(let j=Math.max(0,-start);j<bins&&j+start<l.length;j++){
        const c=win[j]/(1.5*bins);
        const left=a[j]*c,right=-b[j]*c;
        l[j+start]+=left;r[j+start]+=right;
        if(subtract){
          subtract[0][j+start]-=left;
          subtract[1][j+start]-=right;
        }
      }
    }
  };
}
export function meanSeries(values,width,radius){
  const n=values.length/width,out=new Float32Array(values.length);
  const sums=new Float64Array(width);
  for(let frame=-radius;frame<n;frame++){
    const prev=frame-radius-1,next=frame+radius;
    const len=Math.min(n-1,next)-Math.max(0,prev+1)+1;
    for(let k=0;k<width;k++){
      if(next<n)sums[k]+=values[next*width+k];
      if(prev>=0)sums[k]-=values[prev*width+k];
      if(frame>=0)out[frame*width+k]=Math.max(0,sums[k]/len);
    }
  }
  return out;
}
