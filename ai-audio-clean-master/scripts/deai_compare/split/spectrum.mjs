// Shared packed stereo FFT for separation, refinement and QA.
import fft from './fft-code.mjs';
const N=4096;
const cos=new Float64Array(N),sin=new Float64Array(N);
for(let half=1;half<N;half*=2){
  const c=Math.cos(-Math.PI/half),s=Math.sin(-Math.PI/half);
  let a=1,b=0;
  for(let j=0;j<half;j++){
    cos[half+j]=a;sin[half+j]=b;
    const prev=a;a=prev*c-b*s;b=prev*s+b*c;
  }
}
// Input in bit-reversed order. The same butterflies serve both directions.
// Use two double-precision butterflies at a time for analysis and synthesis.
function acceleration(){
  try{
    const {memory,run}=new WebAssembly.Instance(new WebAssembly.Module(fft)).exports;
    const [real,imag,c,s]=[0,1,2,3].map(i=>new Float64Array(memory.buffer,i*32768,4096));
    c.set(cos);s.set(sin);
    const sets=new Map([1024,2048,4096].map(n=>[n,[real.subarray(0,n),imag.subarray(0,n)]]));
    return {run,sets};
  }catch{return null}
}
const vector=acceleration();
export const transformMode=()=>vector?'Stereo SIMD':'Scalar';
export function transform(re,im){
  const buffers=vector&&re instanceof Float64Array&&im instanceof Float64Array&&vector.sets.get(re.length);
  if(!buffers||re.length!==im.length)return scalarTransform(re,im);
  buffers[0].set(re);buffers[1].set(im);
  vector.run(re.byteLength);
  re.set(buffers[0]);im.set(buffers[1]);
}
export function scalarTransform(re,im){
  const N=re.length;
  for(let h=1;h<N;h*=2)for(let start=0;start<N;start+=2*h){
    for(let i=start,j=h;i<start+h;i++,j++){
      const k=i+h,x=re[k],y=im[k],a=cos[j]*x-sin[j]*y,b=cos[j]*y+sin[j]*x;
      re[k]=re[i]-a;im[k]=im[i]-b;re[i]+=a;im[i]+=b;
    }
  }
}
