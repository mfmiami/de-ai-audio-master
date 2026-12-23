import converter from './resample-code.mjs';
// Bounded RIFF parsing and sample-accurate stereo conversion. Don't use
// decodeAudioData here: the browser's playback rate may differ from the mix.
export async function readWave(file) {
  if (!file || file.size > 240000000) throw Error('Choose a stereo WAV up to 240 MB.');
  const v=new DataView(await file.arrayBuffer());
  const fail=()=>{ throw Error('Use a complete 48 kHz stereo WAV, PCM or floating point.'); };
  if(v.byteLength<44 || v.getUint32(8)!==0x57415645) fail();
  const le=v.getUint32(0)===0x52494646;
  if(!le && v.getUint32(0)!==0x52494658) fail();
  const u32=i=>v.getUint32(i,le), u16=i=>v.getUint16(i,le);
  const end=Math.min(v.byteLength,8+u32(4));
  let kind,width,base,size;
  for(let at=12;at+8<=end;){
    const id=v.getUint32(at),bytes=u32(at+4);at+=8;
    if(id===0x666d7420){
      if(bytes<16||at+bytes>end||u16(at+2)!==2||u32(at+4)!==48000) fail();
      kind=u16(at);width=u16(at+14)/8;
      if(kind===65534){if(bytes<40||u16(at+16)<22)fail();kind=u32(at+24);}
      if(u16(at+12)!==width*2 || !(kind===1&&[2,3,4].includes(width)||kind===3&&[4,8].includes(width)))fail();
    } else if(id===0x64617461){base=at;size=bytes===0xffffffff?end-at:bytes;}
    if(base&&kind)break;
    at+=bytes+(bytes&1);
  }
  if(!base||!kind||base+size>end||size%(width*2)) fail();
  const n=size/(width*2);
  if(n<96000||n>15360000)throw Error('Use a mix between 2 seconds and 5 minutes 20 seconds.');
  const out=[new Float32Array(n),new Float32Array(n)];
  const sample=kind===3?(width===4?i=>v.getFloat32(i,le):i=>v.getFloat64(i,le)):
    width===2?i=>v.getInt16(i,le)/32768:width===4?i=>v.getInt32(i,le)/2147483648:
    le?i=>(v.getUint16(i,true)+(v.getInt8(i+2)<<16))/8388608:
       i=>((v.getInt8(i)<<16)+v.getUint16(i+1))/8388608;
  for(let i=0,at=base;i<n;i++,at+=width*2){
    const l=sample(at),r=sample(at+width);
    if(!Number.isFinite(l+r)||Math.max(Math.abs(l),Math.abs(r))>16) throw Error('Invalid or extreme samples in this WAV.');
    out[0][i]=l;out[1][i]=r;
  }
  return out;
}

// Band-limited rational 48 ↔ 44.1 kHz conversion. Symmetric Blackman-windowed
// sinc, compensated delay and exact target length, even at the two file edges.
const kernels=new Map();
function kernel(up,down){
  const key=up+'/'+down;
  if(kernels.has(key))return kernels.get(key);
  const radius=48,taps=2*radius,cut=.969*Math.min(1,up/down);
  const coeff=new Float64Array(up*taps);
  for(let p=0;p<up;p++){
    let sum=0;
    for(let k=0;k<taps;k++){
      const d=k-radius+1-p/up,t=Math.PI*d/radius;
      const sinc=d===0?cut:Math.sin(Math.PI*d*cut)/(Math.PI*d);
      sum+=coeff[p*taps+k]=sinc*(.42+.5*Math.cos(t)+.08*Math.cos(2*t));
    }
    for(let k=0;k<taps;k++)coeff[p*taps+k]/=sum;
  }
  kernels.set(key,coeff);
  return coeff;
}

// The scalar path also provides a reference for local conversion benchmarks.
export function convert(x,up,down,n){
  const coeff=kernel(up,down),taps=96,radius=48;
  const padded=new Float32Array(x.length+taps+2);
  padded.set(x,radius-1);
  const y=new Float32Array(n);
  for(let j=0,a=0;j<n;j++,a+=down){
    const ix=Math.floor(a/up),offset=(a-ix*up)*taps;
    let s=0;
    for(let k=0;k<taps;k++)s+=padded[ix+k]*coeff[offset+k];
    y[j]=s;
  }
  return y;
}

let engine;
function loadKernel(){
  if(engine===undefined){
    engine=null;
    try{
      const {memory,run}=new WebAssembly.Instance(new WebAssembly.Module(converter)).exports;
      const buffers=[1,2,3,4].map(k=>new Float32Array(memory.buffer,k*131072,32768));
      engine={run,buffers,table:new Float64Array(memory.buffer,0,160*96)};
    }catch{ /* SIMD unavailable or blocked. Retain the same scalar filter. */ }
  }
  return engine;
}
export const conversionMode=()=>loadKernel()?'Stereo SIMD':'Scalar';
export function convertPair(input,up,down,n){
  if(!((up===147&&down===160)||(up===160&&down===147)||
       (up===125&&down===128)||(up===128&&down===125))||
     !Number.isSafeInteger(n)||n<=0||input.length!==2||
     input.some(x=>!(x instanceof Float32Array)||x.length*up!==n*down)){
    throw Error('Inconsistent stereo conversion ratio or length');
  }
  const fast=loadKernel();
  if(!fast)return input.map(x=>convert(x,up,down,n));
  const {run,buffers,table}=fast;
  const output=[new Float32Array(n),new Float32Array(n)];
  table.set(kernel(up,down));
  // A block spans whole polyphase cycles. Include real context from adjacent
  // blocks and pad only the two physical ends of the recording.
  for(let j=0,offset=0;j<n;j+=up*144,offset+=down*144){
    const count=Math.min(n-j,up*144),inputCount=count*down/up+96;
    const from=offset-47;
    for(let c=0;c<2;c++){
      const source=input[c];
      if(from<0||from+inputCount>source.length)buffers[c].fill(0,0,inputCount);
      buffers[c].set(source.subarray(Math.max(0,from),from+inputCount),Math.max(0,-from));
    }
    run(up,down,count,inputCount);
    for(let c=0;c<2;c++)output[c].set(buffers[2+c].subarray(0,count),j);
  }
  return output;
}

export function encode24(pair,scale=1){
  const n=pair[0].length,b=new Uint8Array(44+6*n),v=new DataView(b.buffer);
  const put=(i,s)=>{for(const ch of s)b[i++]=ch.charCodeAt(0)};
  put(0,'RIFF');put(8,'WAVEfmt ');put(36,'data');
  for(const [i,z] of [[4,b.length-8],[16,16],[24,48000],[28,288000],[40,b.length-44]])v.setUint32(i,z,true);
  for(const [i,z] of [[20,1],[22,2],[32,6],[34,24]])v.setUint16(i,z,true);
  for(let i=0,k=44;i<n;i++)for(let c=0;c<2;c++){
    const a=Math.round(pair[c][i]*scale*8388608);
    if(a>8388607||a< -8388608||!Number.isFinite(a))throw Error('This stem cannot be encoded without clipping.');
    b[k++]=a;b[k++]=a>>>8;b[k++]=a>>>16;
  }
  return b;
}
