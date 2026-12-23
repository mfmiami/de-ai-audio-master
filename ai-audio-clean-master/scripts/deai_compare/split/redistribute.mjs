// Local stereo-linked exchanges between already separated sources. An
// additive exchange keeps the complete mix invariant. The same amount
// leaves the guide, so Other Clean cannot reintroduce it through blending.
import {transform} from './spectrum.mjs';

const clamp=v=>Math.min(1,Math.max(0,v));
const zeros=n=>new Float64Array(n);
const plans=new Map();
function plan(n){
  if(!plans.has(n)){
    const order=new Uint16Array(n),win=zeros(n);
    for(let i=0;i<n;i++){
      order[i]=(order[i>>1]>>1)|((i&1)*n/2);
      win[i]=Math.sin(Math.PI*(i+.5)/n);
    }
    plans.set(n,{order,win});
  }
  return plans.get(n);
}
function read(pair,at,{win,order},[re,im]){
  const [l,r]=pair;
  for(let i=0;i<win.length;i++){
    const k=order[i],j=at+i;
    re[k]=j>=0&&j<l.length?l[j]*win[i]:0;
    im[k]=j>=0&&j<r.length?r[j]*win[i]:0;
  }
  transform(re,im);
}
function power([a,b],k,j){
  return a[k]*a[k]+a[j]*a[j]+b[k]*b[k]+b[j]*b[j];
}
function squared([l,r]){
  let sum=0;
  for(let i=0;i<l.length;i++)sum+=l[i]*l[i]+r[i]*r[i];
  return sum;
}
function exchange(parts,role,n,inputs,filter){
  const target=parts[role],other=parts.other,guide=parts.guide;
  const config=plan(n),{win,order}=config,hop=n/2,length=target[0].length;
  const frames=inputs.map(()=>[zeros(n),zeros(n)]);
  const re=zeros(n),im=zeros(n),left=zeros(hop),right=zeros(hop);
  const mask=zeros(hop+1);
  const [r,i]=frames[1];
  let moved=0;
  for(let start=-hop;start<length;start+=hop){
    for(let j=0;j<inputs.length;j++)read(inputs[j],start,config,frames[j]);
    const edge=clamp(Math.min(start,length-start-n)/(hop*2));
    filter(frames,mask);
    for(let k=0;k<=hop;k++){
      const j=(n-k)%n,p=order[k],q=order[j],gain=mask[k]*edge;
      re[p]=gain*r[k];im[p]=-gain*i[k];
      re[q]=gain*r[j];im[q]=-gain*i[j];
    }
    transform(re,im);
    // Stop writing at the next analysis window. The untouched second half
    // is still needed for the next frame. Two sine windows sum to unit power.
    for(let j=0;j<hop;j++){
      const t=start+j;
      if(t>=0&&t<length){
        const a=left[j]+re[j]*win[j]/n,b=right[j]-im[j]*win[j]/n;
        moved+=a*a+b*b;
        target[0][t]+=a;target[1][t]+=b;
        other[0][t]-=a;other[1][t]-=b;
        if(guide){guide[0][t]-=a;guide[1][t]-=b}
      }
      left[j]=re[j+hop]*win[j+hop]/n;
      right[j]=-im[j+hop]*win[j+hop]/n;
    }
  }
  return moved;
}

// Restore partials only while the model finds an active low note. Track
// the strongest peak's fractional bin and allow detuning on higher partials.
// The transfer tapers to zero at 440 Hz. Silence and near-solo bass bypass it.
export function bassHarmonics(parts){
  const {bass,other}=parts,energy=squared(bass),bed=squared(other);
  const share=bed/(bed+energy+1e-12);
  // With a dominant bass even a quiet bed can hold substantial spill.
  // Ease in when either part is very sparse. The local note check below
  // decides which windows and partials qualify for a transfer.
  const support=.94*clamp((share-.01)/.045)*clamp((1-share)/.065);
  if(!support||energy<1e-10)return {support,ratio:0};
  const n=4096,hz=48000/n,end=Math.ceil(440/hz);
  const floor=energy/bass[0].length*n*n*.25*.015;
  const p=zeros(end);
  let recent=0;
  const moved=exchange(parts,'bass',n,[bass,other],([b,o],mask)=>{
    let low=0,residual=0,peak=0,f0=0;
    for(let k=1;k*hz<155;k++){
      p[k]=power(b,k,n-k);
      if(k<2)continue;
      low+=p[k];residual+=power(o,k,n-k);
      if(p[k]>peak){peak=p[k];f0=k}
    }
    if(f0){
      p[f0+1]=power(b,f0+1,n-f0-1);
      const l=Math.log(p[f0-1]+1e-10),r=Math.log(p[f0+1]+1e-10);
      const curvature=l+r-2*Math.log(p[f0]+1e-10);
      if(curvature< -1e-9)f0+=Math.max(-.5,Math.min(.5,.5*(l-r)/curvature));
    }
    recent=Math.max(recent*.69,low);
    // Release follows the note, but recovery requires current evidence.
    // A stopped bass must never pick up a lingering keyboard or guitar.
    const present=low/(low+.04*floor);
    const active=present*(low+.25*recent)/(low+.25*recent+.04*residual+floor);
    const voiced=clamp((peak/(low+1e-12)-.10)/.32)*clamp(low/(floor+1e-9));
    for(let k=1;k<end;k++){
      const partial=f0>=2?Math.max(1,Math.round(k/f0)):0;
      const distance=(k-f0*partial)/(.95+.11*partial);
      const harmonic=partial?voiced*Math.exp(-.5*distance*distance):0;
      const f=k*hz;
      const amount=.22*clamp((200-f)/100)+.46*clamp((440-f)/240);
      mask[k]=support*active*amount*(.62+.38*harmonic);
    }
  });
  return {support,ratio:moved/energy};
}

// Keep the specialist in charge of the stereo image. The first model
// contributes a little more to the centre than it does to the sides.
// Smooth the confidence over 20 ms. A silent specialist stays silent.
export function combineVocals(voice,prior,bed){
  const n=voice[0].length,hop=960;
  let left=0;
  for(let begin=0;begin<n;begin+=hop){
    const end=Math.min(n,begin+hop);
    let e=0,s=0;
    for(let i=begin;i<end;i++){
      e+=voice[0][i]**2+voice[1][i]**2;
      s+=prior[0][i]**2+prior[1][i]**2;
    }
    const right=e/(e+.02*s+1e-18);
    if(!begin)left=right;
    for(let i=begin;i<end;i++){
      const w=left+(right-left)*(i-begin+.5)/(end-begin);
      const l=prior[0][i]-voice[0][i],r=prior[1][i]-voice[1][i];
      const mid=.5*.18*w*(l+r),side=.5*.08*w*(l-r);
      voice[0][i]+=mid+side;
      voice[1][i]+=mid-side;
      // Complementary exchange also keeps the direct Other guide valid.
      bed[0][i]+=prior[0][i]-voice[0][i];
      bed[1][i]+=prior[1][i]-voice[1][i];
    }
    left=right;
  }
}

// Recover overlapping voice where local and recent evidence agree.
export function voiceDetail(parts,strength=1){
  if(!(strength>0))return 0;
  const {vocals,other,drums,bass}=parts;
  const n=2048,hz=48000/n,limit=Math.ceil(10400/hz);
  const vp=zeros(limit),op=zeros(limit),energy=squared(vocals);
  if(energy<1e-10)return 0;
  const moved=exchange(parts,'vocals',n,[vocals,other,drums,bass],([v,o,d,b],mask)=>{
    for(let k=1;k<limit;k++){
      const j=n-k,f=hz*k;
      const V=power(v,k,j),O=power(o,k,j),D=power(d,k,j),B=power(b,k,j);
      vp[k]=vp[k]*.84+.16*V;
      op[k]=op[k]*.84+.16*O;
      const share=V/(V+O+1e-12),support=vp[k]/(vp[k]+op[k]+1e-10);
      const dot=v[0][k]*o[0][k]+v[0][j]*o[0][j]+v[1][k]*o[1][k]+v[1][j]*o[1][j];
      const agree=clamp(dot/Math.sqrt(V*O+1e-12));
      const mix=(V+O)/(V+O+D+B+1e-12);
      const body=clamp((f-100)/110)*clamp((10400-f)/4600);
      mask[k]=strength*body*clamp(3*share)*(.23+.14*support+.095*agree)*(.55+.45*mix);
    }
  });
  return moved/energy;
}

// Use local agreement to find material that belongs to an audible phrase.
// A second detector can mistake a synth for a singer. Require independent
// voice activity in the surrounding six seconds. Only move sound already in
// Other. Never copy samples from the second classifier into the output.
export function supportVoice(parts,aux){
  const {vocals,other}=parts,length=vocals[0].length;
  if(aux.length!==2||aux.some(a=>a.length!==length))throw Error('Invalid vocal estimate.');
  const hop=960,steps=Math.ceil(length/hop);
  const history=Array.from({length:4},()=>zeros(steps+1));
  for(let p=0;p<steps;p++){
    const end=Math.min(length,(p+1)*hop);
    let v=0,s=0,o=0,vs=0;
    for(let j=p*hop;j<end;j++)for(let ch=0;ch<2;ch++){
      const a=vocals[ch][j],b=aux[ch][j],c=other[ch][j];
      v+=a*a;s+=b*b;o+=c*c;vs+=a*b;
    }
    for(const [k,x] of [v,s,o,vs].entries())history[k][p+1]=history[k][p]+x;
  }
  const [V,S,O,VS]=history;
  const powerV=V[steps]/steps,powerS=S[steps]/steps,bed=O[steps]/steps;
  if(!Number.isFinite(powerV+powerS+bed))throw Error('Non-finite vocal estimate.');
  if(powerS<1e-10||powerV<1e-10||powerV<.005*bed||bed<.008*powerV)return {moved:0};
  const window=(v,p,r=4)=>{
    const a=Math.max(0,p-r),b=Math.min(steps,p+r+1);
    return (v[b]-v[a])/(b-a);
  };
  const control=zeros(steps),gap=zeros(steps);
  for(let p=0;p<steps;p++){
    const v=window(V,p),s=window(S,p),o=window(O,p);
    const active=clamp((window(V,p,150)/powerV-.0001)/.0008);
    const present=clamp((s/powerS-.003)/.04);
    const confidence=clamp((s/(s+o+1e-12)-.02)/.28);
    const agreement=clamp((window(VS,p)/Math.sqrt(v*s+1e-16)-.05)/.45);
    control[p]=active*present*clamp(confidence+agreement);
    gap[p]=clamp((s-v)/(s+1e-12));
  }
  const n=2048,hz=48000/n,limit=Math.ceil(11025/hz);
  const floor=powerS/(hop*2)*.5;
  let at=0;
  const moved=exchange(parts,'vocals',n,[vocals,other,aux],([v,o,s],mask)=>{
    const p=Math.min(steps-1,Math.floor(at/hop));
    at+=n/2;
    const strength=control[p]*(.5+.27*gap[p]);
    for(let k=1;k<limit;k++){
      const j=n-k;
      const x=power(s,k,j),y=power(o,k,j);
      let d=0;
      for(let c=0;c<2;c++)d+=o[c][k]*(s[c][k]-v[c][k])+o[c][j]*(s[c][j]-v[c][j]);
      const band=clamp((hz*k-110)/160)*clamp((11025-hz*k)/3000);
      mask[k]=strength*band*(x/(x+floor))*clamp(d/(y+.04*floor));
    }
  });
  return {moved:moved/V[steps]};
}
