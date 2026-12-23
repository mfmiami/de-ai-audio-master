// A separate listening/export version of Other. The four full stems have
// already been balanced. Preserve them as the way to re-create the stereo mix.
// Use only estimates from the stereo input, never the user’s reference stems.
import {transform} from './spectrum.mjs';

const N=1024,H=N/2,K=H+1,span=21,slots=2*span+2;
const zeros=(n=N)=>new Float64Array(n);
const win=zeros(),rev=new Uint16Array(N),shelf=zeros(K),limitSq=zeros(K),treble=zeros(K);
const clamp=x=>Math.min(1,Math.max(0,x));
for(let k=0;k<N;k++){
  rev[k]=(rev[k>>1]>>1)|((k&1)*H);
  win[k]=Math.sin(Math.PI*(k+.5)/N);
  const hz=k*48000/N;
  if(k<K){
    const low=clamp((210-hz)/150),high=clamp((hz-1500)/1800);
    treble[k]=clamp((hz-2600)/2900);
    shelf[k]=.35*low+.02*high;
    limitSq[k]=(.76-.43*high-.03*low)**2;
  }
}
// Only seek a second estimate when Other carries appreciable energy and
// shares a substantial fraction of that energy with the foreground. Fade
// its influence near the threshold. Do less when the voice is in the back.
export function planIsolation(quality){
  const [v,,,o]=quality.groups;
  const guide=clamp((o.share-.06)/.05)*clamp((o.ambiguity-.075)/.025);
  // A prominent accompaniment can share pitches with the lead. Ease
  // the ceiling down as its share rises, even with a loud singer.
  const ceiling=.72+.48*clamp((.34-o.share)/.14);
  const drive=Math.min(ceiling,.42+.78*clamp((v.share-.04)/.28));
  const blend=.51+.08*clamp((drive-.52)/.55);
  const backing=clamp((o.share-.04)/.06);
  return {guide,drive,blend,backing};
}
function read(pair,start,n,r,i){
  const [l,h]=pair;
  for(let k=0;k<N;k++){
    const t=start+k,j=rev[k];
    r[j]=t>=0&&t<n?l[t]*win[k]:0;
    i[j]=t>=0&&t<n?h[t]*win[k]:0;
  }
  transform(r,i);
}
function energy(x,y,k,j){
  return x[k]*x[k]+y[k]*y[k]+x[j]*x[j]+y[j]*y[j];
}
function alignment(x,y,o,p,k,j){
  return x[k]*o[k]+y[k]*p[k]+x[j]*o[j]+y[j]*p[j];
}
// Local coherence stays bounded when either estimate is very quiet.
function coherence(dot,u,w){
  if(dot<=0||u<=0||w<=0)return 0;
  return Math.min(1,dot/Math.sqrt((u+.0003*w)*(w+.0003*u)+1e-10));
}
function frame(){
  return {o:zeros(),p:zeros(),e:zeros(),f:zeros(),v:zeros(),w:zeros(),cross:zeros(K*5),share:zeros(K),front:0,total:0};
}
function analyze(parts,c,start,n,d,di,b,bi){
  const {v,w,o,p,share,cross}=c;
  read(parts.other,start,n,o,p);
  if(parts.guide)read(parts.guide,start,n,c.e,c.f);
  read(parts.vocals,start,n,v,w);
  read(parts.drums,start,n,d,di);
  read(parts.bass,start,n,b,bi);
  let total=0,front=0;
  // The two complex bins pack left + i*right. Summing their powers
  // gives twice the stereo energy. Use one gain per pair for both ears.
  for(let k=0,a=0;k<K;k++,a+=5){
    const j=(N-k)%N;
    const O=energy(o,p,k,j),V=energy(v,w,k,j),D=energy(d,di,k,j),B=energy(b,bi,k,j);
    const u=V+D+B;
    const weight=k===j?.5:1;
    front+=weight*u;total+=weight*(u+O);
    cross[a]=O;cross[a+1]=V;cross[a+2]=D;
    cross[a+3]=alignment(v,w,o,p,k,j);
    cross[a+4]=alignment(d,di,o,p,k,j);
    const l=v[k]+d[k]+b[k],r=w[k]+di[k]+bi[k];
    const x=v[j]+d[j]+b[j],y=w[j]+di[j]+bi[j];
    share[k]=(l*l+r*r+x*x+y*y)/(u+O+2e-10);
  }
  c.front=front;c.total=total;
}
function slide(sum,add,sub,factor){
  if(sub)for(let i=0;i<sum.length;i++)sum[i]+=add[i]-sub[i];
  else for(let i=0;i<sum.length;i++)sum[i]+=factor*add[i];
}
function reduce(c,local,bed,active,edge,r,i,plan){
  const {v,w,o,p,e,f,cross}=c;
  const strength=edge*plan.drive;
  const backing=plan.backing??1;
  // Centered five-bin and 51-bin box filters with replicated endpoints.
  let O=0,V=0,D=0,vo=0,dr=0,ratio=0;
  for(let k=-2;k<=2;k++){
    const a=Math.max(0,k)*5;
    O+=local[a];V+=local[a+1];D+=local[a+2];vo+=local[a+3];dr+=local[a+4];
  }
  for(let k=-25;k<=25;k++)ratio+=bed[Math.max(0,k)];
  for(let k=0,a=0;k<K;k++,a+=5){
    const j=(N-k)%N,u=rev[k],q=rev[j];
    // A single matching bin is unreliable in a very quiet backing.
    // Require an in-phase vocal over the neighborhood before subtracting
    // the full amount. Voiced overtones on their own are poor evidence.
    let amount=.31+.01*plan.guide;
    if(backing<1){
      const inPhase=clamp(vo/(2.4*Math.max(0,O)+1e-10));
      amount=backing*amount+(1-backing)*(.04+.28*inPhase);
    }
    const voice=amount*strength*clamp(cross[a+3]/(cross[a+1]+.22*cross[a]+2e-11));
    const linked=.10*coherence(vo,V,O)+.16*coherence(dr,D,O);
    const cut=strength*Math.min(.51,linked+.16*Math.max(0,ratio)/(43*51)+shelf[k]*active);
    // The guide is another estimate of the same instruments on the same
    // time grid. Give it less weight in voice-dominated bins.
    const share=cross[a+1]/(cross[a+1]+cross[a]+energy(e,f,k,j)+1e-10);
    const blend=(plan.blend??.51)*plan.guide*edge*(1-.3*share)*(1-.5*cut);
    const a0=-cut*o[k]-voice*v[k]+blend*(e[k]-o[k]);
    const a1= cut*p[k]+voice*w[k]-blend*(f[k]-p[k]);
    const b0=-cut*o[j]-voice*v[j]+blend*(e[j]-o[j]);
    const b1= cut*p[j]+voice*w[j]-blend*(f[j]-p[j]);
    // Bound the actual stereo change, including phase cancellation. A
    // silent bin stays silent and upper harmonics have a tighter limit.
    const norm=a0*a0+a1*a1+b0*b0+b1*b1,maxPower=cross[a]*limitSq[k];
    const gain=norm>maxPower?Math.sqrt(maxPower/norm):1;
    // A small shelf on the *cleaned* signal retains upper harmonics
    // without adding the original spill back. Limit it in voice/drum
    // neighborhoods. Skip sparse backing and exposed instruments.
    const overlap=clamp((D+V)/(O+V+D+1e-10));
    const lift=treble[k]*edge*(plan.backing??0)*.092*(active*(1-.36*overlap));
    const z=gain*(1+lift);
    r[u]=a0*z+o[k]*lift;i[u]=a1*z-p[k]*lift;
    r[q]=b0*z+o[j]*lift;i[q]=b1*z-p[j]*lift;
    const x=Math.min(H,k+3)*5,y=Math.max(0,k-2)*5;
    O+=local[x]-local[y];V+=local[x+1]-local[y+1];D+=local[x+2]-local[y+2];
    vo+=local[x+3]-local[y+3];dr+=local[x+4]-local[y+4];
    ratio+=bed[Math.min(H,k+26)]-bed[Math.max(0,k-25)];
  }
  transform(r,i);
}

// Preserve the attack envelope on short level rises. Measure the peaks in
// the same 5 ms neighborhoods, ignore sustained changes and smooth the
// correction in dB before applying one envelope to both channels. When
// backing instruments are scarce, match more of their original contour.
const block=240;
function restoreAttacks(left,right,energy,original,clean,match,sparse){
  const len=original.length;
  const curve=zeros(len);
  const radius=[.012,.07,.24,.356,.24,.07,.012];
  let past=0;
  for(let k=0;k<len;k++){
    const end=Math.min(k+2,len),from=Math.max(k-1,0);
    let a=0,b=0;
    for(let j=from;j<end;j++){a=Math.max(a,original[j]);b=Math.max(b,clean[j])}
    const onset=clamp(energy[k]*Math.min(9,k)/(Math.max(0,past)+1e-9)-.85);
    const db=20*Math.log10((a+1e-5)/(b*match+1e-5));
    curve[k]=Math.min(2.2,Math.max(-2.2,db))*(sparse+(1-sparse)*.8*onset);
    past+=energy[k]-(k>=9?energy[k-9]:0);
  }
  for(let k=0;k<len;k++){
    let value=0;
    for(let j=-3;j<=3;j++)value+=radius[j+3]*curve[Math.max(0,Math.min(len-1,k+j))];
    clean[k]=10**(value/20);
  }
  let sum=0,peak=0;
  for(let k=0;k<=len;k++){
    const a=clean[Math.max(0,k-1)],b=clean[Math.min(k,len-1)];
    const start=k*block-block/2,end=Math.min(left.length,start+block);
    for(let j=Math.max(0,start);j<end;j++){
      const gain=a+(b-a)*(j-start)/block;
      const l=left[j]=left[j]*gain,h=right[j]=right[j]*gain;
      sum+=l*l+h*h;peak=Math.max(peak,Math.abs(l),Math.abs(h));
    }
  }
  return {sum,peak};
}

// Overwrite only the worker's spare copy of Other after Full is encoded.
// At most 44 FFT frames plus a few scalars per 5 ms block are retained.
export function isolateOther(parts,scale=1,plan={guide:0,drive:1}){
  if(plan.guide&&!parts.guide)throw Error('Missing aligned instrument estimate.');
  const [left,right]=parts.other,n=left.length,last=Math.ceil(n/H);
  const ring=Array.from({length:slots},frame);
  const at=m=>ring[Math.min(last,Math.max(0,m))%slots];
  const d=zeros(),di=zeros(),b=zeros(),bi=zeros(),r=zeros(),im=zeros();
  const local=zeros(K*5),bed=zeros(K),carryL=zeros(H),carryR=zeros(H);
  const len=Math.ceil(n/block),energy=zeros(len),original=zeros(len),clean=zeros(len);
  let front=0,total=0,whole=0,before=0,after=0,change=0;
  for(let m=0;m<=Math.min(last,span);m++){
    analyze(parts,at(m),(m-1)*H,n,d,di,b,bi);
  }
  // Four and 21 frames of look-ahead respectively. In-place synthesis
  // only commits the first half of each frame, including the final tail.
  for(let m=0;m<=span;m++){
    const c=at(m);
    slide(bed,c.share,null,m?1:span+1);
    if(m<=4)slide(local,c.cross,null,m?1:5);
    if(m<=11){front+=(m?1:12)*c.front;total+=(m?1:12)*c.total}
  }
  for(let m=0;m<=last;m++){
    if(m){
      if(m+span<=last)analyze(parts,at(m+span),(m+span-1)*H,n,d,di,b,bi);
      slide(bed,at(m+span).share,at(m-span-1).share);
      slide(local,at(m+4).cross,at(m-5).cross);
      front+=at(m+11).front-at(m-12).front;
      total+=at(m+11).total-at(m-12).total;
    }
    const start=(m-1)*H,edge=clamp(Math.min(start,n-start-N)/(3*H));
    whole+=at(m).total/N;
    reduce(at(m),local,bed,clamp(5*front/(Math.max(0,total)+1e-7)),edge,r,im,plan);
    for(let k=0;k<H;k++){
      const t=start+k;
      if(t>=0&&t<n){
        const l=left[t],h=right[t];
        const x=left[t]=l+carryL[k]+r[k]*win[k]/N;
        const y=right[t]=h+carryR[k]-im[k]*win[k]/N;
        const bin=Math.floor(t/block);
        energy[bin]+=l*l+h*h;
        original[bin]=Math.max(original[bin],Math.abs(l),Math.abs(h));
        clean[bin]=Math.max(clean[bin],Math.abs(x),Math.abs(y));
        before+=l*l+h*h;after+=x*x+y*y;
        change+=(x-l)**2+(y-h)**2;
      }
      carryL[k]=r[k+H]*win[k+H]/N;carryR[k]=-im[k+H]*win[k+H]/N;
    }
  }
  if(!Number.isFinite(before+after))throw Error('The isolated instruments contain invalid samples.');
  const active=change>Math.max(1e-12,1e-9*before);
  if(!active)return {active,gain:1,levelDb:0};
  const sparse=clamp((.12-before/Math.max(whole,1e-12))/.09);
  const {sum,peak}=restoreAttacks(left,right,energy,original,clean,Math.sqrt(before/Math.max(after,1e-12)),sparse);
  // Level match the entire take, with a ceiling for limited headroom.
  const gain=Math.min(Math.sqrt(before/Math.max(sum,1e-12)),10**.15,(1-1/8388608)/(peak*scale));
  return {gain,active,peak:peak*gain*scale,
    levelDb:10*Math.log10(Math.max(1e-16,gain*gain*sum/before))};
}
