import {observe,activity} from './envelope.mjs';
// Run one or more of the official Deezer masks over the same stereo frames.
// Each model sees only the input magnitudes. All separation happens locally.
import {transform} from './spectrum.mjs';
import {deezer} from './parameters.mjs';
import {wasm} from './models.mjs';
import {runtime} from './inference.mjs';

const N=4096,H=1024,T=512,F=1024,P=T*F,L=11*44100;
const shape=[1,2,T,F];
const left=Math.round(((T-1)*H+N-L)/2);
const win=new Float64Array(N),ix=new Uint16Array(N);
for(let i=0;i<N;i++){
  win[i]=.5-.5*Math.cos(i*Math.PI*2/N);
  ix[i]=(ix[i>>1]>>1)|((i&1)*2048);
}
const clamp=x=>Math.max(0,Math.min(1,x));
const pair=n=>[new Float32Array(n),new Float32Array(n)];
const roles=['vocals','drums','bass','other'];
const all=fn=>roles.map(fn);
export async function prepare(groups,load,status){
  const sets={},sessions=[];
  let size=0;
  try{
    for(const count of groups){
      const parts=[];
      for(let i=0;i<(count===2?1:count);i++){
        const meta=deezer[count+'.'+i];
        status(meta.name);
        const session=await runtime(await load(meta),shape,()=>load(wasm));
        sessions.push(session);
        size+=meta.size;
        parts.push(session);
      }
      sets[count]=parts;
    }
  }catch(e){
    for(const s of sessions)await s.release();
    throw e;
  }
  return {
    size,groups,
    async release(){for(const s of sessions)await s.release()},
    async forward(input){
      const results={};
      for(const [count,nets] of Object.entries(sets)){
        const res=[];
        for(const net of nets)await net.forward(input,v=>{
          if(v.length!==P*2)throw Error('Bad separation mask.');
          res.push(new Float32Array(v));
        });
        results[count]=res;
      }
      return results;
    }
  };
}

// Four separate sigmoid outputs or five simultaneous softmax scores.
// Pool the piano into Other after computing the five-way probabilities.
export function masks(logits,{power=2,mix5=.5,mix2=.35}={},consensus=null){
  const result=all(()=>new Float32Array(2*P));
  const [V,D,B,O]=result;
  const u=logits[2]?.[0],four=logits[4],five=logits[5];
  if(!four&&!five)throw Error('Choose a four- or five-stem model.');
  for(let j=0;j<2*P;j++){
    let v=0,d=0,b=0,o=0;
    if(four){
      v=four[0][j];d=four[1][j];b=four[2][j];o=four[3][j];
      const g=1/Math.max(1e-18,v+d+b+o);
      v*=g;d*=g;b*=g;o*=g;
    }
    if(five){
      const m=Math.max(five[0][j],five[1][j],five[2][j],five[3][j],five[4][j]);
      const x=Math.exp(five[0][j]-m),y=Math.exp(five[2][j]-m),z=Math.exp(five[3][j]-m);
      const r=Math.exp(five[1][j]-m)+Math.exp(five[4][j]-m);
      if(consensus)consensus[j]=v>.8&&u[j]>.8&&x>.8*(x+y+z+r)?1:0;
      const share=four?mix5:1,g=share/(x+y+z+r);
      v=v*(1-share)+g*x;d=d*(1-share)+g*y;b=b*(1-share)+g*z;o=o*(1-share)+g*r;
    }
    if(u){
      const a=clamp((v+d+o+b)>0?u[j]:0);
      const gain=1-mix2+mix2*(1-a)/Math.max(1e-5,1-v);
      v+=mix2*(a-v);d*=gain;b*=gain;o*=gain;
    }
    if(power===2){v*=v;d*=d;b*=b;o*=o}
    else if(power!==1){v**=power;d**=power;b**=power;o**=power}
    const scale=1/(v+d+b+o+1e-14);
    V[j]=v*scale;D[j]=d*scale;B[j]=b*scale;O[j]=1-(v+d+b)*scale;
  }
  return result;
}

// Extend the high end using the recent distribution in the top octave.
// The original complex samples stay intact and the four gains sum to 1.
function upper(input,masks){
  const high=all(()=>new Float64Array(T));
  for(let t=0;t<T;t++){
    let total=0;
    for(let k=600,i=t*F+k;k<F;k++,i++){
      const l=input[i]**2,r=input[i+P]**2;
      total+=l+r;
      for(let p=0;p<4;p++)high[p][t]+=l*masks[p][i]+r*masks[p][i+P];
    }
    for(let p=0;p<4;p++)high[p][t]=(high[p][t]+(p===3?1e-10:0))/(total+1e-10);
  }
  return high;
}
export function segment(){
  const input=new Float32Array(2*P);
  const re=new Float32Array(N*T),im=new Float32Array(N*T);
  const x=new Float64Array(N),y=x.slice(),a=x.slice(),b=x.slice();
  return {
    encode([l,r],pos,n){
      const period=2*(n-1);
      for(let t=0;t<T;t++){
        for(let k=0,j=t*H-left;k<N;k++,j++){
          const ref=Math.abs(j)%period,p=pos+(ref>=n?period-ref:ref);
          x[ix[k]]=l[p]*win[k];y[ix[k]]=r[p]*win[k];
        }
        transform(x,y);
        re.set(x,t*N);im.set(y,t*N);
        for(let k=0,i=t*F;k<F;k++,i++){
          const j=(N-k)%N;
          const u=x[k]+x[j],v=y[k]-y[j],q=y[k]+y[j],s=x[j]-x[k];
          input[i]=.5*Math.sqrt(u*u+v*v);
          input[P+i]=.5*Math.sqrt(q*q+s*s);
        }
      }
      return input;
    },
    decode(coeff,out){
      const high=upper(input,coeff);
      for(let p=0;p<4;p++){
        const [l,r]=out[p],m=coeff[p],n=l.length;
        l.fill(0);r.fill(0);
        for(let t=0;t<T;t++){
          const off=t*N;
          const h0=high[p][t];
          for(let k=0,i=t*F;k<=N/2;k++,i++){
            const j=(N-k)%N;
            const g=k<F?.5*m[i]:.5*h0,h=k<F?.5*m[P+i]:.5*h0;
            const u=(re[off+k]+re[off+j])*g,v=(im[off+k]-im[off+j])*g;
            const q=(im[off+k]+im[off+j])*h,s=(re[off+j]-re[off+k])*h;
            a[ix[k]]=u-s;b[ix[k]]=-v-q;
            a[ix[j]]=u+s;b[ix[j]]=v-q;
          }
          transform(a,b);
          for(let k=0,j=t*H-left;k<N;k++,j++){
            if(j<0||j>=n)continue;
            const amp=win[k]/(N*1.5);
            l[j]+=a[k]*amp;r[j]-=b[k]*amp;
          }
        }
      }
      return out;
    }
  };
}
// Move the analysis magnitudes two semitones down and reproject the
// masks. This changes only the estimated gains. All phases, sample times
// and the pitch of the audio come from the original unshifted frames.
const ratio=2**(-2/12);
const mapping=step=>{
  const index=new Uint16Array(F),weight=new Float32Array(F);
  for(let k=0;k<F;k++){
    const x=Math.min(F-1,k*step);
    index[k]=Math.min(F-2,Math.floor(x));
    weight[k]=x-index[k];
  }
  return {index,weight};
};
const analysisMap=mapping(1/ratio),maskMap=mapping(ratio);
const raised=2**(4/12);
const raisedInput=mapping(1/raised),raisedMask=mapping(raised);
export const lowerAnalysis=input=>interpolate(input,analysisMap);
export const raisedAnalysis=input=>interpolate(input,raisedInput);
function interpolate(input,{index,weight}){
  const out=new Float32Array(input.length);
  for(let off=0;off<input.length;off+=F)for(let k=0;k<F;k++){
    const j=off+index[k],f=weight[k];
    const a=input[j],b=input[j+1];
    out[off+k]=Math.sqrt((1-f)*a*a+f*b*b);
  }
  return out;
}
export function combineAnalysis(base,second,mix=.5){
  const {index,weight}=maskMap;
  for(let p=0;p<4;p++){
    const out=base[p],input=second[p];
    for(let off=0;off<out.length;off+=F)for(let k=0;k<F;k++){
      const j=off+index[k],f=weight[k],a=input[j],u=off+k;
      out[u]+=mix*(a+f*(input[j+1]-a)-out[u]);
    }
  }
}

// Ask the model to reassess only the vocal and bass share in the lower
// register. The second estimate cannot take energy from drums or Other.
// The projection ends well below the highest mapped frequency.
export function combineRegister(base,second,amount){
  const {index,weight}=raisedMask;
  const v=base[0],b=base[2],hi=second[0],lo=second[2];
  for(let off=0;off<v.length;off+=F)for(let k=1;k<67;k++){
    const i=off+k,j=off+index[k],f=weight[k],hz=k*44100/N;
    const lead=hi[j]+f*(hi[j+1]-hi[j]),bass=lo[j]+f*(lo[j+1]-lo[j]);
    const total=lead+bass;
    if(total<1e-6)continue;
    const band=clamp((hz-38)/30)*clamp((715-hz)/305);
    const change=amount*band*((v[i]+b[i])*lead/total-v[i]);
    v[i]+=change;
    b[i]-=change;
  }
}

// A strong sub-bass can hide a low vocal fundamental. Count only frames
// with voice above the disputed band so a lone bass note cannot trigger it.
export function lowEvidence(input,voice){
  let body=0,bottom=0,all=0,vocal=0;
  for(let t=0;t<2*T;t++){
    const offset=t*F;
    let low=0,mid=0,total=0;
    for(let k=2;k<=146;k++){
      const i=offset+k,sq=input[i]**2,energy=voice[i]**2*sq;
      total+=sq;
      if(k<6)continue;
      if(k<17)low+=energy;
      else mid+=energy;
    }
    const presence=clamp(14*mid/(total+1e-8));
    bottom+=low*presence;body+=mid*presence;
    all+=total;vocal+=mid;
  }
  return clamp((bottom/(bottom+body+1e-10)-.032)/.115)*clamp(16*vocal/(all+1e-10));
}
export async function separate(model,channels,progress,options){
  const length=channels[0].length;
  if(length<2||channels[1].length!==length)throw Error('Invalid stereo input.');
  const count=Math.max(1,1+Math.ceil((length-L)/(L*.75)));
  const local=segment(),weight=new Float32Array(length);
  const n=Math.min(length,L),part=all(()=>pair(n)),out=all(()=>pair(length));
  const activityRow=options.activity?activity(length):null;
  const flags=activityRow?new Uint8Array(2*P):null;
  let networkSeconds=0,rechecks=0,raisedWindows=0;
  for(let w=0;w<count;w++){
    const pos=count===1?0:Math.round(w*(length-L)/(count-1));
    const input=local.encode(channels,pos,n);
    const before=performance.now();
    const base=masks(await model.forward(input),options,flags);
    if(flags)observe(activityRow,pos,n,input,base[0],flags);
    if(options.second){
      // Choose one analysis direction per window. The original
      // recording supplies every output phase and sample position.
      const ratio=lowEvidence(input,base[0]);
      const weight=options.second*clamp(Math.min(1-ratio*1.5,(.25-ratio)/.18));
      if(ratio>.25){
        const up=masks(await model.forward(raisedAnalysis(input)),options);
        combineRegister(base,up,0.37*clamp((ratio-.25)/.4));
        rechecks++;raisedWindows++;
      }else if(weight>.01){
        const alternate=masks(await model.forward(lowerAnalysis(input)),options);
        combineAnalysis(base,alternate,weight);
        rechecks++;
      }
    }
    networkSeconds+=(performance.now()-before)/1000;
    local.decode(base,part);
    for(let j=0;j<n;j++){
      const amp=Math.min(1,w?j/(L/10):1,w+1<count?(n-j-1)/(L/10):1);
      weight[pos+j]+=amp;
      for(let p=0;p<4;p++){
        out[p][0][pos+j]+=part[p][0][j]*amp;out[p][1][pos+j]+=part[p][1][j]*amp;
      }
    }
    progress(w+1,count);
  }
  for(const group of out)for(const c of group)for(let i=0;i<length;i++)c[i]/=weight[i];
  return {windows:count,activityRow,rechecks,raisedWindows,networkSeconds,tracks:Object.fromEntries(roles.map((k,p)=>[k,out[p]]))};
}
