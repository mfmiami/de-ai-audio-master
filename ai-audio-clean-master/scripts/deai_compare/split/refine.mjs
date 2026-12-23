// Local, stereo-linked corrections. Each transform packs L + iR. A bin and
// its mirror together give the energy and real inner product of both channels.
import {transform} from './spectrum.mjs';
const N=1024,H=N/2,rev=new Uint16Array(N),win=new Float64Array(N);
for(let k=0;k<N;k++){
  rev[k]=(rev[k>>1]>>1)|((k&1)*H);
  win[k]=Math.sin(Math.PI*(k+.5)/N);
}
const zeros=()=>new Float64Array(N);
const clamp=x=>Math.max(0,Math.min(1,x));
const low=zeros(),high=zeros(),body=zeros();
for(let k=0;k<=H;k++){
  const hz=k*48000/N;
  low[k]=clamp((240-hz)/80);
  high[k]=clamp((hz-2600)/3800);
  body[k]=clamp((hz-155)/105)-high[k];
}
function power(r,i,k,j){
  return r[k]*r[k]+i[k]*i[k]+r[j]*r[j]+i[j]*i[j];
}
function readFrame(pair,start,n,r,i){
  const [l,h]=pair;
  for(let u=0;u<N;u++){
    const t=start+u,k=rev[u];
    r[k]=t>=0&&t<n?l[t]*win[u]:0;
    i[k]=t>=0&&t<n?h[t]*win[u]:0;
  }
  transform(r,i);
}
// Sine windows give unity gain at 50% overlap. Write only the first half,
// which the next frame no longer needs. Conjugate before and after the FFT.
function addCorrection(pair,start,n,r,i,carry){
  transform(r,i);
  const [l,h]=pair,[p,q]=carry;
  for(let k=0;k<H;k++){
    const t=start+k;
    if(t>=0&&t<n){
      l[t]+=p[k]+r[k]*win[k]/N;
      h[t]+=q[k]-i[k]*win[k]/N;
    }
    p[k]=r[k+H]*win[k+H]/N;q[k]=-i[k+H]*win[k+H]/N;
  }
}
// Also usable on archived model statistics. No reference scores are inputs.
export function reviewGroups(measured,rawDb){
  const groups=measured.map(({name,share,ambiguity})=>{
    // Prompt a listen when a tenth of a source's energy overlaps, well
    // before the original quarter-energy threshold. This is a heuristic.
    const concern=share<.003?'faint':ambiguity>=.10?'overlap':null;
    return {name,share,ambiguity,concern};
  });
  const review=groups.filter(g=>g.concern).map(g=>g.name);
  const residual=rawDb<20;
  return {groups,review,residual,warning:!!(review.length||residual)};
}
export function assess(energy,overlap,rawDb){
  const total=energy.reduce((a,b)=>a+b,0)||1;
  const names=['Vocals','Drums','Bass','Other'];
  const groups=names.map((name,i)=>{
    const share=energy[i]/total;
    const ambiguity=energy[i]>0?overlap[i]/energy[i]:0;
    return {name,share,ambiguity};
  });
  return reviewGroups(groups,rawDb);
}
export function refine(mix,parts,rawDb,preserveVocal=false){
  const n=mix[0].length,src=[parts.vocals,parts.drums,parts.bass,parts.other,mix];
  // Estimate the instrumentation budget before changing any sample. When
  // the backing is sparse, keep the full vocal width and limit transfers
  // out of Other. Crossfade to normal treatment to avoid a threshold jump.
  let backingPower=0,allPower=0,rhythmPower=0;
  for(let g=0;g<4;g++){
    const [l,r]=src[g];
    let powerSum=0;
    for(let i=0;i<n;i++)powerSum+=l[i]*l[i]+r[i]*r[i];
    if(g===3)backingPower=powerSum;
    if(g===1||g===2)rhythmPower+=powerSum;
    allPower+=powerSum;
  }
  const support=clamp((backingPower/(allPower||1)-.04)/.06);
  // Crossfades based only on raw source powers. When the voice is loud
  // relative to the rhythm section, broad transfers can swamp a quiet
  // instrument. Favor selective recovery of side detail in that case.
  const rhythmShare=rhythmPower/(allPower-backingPower||1);
  const strength=support*clamp((rhythmShare-.60)/.22);
  const hasOther=clamp(100*backingPower/(allPower||1));
  const re=src.map(zeros),im=src.map(zeros);
  const [v,d,b,o,x]=re,[vi,di,bi,oi,xi]=im;
  const vr=zeros(),vj=zeros(),br=zeros(),bj=zeros();
  const vc=[zeros(),zeros()],bc=[zeros(),zeros()];
  const energy=[0,0,0,0],overlap=[0,0,0,0];
  let shared=0,leak=0,voiceMove=0,bassMove=0,returned=0,restored=0;
  let bed=0,total=0,lowBand=0,bassBand=0;
  for(let start=-H;start<n;start+=H){
    for(let s=0;s<5;s++)readFrame(src[s],start,n,re[s],im[s]);
    // Follow the accompaniment over ~100 ms and bass over ~200 ms. Use
    // the model output only. No stem references or song names are inputs.
    let voice=0,backing=0,sub=0,foundation=0;
    for(let k=0;k<N;k++){
      const vv=v[k]*v[k]+vi[k]*vi[k],bb=b[k]*b[k]+bi[k]*bi[k];
      const rest=bb+d[k]*d[k]+di[k]*di[k]+o[k]*o[k]+oi[k]*oi[k];
      voice+=vv;backing+=rest;
      if(k<8||k>N-8){sub+=bb;foundation+=vv+rest}
    }
    bed=.9*bed+backing;total=.9*total+backing+voice;
    lowBand=.95*lowBand+foundation;bassBand=.95*bassBand+sub;
    const backingLevel=clamp(14*bed/(total+1e-9));
    const busy=support*backingLevel,blend=strength*backingLevel;
    // Edge padding smears strong notes into adjacent frequencies. Require
    // full windows and fade in the new bass routing over three hops.
    const edge=clamp(Math.min(start,n-start-N)/(3*H));
    const bassPresence=clamp(5*bassBand/(lowBand+1e-9))*clamp(40*sub/(foundation+1e-9));
    for(let k=0;k<=H;k++){
      const j=(N-k)%N;
      const V=power(v,vi,k,j),D=power(d,di,k,j),B=power(b,bi,k,j),O=power(o,oi,k,j);
      const t=V+D+B+O+1e-15;
      const scale=k===j?.5:1;
      energy[0]+=scale*V;energy[1]+=scale*D;energy[2]+=scale*B;energy[3]+=scale*O;
      overlap[0]+=scale*V*(1-V/t);overlap[1]+=scale*D*(1-D/t);
      overlap[2]+=scale*B*(1-B/t);overlap[3]+=scale*O*(1-O/t);
      const a=x[k]-v[k]-d[k]-b[k]-o[k],c=xi[k]-vi[k]-di[k]-bi[k]-oi[k];
      const f=x[j]-v[j]-d[j]-b[j]-o[j],g=xi[j]-vi[j]-di[j]-bi[j]-oi[j];
      const error=a*a+c*c+f*f+g*g;
      // Return only a bounded, in-phase component of Other in vocal bins.
      // Ease back vocal energy in drum-dominated bins without gating tails.
      const dot=v[k]*o[k]+vi[k]*oi[k]+v[j]*o[j]+vi[j]*oi[j];
      const recovery=(.10+.22*support)*Math.max(0,dot)/Math.sqrt(t*O+1e-25);
      const bleed=.085*D/t;
      // The bass gets low-frequency correction where it dominates. Let vocals
      // share larger local residuals. Leave the direct drum transients intact.
      const vocal=V/t*Math.min(.60,8*error/t);
      const bass=(.20+.35*(1-support))*B/t*Math.min(1,Math.max(0,2-k*(48000/N)/450));
      const u=rev[k],w=rev[j];
      if(preserveVocal){
        // The dedicated stereo vocal estimate already includes the backing
        // singers. Keep it intact. Avoid transferring its harmonics into Bass.
        br[u]=a*bass;bj[u]=-c*bass;
        br[w]=f*bass;bj[w]=-g*bass;
        continue;
      }
      const rv=o[k]*recovery-v[k]*bleed+a*vocal,iv=oi[k]*recovery-vi[k]*bleed+c*vocal;
      const sv=o[j]*recovery-v[j]*bleed+f*vocal,tv=oi[j]*recovery-vi[j]*bleed+g*vocal;
      const vl=v[k]+rv,il=vi[k]+iv,vh=v[j]+sv,ih=vi[j]+tv;
      // With L+iR packing the side part in bin k is (real[k]-imag[j],
      // imag[k]-real[j])/2. The mirror has the opposite swapped values.
      // Return a small amount of wide and upper-band bleed to the backing.
      const sideR=.05*busy*(vl-ih),sideI=.05*busy*(il-vh);
      const shade=busy*(.009*clamp(30*(1-V/t))+.056*high[k]);
      vr[u]=rv-sideR-shade*vl;vj[u]=-iv+sideI+shade*il;
      vr[w]=sv+sideI-shade*vh;vj[w]=-tv-sideR+shade*ih;

      // Recover low harmonics left in the accompaniment only if the model
      // found bass nearby. Favor the center and protect vocal and drum bins.
      const amount=(.12+.08*support)*low[k]*bassPresence*(1-V/t)*(1-D/t);
      const ar=a*bass,ai=c*bass,cr=f*bass,ci=g*bass;
      const mr=o[k]+a-rv-ar,mi=oi[k]+c-iv-ai;
      const nr=o[j]+f-sv-cr,ni=oi[j]+g-tv-ci;
      const bassR=amount*(.725*mr+.275*ni),bassI=amount*(.725*mi+.275*nr);
      const bassJ=amount*(.725*nr+.275*mi),bassK=amount*(.725*ni+.275*mr);
      // Estimate the current vocal, bass and remaining accompaniment in
      // these bins. The imaginary components of the stored deltas have
      // already been conjugated for the inverse transform.
      const lv=v[k]+vr[u],li=vi[k]-vj[u],rv2=v[j]+vr[w],ri=vi[j]-vj[w];
      const lb=b[k]+ar+bassR,la=bi[k]+ai+bassI,rb=b[j]+cr+bassJ,ra=bi[j]+ci+bassK;
      const lo=x[k]-d[k]-lb-lv,lj=xi[k]-di[k]-la-li;
      const ro=x[j]-d[j]-rb-rv2,rj=xi[j]-di[j]-ra-ri;
      const pv=lv*lv+li*li+rv2*rv2+ri*ri;
      const po=lo*lo+lj*lj+ro*ro+rj*rj;
      const pb=lb*lb+la*la+rb*rb+ra*ra;
      const sum=pv+po+pb+D+1e-15;
      const voiceShare=pv/sum,otherShare=po/sum;
      const phase=clamp((lo*lv+lj*li+ro*rv2+rj*ri)/Math.sqrt(pv*po+1e-24));

      // In the vocal range, retain more of the model's stereo detail in
      // voice-dominant bins. Recover a portion of the side signal in Other
      // only where the model also found voice. No delay or decorrelation.
      const keep=body[k]*(.36+.64*voiceShare)*(
        .10*(1-phase)*(.4*hasOther+.6*support)*backingLevel+.05*blend*phase);
      const spread=.07*blend*voiceShare*body[k];
      const keepR=.5*(keep*(lv-ri)+spread*(lo-rj));
      const keepI=.5*(keep*(li-rv2)+spread*(lj-ro));
      const moveR=sideR-keepR,moveI=sideI-keepI;
      voiceMove+=scale*(moveR*moveR+moveI*moveI)*2;
      restored+=scale*(keepR*keepR+keepI*keepI)*2;

      // Use the same gain on L and R. Prefer positive phase agreement for
      // returning vocal spill, with a smaller transfer in sparse material.
      const pull=.09*blend*voiceShare*phase*body[k];
      // Keep the vocal core where it is distinct from the accompaniment.
      // Ease coincident energy toward the stronger source. Only act when
      // there is actual competition rather than a lone, undisturbed note.
      const focus=body[k]*voiceShare*backingLevel*clamp(180*otherShare)
        *(.42+.58*support)*(1-.65*strength);
      const level=focus*(.029-.031*phase)-.055*otherShare*phase-.022*busy*high[k];
      // Send competing low harmonics directly to Bass. This prevents a
      // reduction in the vocal stem from reappearing in Other.
      const bassMask=pb/sum*bassPresence*edge;
      const bassFromVoice=.27*bassMask*(low[k]+.10*body[k]);
      const bassFromOther=.33*bassMask*(1-.38*low[k]*support)*(1-.97*(support-strength));
      const gain=level-bassFromVoice;
      vr[u]+=gain*lv+pull*lo+keepR;vj[u]-=gain*li+pull*lj+keepI;
      vr[w]+=gain*rv2+pull*ro-keepI;vj[w]-=gain*ri+pull*rj-keepR;
      br[u]=ar+bassR+bassFromVoice*lv+bassFromOther*lo;
      bj[u]=-ai-bassI-bassFromVoice*li-bassFromOther*lj;
      br[w]=cr+bassJ+bassFromVoice*rv2+bassFromOther*ro;
      bj[w]=-ci-bassK-bassFromVoice*ri-bassFromOther*rj;
      returned+=scale*pull*pull*po;
      bassMove+=scale*(bassR*bassR+bassI*bassI+bassJ*bassJ+bassK*bassK);
      shared+=scale*O*recovery*recovery;leak+=scale*V*bleed*bleed;
    }
    if(!preserveVocal)addCorrection(parts.vocals,start,n,vr,vj,vc);
    addCorrection(parts.bass,start,n,br,bj,bc);
  }
  return {...assess(energy,overlap,rawDb),
    support,strength,vocalReturn:returned/(energy[0]||1),sideRecovery:restored/(energy[0]||1),
    vocalSideAdjustment:voiceMove/(energy[0]||1),bassRecovery:bassMove/(energy[2]||1),
    recoveryRatio:shared/(energy[0]||1),bleedRatio:leak/(energy[0]||1)};
}

// After the vocal and drum decisions are final, reduce components that
// Bass and Other would cancel on summation. Operate on their actual overlap-
// added waveforms. No new full-song buffers are needed. Other is the full-rate
// remainder already held in the worker. The caller recomputes it after this
// function updates Bass, preserving the original mix.
const harmonic=zeros(),sub=zeros(),rolloff=zeros();
for(let k=0;k<=H;k++){
  const hz=k*48000/N;
  rolloff[k]=clamp((1400-hz)/430);
  const rise=clamp((hz-52)/64);
  harmonic[k]=rise*rolloff[k];
  sub[k]=1-rise;
}
export function resolveBass(bass,other,support){
  if(!(support>0))return;
  const n=bass[0].length;
  const b=zeros(),bi=zeros(),o=zeros(),oi=zeros();
  const change=zeros(),imag=zeros(),carry=[zeros(),zeros()];
  for(let start=-H;start<n;start+=H){
    // A cut through a note spreads energy into low bins at a padded
    // edge. Bypass partial windows and fade over the next three hops.
    const weight=support*clamp(Math.min(start,n-start-N)/(3*H));
    readFrame(bass,start,n,b,bi);
    readFrame(other,start,n,o,oi);
    for(let k=0;k<=H;k++){
      const j=(N-k)%N,u=rev[k],w=rev[j];
      if(!rolloff[k]){
        change[u]=imag[u]=change[w]=imag[w]=0;
        continue;
      }
      const B=power(b,bi,k,j),O=power(o,oi,k,j);
      const sum=B+O+1e-15;
      const dot=b[k]*o[k]+bi[k]*oi[k]+b[j]*o[j]+bi[j]*oi[j];
      // Use one real coefficient for both channels. Negative inner product
      // indicates destructive interference. Bound the exchange below half
      // to avoid swapping the two estimates, even for opposite polarities.
      const trade=weight*harmonic[k]*Math.min(.45,2.35*Math.max(0,-dot)/sum);
      // In the sub-bass, return only the shared center component in phase
      // with active bass. Above it, keep wide instrumental detail in Other.
      const agree=clamp(dot/Math.sqrt(B*O+1e-24));
      const center=.5*.18*weight*sub[k]*agree*B/sum;
      const side=.5*.14*weight*rolloff[k]*O/sum;
      const midR=center*(o[k]+oi[j]),midI=center*(oi[k]+o[j]);
      const sideR=side*(b[k]-bi[j]),sideI=side*(bi[k]-b[j]);
      change[u]=trade*(o[k]-b[k])+midR-sideR;
      imag[u]=-trade*(oi[k]-bi[k])-midI+sideI;
      change[w]=trade*(o[j]-b[j])+midI+sideI;
      imag[w]=-trade*(oi[j]-bi[j])-midR-sideR;
    }
    addCorrection(bass,start,n,change,imag,carry);
  }
}
