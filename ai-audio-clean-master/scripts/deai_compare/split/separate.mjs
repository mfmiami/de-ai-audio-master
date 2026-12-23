import {recover} from './overlap.mjs';
import {applyEnvelope} from './envelope.mjs';
import {kicks} from './kicks.mjs';
import {getProfile} from './choices.mjs';
import {rhythm} from './rhythm.mjs';
import {phrases} from './phrases.mjs';
import {lowVoice} from './anchor.mjs';
import {threads} from './inference.mjs';
import {voiceDetail,bassHarmonics} from './redistribute.mjs';
import {refine,resolveBass} from './refine.mjs';
import {isolateOther,planIsolation} from './isolate.mjs';
import {transformMode} from './spectrum.mjs';
import {readWave,convertPair,conversionMode,encode24} from './pcm.mjs';
import {prepare,separate} from './sep.mjs';

const now=()=>performance.now()/1000;
const send=(percent,message)=>console.error('['+Math.round(percent)+'%] '+message);

export async function run(file,mode,modelData){
  const started=now();
  const profile=getProfile(mode);
  const {groups,power,recovery}=profile;
  const ids=groups.split('+').map(Number);
  send(0,'Reading stereo WAV');
  const mix=await readWave(file),n=mix[0].length;
  let energy=0;
  for(const x of mix) for(let i=0;i<n;i++)energy+=x[i]*x[i];
  if(energy/n<1e-12)throw Error('This mix is silent. Choose another WAV.');
  const model=await prepare(ids,modelData,name=>send(3,'Preparing '+name));
  const ready=now(),backend='CPU';
  send(6,'Converting a copy to 44.1 kHz');
  // Only the rate converter needs complete cycles. Pad its private input
  // by at most 159 frames and trim before refinement, metering and export.
  const cycles=Math.ceil(n/160),aligned=cycles*160;
  const down=convertPair(aligned===n?mix:mix.map(x=>{
    const padded=new Float32Array(aligned);
    padded.set(x);
    return padded;
  }),147,160,cycles*147);
  const t0=now();
  send(8,'Separating the first section');
  const {tracks,windows,activityRow,rechecks,raisedWindows,networkSeconds}=await separate(model,down,(part,total)=>{
    send(8+72*part/total,'Spleeter · Separating '+part+' of '+total);
  },profile);
  const t1=now();
  await model.release();
  send(81,'Restoring 48 kHz and checking the mix');
  const up=now(),parts={};
  for(const k of ['vocals','drums','bass','other']){
    parts[k]=convertPair(tracks[k],160,147,aligned).map(x=>x.subarray(0,n));
    delete tracks[k];
  }
  const restored=now();
  let err=0,peak=0,delta=0,prePeak=0;
  for(let c=0;c<2;c++){
    const v=parts.vocals[c],d=parts.drums[c],b=parts.bass[c],o=parts.other[c],x=mix[c];
    for(let i=0;i<n;i++){
      const e=x[i]-v[i]-d[i]-b[i]-o[i];
      err+=e*e;prePeak=Math.max(prePeak,Math.abs(e));
    }
  }
  if(!Number.isFinite(err)||err>energy*.25)throw Error('Check reconstruction and model data.');
  const rawReconstructionDb=10*Math.log10(energy/Math.max(1e-24,err));
  send(85,'Checking overlap and refining vocals');
  parts.guide=parts.other.map(c=>c.slice());
  const refineStart=now(),quality=refine(mix,parts,rawReconstructionDb,false);
  const balanceStart=now();
  function restore(){
    for(let c=0;c<2;c++){
      const v=parts.vocals[c],d=parts.drums[c],b=parts.bass[c],o=parts.other[c],x=mix[c];
      for(let i=0;i<n;i++)o[i]=x[i]-v[i]-d[i]-b[i];
    }
  }
  if(quality.support>0){
    send(88,'Separating bass from the remaining instruments');
    restore();
    resolveBass(parts.bass,parts.other,quality.support);
  }
  let details=null;
  if(recovery){
    send(91,'Checking vocal detail and bass harmonics');
    restore();
    details={voice:voiceDetail(parts),bass:bassHarmonics(parts)};
    send(92,'Comparing repeated phrases');
    restore();
    details.phrases=phrases(parts.vocals,parts.other,parts.guide);
    send(93,'Checking the low vocal register');
    details.activity=applyEnvelope(parts.vocals,activityRow);
    details.low=lowVoice(parts.vocals,parts.bass);
    details.rhythm=rhythm(parts.bass,parts.drums);
    details.kicks=kicks(parts.bass,parts.drums);
    if(profile.second&&details.low.active){
      restore();
      details.overlap=recover(parts.vocals,parts.other,details.low.ratio,parts.guide);
    }
  }
  const balanceSeconds=now()-balanceStart;
  restore();
  for(let c=0;c<2;c++){
    const v=parts.vocals[c],d=parts.drums[c],b=parts.bass[c],o=parts.other[c],x=mix[c];
    for(let i=0;i<n;i++){
      peak=Math.max(peak,Math.abs(v[i]),Math.abs(d[i]),Math.abs(b[i]),Math.abs(o[i]));
      delta=Math.max(delta,Math.abs(x[i]-v[i]-d[i]-b[i]-o[i]));
    }
  }
  const refinementSeconds=now()-refineStart;
  if(!Number.isFinite(peak))throw Error('Invalid refined samples. Try original stems.');
  const plan=planIsolation(quality);
  const guideSeconds=0;
  const scale=Math.min(1,(1-1/8388608)/peak),files=[];
  function wave(label,samples,level){
    let name=label+'.wav';
    if(file.name.toLowerCase()===name.toLowerCase())name='Split '+name;
    return new File([encode24(samples,level)],name,{type:'audio/wav'});
  }
  // Encode the exact remainder first. Clean is a separate alternative for
  // solo use. The Full set still nulls against the source after shared gain.
  send(94,'Saving full backing instruments');
  const other=wave('Other',parts.other,scale);
  const isolationStart=now();
  send(95,'Reducing bleed in Other');
  const isolation=isolateOther(parts,scale,plan);
  delete parts.guide;
  const cleanOther=isolation.active?wave('Other Clean',parts.other,scale*isolation.gain):null;
  const isolationSeconds=now()-isolationStart;
  delete parts.other;
  for(const [i,role] of ['vocals','drums','bass'].entries()){
    const label=role[0].toUpperCase()+role.slice(1);
    send(96+i,'Encoding '+role+' · 24-bit WAV');
    files.push(wave(label,parts[role],scale));
    delete parts[role];
  }
  files.push(other);
  const stats={detail:null,model:'Spleeter '+groups,mode,modelBytes:model.size,rechecks,raisedWindows,power,engine:model.engine||'ONNX WASM',allocated:model.allocated||0,recovery:details,windows,backend,threads:threads(),frames:n,scale,peak,isolation,isolationSeconds,plan,guideSeconds,
    rawReconstructionDb,prePeak,delta,quality,readySeconds:ready-started,refinementSeconds,balanceSeconds,
    converter:conversionMode(),transform:transformMode(),downSeconds:t0-ready,upSeconds:restored-up,conversionSeconds:t0-ready+restored-up,
    seconds:now()-started,inferenceSeconds:networkSeconds,separationSeconds:t1-t0};
  return {files,cleanOther,stats};
}
