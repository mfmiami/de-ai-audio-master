"""Optional offline inspection of aligned inputs. No changes to source or render audio."""
import base64
from contextlib import ExitStack
from html import escape
import json
import math
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from . import listening, player, rap, render, smart_import
from .common import SR


def _db(value):
    return round(20 * math.log10(value), 3) if value > 0 else None


def _scan(files, rows, n, directory):
    # Bound the decoded block size even with very large stem sets. Use a
    # separate local block per interval so file:// playback requires no server.
    chunk = min(2 * SR, 2_000_000 // len(files))
    stride = math.ceil(n / 640)
    peaks = np.zeros((len(files), math.ceil(n / stride)))
    clipped = np.zeros(len(files), dtype=np.int64)
    power = np.zeros(len(files))
    sum_power = error = bound = 0.
    directory.mkdir()
    with ExitStack() as stack:
        streams = [stack.enter_context(sf.SoundFile(f)) for f in files]
        limits = np.array([1 - 2 ** (1 - int(f.subtype[4:])) if f.subtype.startswith("PCM_")
                           else 1. for f in streams])
        for index, start in enumerate(range(0, n, chunk)):
            count = min(n - start, chunk)
            samples = np.stack([f.read(count, dtype="float32", always_2d=True) for f in streams])
            if samples.shape != (len(files), count, 2) or not np.isfinite(samples).all():
                raise ValueError("Missing or invalid samples during inspection")
            clipped += ((samples >= limits[:, None, None]) | (samples <= -1)).sum(axis=(1, 2))
            power += np.einsum("ijk,ijk->i", samples, samples, dtype=np.float64)
            mix = samples[0]
            summed = samples[1:].sum(axis=0, dtype=np.float64)
            sum_power += float(np.sum(summed ** 2))
            error += float(np.sum((mix - summed) ** 2))
            amp = np.abs(samples)
            bound = max(bound, float(amp[0].max()), float(amp[1:].sum(axis=0, dtype=np.float64).max()))
            offsets = np.r_[0, np.arange(stride - start % stride, count, stride)]
            reduced = np.maximum.reduceat(amp.max(axis=2), offsets, axis=1)
            target = peaks[:, start // stride:start // stride + len(offsets)]
            np.maximum(target, reduced, out=target)
            # Fixed syntax, numeric index, base64 audio only. Never include a filename.
            data = base64.b64encode(samples.astype("<f4", copy=False).tobytes())
            (directory / f"{index}.js").write_bytes(b"part(" + str(index).encode() + b",'" + data + b"');\n")
    for row, env, clips, squared in zip(rows, peaks, clipped, power):
        peak = float(env.max())
        flags = []
        if not peak:
            flags.append("Silent")
        elif peak < .0001:
            flags.append("Very quiet")
        if clips:
            flags.append("Check possible clipping")
        row.update(peak_dbfs=_db(peak), rms_dbfs=_db(math.sqrt(squared / (2*n))),
                   full_scale_samples=int(clips), warnings=flags,
                   wave=np.round(env / (peak or 1), 5).tolist())
    ratio = math.sqrt(power[0] / sum_power) if min(power[0], sum_power) > 1e-12 else 1.
    safe = .94 / max(1., bound)
    return dict(frames=n, sample_rate=SR, block_frames=chunk, tracks=rows,
                mix_gain=safe * min(1, 1/ratio), sum_gain=safe * min(1, ratio),
                exact_sum=error == 0,
                relative_error_db=_db(math.sqrt(error / power[0])) if power[0] else None)


def inspect(source, stems, output):
    if not stems:
        raise ValueError("Supply or generate the stems first.")
    mix, folder, out = Path(source), Path(stems), Path(output)
    out.mkdir(parents=True, exist_ok=True)
    n = sf.info(mix).frames
    tracks = render.Stems(folder, n, mix)
    size = math.ceil(n * (1 + len(tracks.files)) * 8 * 4 / 3)
    if size > shutil.disk_usage(out).free:
        raise ValueError(f"Need about {size / 1e6:.1f} MB free for the local monitor files.")
    print(f"Preparing {size / 1e6:.1f} MB of monitoring audio in a new inspection folder.", file=sys.stderr)
    info = smart_import.annotate({}).get("smart_import", {})
    meta = {row["engine_name"]: row for row in info.get("stems", [])}
    rows = [dict(name=mix.name, role="mix")]
    for f in tracks.files:
        row = meta.get(f.name, {})
        rows.append(dict(name=row.get("name", f.name),
                         role=row.get("role") or smart_import.dsp.individual_stem_role(f.name)))
    aligned = info.get("alignment")
    issue = None
    if not aligned:
        try:
            aligned = rap.alignment(sf.read(mix)[0], tracks)
        except ValueError as exc:
            issue = str(exc)
    with TemporaryDirectory(prefix=".deai-", dir=out) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        report = _scan([mix, *tracks.files], rows, n, stage / "monitor")
        report.update(alignment=aligned, timing_warning=issue, corrections=info.get("corrections", []))
        smart_import.annotate(report)
        data = json.dumps(report, allow_nan=False, separators=(",", ":"))
        (stage / "inspection.json").write_text(data + "\n", encoding="utf-8")
        before, after = player.embed(_HTML, media=False).split("@@REPORT@@")
        page = before.replace("@@TITLE@@", escape(mix.stem)) + data.replace("<", r"\u003c") + after
        (stage / "Inspect.html").write_text(page, encoding="utf-8")
        final = listening._save_folder(stage, out, f"{mix.stem}-Inspection")
    summary = {k: v for k, v in report.items() if k != "tracks"}
    summary.update(tracks=[{k: v for k, v in r.items() if k != "wave"} for r in rows],
                   inspector_path=str(final / "Inspect.html"), report_path=str(final / "inspection.json"))
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline' 'self' file:; base-uri 'none'; form-action 'none'">
<title>Stem inspector · DeAI Audio</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}body{background:#090b16;color:#f7f6ff;font:1rem/1.5 system-ui;margin:auto;padding:24px 15px;max-width:960px}
h1{margin:6px 0;overflow-wrap:anywhere}p,small{color:#c1c5dc}header{color:#83ead2;font-weight:600}
main{background:#181b2d;border:1px solid #31354b;border-radius:18px;padding:18px}
button{border:1px solid #4c5068;border-radius:10px;font:600 .93rem system-ui;padding:11px;color:inherit;background:#22263d;cursor:pointer}
button[aria-pressed=true]{background:#1b4241;color:#8af5dd;border-color:#409286}
#play{color:#131124;background:#baa0ff;min-width:76px}#bus{position:sticky;top:0;background:#181b2d;z-index:1;padding:10px 0}
.controls{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin:7px 0}input{accent-color:#beadff;flex:1;min-width:80px}
article{display:grid;grid-template-columns:minmax(120px,1fr) minmax(90px,2fr) 98px auto;align-items:center;gap:10px;border-top:1px solid #31344a;padding:12px 0}
strong,small{display:block;overflow-wrap:anywhere}small{font-size:.875rem}output{font:14px monospace}canvas{width:100%;height:54px;background:#0c0e1d;cursor:crosshair;border-radius:6px}
.dim canvas{opacity:.42}.flag,#notice{color:#ffd094}#notice:empty{display:none}
@media(max-width:680px){article{grid-template-columns:1fr auto}canvas{grid-area:2/1/3/3}article .controls{grid-column:1/3;margin:0}main{padding:11px}button{padding:9px}}
@@MODE_STYLE@@
</style></head><body><header>DeAI Audio · Stem inspector</header><h1>@@TITLE@@</h1>
<p id="status"></p><main><div id="bus"><div class="controls"><button id="mix">Original</button><button id="sum">Stem sum</button>
<button id="mono">Mono</button><button id="reset">Reset mix</button></div>
<div class="controls"><button id="play">Play</button><input id="seek" type="range" min="0" step=".01" aria-label="Seek"><output id="clock"></output></div>
@@MODES@@
<p id="notice" role="alert"></p></div><div id="parts"></div></main>
<p>Solo or mute any combination. Select a waveform to seek. Waveforms scale to each part’s own peak. Playback uses a shared clock and matches the original and complete sum by RMS. The difference uses the unadjusted sum. Keep the monitor folder beside this page.</p>
<script type="application/json" id="data">@@REPORT@@</script>
<script>
'use strict';
@@PLAYBACK@@
const $=id=>document.getElementById(id),info=JSON.parse($('data').textContent);
const rate=info.sample_rate,n=info.frames,size=info.block_frames,span=n/rate,seek=$('seek');
const parts=[],voices=new Set(),stamp=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
let ctx,bus,playing=false,mono=false,mix=false,pos=0,origin=null,token=0,timer,frame;
const diff=info.exact_sum?'Exact sum':info.relative_error_db==null?'Silent mix':info.relative_error_db.toFixed(1)+' dB difference relative to mix';
$('status').textContent=(info.timing_warning||'Alignment verified')+' · '+diff+
  (info.corrections.length?' · '+info.corrections.length+' timing corrections':'');
function paint(){
  if(playing&&origin!==null)pos=Math.min(span,Math.max(0,ctx.currentTime-origin));
  seek.value=pos;$('clock').textContent=stamp(pos)+' / '+stamp(span);
  for(const p of parts){
    const c=p.canvas.getContext('2d');
    c.clearRect(0,0,640,88);c.drawImage(p.image,0,0);
    c.fillStyle='#ffffff';c.fillRect(pos/span*640,0,2,88);
  }
}
function tick(){
  paint();
  if(pos>=span){stop();pos=0;paint();return}
  frame=requestAnimationFrame(tick);
}
function pressed(btn,value){btn.setAttribute('aria-pressed',String(value))}
function controls(){
  const any=parts.some(p=>p.solo);
  pressed($('mix'),mix);pressed($('sum'),!mix);pressed($('mono'),mono);
  if(bus)bus.channelCount=mono?1:2;
  $('play').textContent=playing?'Pause':'Play';
  parts.forEach((p,i)=>{
    const on=i?!mix&&!p.mute&&(!any||p.solo):mix;
    p.row.classList.toggle('dim',!on);
    if(i){pressed(p.s,p.solo);pressed(p.m,p.mute)}
    if(p.level)p.level.gain.setTargetAtTime(on?(i?info.sum_gain:info.mix_gain):0,ctx.currentTime,.004);
  });
}
function stop(){
  paint();token++;playing=false;origin=null;
  cancelAnimationFrame(frame);clearTimeout(timer);
  for(const node of voices){node.stop();node.disconnect()}
  voices.clear();controls();
}
function request(k,id){
  if(id!==token||k*size>=n)return;
  const script=document.createElement('script');
  script.dataset.run=id;script.src='./monitor/'+k+'.js';
  script.onerror=()=>{if(token===id){stop();$('notice').textContent='Cannot read the monitoring audio. Keep the monitor folder beside Inspect.html.'}};
  script.onload=()=>script.remove();document.head.append(script);
}
function part(k,data){
  const id=Number(document.currentScript.dataset.run);
  if(!playing||id!==token)return;
  const count=Math.min(size,n-k*size);
  const text=atob(data),bytes=new Uint8Array(text.length);
  for(let j=0;j<text.length;j++)bytes[j]=text.charCodeAt(j);
  const floats=new Float32Array(bytes.buffer);
  const buffers=parts.map((p,i)=>{
    const buf=ctx.createBuffer(2,count,rate),l=buf.getChannelData(0),r=buf.getChannelData(1);
    for(let j=0,u=i*count*2;j<count;j++,u+=2){l[j]=floats[u];r[j]=floats[u+1]}
    return buf;
  });
  const offset=origin===null?Math.max(0,pos-k*size/rate):0;
  if(origin===null||origin+k*size/rate<ctx.currentTime)origin=ctx.currentTime+.045-k*size/rate-offset;
  const at=origin+k*size/rate+offset;
  buffers.forEach((buf,i)=>{
    const node=ctx.createBufferSource();node.buffer=buf;node.connect(parts[i].level);
    voices.add(node);node.onended=()=>{node.disconnect();voices.delete(node)};
    node.start(at,offset);
  });
  timer=setTimeout(()=>request(k+1,id),Math.max(0,1000*(at+count/rate-offset-ctx.currentTime-.55*size/rate)));
}
async function start(){
  const id=++token;
  if(pos>=span)pos=0;
  try{
    if(!ctx){
      ctx=new AudioContext({sampleRate:rate});bus=ctx.createGain();bus.channelCountMode='explicit';playback.bus(ctx,bus,ctx.destination);
      for(const p of parts){p.level=ctx.createGain();p.level.gain.value=0;p.level.connect(bus)}
    }
    await ctx.resume();if(id!==token)return;
    playing=true;$('notice').textContent='';controls();request(Math.floor(pos*rate/size),id);tick();
  }catch{stop();$('notice').textContent='Audio playback unavailable.'}
}
function jump(t){
  const resume=playing;stop();pos=Math.max(0,Math.min(span,t));paint();if(resume)start();
}
seek.max=span;seek.oninput=()=>jump(Number(seek.value));
$('play').onclick=()=>playing?stop():start();
$('mix').onclick=()=>{mix=true;controls()};$('sum').onclick=()=>{mix=false;controls()};
$('mono').onclick=()=>{mono=!mono;controls()};
$('reset').onclick=()=>{for(const p of parts)p.solo=p.mute=false;mix=mono=false;controls()};
function tag(type,parent,text){
  const el=document.createElement(type);if(text)el.textContent=text;parent.append(el);return el;
}
info.tracks.forEach((t,i)=>{
  const row=tag('article',$('parts')),label=tag('div',row);
  tag('strong',label,i?t.role.toUpperCase():'Original mix');tag('small',label,t.name);
  const flags=t.warnings.slice();
  if(t.full_scale_samples)flags.push(t.full_scale_samples+' full-scale samples');
  const edit=info.corrections.find(e=>e.name===t.name);
  if(edit)flags.push('Timing corrected');
  if(flags.length)tag('small',label,flags.join(' · ')).className='flag';
  const canvas=tag('canvas',row);canvas.width=640;canvas.height=88;
  const image=canvas.cloneNode(),c=image.getContext('2d');
  c.fillStyle=['#93baff','#69ead0','#c5a5ff','#ffb98f'][i%4];
  t.wave.forEach((v,k)=>{const h=Math.max(.8,v*43);c.fillRect(k*640/t.wave.length,44-h,Math.ceil(640/t.wave.length),h*2)});
  canvas.onclick=e=>{const r=canvas.getBoundingClientRect();jump(span*(e.clientX-r.left)/r.width)};
  tag('output',row,(t.peak_dbfs==null?'−∞':t.peak_dbfs.toFixed(1))+' dBFS');
  const p={row,canvas,image,solo:false,mute:false},actions=tag('div',row);actions.className='controls';
  if(i){
    p.s=tag('button',actions,'Solo');p.m=tag('button',actions,'Mute');
    p.s.onclick=()=>{mix=false;p.solo=!p.solo;if(p.solo)p.mute=false;controls()};
    p.m.onclick=()=>{mix=false;p.mute=!p.mute;if(p.mute)p.solo=false;controls()};
  }
  parts.push(p);
});
controls();paint();
</script></body></html>"""
