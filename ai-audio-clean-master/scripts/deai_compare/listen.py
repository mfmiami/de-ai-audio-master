"""Offline A/B player. Only small waveform envelopes and measurements are embedded."""
from html import escape
import json
from urllib.parse import quote

from . import player


def _track(record):
    # Keep media beside the HTML. A filename can contain URL delimiters, Unicode
    # and even HTML markup. Do not embed source paths or other report fields.
    name = str(record["file"])
    if ("\\" in name or any(p in ("", ".", "..") for p in name.split("/"))
            or not name.lower().endswith(".wav")):
        raise ValueError("Use a relative WAV path within the listening folder.")
    return {"url": "./" + quote(name), "peaks": record["peaks"], "sha256": record.get("sha256")}


def page(title, original, takes, *, start_frame=0, checked=False):
    """Make a self-contained page referencing one original and one or two local WAVs."""
    if not 1 <= len(takes) <= 2 or start_frame < 0:
        raise ValueError("Expected one or two takes and a nonnegative starting frame.")
    frames = takes[0]["frames"]
    if frames <= 0 or any(t["frames"] != frames for t in takes):
        raise ValueError("All takes need the same positive frame count.")
    tracks = [dict(_track(original), name="Original", lufs=original.get("metrics", {}).get("lufs"))]
    for key, take in zip("AB", takes):
        metrics = take["metrics"]
        peak = max(metrics["peak8"], metrics.get("dbtp", metrics["peak8"]))
        tracks.append(dict(_track(take), name=f"{key} · {take['name']}", peak=peak,
                           lufs=metrics["lufs"], clips=metrics["clips"], quality=metrics["quality"],
                           gain=metrics.get("headroom", {}).get("gain_db")))
        tracks[-1]["guide"] = take.get("listening_guide")
        if take.get("difference"):
            tracks[-1]["difference"] = _track(take["difference"])
    # Only attenuate playback. The original and all rendered WAVs are immutable.
    if (any((t["gain"] or 0.) < -.005 for t in tracks[1:]) and
            all(t["lufs"] is not None for t in tracks)):
        quietest = min(t["lufs"] for t in tracks)
        for t in tracks:
            t["volume"] = 10 ** ((quietest - t["lufs"]) / 20)
    data = json.dumps(dict(tracks=tracks, start=start_frame / 48000, duration=frames / 48000),
                      separators=(",", ":"), allow_nan=False)
    # The HTML parser recognizes closing script tags even in JSON strings.
    link = '<p><a href="Review/Check.html">Compare previews with the full export →</a></p>' if checked else ""
    head, body = player.embed(_PAGE).replace("@@CHECK@@", link).split("@@DATA@@")
    return head.replace("@@TITLE@@", escape(str(title))) + data.replace("<", r"\u003c") + body


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src 'self' file: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>@@TITLE@@ · DeAI Audio</title>
<style>
@@MODE_STYLE@@
a{color:var(--mint)}
*{box-sizing:border-box}
:root{color-scheme:dark;--ink:#f7f7ff;--muted:#b4bad1;--line:#30334a;--mint:#67e6cd;--violet:#b9a1ff}
body{margin:0 auto;width:min(1024px,93%);min-height:100vh;background:radial-gradient(ellipse at 75% 0,#21193b,transparent 56%),#080b14;color:var(--ink);font:1rem/1.48 system-ui,sans-serif}
header,nav,.row,#cues{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header{padding:24px 0;font-size:1.2rem}
header span{margin-left:auto;color:var(--mint);font-size:.9rem}
header svg{width:36px}
h1{font-size:clamp(1.25rem,4vw,1.8rem);margin:0;letter-spacing:-.025em;overflow-wrap:anywhere}
h2{font-size:1.1rem;margin:0}
p{margin:8px 0 0;font-size:.92rem;color:var(--muted)}
section{background:linear-gradient(135deg,#181b2b,#101321);border:1px solid var(--line);border-radius:18px;margin:18px 0;padding:clamp(12px,2vw,22px)}
button{cursor:pointer;font:600 .94rem/1.4 system-ui,sans-serif;background:#23263b;color:inherit;padding:10px 14px;border-radius:10px;border:1px solid #3b3f59;overflow-wrap:anywhere}
button:hover{border-color:var(--violet)}
button:focus-visible,input:focus-visible{outline:3px solid var(--mint);outline-offset:2px}
button[aria-pressed=true]{background:#393056;border-color:var(--violet)}
#play{background:var(--violet);color:#110d1b;min-width:80px}
#time,#span,#range,td{font-variant-numeric:tabular-nums}
#span{color:var(--muted)}
#range{color:var(--mint);font-size:.94rem}
#wave{position:relative;height:152px;overflow:hidden;border-radius:10px;background:repeating-linear-gradient(90deg,#0b0e1c 0 calc(5% - 1px),#191b2d calc(5% - 1px) 5%);margin:16px 0}
canvas,#seek{position:absolute;inset:0;width:100%;height:100%}
#seek{appearance:none;background:transparent;margin:0;cursor:pointer;outline-offset:-3px}
#seek::-webkit-slider-thumb{appearance:none;width:2px;height:152px;background:white}
#seek::-moz-range-thumb{width:2px;border:none;height:152px;background:white}
#band{position:absolute;inset-block:0;background:#a58aff37;border-inline:1px solid var(--violet)}
.dot{position:absolute;width:24px;height:24px;padding:0;border:0;border-radius:50%;transform:translateX(-50%);background:radial-gradient(circle,var(--cue) 33%,#101321 35% 46%,transparent 48%)}
.dot:hover{background:var(--cue)}
#cues{margin-top:12px}
#cues button{font-weight:500;border-left:3px solid var(--cue);font-size:.88rem;flex:1 1 auto}
table{width:100%;border-collapse:collapse;table-layout:fixed;margin:12px 0}
th,td{padding:10px 4px;text-align:right;font-size:.94rem;overflow-wrap:anywhere;border-bottom:1px solid var(--line)}
th:first-child{text-align:left;color:var(--muted);font-weight:500}
tr>:first-child{width:38%}
.selected{color:var(--mint)}
#notice{color:#ffb68d}
summary{cursor:pointer;color:var(--violet);font-size:.95rem}
footer{padding-bottom:24px}
@media(max-width:560px){th,td{font-size:.875rem}nav button{flex:auto;padding:8px}.row{gap:8px}header{padding:16px 0}}
[hidden]{display:none!important}
dialog{width:min(94%,540px);background:#191c30;border:1px solid var(--line);color:var(--ink);padding:22px;border-radius:18px}
dialog::backdrop{background:#070914}
select{max-width:100%;color:var(--ink);font:inherit;padding:9px;background:#101224;border:1px solid var(--line);border-radius:8px}
dialog label{display:grid;gap:6px;margin:15px 0}
dialog .row{margin-top:14px}
#blindTime{width:100%;accent-color:var(--mint)}
button:disabled{opacity:.5;cursor:default}
#difference[aria-pressed=true],#deltaNote{color:#ffcf9d}
#blindOpen{margin-left:auto}
#guide{border-top:1px solid var(--line);margin:16px 0;padding-top:14px}
#guide strong{color:var(--mint)}
#guide button{margin-top:10px}
@media(max-width:600px){#blindOpen{margin:0}dialog{padding:16px}}
</style>
</head>
<body>
<header>
<svg viewBox="0 0 48 48" fill="none" aria-hidden="true">
<defs><linearGradient id="signal"><stop stop-color="#50f4db"/><stop offset="1" stop-color="#ce99ff"/></linearGradient></defs>
<path stroke="url(#signal)" stroke-width="5.4" stroke-linecap="round" d="M12 5h11a19 19 0 0 1 0 38H12M4 20v8m8-14v20m8-17v14m8-10v6"/>
</svg><b>DeAI Audio</b><span>Local playback</span>
</header>
<main>
<h1>@@TITLE@@</h1>
<p id="span"></p>
@@CHECK@@
<section aria-label="Compare audio">
<nav aria-label="Listen to"></nav>
<div id="wave">
<canvas aria-hidden="true" width="2048" height="280"></canvas>
<div id="band" hidden></div>
<input id="seek" aria-label="Playback position" type="range" min="0" value="0" step="0.001">
<div id="marks"></div>
</div>
<div class="row">
<button id="play">Play</button><output id="time" aria-live="off"></output>
<button id="difference" aria-pressed="false" hidden>Difference</button>
<button id="loop" aria-pressed="false">Loop</button><span id="range"></span><button id="blindOpen">Blind A/B</button>
</div>
@@MODES@@
<p id="deltaNote" hidden></p>
<p id="notice" role="alert" hidden></p>
<p id="matched" hidden>Playback levels matched for comparison. The WAVs keep their export levels.</p>
<p id="hint"></p>
<div id="cues"></div>
<noscript>Enable JavaScript to use this local player, or open the WAVs directly.</noscript>
</section>
<section>
<h2>Quality dashboard</h2>
<p>Changes against the original. The highlighted column follows the selected take.</p>
<table aria-label="Take measurements"></table>
<div id="guide" hidden><strong id="focus"></strong><p id="advice"></p><div class="row" id="review"></div></div>
<details><summary>How to read this</summary>
<p>The table shows the 90th percentile of absolute changes. Markers show the largest signed change of at least 0.05 dB in each category. A dash means there was too little active signal. Use these values to choose where to listen.</p>
<p>Drum impact measures the first 25 ms of each hit. Vocal detail measures 4–10 kHz energy during the first 25 ms of lead entries. Both use the full mix at times identified from the stems. Tonal balance compares upper frequencies with the body of the mix. Stereo width compares side energy with mid energy.</p>
</details>
</section>
</main>
<dialog id="blind" aria-labelledby="trial">
<div class="row"><h2 id="trial">Blind A/B</h2><button id="closeBlind" style="margin-left:auto">Close</button></div>
<div id="setup">
<p>Choose two versions. Playback matches integrated loudness. The order is shuffled independently in each round.</p>
<label>Versions<select id="pair"></select></label>
<label>Rounds<select id="count"><option>1</option><option>3</option><option>5</option></select></label>
<button id="begin">Start listening</button></div>
<div id="trialBody" hidden>
<p>Use 1, 2 or X to switch at the same position. Listen to both before voting.</p>
<div class="row"><button id="sample1">Sample 1</button><button id="sample2">Sample 2</button><button id="listen">Pause</button></div>
<div class="row"><input id="blindTime" aria-label="Position" type="range" step=".01" min="0"></div>
<div class="row"><button id="vote1">Prefer 1</button><button id="vote2">Prefer 2</button><button id="tie">No preference</button></div>
<p role="alert" id="trialNotice"></p>@@MODES@@</div>
<div id="summary" hidden><p id="tally"></p><ol id="history"></ol><button id="again">Try again</button></div>
</dialog>
<footer><p id="keys"></p><p>Keep this page and its WAV files together for offline playback.</p></footer>
<script id="data" type="application/json">@@DATA@@</script>
<script>
'use strict';
@@PLAYBACK@@
const $ = id => document.getElementById(id);
const {tracks,start,duration} = JSON.parse($('data').textContent);
const takes = tracks.slice(1);
const kinds = {
  drums:['Drum impact','#fab573'],vocals:['Vocal detail','#d7a4ff'],
  tone:['Tonal balance','#67e6cd'],width:['Stereo width','#82bdff']
};
const db = n => n == null ? '—' : n.toFixed(2)+' dB';
function stamp(position) {
  const s = Math.floor((start+position)*100+0.00001);
  return Math.floor(s/6000)+':'+String(Math.floor(s/100)%60).padStart(2,'0')+'.'+String(s%100).padStart(2,'0');
}
$('span').textContent = stamp(0)+' – '+stamp(duration)+'  ·  Stereo  ·  24-bit WAV  ·  48 kHz';
$('keys').textContent = 'Space to play or pause · L to loop · 1 original · 2 take A'+
  (takes.length===2 ? ' · 3 take B · X to swap A and B' : ' · X to swap original and A');
const table = document.querySelector('table');
function row(name, values, header=false) {
  const tr = table.insertRow();
  [name,...values].forEach((text,i) => {
    const cell = document.createElement(header || i===0 ? 'th':'td');
    if(header || i===0) cell.scope = header ? 'col':'row';
    cell.textContent = text;
    tr.append(cell);
  });
}
row('Measurement',takes.map(t=>t.name),true);
for(const [kind,[label]] of Object.entries(kinds)) row(label,takes.map(t=>db(t.quality.metrics[kind].db)));
row('Loudness',takes.map(t=>t.lufs.toFixed(2)+' LUFS'));
if(tracks[0].lufs!=null) row('Loudness change', takes.map(t=>{
  const delta=t.lufs-tracks[0].lufs;
  return (delta>=.005?'+':'')+(Math.abs(delta)<.005?0:delta).toFixed(2)+' LU';
}));
if(takes.some(t=>t.gain!=null)) row('Peak protection',takes.map(t=>
  t.gain==null?'Off':t.gain<-.005?db(t.gain):'Original target'));
$('matched').hidden=tracks[0].volume==null;
row('True peak',takes.map(t=>t.peak.toFixed(2)+' dBTP'));
row('Clipped samples',takes.map(t=>t.clips));

const seek = $('seek'), band = $('band'), canvas = document.querySelector('canvas');
seek.max = duration;
let active = 1, inspected = 1, loop = null;
function fail(i) {
  if(active!==i) return;
  if($('blind').open){$('trialNotice').textContent='Audio unavailable. Keep all WAV files beside this page.';return}
  $('notice').textContent='Could not play '+tracks[i].name+'. Check the WAV file and your browser’s audio settings.';
  $('notice').hidden=false;
}
function media(track,i){
  const player = new Audio();
  player.preload = 'metadata';
  player.volume = track.volume ?? 1;
  player.onerror = ()=>fail(i);
  // Background tabs may suspend animation frames. Keep looping on media events too.
  player.ontimeupdate = ()=>{
    if(i===active && loop && !player.paused && player.currentTime>=loop[1])
      player.currentTime=loop[0];
  };
  player.src = track.url;
  player.onended = ()=>{
    if(i===active && loop) {player.currentTime=loop[0];play()}
  };
  return player;
}
const regular=tracks.map(media), audio=regular.slice();
const residual=tracks.map((t,i)=>t.difference ? media(t.difference,i) : null);
const resumeMonitor=linkPlayback(tracks.flatMap((track,i)=>[
  {track,audio:regular[i]}, ...(residual[i]?[{track:track.difference,audio:residual[i]}]:[])
]));
let difference=false;
function delta(enabled){
  const was=audio[active], pos=was.currentTime, running=!was.paused;
  was.pause();
  difference=enabled;
  if(enabled&&!active)active=inspected;
  for(let i=1;i<audio.length;i++)audio[i]=enabled?residual[i]:regular[i];
  audio[active].currentTime=pos;
  $('difference').setAttribute('aria-pressed',String(enabled));
  $('deltaNote').hidden=!enabled;
  $('matched').hidden=enabled||tracks[0].volume==null;
  if(running)play();
  draw();
}
$('difference').hidden=!residual.slice(1).every(Boolean);
$('difference').onclick=()=>delta(!difference);
const tabs = tracks.map((t,i)=>{
  const button=document.createElement('button');
  button.textContent=t.name;
  button.onclick=()=>choose(i);
  document.querySelector('nav').append(button);
  return button;
});
function play() {
  resumeMonitor();
  const i=active;
  $('notice').hidden=true;
  audio[i].play().catch(err=>{if(err.name!=='AbortError') fail(i)});
}
function toggle() {
  const a=audio[active];
  if(!a.paused) return a.pause();
  if(a.ended) a.currentTime=loop ? loop[0] : 0;
  play();
}
function setLoop(at) {
  loop=null;
  if(at!=null) {
    const from=Math.max(0,Math.min(at,duration-6));
    loop=[from,Math.min(from+6,duration)];
    band.style.left=100*from/duration+'%';
    band.style.width=100*(loop[1]-from)/duration+'%';
    audio[active].currentTime=from;
  }
  band.hidden=!loop;
  $('loop').setAttribute('aria-pressed',String(!!loop));
  $('range').textContent=loop ? stamp(loop[0])+' – '+stamp(loop[1]) : '';
}
function choose(i) {
  if(!i&&difference)delta(false);
  if(active===i) return;
  const prev=audio[active], resume=!prev.paused, time=prev.currentTime;
  prev.pause();
  active=i;
  if(i) inspected=i;
  $('notice').hidden=true;
  audio[i].currentTime=time;
  if(resume) play();
  draw();
}
function draw() {
  tabs.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===active)));
  for(const tr of table.rows) [...tr.cells].forEach((c,i)=>c.classList.toggle('selected',i===inspected));
  const g=canvas.getContext('2d'), w=canvas.width, mid=canvas.height/2;
  g.clearRect(0,0,w,2*mid);
  g.fillStyle=['#94c6ff','#b398ff','#52e3cf'][active];
  if(difference)g.fillStyle='#ffae81';
  const peaks=difference?tracks[active].difference.peaks:tracks[active].peaks;
  $('deltaNote').textContent=tracks[active].name+' minus original · Level matched with extra headroom. Timing and phase changes are audible too.';
  advice();
  peaks.forEach((v,i)=>{
    const height=Math.max(1,mid*v);
    g.fillRect(w*i/peaks.length,mid-height,w/peaks.length+0.5,height*2);
  });
  $('marks').replaceChildren();
  $('cues').replaceChildren();
  const cues=tracks[inspected].quality.highlights;
  $('hint').textContent=tracks[inspected].name+(cues.length ? ' · Select a change to loop the passage.' : ' · No changes above the marker threshold.');
  for(const [i,cue] of cues.entries()) {
    const [name,color]=kinds[cue.kind];
    const label=stamp(cue.time)+' · '+name+' '+(cue.db>0?'+':'')+db(cue.db);
    const go=()=>{choose(inspected);setLoop(cue.time-2);play()};
    const button=document.createElement('button');
    button.style.setProperty('--cue',color);
    button.textContent=label;
    button.onclick=go;
    $('cues').append(button);
    const dot=document.createElement('button');
    dot.className='dot';
    dot.setAttribute('aria-label','Loop '+label);
    dot.title=label;
    dot.style.setProperty('--cue',color);
    dot.style.left='clamp(12px,'+(100*cue.time/duration)+'%,calc(100% - 12px))';
    dot.style.top=(4+24*i)+'px';
    dot.onclick=go;
    $('marks').append(dot);
  }
}
function jump(t) {
  if(loop && (t<loop[0] || t>=loop[1])) setLoop(null);
  audio[active].currentTime=Math.min(duration,Math.max(0,t));
}
function tick() {
  const a=audio[active];
  if(loop && !a.paused && a.currentTime>=loop[1]) a.currentTime=loop[0];
  const clock=stamp(a.currentTime);
  if($('time').value!==clock) {
    seek.value=a.currentTime;
    seek.setAttribute('aria-valuetext',clock);
    $('time').value=clock;
  }
  const action=a.paused?'Play':'Pause';
  if($('play').textContent!==action) $('play').textContent=action;
  requestAnimationFrame(tick);
}
$('play').onclick=toggle;
$('loop').onclick=()=>setLoop(loop ? null : audio[active].currentTime);
seek.oninput=()=>jump(Number(seek.value));
document.addEventListener('keydown',e=>{
  if(e.ctrlKey || e.altKey || e.metaKey || e.target.tagName==='SELECT' || e.target.type==='file') return;
  if($('blind').open){
    if(!$('trialBody').hidden && !e.repeat && ['1','2','x','X'].includes(e.key)){
      e.preventDefault();sample(e.key==='1'?0:e.key==='2'?1:1-selected);
    }
    return;
  }
  const k=e.key.toLowerCase();
  if(k===' ' && e.target.tagName==='BUTTON') return;
  if(k===' ') toggle();
  else if(k==='l' && !e.repeat) $('loop').click();
  else if(k==='x' && !e.repeat) choose(active===1 ? (takes.length===2 ? 2:0):1);
  else if(/^[123]$/.test(k) && Number(k)<=tracks.length) choose(Number(k)-1);
  else if(k==='arrowleft' || k==='arrowright') jump(audio[active].currentTime+(k==='arrowleft'?-5:5));
  else return;
  e.preventDefault();
});
function advice(){
  const guide=tracks[inspected].guide;
  $('guide').hidden=!guide;
  if(!guide)return;
  const cue=guide.focus;
  $('focus').textContent=guide.safety_warning?'Check output peaks':cue?cue.label+' · '+stamp(cue.time):'Listening guide';
  $('advice').textContent=guide.safety_warning?'Review the peak and clip counts before using this version.':
    cue?cue.tip+' This moment changes by '+db(cue.signed_db)+'.'+(cue.closer?' '+tracks[cue.closer==='peer'?3-inspected:inspected].name+' is closer to the original across this measure.':''):
    'No reliable highlight. Compare by ear before choosing a take.';
  $('review').replaceChildren();
  if(!cue)return;
  for(const i of (takes.length===1?[inspected]:[inspected,3-inspected])){
    const btn=document.createElement('button');
    btn.textContent='Hear '+(i===1?'A':'B')+' here';
    btn.onclick=()=>{if(difference)delta(false);choose(i);setLoop(cue.time-2);play()};
    $('review').append(btn);
  }
}
const blind=$('blind'), pairs=[];
for(let i=0;i<tracks.length;i++)for(let j=i+1;j<tracks.length;j++){
  if([i,j].every(k=>Number.isFinite(tracks[k].lufs))){
    $('pair').add(new Option(tracks[i].name+' vs '+tracks[j].name,String(pairs.length)));
    pairs.push([i,j]);
  }
}
$('blindOpen').disabled=!pairs.length;
let prior, pair, order, votes, selected, heard, timer, bounds;
function panel(which){
  for(const k of ['setup','trialBody','summary'])$(k).hidden=k!==which;
}
function setup(){
  panel('setup');$('trial').textContent='Blind A/B';
  $('tally').textContent='';$('history').replaceChildren();
  $('pair').focus();
}
$('blindOpen').onclick=()=>{
  if(difference)delta(false);
  audio[active].pause();
  prior={id:active,pos:audio[active].currentTime,inspected};
  bounds=loop||[0,duration];
  $('pair').value=String(pairs.length-1);
  blind.showModal();setup();
};
function sample(i){
  selected=i;
  choose(order[i]);play();
  for(let k=0;k<2;k++)$('sample'+(k+1)).setAttribute('aria-pressed',String(i===k));
}
function round(){
  order=pair.slice();
  if(crypto.getRandomValues(new Uint8Array(1))[0]&1)order.reverse();
  heard=[0,0];
  for(const id of ['vote1','vote2','tie'])$(id).disabled=true;
  $('trial').textContent='Round '+(votes.length+1)+' of '+$('count').value;
  $('trialNotice').textContent='';
  audio[active].currentTime=bounds[0];
  sample(0);
}
$('begin').onclick=()=>{
  pair=pairs[Number($('pair').value)];
  const target=Math.min(...pair.map(i=>tracks[i].lufs));
  for(const i of pair)audio[i].volume=10**((target-tracks[i].lufs)/20);
  votes=[];panel('trialBody');
  $('blindTime').min=bounds[0];$('blindTime').max=bounds[1];
  round();$('sample1').focus();
  timer=setInterval(()=>{
    const a=audio[active];
    if(!a.paused&&!a.seeking&&a.readyState>=2)heard[selected]++;
    $('blindTime').value=a.currentTime;
    $('listen').textContent=a.paused?'Play':'Pause';
    if(heard.every(n=>n>=4))for(const id of ['vote1','vote2','tie'])$(id).disabled=false;
  },100);
};
$('sample1').onclick=()=>sample(0);
$('sample2').onclick=()=>sample(1);
$('listen').onclick=toggle;
$('blindTime').oninput=()=>{audio[active].currentTime=Number($('blindTime').value)};
function restore(){
  clearInterval(timer);audio[active].pause();
  for(let i=0;i<audio.length;i++)audio[i].volume=tracks[i].volume??1;
  active=prior.id;inspected=prior.inspected;
  audio[active].currentTime=prior.pos;draw();
}
function vote(i){
  if(heard.some(n=>n<4))return;
  const choice=i<0?null:order[i];
  votes.push(choice);
  const li=document.createElement('li');
  li.textContent='1 = '+tracks[order[0]].name+' · 2 = '+tracks[order[1]].name+' · '+(choice==null?'No preference':'Preferred '+(i+1));
  $('history').append(li);
  if(votes.length<Number($('count').value)){round();return}
  restore();panel('summary');
  $('trial').textContent='Listening results';
  $('tally').textContent=pair.concat(null).map(k=>(k==null?'No preference':tracks[k].name)+' · '+votes.filter(v=>v===k).length).join(' / ');
}
$('vote1').onclick=()=>vote(0);
$('vote2').onclick=()=>vote(1);
$('tie').onclick=()=>vote(-1);
$('again').onclick=setup;
$('closeBlind').onclick=()=>blind.close();
blind.onclose=()=>{restore();$('history').replaceChildren();$('tally').textContent='';votes=order=null};

draw();
tick();
</script>
</body>
</html>
"""
