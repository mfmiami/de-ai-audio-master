'use strict';
// All paths end at a speaker or playback meter. None feed the render worker.
// These are broad listening checks, not models of particular devices.
const playback=(()=>{
  const modes=[
    {id:'studio',name:'Studio',hint:'Unfiltered stereo playback.',gain:0},
    {id:'phone',name:'Smartphone',hint:'Mono with less bass and top end. Check words and hooks.',mono:true,gain:-3,
      eq:[['highpass',350],['lowpass',7400]]},
    {id:'car',name:'Car',hint:'A bass lift with listening headroom. Check kick and bass together.',gain:-5,
      eq:[['lowshelf',150,4],['peaking',340,-1.5]]},
    {id:'small',name:'Small speakers',hint:'Stereo with reduced low end. Listen for the vocal over the beat.',gain:-2,
      eq:[['highpass',175],['lowpass',12500]]},
    {id:'mono',name:'Mono',hint:'Left and right summed equally. Listen for parts that fade or disappear.',mono:true,gain:0},
    {id:'quiet',name:'Low volume',hint:'18 dB quieter. Check which elements still come through.',gain:-18}
  ];
  let selected='studio';
  const routes=new Set();
  function bus(ctx,input,destination){
    const output=ctx.createGain();
    output.channelCountMode='explicit';
    output.channelCount=2;
    output.connect(destination);
    const paths=modes.map(m=>{
      let tail=input;
      if(m.mono){
        const mono=ctx.createGain();
        mono.channelCount=1;mono.channelCountMode='explicit';mono.channelInterpretation='speakers';
        tail=tail.connect(mono);
      }
      for(const [type,hz,db] of m.eq||[]){
        const eq=ctx.createBiquadFilter();
        eq.type=type;eq.frequency.value=hz;
        // Web Audio specifies Q in dB for its high/low-pass filters.
        eq.Q.value=type==='peaking' ? .8 : -3;
        if(db!==undefined)eq.gain.value=db;
        tail=tail.connect(eq);
      }
      const level=ctx.createGain(),gain=10**(m.gain/20);
      level.gain.value=m.id===selected?gain:0;
      tail.connect(level).connect(output);
      return {level,gain,mode:m.id};
    });
    function update(){
      for(const {level,gain,mode} of paths){
        const param=level.gain, t=ctx.currentTime;
        if(param.cancelAndHoldAtTime)param.cancelAndHoldAtTime(t);
        else {param.cancelScheduledValues(t);param.setValueAtTime(param.value,t)}
        param.linearRampToValueAtTime(mode===selected?gain:0,t+.025);
      }
    }
    routes.add(update);
    return {output,release(){routes.delete(update);input.disconnect();output.disconnect()}};
  }
  function select(id){
    const m=modes.find(x=>x.id===id);
    if(!m)return;
    selected=id;
    for(const box of document.querySelectorAll('[data-playback]')){
      box.value=selected;
      box.closest('.playbackMode').classList.toggle('colored',selected!=='studio');
    }
    for(const tip of document.querySelectorAll('[data-mode-tip]'))tip.textContent=m.hint;
    for(const reset of document.querySelectorAll('[data-mode-reset]'))reset.hidden=selected==='studio';
    for(const apply of routes)apply();
  }
  for(const box of document.querySelectorAll('[data-playback]')){
    box.replaceChildren(...modes.map(m=>new Option(m.name,m.id)));
    box.onchange=()=>select(box.value);
  }
  for(const reset of document.querySelectorAll('[data-mode-reset]'))reset.onclick=()=>select('studio');
  select(selected);
  return {bus,select,current:()=>selected};
})();
