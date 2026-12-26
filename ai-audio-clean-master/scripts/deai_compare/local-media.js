// Chrome plays file: media directly, but feeding file: URLs to a Web Audio
// graph produces silence. Grant read access only if simulation is requested.
// Never send a file to a server or change the source of a working Studio
// player until all required WAVs have been verified.
function linkPlayback(entries) {
  const controls = [...document.querySelectorAll('[data-allow]')];
  const selectors = [...document.querySelectorAll('[data-playback]')];
  const names = entries.map(({track})=>decodeURIComponent(track.url.slice(2)));
  let mode, ctx, busy=false, ready=false;
  function dismiss() {
    for(const box of controls)box.hidden=true;
    playback.select('studio');
  }
  function request(message) {
    for(const box of controls){
      box.hidden=false;
      box.querySelector('[data-file-note]').textContent=message;
      for(const el of box.querySelectorAll('input,button'))el.disabled=busy;
    }
    for(const box of selectors)box.disabled=busy;
  }
  async function enable(read) {
    if(busy||ready)return;
    busy=true;
    request('Checking the local WAVs for this session…');
    try {
      const context=ctx??=new AudioContext();
      const access=read();
      const [files]=await Promise.all([access,context.resume()]);
      for(const [i,file] of files.entries()){
        if(!file)throw Error('missing');
        const bytes=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());
        const hash=Array.from(new Uint8Array(bytes),v=>v.toString(16).padStart(2,'0')).join('');
        if(hash!==entries[i].track.sha256)throw Error('changed');
      }
      const input=context.createGain();
      playback.bus(context,input,context.destination);
      for(const [i,{audio}] of entries.entries()){
        const pos=audio.currentTime,running=!audio.paused;
        audio.pause();
        audio.src=URL.createObjectURL(files[i]);
        context.createMediaElementSource(audio).connect(input);
        audio.currentTime=pos;
        if(running)audio.play().catch(()=>{});
      }
      ready=true;
      for(const box of controls)box.hidden=true;
      playback.select(mode);
    } catch(e) {
      if(e.name==='AbortError')dismiss();
      else request('Choose the folder containing this page, or select all '+names.length+
        ' unchanged session WAVs together. Extra files are ignored. You can still use Studio.');
    } finally {
      busy=false;
      for(const box of document.querySelectorAll('[data-allow] button,[data-allow] input,[data-playback]'))box.disabled=false;
    }
  }
  for(const box of controls){
    const folder=box.querySelector('[data-folder]');
    folder.hidden=!window.showDirectoryPicker;
    folder.onclick=()=>enable(async()=>{
      const dir=await window.showDirectoryPicker({mode:'read'});
      return Promise.all(names.map(async name=>(await dir.getFileHandle(name)).getFile()));
    });
    const input=box.querySelector('input');
    input.onchange=()=>{
      const selected=new Map(Array.from(input.files,file=>[file.name,file]));
      input.value='';
      if(selected.size)enable(()=>names.map(name=>selected.get(name)));
    };
    box.querySelector('[data-cancel]').onclick=dismiss;
  }
  for(const box of selectors)box.onchange=()=>{
    mode=box.value;
    const name=box.selectedOptions[0].text;
    if(ready)return playback.select(mode);
    dismiss();
    if(mode!=='studio')request('To hear '+name+', select the '+names.length+
      ' session WAVs beside this page. Playback stays in Studio until then. Everything stays on this device.');
  };
  return ()=>{if(ctx?.state==='suspended')ctx.resume().catch(()=>{})};
}
