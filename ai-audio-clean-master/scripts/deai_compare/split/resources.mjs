// Only the fixed, published Spleeter weights can be requested. Audio paths
// are never included in a request. The inference runtime ships in the package.
import {createHash,randomUUID} from 'node:crypto';
import {mkdir,readFile,rename,rm,stat,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {gunzipSync} from 'node:zlib';
import {wasm} from './models.mjs';

function verify(meta,bytes){
  return bytes.length===meta.size&&createHash('sha256').update(bytes).digest('hex')===meta.sha;
}
export function resources(cache,offline){
  return async meta=>{
    const [name]=meta.files;
    if(meta===wasm){
      const bytes=gunzipSync(await readFile(new URL('./lib/'+name,import.meta.url)),{maxOutputLength:meta.size});
      if(!verify(meta,bytes))throw Error('Damaged ONNX runtime. Reinstall DeAI Audio.');
      return new Uint8Array(bytes);
    }
    if(!/^spleeter-[245]-[0-4]\.onnx$/.test(name))throw Error('Unknown model.');
    const dest=join(cache,name);
    try{
      if((await stat(dest)).size===meta.size){
        const bytes=await readFile(dest);
        if(verify(meta,bytes))return bytes;
      }
      if(offline)throw Error('Model failed verification: '+dest);
    }catch(error){
      if(error.code!=='ENOENT')throw error;
      if(offline)throw Error('Missing offline model: '+dest);
    }
    await mkdir(cache,{recursive:true});
    console.error('Downloading '+name+' to the local model cache');
    const response=await fetch('https://deaiaudio.app/split/lib/'+name,{
      redirect:'error',signal:AbortSignal.timeout(120000)
    });
    if(!response.ok)throw Error('Could not download '+name+' (HTTP '+response.status+').');
    const bytes=new Uint8Array(meta.size);
    let offset=0;
    for await(const chunk of response.body){
      if(offset+chunk.length>bytes.length)throw Error('Oversize model: '+name);
      bytes.set(chunk,offset);
      offset+=chunk.length;
    }
    if(offset!==meta.size||!verify(meta,bytes))throw Error('Model failed verification: '+name);
    const part=dest+'.'+randomUUID()+'.tmp';
    try{
      await writeFile(part,bytes,{flag:'wx'});
      await rename(part,dest);
    }finally{await rm(part,{force:true})}
    return bytes;
  };
}
