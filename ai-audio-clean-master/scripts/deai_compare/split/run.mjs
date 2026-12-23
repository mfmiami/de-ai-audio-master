// Node 22+ host for the same Spleeter masks and refinement as the web beta.
import {readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {resources} from './resources.mjs';
import {run} from './separate.mjs';

async function main(){
  const [input,output,mode,cache,policy]=process.argv.slice(2);
  const file=new File([await readFile(input)],'Mix.wav');
  const {files,cleanOther,stats}=await run(file,mode,resources(cache,policy==='offline'));
  for(const f of [...files,cleanOther].filter(Boolean)){
    await writeFile(join(output,f.name),new Uint8Array(await f.arrayBuffer()),{flag:'wx'});
  }
  await writeFile(join(output,'split.json'),JSON.stringify(stats,null,2)+'\n',{flag:'wx'});
}
main().catch(error=>{
  console.error('Stem splitter: '+error.message+(error.cause?.message?' ('+error.cause.message+')':''));
  process.exitCode=1;
});
