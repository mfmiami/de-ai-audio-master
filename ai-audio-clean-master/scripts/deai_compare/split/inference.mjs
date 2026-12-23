export const threads=()=>globalThis.crossOriginIsolated?
  Math.min(4,Math.max(1,Math.floor(navigator.hardwareConcurrency/2))):1;
let wasmLoaded=false;
export async function runtime(data,shape,readRuntime){
  const ort=await import('./lib/ort-1.30/ort.webgpu.min.mjs');
  ort.env.wasm.wasmPaths=new URL('./lib/ort-1.30/',import.meta.url).href;
  if(!wasmLoaded)ort.env.wasm.wasmBinary=await readRuntime();
  ort.env.wasm.numThreads=threads();
  ort.env.logLevel='error';
  const session=await ort.InferenceSession.create(data,{
    executionProviders:['wasm']
  });
  wasmLoaded=true;
  return {
    engine:'ONNX WASM',
    release:()=>session.release(),
    async forward(spec,consume){
      const input=new ort.Tensor('float32',spec,shape);
      let out;
      try{
        out=(await session.run({audio:input}))[session.outputNames[0]];
        consume(out.data);
      }finally{input.dispose();out?.dispose()}
    }
  };
}
