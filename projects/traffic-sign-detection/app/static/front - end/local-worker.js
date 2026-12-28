/** Browser-local two-stage ONNX inference.
 * WebGPU and WASM are deliberately separate modes: no silent CPU fallback for GPU.
 * Camera pixels never leave the worker/device in local modes.
 */
import {decodeYolo} from './postprocess.js';
import {MODEL_RELEASE, loadModelBytes} from './model-cache.js';
import {loadModelsWithPrefetch} from './model-pipeline.js';

const ORT_URL='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.mjs';
const RUNTIME_DIR='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
const MODEL_DIR=new URL('./models/',import.meta.url);
const MEAN=[0.485,0.456,0.406], STD=[0.229,0.224,0.225];
let ort=null, yolo=null, mapping=null, provider=null, resnets=new Map(), busy=false;
const modelStatus=(type,more={})=>emit('model-status',{status:type,...more});
const emit=(type,extra={})=>self.postMessage({type,...extra});
const message=(text)=>emit('progress',{text});
function getOutput(result){const k=Object.keys(result)[0];return result[k];}
async function loadRuntime(){
  if(ort)return;
  message('Loading ONNX inference runtime…');
  modelStatus('runtime',{text:'Loading browser inference engine…'});
  const vendor=new URL('./vendor/ort.webgpu.min.mjs',import.meta.url);
  let useVendor=false;
  // A SPA fallback can return HTTP 200 with HTML for a nonexistent vendor file.
  // Only attempt the local module when the content type looks like JavaScript.
  try {
    const response=await fetch(vendor,{method:'HEAD'});
    const contentType=response.headers.get('content-type')||'';
    if(response.ok && /javascript|ecmascript/i.test(contentType)) {
      ort=await import(vendor.href);
      useVendor=true;
    }
  } catch { /* Fall back to the pinned CDN runtime. */ }
  if(!ort)ort=await import(ORT_URL);
  ort.env.wasm.wasmPaths=useVendor?new URL('./vendor/',import.meta.url).href:RUNTIME_DIR;
  // Cross-origin isolation is needed for multithreaded WebAssembly.
  ort.env.wasm.numThreads=self.crossOriginIsolated?Math.min(2,navigator.hardwareConcurrency||2):1;
  modelStatus('runtime-ready',{text:'Inference engine loaded.'});
}
// Transfer up to three model files concurrently, but initialize sessions one
// by one. This prevents multiple heavy GPU/WASM graph compilations at once.
const DOWNLOAD_CONCURRENCY = 3;
const MODEL_PLAN = [
  {file:'yolo.onnx',title:'YOLO11 detector',order:1,category:null},
  ...Array.from({length:5},(_,category)=>({
    file:`resnet_${category}.onnx`,title:`ResNet18 classifier ${category+1}/5`,
    order:category+2,category
  }))
];

async function downloadModel({file,title,order},signal) {
  modelStatus('start',{file,title,order,totalModels:MODEL_PLAN.length});
  const url=new URL(file,MODEL_DIR);
  url.searchParams.set('v',MODEL_RELEASE);
  let lastVisualUpdate=0;
  const onProgress=update=>{
    if(update.stage==='downloading'){
      const now=performance.now();
      // Throttle progress UI updates, not the actual network transfer.
      if(now-lastVisualUpdate<85)return;
      lastVisualUpdate=now;
    }
    modelStatus('transfer',{file,title,order,totalModels:MODEL_PLAN.length,...update});
  };
  return loadModelBytes({url,file,onProgress,signal});
}

async function createSession({file,title,order},selected,{bytes,fromCache,cacheSaved}) {
  modelStatus('preparing',{file,title,order,totalModels:MODEL_PLAN.length,cached:fromCache,cacheSaved,
    text:`Preparing ${selected==='webgpu'?'GPU':'CPU'} session for ${title}…`});
  const opts={executionProviders:[selected],graphOptimizationLevel:'all',executionMode:'sequential'};
  // Pass the Uint8Array directly; ONNX Runtime will not refetch the model.
  const session=await ort.InferenceSession.create(bytes,opts);
  modelStatus('complete',{file,title,order,totalModels:MODEL_PLAN.length,cached:fromCache,cacheSaved,
    text:`${title} ready.`});
  return session;
}

async function init(selected) {
  if(selected==='webgpu'){
    if(!self.isSecureContext)throw new Error('WebGPU requires HTTPS or localhost.');
    if(!navigator.gpu)throw new Error('WebGPU is not available. Try Chrome/Edge with hardware acceleration, or Local CPU.');
    if(!(await navigator.gpu.requestAdapter()))throw new Error('No WebGPU adapter detected on this device.');
  }
  provider=selected;
  const initStart=performance.now();
  await loadRuntime();
  mapping=await (async()=>{
    const r=await fetch(new URL('./mapping.json',import.meta.url));
    if(!r.ok)throw new Error('Cannot load class mapping: HTTP '+r.status);
    return r.json();
  })();

  // Bounded prefetch keeps at most three downloaded/pending buffers at a time,
  // rather than retaining all ~223 MiB of weights in JS while compiling graphs.
  message('Downloading up to three models in parallel; initializing sessions one at a time…');
  await loadModelsWithPrefetch(MODEL_PLAN,{
    concurrency:DOWNLOAD_CONCURRENCY,
    fetchModel:downloadModel,
    initialize:(item,data)=>createSession(item,selected,data),
    onReady:(item,session)=>{
      if(item.category===null)yolo=session;
      else resnets.set(item.category,session);
    }
  });

  const elapsedMs=performance.now()-initStart;
  modelStatus('all-ready',{text:'All six ONNX models are downloaded and initialized.',elapsedMs});
  message('All six models ready. Local detection can start now.');
  emit('ready',{provider,loadedModels:MODEL_PLAN.length,elapsedMs});
}
async function getResnet(category){
  const classifier=resnets.get(category);
  if(!classifier)throw new Error(`ResNet classifier ${category} was not initialized.`);
  return classifier;
}
function tensorRgb(imageData, width,height,normalize=false){
  const pixels=imageData.data,n=width*height,chw=new Float32Array(3*n);
  for(let i=0,j=0;i<n;i++,j+=4){
    const r=pixels[j]/255,g=pixels[j+1]/255,b=pixels[j+2]/255;
    if(normalize){chw[i]=(r-MEAN[0])/STD[0];chw[i+n]=(g-MEAN[1])/STD[1];chw[i+2*n]=(b-MEAN[2])/STD[2];}
    else{chw[i]=r;chw[i+n]=g;chw[i+2*n]=b;}
  }
  return new ort.Tensor('float32',chw,[1,3,height,width]);
}
// Reuse drawing buffers instead of allocating new OffscreenCanvas objects per frame/sign.
// Only resize if dimensions actually change; resizing clears the 2D context.
const canvasPool = new Map();
function getCanvas(key,width,height){
  if(typeof OffscreenCanvas==='undefined')throw new Error('OffscreenCanvas required. Try a recent Chrome or Edge.');
  let canvas=canvasPool.get(key);
  if(!canvas){canvas=new OffscreenCanvas(width,height);canvasPool.set(key,canvas);}
  else if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}
  return canvas;
}
function softmaxMax(logits){
  let index=0,max=-Infinity;
  for(let i=0;i<logits.length;i++)if(logits[i]>max){max=logits[i];index=i;}
  let denom=0;for(const v of logits)denom+=Math.exp(v-max);
  return {index,confidence:1/denom};
}
async function processFrame({width,height,rgba,confidence}){
  const begin=performance.now();
  const source=getCanvas('source',width,height);
  const sctx=source.getContext('2d',{willReadFrequently:true});
  sctx.putImageData(new ImageData(new Uint8ClampedArray(rgba),width,height),0,0);
  const inputSize=640; // Preserve original YOLO input size and accuracy.
  const scale=Math.min(inputSize/width,inputSize/height);
  const dw=width*scale,dh=height*scale;
  const inputCanvas=getCanvas('yolo-input',inputSize,inputSize);
  const ictx=inputCanvas.getContext('2d',{willReadFrequently:true});
  ictx.fillStyle='rgb(114,114,114)';ictx.fillRect(0,0,inputSize,inputSize);
  ictx.drawImage(source,(inputSize-dw)/2,(inputSize-dh)/2,dw,dh);
  const input=tensorRgb(ictx.getImageData(0,0,inputSize,inputSize),inputSize,inputSize);
  let preprocessMs=performance.now()-begin;

  const yoloStart=performance.now();
  const outputs=await yolo.run({[yolo.inputNames[0]]:input});
  const output=getOutput(outputs);
  const yoloTensor={data:typeof output.getData==='function'?await output.getData():output.data,dims:output.dims};
  const yoloMs=performance.now()-yoloStart;

  const postStart=performance.now();
  const boxes=decodeYolo(yoloTensor,width,height,inputSize,confidence,12);
  const postprocessMs=performance.now()-postStart;
  const records=[];
  let resnetMs=0,loadMs=0;
  const crop=getCanvas('resnet-crop',224,224);
  const cctx=crop.getContext('2d',{willReadFrequently:true});

  for(const b of boxes){
    const cat=b.category_id;
    const loadStart=performance.now();
    const classifier=await getResnet(cat);
    loadMs+=performance.now()-loadStart; // Tiny for cached classifiers; large on first use.
    const cropStart=performance.now();
    const x=Math.floor(b.x1),y=Math.floor(b.y1);
    const cw=Math.max(1,Math.ceil(b.x2)-x),ch=Math.max(1,Math.ceil(b.y2)-y);
    cctx.drawImage(source,x,y,cw,ch,0,0,224,224);
    const cropInput=tensorRgb(cctx.getImageData(0,0,224,224),224,224,true);
    preprocessMs+=performance.now()-cropStart;

    const resnetStart=performance.now();
    const res=await classifier.run({[classifier.inputNames[0]]:cropInput});
    const out=getOutput(res);
    const vals=typeof out.getData==='function'?await out.getData():out.data;
    resnetMs+=performance.now()-resnetStart;
    const {index,confidence:score}=softmaxMax(vals);
    const mapped=mapping[String(cat)]?.[String(index)];
    if(!mapped)continue; // Background class.
    records.push({bbox:[b.x1/width,b.y1/height,b.x2/width,b.y2/height],
      class_number:mapped.class_number,class_name:mapped.class_name,
      category_id:cat,confidence:score,yolo_confidence:b.yolo_confidence});
  }
  emit('result',{
    detections:records,ms:performance.now()-begin,
    timing:{yoloMs,resnetMs,preprocessMs,postprocessMs,loadMs}
  });
}
self.onmessage=async(e)=>{
  const data=e.data;
  if(data.type==='init'){
    try{await init(data.provider);}catch(err){emit('error',{message:String(err.message||err)});}
  }
  if(data.type==='frame' && !busy){
    if(!yolo){emit('error',{message:'YOLO model has not loaded.'});return;}
    busy=true;
    try{await processFrame(data);}catch(err){emit('error',{message:String(err.message||err)});}finally{busy=false;}
  }
};
