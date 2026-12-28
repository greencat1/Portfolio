/* Road Sign Detector: browser GPU / browser CPU / existing FastAPI WebSocket.
   Server protocol is unchanged: base64 JPEG frame -> JSON array of detections.
*/
const $ = id => document.getElementById(id);
const video = $('camera');
const stage = $('videoStage');
const overlay = $('overlay');
const ctx = overlay.getContext('2d');
const frameCanvas = document.createElement('canvas');
const frameCtx = frameCanvas.getContext('2d', {willReadFrequently:true});
const modeButtons = [...document.querySelectorAll('[data-mode]')];
const welcomeButtons = [...document.querySelectorAll('[data-welcome-mode]')];
const modes = {
  gpu: {
    name:'LOCAL GPU',short:'Local GPU',device:'GPU',
    description:'Uses your graphics card through WebGPU. Usually faster, depending on device compatibility and performance.',
    privacy:'VIDEO STAYS ON YOUR DEVICE'
  },
  cpu: {
    name:'LOCAL CPU',short:'Local CPU',device:'CPU',
    description:'Runs the models directly in your browser using WebAssembly. More compatible, but usually slower.',
    privacy:'VIDEO STAYS ON YOUR DEVICE'
  },
  server: {
    name:'REMOTE SERVER',short:'Remote server',device:'Server',
    description:'Uses our US-based inference server. Long-distance network latency may delay the bounding boxes.',
    privacy:'FRAMES SENT TO SERVER'
  }
};
function defaultWsURL(){
  const host = location.hostname;
  if(!host || host==='localhost' || host==='127.0.0.1')
    return 'wss://cv.greencat1.tech/ws/detect';
  return `${location.protocol==='https:'?'wss:':'ws:'}//${location.host}/ws/detect`;
}
$('serverUrl').value = defaultWsURL();
let mode='gpu';
let cameraStream=null, worker=null, ws=null;
let running=false, starting=false, waiting=false;
let generation=0, startupCancel=null, frameTimeout=null, nextFrameTimer=null;
let lastFrameStarted=0, lastResultAt=0, currentDetections=[];

function setStatus(text,error=false){
  $('statusText').textContent=text;
  document.querySelector('.info-strip').classList.toggle('error',error);
}
function setConnection(text,active=false){
  $('connectionStatus').lastChild.textContent=' '+text;
  $('connectionStatus').classList.toggle('active',active);
  stage.classList.toggle('active',active);
}
function showLoading(title,message=''){
  $('loadingState').classList.remove('hidden');
  $('loadingTitle').textContent=title;
  $('loadingMessage').textContent=message;
}
function hideLoading(){$('loadingState').classList.add('hidden');}

// v6.1: unified progress panel, six per-model download bars and a total
// based on actual streamed bytes. Cache hits count as available immediately.
// The 100% figure applies to WEIGHT TRANSFER, not GPU graph compilation.
const LOADER_PHASES=['runtime','download','prepare'];
const MODEL_PLAN=[
  {file:'yolo.onnx',title:'YOLO11 detector',size:Math.round(10.1*1048576)},
  {file:'resnet_0.onnx',title:'ResNet18 · Forbidden',size:Math.round(42.7*1048576)},
  {file:'resnet_1.onnx',title:'ResNet18 · Warning',size:Math.round(42.7*1048576)},
  {file:'resnet_2.onnx',title:'ResNet18 · Mandatory',size:Math.round(42.6*1048576)},
  {file:'resnet_3.onnx',title:'ResNet18 · Information',size:Math.round(42.6*1048576)},
  {file:'resnet_4.onnx',title:'ResNet18 · Priority',size:Math.round(42.6*1048576)}
];
const MODEL_TOTAL=MODEL_PLAN.reduce((sum,item)=>sum+item.size,0);
let loaderTimer=null,loaderCurrentFile='';
let modelStates=new Map(),modelRowEls=new Map();
const formatMiB=bytes=>`${(Number(bytes||0)/1048576).toFixed(1)} MB`;
function showModelLoader(title,description){
  clearTimeout(loaderTimer);
  $('modelLoader').classList.remove('hidden');
  $('modelLoader').setAttribute('aria-hidden','false');
  if(title)$('modelLoaderTitle').textContent=title;
  if(description)$('modelLoaderDescription').textContent=description;
}
function hideModelLoader(){
  clearTimeout(loaderTimer);
  $('modelLoader').classList.add('hidden');
  $('modelLoader').setAttribute('aria-hidden','true');
  loaderCurrentFile='';
}
function setLoaderStage(phase){
  const position=LOADER_PHASES.indexOf(phase);
  for(let index=0;index<LOADER_PHASES.length;index++){
    const row=$('loaderStage'+LOADER_PHASES[index][0].toUpperCase()+LOADER_PHASES[index].slice(1));
    row.classList.toggle('active',index===position);
    row.classList.toggle('done',index<position);
    row.querySelector('.loader-step-mark').textContent=index<position?'✓':index===position?'↻':'•';
  }
}
function setLoaderProgress(loaded,total,complete=false){
  const max=Math.max(0,Number(total)||0);
  const current=Math.max(0,Number(loaded)||0);
  if(max>0){
    const percent=complete?100:Math.min(99,Math.floor(current/max*100));
    $('modelLoaderPercent').textContent=percent+'%';
    $('modelLoaderFill').classList.remove('loader-indeterminate');
    $('modelLoaderFill').style.width=percent+'%';
    $('modelLoaderTrack').setAttribute('aria-valuenow',String(percent));
  }else{
    $('modelLoaderPercent').textContent='…';
    $('modelLoaderFill').classList.add('loader-indeterminate');
    $('modelLoaderFill').style.width='';
    $('modelLoaderTrack').removeAttribute('aria-valuenow');
  }
}
function resetModelProgress(){
  modelStates=new Map();
  modelRowEls=new Map();
  const fragment=document.createDocumentFragment();
  for(const plan of MODEL_PLAN){
    modelStates.set(plan.file,{loaded:0,size:plan.size,phase:'pending',ready:false,cached:false,cacheSaved:false});
    const row=document.createElement('div');
    row.className='loader-model-row';
    const top=document.createElement('div');top.className='loader-model-row-top';
    const name=document.createElement('span');name.className='loader-model-name';name.textContent=plan.title;
    const status=document.createElement('span');status.className='loader-model-status';status.textContent='Waiting';
    top.append(name,status);
    const bar=document.createElement('div');bar.className='loader-model-bar';
    bar.setAttribute('role','progressbar');bar.setAttribute('aria-label',plan.title+' model transfer');
    bar.setAttribute('aria-valuemin','0');bar.setAttribute('aria-valuemax','100');
    bar.setAttribute('aria-valuenow','0');
    const fill=document.createElement('div');fill.className='loader-model-bar-fill';
    bar.append(fill);
    const foot=document.createElement('div');foot.className='loader-model-row-foot';
    const bytes=document.createElement('span');bytes.textContent=`0 / ~${formatMiB(plan.size)}`;
    const pct=document.createElement('span');pct.textContent='0%';
    foot.append(bytes,pct);
    row.append(top,bar,foot);fragment.append(row);
    modelRowEls.set(plan.file,{row,status,bar,fill,bytes,pct});
  }
  $('loaderModels').replaceChildren(fragment);
  $('modelLoaderEyebrow').textContent='SIX ONNX MODELS · STARTUP';
  $('modelLoaderNote').textContent='Up to three models download concurrently, while GPU/CPU sessions initialize one at a time. Saved weights are reused after F5.';
  refreshModelProgress();
}
function refreshModelProgress(){
  let available=0,readyCount=0,cachedCount=0;
  for(const plan of MODEL_PLAN){
    const state=modelStates.get(plan.file);
    const elements=modelRowEls.get(plan.file);
    if(!state||!elements)continue;
    const amount=Math.max(0,Math.min(state.loaded,state.size));
    available+=amount;
    readyCount+=Number(state.ready);
    cachedCount+=Number(state.cached);
    // When network completes, display 100% regardless of approximate file-size metadata.
    const percent=(state.phase==='ready'||state.phase==='preparing'||state.phase==='downloaded'||state.phase==='cached')
      ?100:Math.min(99,Math.floor(amount/state.size*100));
    elements.fill.style.width=percent+'%';
    elements.pct.textContent=percent+'%';
    elements.bytes.textContent=`${formatMiB(amount)} / ~${formatMiB(state.size)}`;
    elements.bar.setAttribute('aria-valuenow',String(percent));
    elements.row.classList.toggle('is-active',['checking','downloading','saving','preparing'].includes(state.phase));
    elements.row.classList.toggle('is-ready',state.ready);
    let label='Waiting';
    if(state.phase==='checking')label='Checking saved copy…';
    else if(state.phase==='downloading')label='Downloading…';
    else if(state.phase==='saving')label='Saving to browser…';
    else if(state.phase==='cached')label='Loaded from saved cache';
    else if(state.phase==='downloaded')label=state.cacheSaved?'Saved in browser':'Downloaded · cache unavailable';
    else if(state.phase==='preparing')label='Preparing '+(mode==='gpu'?'GPU':'CPU')+' session…';
    else if(state.phase==='ready')label=state.cached?'✓ Ready · reused cache':'✓ Ready';
    elements.status.textContent=label;
  }
  const allWeightsAvailable=MODEL_PLAN.every(x=>{
    const status=modelStates.get(x.file)?.phase;
    return ['ready','preparing','downloaded','cached'].includes(status);
  });
  setLoaderProgress(available,MODEL_TOTAL,allWeightsAvailable);
  // Downloading and session setup overlap. Do not mark transfers as done
  // while other model files are still being fetched.
  if (allWeightsAvailable) setLoaderStage('prepare');
  else if (MODEL_PLAN.some(x=>modelStates.get(x.file)?.phase!=='pending')) setLoaderStage('download');
  $('modelLoaderBytes').textContent=`${formatMiB(available)} / ~${formatMiB(MODEL_TOTAL)} available`;
  $('modelLoaderFile').textContent=`${readyCount}/6 sessions ready · ${cachedCount} from saved cache`;
}
function updateModelLoader(m){
  const stage=m.status;
  if(stage==='runtime'){
    showModelLoader('Preparing local inference','Loading ONNX Runtime in the browser. All six models will be prepared before video processing.');
    $('modelLoaderEyebrow').textContent='STEP 01 / BROWSER ENGINE';
    setLoaderStage('runtime');
    setLoaderProgress(0,0);
    return;
  }
  if(stage==='runtime-ready'){
    setLoaderStage('download');
    return;
  }
  if(stage==='all-ready'){
    showModelLoader('All six models are ready','Camera inference can now begin without loading additional classifiers.');
    refreshModelProgress();
    const row=$('loaderStagePrepare');row.classList.remove('active');row.classList.add('done');
    row.querySelector('.loader-step-mark').textContent='✓';
    return;
  }
  if(!m.file)return;
  const state=modelStates.get(m.file);
  if(!state)return;
  if(stage==='start'){
    loaderCurrentFile=m.file;
    state.phase='checking';state.loaded=0;
    showModelLoader('Preparing all six models','Checking cached models and downloading up to three files concurrently.');
    setLoaderStage('download');
  }else if(stage==='transfer'){
    if(m.stage==='notice'){
      $('modelLoaderNote').textContent=m.text;
      return;
    }
    if(m.stage==='cached'){
      state.cached=true;state.cacheSaved=true;state.loaded=state.size;state.phase='cached';
      showModelLoader('Using saved ONNX models',''+m.file+' is already stored on this device. No repeat download from the VPS.');
    }else if(m.stage==='downloading'){
      state.phase='downloading';state.loaded=Math.max(state.loaded,Number(m.loadedBytes)||0);
      showModelLoader('Downloading all six models','Up to three model files are downloading in parallel. See each progress bar below.');
    }else if(m.stage==='saving'){
      state.loaded=state.size;state.phase='saving';
      showModelLoader('Saving ONNX model in browser','Saving '+m.file+' for future visits…');
    }else if(m.stage==='download-complete'){
      state.loaded=state.size;state.phase='downloaded';state.cacheSaved=!!m.cacheSaved;
      showModelLoader('Model transfer complete','Downloading remaining models while preparing GPU / CPU sessions.');
    }
  }else if(stage==='preparing'){
    state.loaded=state.size;state.phase='preparing';
    showModelLoader('Initializing neural networks','Loading '+m.file+' into the '+(mode==='gpu'?'GPU':'CPU')+' inference engine. This runs again after a page refresh.');
    // Keep the transfer stage active if other models are still downloading.
  }else if(stage==='complete'){
    state.loaded=state.size;state.phase='ready';state.ready=true;
    state.cached=!!m.cached;state.cacheSaved=!!m.cacheSaved;
    showModelLoader('Preparing all six models',m.title+' is ready. '+MODEL_PLAN.filter(x=>modelStates.get(x.file).ready).length+' of 6 sessions initialized.');
  }
  refreshModelProgress();
}
$('modelLoaderCancel').addEventListener('click',()=>stopDetection());
$('clearModelCache').addEventListener('click',async()=>{
  if(running||starting){setStatus('Stop detection before clearing saved models.',true);return;}
  if(!('caches' in window)){setStatus('Browser Cache Storage is not available.',true);return;}
  if(!confirm('Delete saved ONNX models from this browser? They will need downloading again.'))return;
  try{
    const keys=await caches.keys();
    const owned=keys.filter(key=>key.startsWith('visionlab-onnx-'));
    await Promise.all(owned.map(key=>caches.delete(key)));
    setStatus('Cleared '+owned.length+' model cache(s). Reload detection to download again.');
  }catch(error){setStatus('Could not clear cache: '+(error.message||error),true);}
});
function setButtons(){
  const hasCamera=!!cameraStream;
  $('cameraBtn').disabled=starting;
  $('detectBtn').disabled=!hasCamera || running || starting;
  $('stopBtn').disabled=!running && !starting;
  $('cameraBtn').textContent=hasCamera?'◉ Disable camera':'◉ Enable camera';
}
function clearFrameTimers(){
  clearTimeout(frameTimeout);clearTimeout(nextFrameTimer);
  frameTimeout=null;nextFrameTimer=null;
}
function resetMetrics(){
  $('latency').textContent='—';$('fps').textContent='—';$('count').textContent='—';
  $('timingBreakdown').textContent='Start Local GPU or CPU to see stage timings.';
  $('signCount').textContent='0 / frame';lastResultAt=0;
  $('detectionsList').innerHTML='<div class="no-detections"><div class="small-reticle">□</div><p>No detections yet</p><span>Detected sign classes and confidence will appear here.</span></div>';
}
function stopDetection(keepStatus=false){
  generation++;
  if(startupCancel){const cancel=startupCancel;startupCancel=null;cancel();}
  running=false;starting=false;waiting=false;
  clearFrameTimers();
  if(worker){worker.terminate();worker=null;}
  if(ws){const socket=ws;ws=null;socket.onopen=null;socket.onclose=null;socket.onerror=null;socket.onmessage=null;try{socket.close();}catch{}}
  setConnection('Idle');
  $('feedLabel').textContent=cameraStream?'CAMERA READY':'CAMERA INACTIVE';
  hideLoading();hideModelLoader();currentDetections=[];drawOverlay([]);resetMetrics();setButtons();
  if(!keepStatus)setStatus(cameraStream?'Detection stopped. Camera is still available.':'Ready. Enable your camera to start.');
}
function errorAndStop(message){stopDetection(true);setStatus(message,true);}
function setMode(next){
  if(!modes[next])return;
  if(next!==mode)stopDetection();
  mode=next;
  modeButtons.forEach(b=>{
    const selected=b.dataset.mode===mode;
    b.classList.toggle('selected',selected);
    b.setAttribute('aria-pressed',String(selected));
  });
  welcomeButtons.forEach(b=>{
    const selected=b.dataset.welcomeMode===mode;
    b.classList.toggle('selected',selected);
    b.setAttribute('aria-pressed',String(selected));
  });
  $('modeDescription').textContent=modes[mode].description;
  $('panelMode').textContent=modes[mode].name;
  $('computeDevice').textContent=modes[mode].device;
  $('latencyLabel').textContent=mode==='server'?'Round-trip time':'Local frame latency';
  $('privacyIndicator').textContent=modes[mode].privacy;
  $('serverSettings').classList.toggle('hidden',mode!=='server');
  $('timingBreakdown').textContent=mode==='server'?'Server inference stages are not measured by this browser.':'Start local detection to measure YOLO, ResNet and preprocessing.';
  $('welcomeContinue').firstChild.textContent='Continue with '+modes[mode].short+' ';
  if(!running && !starting)setStatus('Selected '+modes[mode].short+'. Enable your camera to begin.');
}
modeButtons.forEach(b=>b.addEventListener('click',()=>setMode(b.dataset.mode)));
welcomeButtons.forEach(b=>b.addEventListener('click',()=>setMode(b.dataset.welcomeMode)));
function closeWelcome(){
  $('welcome').classList.add('hidden');
  document.body.classList.remove('welcome-open');
  $('cameraBtn').focus();
}
$('welcomeContinue').addEventListener('click',closeWelcome);
$('welcomeClose').addEventListener('click',closeWelcome);
// Intro intentionally appears on each new page load, before camera permission.
window.addEventListener('keydown',e=>{
  if(e.key==='Escape' && !$('welcome').classList.contains('hidden'))closeWelcome();
});
document.body.classList.add('welcome-open');
setMode('gpu');
setTimeout(()=>$('welcomeContinue').focus(),0);

$('cameraBtn').addEventListener('click',async()=>{
  if(cameraStream){
    stopDetection();
    cameraStream.getTracks().forEach(track=>track.stop());
    cameraStream=null;video.srcObject=null;
    $('emptyState').classList.remove('hidden');
    $('stageResolution').textContent='—';setButtons();setStatus('Camera stopped.');return;
  }
  if(!navigator.mediaDevices?.getUserMedia){setStatus('Camera access requires HTTPS or localhost.',true);return;}
  starting=true;setButtons();setStatus('Requesting camera access…');
  try{
    const stream=await navigator.mediaDevices.getUserMedia({
      audio:false,video:{width:{ideal:1280},height:{ideal:720},facingMode:'environment'}
    });
    cameraStream=stream;video.srcObject=stream;
    await new Promise(resolve=>{
      if(video.readyState>=1)return resolve();
      video.addEventListener('loadedmetadata',resolve,{once:true});
    });
    await video.play();
    $('emptyState').classList.add('hidden');
    $('stageResolution').textContent=`${video.videoWidth} × ${video.videoHeight}`;
    setStatus('Camera is ready. Start detection using '+modes[mode].short+'.');
  }catch(error){setStatus('Camera error: '+(error.message||error),true);}
  finally{starting=false;setButtons();}
});

function drawOverlay(detections){
  const rect=stage.getBoundingClientRect();
  const dpr=window.devicePixelRatio||1,cw=rect.width,ch=rect.height;
  const tw=Math.round(cw*dpr),th=Math.round(ch*dpr);
  if(overlay.width!==tw||overlay.height!==th){overlay.width=tw;overlay.height=th;}
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,cw,ch);
  if(!video.videoWidth||!video.videoHeight)return;
  const scale=Math.min(cw/video.videoWidth,ch/video.videoHeight);
  const viewW=video.videoWidth*scale,viewH=video.videoHeight*scale;
  const ox=(cw-viewW)/2,oy=(ch-viewH)/2;
  for(const det of detections){
    const [a,b,c,d]=det.bbox||[];
    if(![a,b,c,d].every(Number.isFinite))continue;
    const x=ox+a*viewW,y=oy+b*viewH,w=(c-a)*viewW,h=(d-b)*viewH;
    if(w<=0||h<=0)continue;
    ctx.strokeStyle='#90e1b2';ctx.lineWidth=2;ctx.strokeRect(x,y,w,h);
    const title=String(det.class_name||'sign').replace(/_/g,' ');
    const conf=Number(det.confidence||0);
    const label=title+` ${Math.round(conf*100)}%`;
    ctx.font='600 11px Segoe UI, Arial, sans-serif';
    const width=ctx.measureText(label).width,labelY=y>24?y-22:y+3;
    ctx.fillStyle='#90e1b2';ctx.fillRect(x,labelY,width+13,19);
    ctx.fillStyle='#0b2721';ctx.fillText(label,x+6,labelY+13);
  }
}
function displayResults(detections,ms){
  currentDetections=detections;drawOverlay(detections);
  $('count').textContent=String(detections.length);
  $('signCount').textContent=`${detections.length} / frame`;
  $('latency').textContent=Math.round(ms);
  const now=performance.now();
  if(lastResultAt){const fps=1000/(now-lastResultAt);$('fps').textContent=Number.isFinite(fps)?fps.toFixed(1):'—';}
  lastResultAt=now;
  if(!detections.length){
    $('detectionsList').innerHTML='<div class="no-detections"><div class="small-reticle">□</div><p>No signs in this frame</p><span>Point the camera at a road sign.</span></div>';
    return;
  }
  const fragment=document.createDocumentFragment();
  for(const det of detections){
    const item=document.createElement('div');item.className='detection-item';
    const label=document.createElement('span');label.className='det-label';
    label.textContent=String(det.class_name||'sign').replace(/_/g,' ');
    const small=document.createElement('small');small.textContent='Class '+(det.class_number??'?');label.append(small);
    const conf=document.createElement('span');conf.className='det-conf';
    conf.textContent=Math.round(Number(det.confidence||0)*100)+'%';
    item.append(label,conf);fragment.append(item);
  }
  $('detectionsList').replaceChildren(fragment);
}
function prepareFrame(){
  const w=video.videoWidth,h=video.videoHeight;
  if(!w||!h)return null;
  const scale=Math.min(1,640/w,480/h);
  const width=Math.round(w*scale),height=Math.round(h*scale);
  if(frameCanvas.width!==width||frameCanvas.height!==height){
    frameCanvas.width=width;frameCanvas.height=height;
  }
  frameCtx.drawImage(video,0,0,width,height);
  return {width,height};
}
function scheduleNext(){
  if(!running||waiting)return;
  clearTimeout(nextFrameTimer);
  nextFrameTimer=setTimeout(()=>{
    nextFrameTimer=null;
    if(running&&!waiting)sendFrame();
  },mode==='server'?35:0); // No local delay; keep a small gap for the already CPU-saturated remote server.
}
function armTimeout(token,overrideMs=0){
  clearTimeout(frameTimeout);
  frameTimeout=setTimeout(()=>{
    if(token===generation && waiting)errorAndStop('No inference response. Check device performance or server availability.');
  },overrideMs||(mode==='server'?30000:60000));
}
function releaseResult(detections,ms){
  clearTimeout(frameTimeout);frameTimeout=null;
  if(!running)return;
  displayResults(detections,ms);
  waiting=false;hideLoading();scheduleNext();
}
function sendFrame(){
  if(!running||waiting||video.readyState<2)return;
  const size=prepareFrame();
  if(!size){scheduleNext();return;}
  waiting=true;
  const token=generation;
  if(mode==='server'){
    if(!ws||ws.readyState!==WebSocket.OPEN){errorAndStop('Remote server is disconnected.');return;}
    // Frame arrives as a base64 string to the unchanged FastAPI /ws/detect endpoint.
    frameCanvas.toBlob(blob=>{
      if(token!==generation||!running||!waiting)return;
      if(!blob){errorAndStop('Could not encode a JPEG frame.');return;}
      const reader=new FileReader();
      reader.onerror=()=>{if(token===generation)errorAndStop('Could not read encoded frame.');};
      reader.onload=()=>{
        if(token!==generation||!running||!ws||ws.readyState!==WebSocket.OPEN)return;
        try{
          const b64=String(reader.result).split(',')[1];
          lastFrameStarted=performance.now();
          ws.send(b64);
          armTimeout(token);
        }catch(err){errorAndStop('Could not send frame: '+(err.message||err));}
      };
      reader.readAsDataURL(blob);
    },'image/jpeg',0.65);
  }else{
    if(!worker){errorAndStop('Local inference worker stopped.');return;}
    try{
      lastFrameStarted=performance.now();
      armTimeout(token);
      const rgba=frameCtx.getImageData(0,0,size.width,size.height).data;
      worker.postMessage({
        type:'frame',width:size.width,height:size.height,rgba:rgba.buffer,
        confidence:Number($('threshold').value)/100
      },[rgba.buffer]);
    }catch(err){errorAndStop('Local frame error: '+(err.message||err));}
  }
}
function validateServerURL(){
  const raw=$('serverUrl').value.trim();
  let url;
  try{url=new URL(raw);}catch{throw new Error('Enter a valid WebSocket URL (wss://…).');}
  if(!['ws:','wss:'].includes(url.protocol))throw new Error('WebSocket URL must start with ws:// or wss://.');
  if(location.protocol==='https:'&&url.protocol!=='wss:')throw new Error('HTTPS pages require a secure wss:// WebSocket.');
  return url.href;
}
async function initServer(token){
  const url=validateServerURL();
  showLoading('Connecting to inference server','Opening WebSocket…');
  setStatus('Connecting to '+new URL(url).host+'…');
  const socket=new WebSocket(url);
  ws=socket;
  await new Promise((resolve,reject)=>{
    let settled=false;
    const timeout=setTimeout(()=>finish(reject,new Error('WebSocket connection timed out (15 s).')),15000);
    function finish(fn,value){if(settled)return;settled=true;clearTimeout(timeout);startupCancel=null;fn(value);}
    startupCancel=()=>finish(reject,new Error('Connection canceled'));
    socket.onopen=()=>finish(resolve);
    socket.onerror=()=>{
      if(!settled)finish(reject,new Error('Cannot connect to the remote WebSocket. Check Caddy /ws/detect routing.'));
      else if(token===generation)errorAndStop('WebSocket error during detection.');
    };
    socket.onclose=()=>{
      if(!settled)finish(reject,new Error('Remote server closed the connection during startup.'));
      else if(token===generation&&running)errorAndStop('Remote server disconnected.');
    };
    socket.onmessage=event=>{
      if(token!==generation||!running||!waiting)return;
      try{
        const parsed=JSON.parse(event.data);
        if(!Array.isArray(parsed))throw new Error(parsed?.error||'Unexpected WebSocket response.');
        releaseResult(parsed,performance.now()-lastFrameStarted);
      }catch(err){errorAndStop('Invalid server response: '+(err.message||err));}
    };
  });
}
async function initLocal(token){
  if(mode==='gpu'&&!navigator.gpu)throw new Error('WebGPU unavailable. Try a recent Chrome/Edge with hardware acceleration, or Local CPU.');
  worker=new Worker(new URL('./local-worker.js?v=6.1.0',import.meta.url),{type:'module'});
  await new Promise((resolve,reject)=>{
    let settled=false;
    const timeout=setTimeout(()=>finish(reject,new Error('Preparing six ONNX models exceeded 15 minutes. Check the network, model cache and device memory.')),900000);
    function finish(fn,value){if(settled)return;settled=true;clearTimeout(timeout);startupCancel=null;fn(value);}
    startupCancel=()=>finish(reject,new Error('Loading canceled'));
    worker.onmessage=event=>{
      if(token!==generation)return;
      const m=event.data;
      if(m.type==='model-status'){
        updateModelLoader(m);
        if(running && waiting && (m.status==='start'||m.status==='transfer'||m.status==='preparing'))armTimeout(token,300000);
      }else if(m.type==='progress'){
        if(starting)showLoading('Loading local models',m.text);
        setStatus(m.text);
      }else if(m.type==='ready')finish(resolve);
      else if(m.type==='result'){
        if(!running||!waiting)return;
        if(m.timing){
          const t=m.timing,fmt=x=>Number.isFinite(x)?Math.round(x)+' ms':'—';
          $('timingBreakdown').textContent='YOLO '+fmt(t.yoloMs)+' · ResNet '+fmt(t.resnetMs)+
            ' · Preprocess '+fmt(t.preprocessMs)+' · NMS '+fmt(t.postprocessMs)+
            (t.loadMs>10?' · Model initialization '+fmt(t.loadMs):'');
        }
        // Keep existing wall-clock latency, which includes frame capture and Worker messages.
        releaseResult(m.detections,performance.now()-lastFrameStarted);
      }else if(m.type==='error'){
        if(starting)finish(reject,new Error(m.message));
        else errorAndStop('Local inference: '+m.message);
      }
    };
    worker.onerror=event=>{
      const message='ONNX worker error: '+(event.message||'unknown error');
      if(starting)finish(reject,new Error(message));
      else errorAndStop(message);
    };
    worker.postMessage({type:'init',provider:mode==='gpu'?'webgpu':'wasm'});
  });
}
async function startDetection(){
  if(!cameraStream||running||starting)return;
  const token=++generation;
  starting=true;setButtons();resetMetrics();
  showLoading('Preparing inference engine','Connecting and loading models…');
  if(mode!=='server'){
    resetModelProgress();
    showModelLoader('Preparing local inference','Checking saved weights and initializing all six ONNX models before detection…');
    setLoaderStage('runtime');setLoaderProgress(0,0);
    if(navigator.storage?.persist){
      // Requests persistent origin storage if the browser grants it.
      // This cannot override the user's cache-clearing or storage eviction choices.
      navigator.storage.persist().then(granted=>{
        $('cacheNote').textContent=granted?
          'Persistent browser storage granted. Model files are kept unless you clear site data.':
          'Browser-managed storage: models are cached, but the browser may remove them if space is low.';
      }).catch(()=>{});
    }
  }
  try{
    if(mode==='server')await initServer(token);
    else await initLocal(token);
    if(token!==generation)return;
    starting=false;running=true;waiting=false;
    setConnection('Running',true);
    $('feedLabel').textContent=mode==='server'?'REMOTE DETECTION':'LOCAL DETECTION';
    hideLoading();hideModelLoader();setButtons();
    setStatus(mode==='server'?'Connected. Camera frames are sent to your selected inference server.':'Detection running on your '+(mode==='gpu'?'GPU':'CPU')+'. No frames uploaded.');
    sendFrame();
  }catch(err){
    if(token===generation)errorAndStop('Cannot start detection: '+(err.message||err));
  }
}
$('detectBtn').addEventListener('click',startDetection);
$('stopBtn').addEventListener('click',()=>stopDetection());
$('threshold').addEventListener('input',()=>{
  $('confidenceLabel').textContent=$('threshold').value+'%';
});
window.addEventListener('resize',()=>drawOverlay(currentDetections));
window.addEventListener('beforeunload',()=>{
  if(cameraStream)cameraStream.getTracks().forEach(t=>t.stop());
  if(worker)worker.terminate();
  if(ws)try{ws.close();}catch{}
});
setButtons();
