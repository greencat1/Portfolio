/**
 * Persistent ONNX model storage for the dedicated inference Web Worker.
 * Cache Storage survives page reloads (subject to browser eviction/quota).
 * No Service Worker is required. Change MODEL_RELEASE when model weights change.
 */
export const MODEL_RELEASE = 'traffic-sign-models-2026-12-v1';
export const MODEL_CACHE = `visionlab-onnx-${MODEL_RELEASE}`;
export const MODEL_SIZES = Object.freeze({
  'yolo.onnx': Math.round(10.1 * 1048576),
  'resnet_0.onnx': Math.round(42.7 * 1048576),
  'resnet_1.onnx': Math.round(42.7 * 1048576),
  'resnet_2.onnx': Math.round(42.6 * 1048576),
  'resnet_3.onnx': Math.round(42.6 * 1048576),
  'resnet_4.onnx': Math.round(42.6 * 1048576)
});
const notify = (callback, status) => {
  if (typeof callback === 'function') callback(status);
};

export async function loadModelBytes({
  url,
  file,
  onProgress,
  signal,
  cacheStorage = globalThis.caches,
  fetchFn = globalThis.fetch,
  cacheName = MODEL_CACHE
}) {
  const target = typeof url === 'string' ? url : url.href;
  const request = new Request(target, {method:'GET', credentials:'same-origin'});
  const expectedBytes = MODEL_SIZES[file] || 0;
  let cache = null;
  if (cacheStorage?.open) {
    try {
      cache = await cacheStorage.open(cacheName);
      const saved = await cache.match(request);
      if (saved?.ok) {
        const data = new Uint8Array(await saved.arrayBuffer());
        if (data.byteLength > 0) {
          notify(onProgress,{stage:'cached',loadedBytes:data.byteLength,totalBytes:data.byteLength,
            expectedBytes,cached:true,cacheSaved:true});
          return {bytes:data,fromCache:true,cacheSaved:true};
        }
        await cache.delete(request);
      }
    } catch (error) {
      cache = null;
      notify(onProgress,{stage:'notice',text:'Browser cache is unavailable. The model will still run.'});
    }
  }

  // A release query makes a new model version bypass stale HTTP caches.
  // The URL supplied by the worker already includes ?v=MODEL_RELEASE.
  const response = await fetchFn(request, {signal});
  if (!response.ok) throw new Error(`Failed to download ${file}: HTTP ${response.status}`);

  const claimedLength = Number(response.headers.get('content-length'));
  // Compression can make Content-Length differ from decoded bytes.
  // Our exported ONNX model's known size is preferable for progress.
  const totalHint = expectedBytes || ((Number.isFinite(claimedLength) && claimedLength>0)?claimedLength:0);
  const parts = [];
  let loadedBytes = 0;

  if (response.body?.getReader) {
    const reader = response.body.getReader();
    try {
      for (;;) {
        const {done,value} = await reader.read();
        if (done) break;
        if (!value?.byteLength) continue;
        parts.push(value);
        loadedBytes += value.byteLength;
        notify(onProgress,{stage:'downloading',loadedBytes,totalBytes:totalHint,
          expectedBytes,cached:false,cacheSaved:false});
      }
    } finally {
      reader.releaseLock();
    }
  } else {
    const raw = new Uint8Array(await response.arrayBuffer());
    parts.push(raw);
    loadedBytes = raw.byteLength;
    notify(onProgress,{stage:'downloading',loadedBytes,totalBytes:totalHint,
      expectedBytes,cached:false,cacheSaved:false});
  }
  if (!loadedBytes) throw new Error(`${file} was empty after download.`);

  const bytes = new Uint8Array(loadedBytes);
  let offset=0;
  for (const part of parts) {bytes.set(part,offset);offset+=part.byteLength;}
  notify(onProgress,{stage:'saving',loadedBytes,totalBytes:loadedBytes,
    expectedBytes,cached:false,cacheSaved:false});
  let cacheSaved = false;
  if (cache) {
    try {
      await cache.put(request,new Response(bytes,{status:200,headers:{'Content-Type':'application/octet-stream'}}));
      cacheSaved = true;
    } catch (error) {
      notify(onProgress,{stage:'notice',
        text:'Could not save model on disk (browser storage limit or private mode).'});
    }
  }
  notify(onProgress,{stage:'download-complete',loadedBytes,totalBytes:loadedBytes,
    expectedBytes,cached:false,cacheSaved});
  return {bytes,fromCache:false,cacheSaved};
}
