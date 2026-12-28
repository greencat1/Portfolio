# Vision Lab — Road Sign Detection Frontend

**Version:** 6.1.0 · **Live demo:** https://cv.greencat1.tech/ · **Author:** Ivan Sazontov

A browser-based, real-time traffic-sign recognition interface with three execution modes: **Local GPU (WebGPU)**, **Local CPU (WebAssembly)**, and **Remote Server (FastAPI over WebSocket)**. The local inference path uses a two-stage pipeline: a **YOLO11** detector predicts the bounding boxes and one of **five category-specific ResNet18** classifiers recognizes the sign. The displayed mapping covers **55 sign classes across five categories**.

The frontend is written in **vanilla HTML, CSS, and JavaScript (ES modules)**. It does not require React, a JavaScript build step, or a frontend framework. Model execution in local modes uses **ONNX Runtime Web 1.22.0**.

> **Project status.** This README documents the v6.1 frontend source code and its existing interfaces. Actual throughput, device compatibility, and model accuracy depend on the supplied `.onnx` weights, browser, hardware, and server. Do not interpret the architecture description as a measured performance claim.

## Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Repository structure](#repository-structure)
4. [Inference modes](#inference-modes)
5. [Local inference pipeline](#local-inference-pipeline)
6. [Model downloads, concurrency, and caching](#model-downloads-concurrency-and-caching)
7. [Camera and frame processing](#camera-and-frame-processing)
8. [Worker messages and remote protocol](#worker-messages-and-remote-protocol)
9. [Running locally](#running-locally)
10. [Deployment with Caddy](#deployment-with-caddy)
11. [Configuration reference](#configuration-reference)
12. [Testing](#testing)
13. [Performance and resource considerations](#performance-and-resource-considerations)
14. [Troubleshooting](#troubleshooting)
15. [Privacy and security](#privacy-and-security)
16. [Limitations and possible improvements](#limitations-and-possible-improvements)

## Features

- **Three selectable inference environments**, with a distinct privacy indicator for each mode.
- **Live camera input** via `navigator.mediaDevices.getUserMedia()`; camera access is requested only after the user enables it.
- **Two-stage sign recognition:** YOLO11 detects a sign's location and category; one of five ResNet18 models predicts the final label.
- **55 mapped classes**, including prohibitory, warning, mandatory, informational, and priority signs.
- **Bounding-box overlays** on a canvas aligned to the displayed video, with class labels and confidence values.
- **Streaming model-download progress:** six per-model progress bars, total weight-transfer progress, cache hits, and session readiness.
- **Bounded parallel downloads:** up to three ONNX weight downloads at once by default, with **one session initialization at a time**.
- **Persistent browser model cache**, subject to storage availability and eviction.
- **Remote inference fallback** using the existing FastAPI WebSocket API; no model downloads are needed in remote mode.
- **Live diagnostic metrics:** recognized object count, frame latency / round-trip latency, observed update rate, and local inference-stage timings.
- **Responsive UI** for different viewport sizes.

## Architecture

```mermaid
flowchart TD
    UI[HTML + CSS + app.js] --> Camera[Browser camera]
    UI --> Mode{Execution mode}
    Camera --> Frame[Resize captured frame]
    Frame --> Mode

    Mode -->|Local GPU or CPU| Worker[local-worker.js Web Worker]
    Worker --> Runtime[ONNX Runtime Web]
    Worker --> Pipeline[model-pipeline.js]
    Pipeline --> Cache[model-cache.js / Cache Storage]
    Cache --> Weights[Six ONNX files on HTTPS host]
    Worker --> YOLO[YOLO11 detector]
    YOLO --> Post[postprocess.js / NMS]
    Post --> Classifiers[One of five ResNet18 classifiers]
    Classifiers --> Mapping[mapping.json]
    Mapping --> Results[Detections + timing]

    Mode -->|Remote Server| WS[WebSocket /ws/detect]
    WS --> API[FastAPI inference server]
    API --> Results
    Results --> UI
```

**Main thread (`app.js`):** DOM and UI state, camera controls, canvas overlays, loading indicators, metrics, WebSocket communication, and Worker lifecycle.

**Inference Worker (`local-worker.js`):** ONNX Runtime setup, model loading and initialization, image preprocessing, detector and classifier execution, and result messages. CPU/GPU inference is deliberately separated from the main UI thread.

**Download pipeline (`model-pipeline.js`):** Bounded asynchronous weight-prefetch queue with stable initialization order. This module is **required** by `local-worker.js`.

**Cache module (`model-cache.js`):** Cache Storage lookup, network fetch, progress notification, byte assembly, and cache writes.

**Postprocessing (`postprocess.js`):** Decodes supported YOLO output layouts, remaps coordinates, filters confidence, and applies category-aware non-maximum suppression (NMS).

## Repository structure

```text
front-end/
├── index.html                 # UI markup, metadata, panels, modal dialogs
├── styles.css                 # Design system, responsive styles, loader UI
├── app.js                     # Camera, UI, modes, progress, WebSocket client
├── local-worker.js            # Browser inference / model initialization
├── model-pipeline.js          # Concurrent download, serial session setup
├── model-cache.js             # Cache Storage + streamed downloads
├── postprocess.js            # YOLO output decoder + NMS
├── mapping.json              # Category/class ID → readable sign label
├── package.json              # Node-based tests; no build step
├── models/
│   ├── yolo.onnx              # Supply separately
│   ├── resnet_0.onnx          # Supply separately
│   ├── resnet_1.onnx
│   ├── resnet_2.onnx
│   ├── resnet_3.onnx
│   └── resnet_4.onnx
└── vendor/                    # Optional self-hosted ONNX Runtime assets
```

**Important:** The source archive may not contain model weight binaries. Keep the original six `.onnx` files and their names. Never upload an empty `models/` folder over production weights or remove the production weights during a code-only update.

## Inference modes

| Mode | Execution | Model files downloaded by browser? | Video/frame privacy | Requirements |
|---|---|---|---|---|
| **Local GPU** | WebGPU via ONNX Runtime Web | Yes, first uncached run | Camera frames remain in the browser | HTTPS/localhost, supported browser, working WebGPU adapter and operators |
| **Local CPU** | WebAssembly via ONNX Runtime Web | Yes, first uncached run | Camera frames remain in the browser | Browser with WASM and Worker support |
| **Remote Server** | Existing FastAPI inference backend | No | Camera frames are sent to the configured server | Reachable `ws://` / `wss://` endpoint, matching server protocol |

There is **no silent GPU-to-CPU fallback** in the local Worker: if WebGPU is unavailable, the user must select Local CPU explicitly. Switching modes stops the current Worker or WebSocket connection and resets the inference state.

### Category mapping

The five classifier indexes in the source correspond to:

| Category index | Model | Category |
|---|---|---|
| `0` | `resnet_0.onnx` | Prohibitory / Forbidden |
| `1` | `resnet_1.onnx` | Warning |
| `2` | `resnet_2.onnx` | Mandatory |
| `3` | `resnet_3.onnx` | Information |
| `4` | `resnet_4.onnx` | Priority |

`mapping.json` translates each `(category_id, classifier_output_index)` into `class_number` and `class_name`. Keep the mapping synchronized with the exported model heads. A prediction without a mapping entry is skipped by the current Worker.

## Local inference pipeline

1. The application launches an **ES-module Web Worker** and sends `{ type: 'init', provider: 'webgpu' | 'wasm' }`.
2. The Worker loads **ONNX Runtime Web 1.22.0**, using a suitable local `vendor/` copy when available or the pinned jsDelivr distribution otherwise.
3. The Worker loads `mapping.json`, fetches/caches all six models, and initializes the ONNX Runtime sessions. Detection does **not** start until all six sessions are ready.
4. The main thread sends a frame's RGBA buffer and the current YOLO confidence threshold to the Worker.
5. The Worker letterboxes the image to **640 × 640**, normalizes RGB pixels to the detector's channel-first tensor layout, and runs YOLO11.
6. `postprocess.js` decodes supported YOLO outputs (`[1,9,N]`, `[1,N,9]`, or NMS output `[1,N,6]`), removes candidates below the configured threshold, converts boxes back to the source coordinate system, and runs category-aware NMS (`IoU = 0.45`). The local path limits candidates to **12 detections per frame**.
7. For each surviving detection, the Worker crops and resizes the sign to **224 × 224**, applies ImageNet mean/std normalization, selects the ResNet18 corresponding to the detected category, and obtains its class prediction.
8. The Worker maps the prediction to a sign label and sends detections and timing data back to `app.js`.
9. The main thread draws bounding boxes on the video overlay and updates the results panel.

This is **two-stage classification**: YOLO predicts a broad category, and the corresponding ResNet predicts the final sign. The current implementation runs the needed classifier **for each detected sign**, rather than once per frame.

## Model downloads, concurrency, and caching

The six ONNX files total approximately **223.3 MiB** based on the sizes estimated by the UI:

| File | Approximate size |
|---|---:|
| `yolo.onnx` | 10.1 MiB |
| `resnet_0.onnx` | 42.7 MiB |
| `resnet_1.onnx` | 42.7 MiB |
| `resnet_2.onnx` | 42.6 MiB |
| `resnet_3.onnx` | 42.6 MiB |
| `resnet_4.onnx` | 42.6 MiB |

### How concurrent loading works

`local-worker.js` defines:

```js
const DOWNLOAD_CONCURRENCY = 3;
```

It passes that limit explicitly to `loadModelsWithPrefetch()` in `model-pipeline.js`. The pipeline:

- Starts up to **three outstanding downloads**.
- Awaits models in a **stable order**, starting with YOLO.
- When a model is available, starts another download before initializing the loaded model, allowing **downloads and initialization to overlap**.
- Creates **only one ONNX inference session at a time**, avoiding concurrent heavy graph compilation.
- Cancels in-flight downloads with `AbortController` if the pipeline fails. Closing the Worker also stops its work.

To test six concurrent downloads, change **`DOWNLOAD_CONCURRENCY` in `local-worker.js`**, not only the default `concurrency` parameter in `model-pipeline.js`:

```js
const DOWNLOAD_CONCURRENCY = 6;
```

**Six requests do not mean six times the bandwidth or six inference threads.** All six weights still need to reach the browser. Higher concurrency may shorten network idle periods but may increase peak client memory usage. Measure first-load time and browser memory on target devices before changing the default.

### Cache behavior

`model-cache.js` defines the weight release identifier:

```js
export const MODEL_RELEASE = 'traffic-sign-models-2026-12-v1';
export const MODEL_CACHE = `visionlab-onnx-${MODEL_RELEASE}`;
```

For each model, the Worker attempts to read the matching response from **Cache Storage**. If absent, it performs a network request, reports streamed bytes, and attempts to save a copy. The URL includes `?v=<MODEL_RELEASE>` so a weight release can bypass older asset versions. Cache Storage is browser-managed and may be blocked, evicted, or cleared by the user. **Cache hits skip network transfers but not ONNX session initialization after refresh.**

Use **a new `MODEL_RELEASE` only if the model weights change**. When updating only HTML/CSS/JS, do not needlessly invalidate the ~223 MiB weight cache. The interface's **Clear saved ONNX models** control removes all matching `visionlab-onnx-*` cache namespaces; the next local run will redownload missing models.

The loader's `100%` indicator represents **weight availability/transfer**, **not GPU/WASM graph compilation**. Session counts separately indicate when inference can start.

## Camera and frame processing

- Camera access uses `getUserMedia({ audio: false, video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'environment' } })`.
- The browser captures a frame into an intermediate canvas. Before dispatch, the frame is downscaled to fit **within 640 × 480**, preserving aspect ratio and never upscaling.
- **Local:** raw RGBA bytes are sent to the Worker using a **transferable `ArrayBuffer`**. No base64 conversion or HTTP upload is used for local inference.
- **Remote:** the frame is converted to a **JPEG blob with quality `0.65`**, read as a base64 payload, and sent over WebSocket.
- The application allows **only one inference request in flight** (`waiting` flag); it schedules the next frame after receiving the current result. Consequently, "Updates per second" measures completed updates, not native camera FPS.
- The overlay canvas accounts for `object-fit: contain`, aspect ratio, and device pixel ratio when drawing normalized bounding boxes.

## Worker messages and remote protocol

### Main thread → Worker

```js
// Initialize one local provider
worker.postMessage({ type: 'init', provider: 'webgpu' });
// Or: provider: 'wasm'

// Process one frame (RGBA ArrayBuffer ownership is transferred)
worker.postMessage({
  type: 'frame',
  width: 640,
  height: 360,
  rgba: rgba.buffer,
  confidence: 0.5
}, [rgba.buffer]);
```

### Worker → main thread

| Event type | Purpose |
|---|---|
| `progress` | Human-readable runtime or startup message |
| `model-status` | Stage transitions, per-model download bytes, cache state, readiness |
| `ready` | Six sessions initialized; inference may start |
| `result` | Detected signs and timing breakdown |
| `error` | Error message sent from the Worker |

A local `result` includes a `detections` array and `timing` object with keys such as `yoloMs`, `resnetMs`, `preprocessMs`, `postprocessMs`, and `loadMs`.

### Remote WebSocket protocol

On the deployed site, the default endpoint resolves to the same origin:

```text
wss://cv.greencat1.tech/ws/detect
```

On localhost, the frontend uses the configured production endpoint by default. The user can change it in **Connection & advanced settings** when Remote Server is selected.

The frontend sends **one plain base64-encoded JPEG string per WebSocket message** (without the `data:image/jpeg;base64,` prefix). It expects a JSON-encoded **array of detections** in response. Each detection should contain at least the normalized bounding box and the fields used by the UI:

```json
[
  {
    "bbox": [0.10, 0.15, 0.25, 0.40],
    "class_number": 40,
    "class_name": "prio_stop",
    "confidence": 0.93
  }
]
```

The values above are **illustrative protocol values**, not a recorded prediction. The backend must follow the existing WebSocket format; changing that format requires updating `app.js` as well.

Timeouts configured in the frontend include **15 seconds** for the remote connection, **30 seconds** for a remote inference response, **60 seconds** for a local frame, and **15 minutes** for local startup.

## Running locally

### Prerequisites

- A recent browser with camera and module-Worker support (e.g., Chrome or Edge).
- HTTPS or `localhost` for camera permissions and WebGPU where supported.
- The six original ONNX model files in `models/`.
- An HTTP static server. **Python** is sufficient; **Node.js >= 20** is useful for running tests but not necessary for serving the UI.
- Internet access to the pinned jsDelivr runtime unless the optional `vendor/` runtime is provided locally.

### Start

```bash
# From the frontend project directory
python -m http.server 8000
```

Visit `http://localhost:8000/`, choose Local GPU / Local CPU / Remote Server, enable the camera, then click **Start detection**.

**Do not open `index.html` with `file://`.** Relative module imports, camera access, and Workers are designed for HTTP(S).

To check local assets:

```bash
curl -I http://localhost:8000/local-worker.js
curl -I http://localhost:8000/model-pipeline.js
curl -I http://localhost:8000/models/yolo.onnx
```

## Deployment with Caddy

The production site uses:

- **Hostname:** `cv.greencat1.tech`
- **Static root:** `/var/www/cv`
- **Remote inference route:** `/ws/detect`
- **FastAPI upstream:** `127.0.0.1:8001`

The relevant production Caddy configuration shared for this project is:

```caddyfile
cv.greencat1.tech {
    encode zstd gzip

    @inference path /ws/detect
    handle @inference {
        reverse_proxy 127.0.0.1:8001
    }

    handle /models/* {
        root * /var/www/cv
        header Cache-Control "public, max-age=604800"
        file_server
    }

    handle {
        root * /var/www/cv
        header Cache-Control "no-cache"
        file_server
    }
}
```

**Do not replace the complete Caddyfile** with this snippet if other sites are already hosted there. Caddy's `handle /models/*` matches model asset requests; the actual model files must be in `/var/www/cv/models/`. Caddy normally handles static-file changes without a service restart. The WebSocket upgrade is handled by the reverse proxy.

### Safe code-only update from Windows PowerShell

From the folder containing the updated frontend files (replace the remote address for your infrastructure):

```powershell
scp .\index.html .\styles.css .\app.js .\local-worker.js `
    .\model-pipeline.js .\model-cache.js .\postprocess.js .\mapping.json `
    root@207.231.105.113:/var/www/cv/
```

Or enter it on one line without PowerShell continuation characters. **Always include `model-pipeline.js`: the Worker imports it.** This command updates only the eight source files; it does not delete `models/` or upload 223 MiB of weights again. For a first deployment, copy the six weights to `/var/www/cv/models/` separately.

Before the first update, back up the existing frontend (without copying model weights into the backup):

```bash
tar -czf "/root/cv-code-backup-$(date +%Y%m%d-%H%M%S).tar.gz" \
    --exclude='./models' -C /var/www/cv .
```

After deployment:

```bash
# On the VPS
ls -lh /var/www/cv/model-pipeline.js
ls -lh /var/www/cv/models/*.onnx
curl -I https://cv.greencat1.tech/
curl -I https://cv.greencat1.tech/local-worker.js
curl -I https://cv.greencat1.tech/model-pipeline.js
curl -I https://cv.greencat1.tech/models/yolo.onnx
```

Each required static resource should return a successful HTTP status. The model request should resolve to ONNX bytes, not an HTML fallback document. If you edit Caddy configuration, validate it before reloading:

```bash
sudo caddy validate --config /etc/caddy/Caddyfile
sudo systemctl reload caddy
```

Those two Caddy commands are **not needed for ordinary JavaScript/CSS changes**.

### Frontend code and cache versioning

The HTML loads `styles.css?v=6.1.0` and `app.js?v=6.1.0`. `app.js` starts `local-worker.js?v=6.1.0`. After changing Worker dependencies, update the frontend asset version references as appropriate and hard-refresh the browser. **This code-asset version is separate from `MODEL_RELEASE`; changing JS should not force users to redownload model weights.**

## Configuration reference

| Setting | File / location | Default in v6.1 | What it controls |
|---|---|---|---|
| `DOWNLOAD_CONCURRENCY` | `local-worker.js` | `3` | Number of outstanding model downloads |
| `MODEL_RELEASE` | `model-cache.js` | `traffic-sign-models-2026-12-v1` | ONNX cache namespace and weight URL version |
| `MODEL_SIZES` | `model-cache.js` | Approx. 223.3 MiB total | Download progress hints, not enforced file sizes |
| `ORT_URL` | `local-worker.js` | Pinned ONNX Runtime Web `1.22.0` jsDelivr module | Inference runtime source |
| `MODEL_DIR` | `local-worker.js` | `./models/` relative to Worker | ONNX asset directory |
| `defaultWsURL()` | `app.js` | `/ws/detect` on deployed origin | Remote inference endpoint |
| Camera constraints | `app.js` | Ideal 1280 × 720 | Requested camera resolution (not guaranteed) |
| Captured-frame limit | `app.js` | Fit within 640 × 480 | Size transferred to Worker or backend |
| YOLO input size | `local-worker.js` | 640 × 640 | Detector tensor size |
| Classifier crop size | `local-worker.js` | 224 × 224 | ResNet tensor size |
| YOLO confidence UI | `index.html`, `app.js` | 50%; range 20–85%, step 5% | Detection confidence filter |
| NMS IoU threshold | `postprocess.js` | 0.45 | Overlapping-box suppression |
| Max local detections | `local-worker.js` | 12 per frame | Maximum classifier crops per frame |
| JPEG quality | `app.js` | 0.65 | Remote payload size / image quality |

## Testing

The source tree includes unit tests using the built-in Node.js test runner; no frontend bundler is required.

```bash
node --version    # Node.js 20+ recommended by package.json
npm test
```

The tests cover:

- Maximum of three concurrent downloads with a single active initializer.
- Stable model initialization order.
- Empty model lists, invalid concurrency, and failure propagation.
- Cache Storage write/read and reuse on later loads.
- HTTP error propagation for missing model files.

**The unit tests do not prove** successful GPU execution, compatibility of all six real weights, frame-rate performance, or successful connection to the production backend. Test these separately using the actual `.onnx` files and target hardware.

### Suggested browser smoke test

1. Open the site in a clean browser profile; allow the camera.
2. Run **Local CPU** and confirm six successful model/session preparations.
3. Switch to **Local GPU** on a WebGPU-capable machine and verify predictions.
4. Refresh and confirm that model weights are reused from Cache Storage.
5. Test **Remote Server** and verify the `/ws/detect` WebSocket connection.
6. Check that boxes align with visible signs as the viewport changes size.
7. Check the Console and Network tabs for failed imports or model requests.

## Performance and resource considerations

- **Network:** First-time users may download approximately 223 MiB. Six concurrent downloads do not increase the maximum bandwidth of a constrained client link. Caddy serves the model files; browser-side network conditions and CDN configuration can be limiting factors.
- **RAM:** Download chunks, assembled `Uint8Array` buffers, Cache Storage writes, ONNX sessions, preprocessing buffers, and GPU resources all contribute to memory usage. The total can exceed the weight-file size substantially. Actual peak memory should be measured, not inferred from 223 MiB alone.
- **GPU:** A WebGPU adapter is necessary, but not sufficient: runtime operator support, drivers, device limits, and available memory matter.
- **CPU:** WASM offers broader compatibility but may have lower throughput on limited hardware. WASM threading is conditional on cross-origin isolation in the source.
- **FPS:** The frontend uses backpressure (one outstanding frame), so a slow device produces fewer inference updates rather than building an unlimited queue of pending frames.
- **Latency measurements:** Local latency includes work beyond raw model execution; the displayed `yoloMs` / `resnetMs` fields help distinguish stages. Remote latency includes network round-trip and server work.
- **Cache:** Model files can be reused on a return visit, but ONNX sessions and GPU/WASM initialization are recreated after a full reload.

Use Chrome DevTools **Network** to inspect ONNX transfer timing and **Performance/Memory** to evaluate CPU work and memory peaks on real target devices. Compare `DOWNLOAD_CONCURRENCY = 1`, `3`, and `6` empirically rather than assuming more requests are always faster.

## Troubleshooting

| Symptom | Likely cause | Check / action |
|---|---|---|
| `ONNX worker error: unknown error` on startup | Failed module import, inaccessible Worker dependency, script response mismatch | Inspect DevTools Console; verify `local-worker.js`, `model-pipeline.js`, `postprocess.js`, and `model-cache.js` return JavaScript with HTTP 200 |
| `model-pipeline.js` 404 | Missing file during SCP deployment | Copy `model-pipeline.js` into `/var/www/cv/` next to `local-worker.js` |
| `Failed to download yolo.onnx: HTTP 404` | Weights absent or incorrect path | Check `/var/www/cv/models/yolo.onnx` and model URL |
| WebGPU unavailable / no adapter | Browser, driver, OS, or GPU unsupported | Try current Chrome/Edge, enable hardware acceleration if available, or select Local CPU |
| Model reaches 100%, then seems to stall | Weight transfer done, session compilation still running | Inspect per-session readiness and browser memory; do not equate transfer completion with inference readiness |
| Models redownload on every refresh | Cache unavailable, browser eviction, release mismatch, private mode | Inspect DevTools Application → Cache Storage and `MODEL_RELEASE`; avoid unnecessary release changes |
| Remote server disconnects | FastAPI backend unavailable or WebSocket route mismatch | Check Caddy `/ws/detect` proxy, backend logs, and browser Network → WS |
| Camera cannot open | Permission denied, insecure origin, camera in use | Confirm HTTPS/localhost and browser/device permissions |
| UI appears unchanged after upload | Browser/CDN caching or stale asset URL | Inspect HTML asset URLs; hard refresh; update frontend asset version if needed |
| Predictions are missing / wrong | Mapping mismatch, exported-model compatibility, thresholds, or model behavior | Verify `mapping.json`, model input/output signatures, threshold, and model-specific outputs |

A quick production dependency check:

```bash
for resource in index.html app.js local-worker.js model-pipeline.js model-cache.js postprocess.js mapping.json models/yolo.onnx; do
  echo "== $resource =="
  curl -s -o /dev/null -w '%{http_code} %{content_type}\n' "https://cv.greencat1.tech/$resource"
done
```

## Privacy and security

- **Local GPU and Local CPU:** Camera frames are processed within the browser Worker. The model files and inference runtime are downloaded as assets, but the local detection path does not send camera frames to the inference server.
- **Remote Server:** JPEG frames are sent over the configured WebSocket endpoint. Select this mode only when the user understands that video data leaves the device.
- The remote endpoint field is user-editable. Use trusted **`wss://`** endpoints in production. The frontend requires `wss://` when the page itself is served over HTTPS.
- There is **no access-control or authentication mechanism implemented by this static frontend** for the remote inference API. If authentication, rate limiting, quotas, or logging are needed, enforce them in the backend or proxy.
- Model files and frontend assets are publicly addressable on the static host. Do not bundle secrets, private model data, or API keys into these JavaScript files.
- Camera permission is browser-managed and requested only when the user clicks **Enable camera**. Stop detection and disabling the camera close the relevant connections and tracks.

## Limitations and possible improvements

The following are **ideas**, not implemented features:

- **On-demand ResNet loading** after YOLO detects a category, reducing initial startup at the cost of first-use classifier latency.
- **ONNX optimization / FP16 / INT8** where supported; evaluate class accuracy and hardware compatibility before deployment.
- **Optional adaptive download concurrency** based on device/network measurements instead of a single fixed number.
- **More explicit diagnostics** for Worker import failures (`worker.onerror` filename and line), HTTP failures, and GPU compilation progress.
- **Optional self-hosted runtime assets** for networks where the third-party CDN is slow or blocked.
- **Browser end-to-end tests and benchmarks** with actual models and representative target devices.
- **Selective caching and improved memory budgeting**, especially for mobile and low-RAM devices.

---

**Maintaining the project:** For a normal frontend update, deploy all **eight** runtime source assets together (`index.html`, `styles.css`, `app.js`, `local-worker.js`, `model-pipeline.js`, `model-cache.js`, `postprocess.js`, `mapping.json`). Preserve the existing `models/` directory and only bump `MODEL_RELEASE` when you intentionally publish new weights.
