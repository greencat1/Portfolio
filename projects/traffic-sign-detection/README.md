# Traffic Sign Detection

**Two-stage traffic sign recognition with YOLO and specialized ResNet-18 classifiers.**

The system separates sign localization from fine-grained recognition. YOLO detects five sign categories; a category-specific ResNet-18 then identifies the individual sign. The cascade covers **55 traffic sign classes** and is available through two execution paths: on-device inference in the browser or remote inference through FastAPI.

**[Live demo](https://cv.greencat1.tech/)** · **[Video walkthrough](https://www.youtube.com/watch?v=XS1jED6fzpY)** · **[Frontend source and documentation](app/static/front-end/README.MD)**

## Results

The hybrid detector was evaluated against a single-stage, 55-class YOLO baseline on the project's test set.

| Model | mAP@50 | mAP@50:95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| YOLO baseline (55 classes) | 81.36% | 71.07% | 84.48% | 73.28% |
| YOLO with preprocessing | 84.30% | 73.67% | 82.50% | 79.63% |
| **YOLO + 5 × ResNet-18** | **94.07%** | **85.60%** | **90.33%** | **91.71%** |

Relative to the baseline, the two-stage system improved **mAP@50 by 12.71 percentage points** and **recall by 18.43 percentage points**. These are offline evaluation results, not performance measurements of the browser or remote deployment.

## Architecture

```text
                                  CAMERA / BROWSER
                                         |
                            Select inference environment
                                         |
                   +---------------------+---------------------+
                   |                                           |
              LOCAL INFERENCE                            REMOTE INFERENCE
             WebGPU or WASM                            WebSocket over TLS
                   |                                           |
              Web Worker                           Base64-encoded JPEG frames
                   |                                           |
            ONNX Runtime Web                                  FastAPI
                   |                                           |
               YOLO detector                            Server-side detector
                5 categories                                  5 categories
                   |                                           |
          Box decoding + NMS                             Crop + classify
                   |                                           |
          Crop detected signs                            JSON detections
                   |                                           |
            ResNet-18 by category                                |
                   |                                           |
          Class IDs and confidence -----------------------------+
                                         |
                              Browser canvas overlay
                          Bounding boxes, labels, metrics
```

### Detection and classification

1. **Detection.** YOLO locates road signs and assigns one of five broad categories: prohibitory, warning, mandatory, informational, or priority.
2. **Postprocessing.** The local implementation decodes the detector output, applies confidence filtering and non-maximum suppression, and maps boxes back to the input frame.
3. **Classification.** A crop from each detection is passed to the ResNet-18 assigned to that category. The classifier produces the final sign label.
4. **Presentation.** The browser draws normalized bounding boxes, class names and confidence scores over the live camera feed.

The browser implementation uses a **640 × 640** detector input and **224 × 224** classifier crops. Category-to-class mapping is maintained in [`mapping.json`](app/static/front-end/mapping.json). The mapping contains 55 final classes.

## Browser application

The frontend is written in **HTML, CSS and JavaScript**, without a client-side application framework. The inference worker runs separately from the UI thread so model execution does not block camera controls and rendering.

| Mode | Execution | Model transfer | Camera data |
| --- | --- | --- | --- |
| **Local GPU** | ONNX Runtime Web with WebGPU | ONNX weights downloaded to the browser | Remains on the device |
| **Local CPU** | ONNX Runtime Web with WebAssembly | Same browser-side weights | Remains on the device |
| **Remote server** | FastAPI inference service via WebSocket | No browser-side ONNX download required | JPEG frames sent to the configured server |

The local modes are explicit selections; an unavailable WebGPU device does **not** silently switch to CPU inference. The remote path retains the existing FastAPI WebSocket protocol.

### Model loading and cache

The browser frontend loads six exported ONNX models:

| Asset | Approximate size |
| --- | ---: |
| `yolo.onnx` | 10.1 MiB |
| `resnet_0.onnx` | 42.7 MiB |
| `resnet_1.onnx` | 42.7 MiB |
| `resnet_2.onnx` | 42.6 MiB |
| `resnet_3.onnx` | 42.6 MiB |
| `resnet_4.onnx` | 42.6 MiB |
| **Total** | **223.3 MiB** |

The startup pipeline is designed to reduce idle time without compiling several ONNX graphs simultaneously:

- **Up to three downloads in flight**, configured by `DOWNLOAD_CONCURRENCY` in [`local-worker.js`](app/static/front-end/local-worker.js).
- **Sequential ONNX session initialization.** Downloading a later model can overlap with creation of an earlier session.
- **Eager startup.** Detection starts after all six sessions are available; classifiers are not downloaded during individual frame processing.
- **Persistent browser caching.** [`model-cache.js`](app/static/front-end/model-cache.js) uses Cache Storage to reuse downloaded weights across visits when browser storage is available.
- **Release-aware invalidation.** `MODEL_RELEASE` versions cache entries and model URLs; it should change when model weights change, not on every frontend deployment.
- **Progress reporting.** Per-model transfer status and session readiness are displayed separately. A completed download is not treated as a fully initialized model.

The download scheduler is implemented in [`model-pipeline.js`](app/static/front-end/model-pipeline.js). Browser storage is subject to quotas and eviction. A hard refresh may recreate inference sessions even when the model weights are already cached.

### Frame processing and results

In local mode, camera frames are captured to a canvas, transferred to the Worker and processed as tensors. The worker sends detection records and stage timings back to the UI. The frontend maintains one outstanding inference request at a time, avoiding a growing queue of stale video frames.

In remote mode, the page encodes a frame as JPEG, sends its base64 payload over `wss://.../ws/detect`, and renders the returned detection array. The browser's displayed remote latency includes the network round trip; local timings additionally expose detection, classification, preprocessing and postprocessing stages.

The confidence threshold is adjustable from the interface. Bounding boxes are drawn on a separate canvas aligned with the displayed camera image, including letterboxing offsets.

### Frontend files

The frontend is stored **inside this project**, not at the root of the `Portfolio` repository:

```text
Portfolio/
└── projects/
    └── traffic-sign-detection/
        ├── README.md                   # This document
        └── app/
            └── static/
                └── front-end/
                    ├── README.MD       # Frontend-specific documentation
                    ├── index.html
                    ├── styles.css
                    ├── app.js
                    ├── local-worker.js
                    ├── model-pipeline.js
                    ├── model-cache.js
                    ├── postprocess.js
                    ├── mapping.json
                    ├── package.json
                    └── models/
                        ├── yolo.onnx
                        └── resnet_0.onnx ... resnet_4.onnx
```

This tree focuses on the confirmed frontend layout. The training notebooks, backend modules, experiment artifacts and container configuration belong to the broader project rather than the frontend directory. See the [frontend README](app/static/front-end/README.MD) for module responsibilities and troubleshooting.

## Dataset and training

The experiments used a 55-class traffic sign dataset with a substantial long-tail distribution.

| Property | Value |
| --- | ---: |
| Images | 2,838 |
| Annotations | 4,895 |
| Final classes | 55 |
| Maximum observed class imbalance | 163:1 |

Some of the least represented classes had only **2–6 examples**, while frequent classes exceeded 300 examples. This imbalance affected both localization and fine-grained classification.

The training pipeline used targeted oversampling and Albumentations-based augmentation. Rare classes were expanded toward approximately 150–200 training samples, while mid-frequency groups were balanced within roughly 100–280 samples, depending on the category. Augmentations included geometric transforms, brightness and contrast changes, blur and noise, and CLAHE.

Each second-stage classifier uses an **ImageNet-pretrained ResNet-18**, fully fine-tuned with cross-entropy and label smoothing (`0.1`). Training used AdamW and a ReduceLROnPlateau scheduler.

### Category-level recall

| Category | Recall |
| --- | ---: |
| Prohibitory | 100.0% |
| Warning | 98.5% |
| Informational | 98.4% |
| Priority | 99.6% |
| Mandatory | 79.0% |

Mandatory signs remain the weakest group, particularly where the distinction depends on the direction or combination of arrows. Improving that category is a higher-priority model-quality task than further optimizing the already strong categories.

## Running the frontend locally

Clone the portfolio repository and serve the actual frontend directory:

```bash
git clone https://github.com/greencat1/Portfolio.git
cd Portfolio/projects/traffic-sign-detection/app/static/front-end
python -m http.server 8080
```

Open **http://localhost:8080** in a current Chromium-based browser. `localhost` is permitted for camera and WebGPU development without a public TLS certificate.

Local inference requires all six ONNX weights under `front-end/models/` with the filenames shown above. The HTML/JS files alone are not sufficient. The ONNX Runtime Web module is loaded from a version-pinned CDN URL (`1.22.0`) unless a compatible local `vendor/` distribution is supplied.

For the remote mode, a compatible FastAPI WebSocket service must be running. In development, set the WebSocket endpoint in **Connection & advanced settings**; when hosted at the production domain, the frontend defaults to that domain's `/ws/detect` route.

The frontend does not require a JavaScript build step to serve its static assets. The `package.json` in the frontend directory is for project metadata and developer tooling rather than bundling the browser application.

## Backend and reproducibility

The remote execution path uses the FastAPI service from the original implementation. It receives a base64-encoded JPEG frame over `/ws/detect`, runs detection and classification on the server, and returns a JSON array of detections. The frontend's local modes do not require this service.

From the project directory, the documented Python startup path is:

```bash
cd Portfolio/projects/traffic-sign-detection
python -m pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The project also includes a Docker deployment workflow:

```bash
cd Portfolio/projects/traffic-sign-detection
docker build -t traffic-sign-detector .
docker run --rm -p 8000:8000 traffic-sign-detector
```

These commands run the backend, **not the standalone browser frontend**. Server-side model weights and dependencies must be available in the locations expected by the Python application. Port `8000` is the local run configuration shown here; production currently proxies the backend on `127.0.0.1:8001` through Caddy.

### Experiment workflow

The notebooks document the steps leading to the hybrid system: dataset exploration and class-frequency analysis; the 55-class YOLO baseline; preprocessing experiments; the five-category detector; specialist ResNet training; and final cascade evaluation. Keeping these experiments distinct from the browser implementation makes the reported test-set metrics reproducible independently of the deployment mode.

## Deployment

The deployed demo uses **Caddy** to serve the frontend and proxy WebSocket inference requests.

| Path / service | Deployment role |
| --- | --- |
| `https://cv.greencat1.tech/` | Browser application |
| `https://cv.greencat1.tech/models/*.onnx` | Static model weights for local modes |
| `wss://cv.greencat1.tech/ws/detect` | Remote inference endpoint |
| `/var/www/cv/` | Static web root on the current VPS |
| `127.0.0.1:8001` | FastAPI upstream behind Caddy |

The deployed Caddy configuration separates `/ws/detect` from static traffic and serves model files with a one-week `Cache-Control` lifetime. Non-model assets are configured for revalidation. In addition to HTTP caching, the frontend maintains its own versioned Cache Storage entries for ONNX weights.

For a static-only update, deploy the contents of `app/static/front-end/` to `/var/www/cv/` while preserving the existing `models/` directory if weights have not changed. All imported JavaScript modules must be deployed together; omitting `model-pipeline.js`, for example, prevents the local Worker from starting. Changes to static assets do not require restarting Caddy. Backend changes and changes to Caddy's configuration have separate deployment requirements.

## Limitations and next steps

- **First-visit cost:** local inference requires transferring approximately 223 MiB of model weights, unless they are already cached.
- **Device constraints:** WebGPU availability, available RAM/VRAM and browser support vary by device. Six initialized models are a meaningful memory commitment, particularly on mobile hardware.
- **Latency:** remote inference depends on the user's route to the server as well as server load; browser and server modes should be benchmarked separately.
- **Model errors:** classification of visually similar mandatory signs remains a measurable weakness.
- **Further work:** benchmark cold and warm startup, evaluate quantized exports against accuracy and compatibility requirements, add temporal tracking, and improve mobile-device support.

## Author

**Ivan Sazontov**  
[GitHub](https://github.com/greencat1) · [Portfolio](https://greencat1.tech/)

The repository contains the model development work and the browser/server inference implementations. The [live demo](https://cv.greencat1.tech/) is the fastest way to evaluate the deployed interface.
