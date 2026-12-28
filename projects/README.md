# Machine Learning Projects

Three applied ML systems covering classification, computer vision, and retrieval-augmented generation. Each project includes model work and an application layer, with public demos available for the deployed services.

[Portfolio website](https://greencat1.tech/) · [GitHub profile](https://github.com/greencat1)

## Projects

| Project | Focus | Main technologies | Demo |
| --- | --- | --- | --- |
| [Customer Churn Prediction](customer-churn-prediction/) | Customer-level churn scoring, labeling, retraining, and business analytics | CatBoost, FastAPI, React, Docker, SQL | [Dashboard](https://churn.greencat1.tech/) |
| [Traffic Sign Detection](traffic-sign-detection/) | Two-stage recognition of 55 road-sign classes with local browser and remote server inference | YOLO11, ResNet-18, PyTorch, ONNX Runtime Web, WebGPU, WASM, FastAPI, WebSockets | [Live demo](https://cv.greencat1.tech/) |
| [RAG Portfolio Assistant](llm-portfolio-assistant/) | Document ingestion, vector search, and local LLM-assisted Q&A | FAISS, Sentence-Transformers, Ollama, FastAPI, Streamlit | [Chat interface](https://rag.greencat1.tech/) |

## Customer Churn Prediction

The churn service combines a CatBoost pipeline with a FastAPI application for predictions, customer labels, evaluation, and retraining. Its public React dashboard focuses on customer risk, revenue exposure, and retention planning.

The backend has 23 documented API endpoints and API-key-based role controls. The high-recall model evaluation reports approximately **95.7% recall**, **39% precision**, and **0.84 ROC-AUC**. Those values describe a specific evaluation, not expected performance on every dataset.

The dashboard includes a scenario calculator for outreach campaigns. These calculations are assumptions-based estimates, **not measured retention uplift or realized savings**.

**Links:** [Project files](customer-churn-prediction/) · [Dashboard](https://churn.greencat1.tech/) · [API documentation](https://churn-api.greencat1.tech/docs) · [Video walkthrough (earlier UI)](https://www.youtube.com/watch?v=zrF0L2pznhU)

## Traffic Sign Detection

This project implements a two-stage traffic sign recognition pipeline combining a YOLO11 detector with five category-specific ResNet-18 classifiers. YOLO identifies the sign's location and broad category; the corresponding ResNet model performs fine-grained classification across 55 road-sign classes.

The architecture was developed to improve recognition of visually similar signs while addressing a highly imbalanced training dataset.

**Reported model evaluation:**

| Metric | Result |
| --- | ---: |
| mAP@0.50 | 94.07% |
| mAP@0.50–0.95 | 85.60% |
| Precision | 90.33% |
| Recall | 91.71% |
| mAP@0.50 improvement over YOLO baseline | +12.71 percentage points |

The source dataset contained 2,838 images and 4,895 annotations, with a class-frequency ratio of approximately **163:1**. Training incorporated targeted oversampling, image augmentation, and fine-tuning of pretrained ResNet-18 models.

### Browser and server inference

The application supports three execution modes through a shared web interface:

- **Local GPU (WebGPU):** runs the complete YOLO–ResNet pipeline in the browser using ONNX Runtime Web and GPU acceleration.
- **Local CPU (WebAssembly):** executes the same pipeline through the ONNX Runtime Web WASM backend, without requiring a compatible WebGPU device.
- **Remote Server (FastAPI/WebSocket):** sends camera frames to the deployed FastAPI inference service and receives detection results over a persistent WebSocket connection.

Local inference runs inside a dedicated JavaScript Web Worker, separating model execution from the main UI thread. Camera frames remain on the user's device in both local modes; only remote inference transmits frames to the server.

The browser implementation uses six exported ONNX models totaling approximately **223 MB**. Model loading includes concurrent downloads with bounded concurrency, sequential ONNX session initialization, transfer progress reporting, and persistent browser caching through the Cache Storage API. Previously downloaded weights can be reused across sessions, reducing repeated network transfers.

The frontend also provides camera capture, configurable detection confidence, bounding-box visualization, classification results, and inference timing metrics. The deployed site is served over HTTPS through Caddy, with the remote inference endpoint proxied to FastAPI.

Reported accuracy metrics come from the model evaluation pipeline and should not be interpreted as independently measured performance benchmarks for every browser execution backend or device.

**Links:** [Project files](traffic-sign-detection/) · [Frontend implementation](traffic-sign-detection/app/static/front-end/) · [Live demo](https://cv.greencat1.tech/) · [Video walkthrough](https://www.youtube.com/watch?v=XS1jED6fzpY)

## RAG Portfolio Assistant

The RAG assistant indexes project documents and source files so a user can ask questions about the portfolio. The ingestion pipeline processed **291 files into 8,361 chunks**, including Markdown, Python, notebooks, and PDFs.

The system uses `BAAI/bge-small-en-v1.5` embeddings with FAISS for retrieval. Ollama serves local language models, including TinyLlama and Phi-3 Mini. A FastAPI backend and Streamlit interface expose the workflow, and Docker Compose runs the service components.

The LLM receives retrieved context to ground its responses. As with any RAG system, retrieval and answer quality still need evaluation; using retrieved passages does not guarantee a correct answer.

**Links:** [Project files](llm-portfolio-assistant/) · [Live chat](https://rag.greencat1.tech/) · [API documentation](https://rag-api.greencat1.tech/docs)

## How the projects fit together

The three projects approach deployment and system design from different directions:

- **Churn:** serving tabular ML predictions and making the outputs usable for business decisions.
- **Computer vision:** improving a classifier/detector cascade while keeping inference interactive.
- **RAG:** turning heterogeneous technical files into retrievable context for local language models.

Across the projects, the recurring tools are Python, FastAPI, Docker, and model evaluation. The user interfaces vary according to the task: React for the churn analytics product, a browser/WebSocket demo for vision, and Streamlit for the RAG assistant.

Each project directory contains its own implementation notes and setup instructions.

## Contact

Ivan Sazontov · [Portfolio](https://greencat1.tech/) · [Email](mailto:isazontov1@gmail.com) · [Telegram](https://t.me/Hammerschmidt1)
