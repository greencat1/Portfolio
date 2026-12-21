# Machine Learning Projects

Three applied ML systems covering classification, computer vision, and retrieval-augmented generation. Each project includes model work and an application layer, with public demos available for the deployed services.

[Portfolio website](https://greencat1.tech/) · [GitHub profile](https://github.com/greencat1)

## Projects

| Project | Focus | Main technologies | Demo |
| --- | --- | --- | --- |
| [Customer Churn Prediction](customer-churn-prediction/) | Customer-level churn scoring, labeling, retraining, and business analytics | CatBoost, FastAPI, React, SQLite, Docker | [Dashboard](https://churn.greencat1.tech/) |
| [Traffic Sign Detection](traffic-sign-detection/) | Two-stage detection/classification of 55 road-sign classes | YOLO, ResNet-18, PyTorch, FastAPI, WebSockets | [Live demo](https://cv.greencat1.tech/) |
| [RAG Portfolio Assistant](llm-portfolio-assistant/) | Document ingestion, vector search, and local LLM-assisted Q&A | FAISS, Sentence-Transformers, Ollama, FastAPI, Streamlit | [Chat interface](https://rag.greencat1.tech/) |

## Customer Churn Prediction

The churn service combines a CatBoost pipeline with a FastAPI application for predictions, customer labels, evaluation, and retraining. Its public React dashboard focuses on customer risk, revenue exposure, and retention planning.

The backend has 23 documented API endpoints and API-key-based role controls. The high-recall model evaluation reports approximately **95.7% recall**, **39% precision**, and **0.84 ROC-AUC**. Those values describe a specific evaluation, not expected performance on every dataset.

The dashboard includes a scenario calculator for outreach campaigns. These calculations are assumptions-based estimates, **not measured retention uplift or realized savings**.

**Links:** [Project files](customer-churn-prediction/) · [Dashboard](https://churn.greencat1.tech/) · [API documentation](https://churn-api.greencat1.tech/docs) · [Video walkthrough (earlier UI)](https://www.youtube.com/watch?v=zrF0L2pznhU)

## Traffic Sign Detection

This project uses a two-stage model for 55 traffic sign classes. YOLO detects broad sign categories; five category-specific ResNet-18 classifiers refine the predictions. The split helps address visually similar classes and a highly imbalanced training set.

Reported evaluation results:

| Metric | Result |
| --- | ---: |
| mAP@0.50 | 94.07% |
| Recall | 91.71% |
| mAP@0.50 improvement over YOLO baseline | +12.7 percentage points |

The source dataset had a class-frequency ratio of approximately **163:1**. Training used oversampling and augmentation. The demo streams inference results from FastAPI to a browser interface using WebSockets.

**Links:** [Project files](traffic-sign-detection/) · [Live demo](https://cv.greencat1.tech/) · [Video walkthrough](https://www.youtube.com/watch?v=XS1jED6fzpY)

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
