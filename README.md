# Ivan Sazontov — Machine Learning & Applied AI

I build machine learning applications from model development to deployment: training and evaluation, API design, and interfaces for using the results.

My work covers computer vision, predictive modeling, and retrieval-augmented generation (RAG). I have a master's degree in Applied Mathematics from Moscow Aviation Institute (2024, with honors).

**[Portfolio website](https://greencat1.tech/)** · **[GitHub](https://github.com/greencat1)** · **[Email](mailto:isazontov1@gmail.com)**

## Selected projects

| Project | What it does | Stack | Demo |
| --- | --- | --- | --- |
| **[Customer Churn Prediction](./projects/customer-churn-prediction/)** | Predicts churn and provides customer-risk and revenue analysis | CatBoost, FastAPI, React, SQLite, Docker | [Dashboard](https://churn.greencat1.tech/) · [API](https://churn-api.greencat1.tech/docs) |
| **[Traffic Sign Detection](./projects/traffic-sign-detection/)** | Detects and classifies 55 traffic-sign classes with a two-stage model | YOLO, ResNet, PyTorch, FastAPI, WebSockets | [Live demo](https://cv.greencat1.tech/) |
| **[RAG Portfolio Assistant](./projects/llm-portfolio-assistant/)** | Answers questions about this repository using semantic retrieval and a locally hosted LLM | FAISS, Sentence-Transformers, Ollama, FastAPI, Streamlit | [Assistant](https://rag.greencat1.tech/) · [API](https://rag-api.greencat1.tech/docs) |

### Customer Churn Prediction

A telecom churn prediction service built around a CatBoost model and a FastAPI backend. It supports single and batch inference, API-key authentication with role-based access, labeling, model evaluation, and retraining workflows.

The current web interface is a React-based business dashboard. It reads prediction and model data through the API and includes customer filtering, churn-risk segmentation, revenue-at-risk estimates, and retention scenario modeling.

- **23 REST endpoints**, including inference, labeling, and model-management operations.
- **Approximately 95.7% recall** in the reported model evaluation, with precision around **39%**. The model emphasizes recall, so false positives are an expected trade-off.
- Docker-based backend deployment, SQLite persistence, and a separately served dashboard.

The financial figures in the dashboard are **estimates and user-adjustable scenarios**, not measured revenue recovered from a live retention campaign.

[Dashboard](https://churn.greencat1.tech/) · [Swagger documentation](https://churn-api.greencat1.tech/docs) · [Project files](./projects/customer-churn-prediction/)

### Traffic Sign Detection

A two-stage traffic-sign recognition pipeline: YOLO detects a sign and assigns it to one of five broad groups, then a group-specific ResNet-18 classifier identifies the final class. The model covers **55 classes**.

- **94.07% mAP@50** and **91.71% recall** in the reported evaluation.
- **+12.7 percentage points mAP@50** compared with the baseline YOLO approach (81.36% → 94.07%).
- Addressed a **163:1 class imbalance** with targeted oversampling and augmentation.
- Exposes browser-camera inference through FastAPI and WebSockets.

[Live demo](https://cv.greencat1.tech/) · [Video walkthrough](https://www.youtube.com/watch?v=XS1jED6fzpY) · [Project files](./projects/traffic-sign-detection/)

### RAG Portfolio Assistant

A retrieval-augmented question-answering application built to search my own code, notebooks, and documentation. The ingestion pipeline handles Markdown, Python, Jupyter notebooks, and PDF files; embeddings are indexed in FAISS and retrieved passages are passed to an LLM served with Ollama.

- **291 source files** indexed into **8,361 chunks**.
- Uses `BAAI/bge-small-en-v1.5` embeddings and FAISS vector search.
- Includes Python AST-based parsing and a Streamlit chat interface.
- Runs as multiple services with Docker Compose.

[Live assistant](https://rag.greencat1.tech/) · [API documentation](https://rag-api.greencat1.tech/docs) · [Project files](./projects/llm-portfolio-assistant/)

## Tools I use

| Area | Technologies |
| --- | --- |
| Machine learning | Python, scikit-learn, CatBoost, XGBoost, PyTorch, model evaluation and feature engineering |
| Computer vision | YOLO, ResNet, OpenCV, Albumentations |
| LLM applications | FAISS, Sentence-Transformers, Ollama, RAG pipelines |
| Backend | FastAPI, REST APIs, WebSockets, SQL, SQLite, PostgreSQL |
| Frontend | React, JavaScript, HTML, CSS, Streamlit |
| Development & deployment | Docker, Docker Compose, Git, Linux, Caddy, VPS hosting |

## Repository layout

```text
Portfolio/
├── CV/                       # CV and career materials
├── Courses/                  # Coursework, exercises and certificates
├── projects/                 # Machine learning applications and source code
│   ├── customer-churn-prediction/
│   ├── traffic-sign-detection/
│   └── llm-portfolio-assistant/
├── scientific_publications/  # Conference papers and related material
└── README.md
```

Each project has its own README with implementation details. This file is intended as an overview rather than a replacement for project-level documentation.

## Education and research

**Moscow Aviation Institute** — M.Sc. in Applied Mathematics, 2024 (with honors); B.Sc., 2022.

Completed data science coursework includes:

- **University of Michigan:** Applied Data Science with Python; More Applied Data Science with Python.
- **IBM:** Data Science Fundamentals with Python and SQL.

Additional course materials and ongoing studies are organized in [`Courses/`](./Courses/). They are not all completed certifications.

Research publications cover **SSD-based traffic-sign detection** and **YOLOv7-based traffic-sign detection**. See [`scientific_publications/`](./scientific_publications/) for the papers and supporting materials.

## Contact

- **Website:** [greencat1.tech](https://greencat1.tech/)
- **Email:** [isazontov1@gmail.com](mailto:isazontov1@gmail.com)
- **Telegram:** [@Hammerschmidt1](https://t.me/Hammerschmidt1)
