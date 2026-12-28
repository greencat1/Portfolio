# Ivan Sazontov — Machine Learning & Applied AI

I build machine learning applications from model development to deployment: training and evaluation, API design, and interfaces for using the results.

My work covers computer vision, predictive modeling, and retrieval-augmented generation (RAG). I have a master's degree in Applied Mathematics from Moscow Aviation Institute (2024, with honors).

**[Portfolio website](https://greencat1.tech/)** · **[GitHub](https://github.com/greencat1)** · **[Email](mailto:isazontov1@gmail.com)**

## Selected projects

| Project | What it does | Stack | Demo |
| --- | --- | --- | --- |
| **[Customer Churn Prediction](./projects/customer-churn-prediction/)** | Predicts churn and provides customer-risk and revenue analysis | CatBoost, FastAPI, React, SQL, Docker | [Dashboard](https://churn.greencat1.tech/) · [API](https://churn-api.greencat1.tech/docs) |
| **[Traffic Sign Detection](./projects/traffic-sign-detection/)** | Detects and classifies 55 traffic-sign classes using a two-stage model with local browser and remote server inference | YOLO11, ResNet-18, PyTorch, ONNX Runtime Web, WebGPU, WASM, FastAPI, WebSockets | [Live demo](https://cv.greencat1.tech/) |
| **[RAG Portfolio Assistant](./projects/llm-portfolio-assistant/)** | Answers questions about this repository using semantic retrieval and a locally hosted LLM | FAISS, Sentence-Transformers, Ollama, FastAPI, Streamlit | [Assistant](https://rag.greencat1.tech/) · [API](https://rag-api.greencat1.tech/docs) |

### Customer Churn Prediction

A telecom churn prediction service built around a CatBoost model and a FastAPI backend. It supports single and batch inference, API-key authentication with role-based access, labeling, model evaluation, and retraining workflows.

The current web interface is a React-based business dashboard. It reads prediction and model data through the API and includes customer filtering, churn-risk segmentation, revenue-at-risk estimates, and retention scenario modeling.

- **23 REST endpoints**, including inference, labeling, and model-management operations.
- **Approximately 95.7% recall** in the reported model evaluation.
- Docker-based backend deployment, SQLite persistence, and a separately served dashboard.

The financial figures in the dashboard are **estimates and user-adjustable scenarios**, not measured revenue recovered from a live retention campaign.

[Dashboard](https://churn.greencat1.tech/) · [Swagger documentation](https://churn-api.greencat1.tech/docs) · [Project files](./projects/customer-churn-prediction/)

### Traffic Sign Detection

A two-stage traffic-sign recognition system combining a YOLO11 detector with five category-specific ResNet-18 classifiers. YOLO localizes signs and predicts one of five broad categories; the corresponding ResNet identifies the final class among **55 traffic-sign classes**. The cascade was developed to improve recognition of visually similar signs in an imbalanced dataset.

- **94.07% mAP@50**, **85.60% mAP@50–95**, **90.33% precision**, and **91.71% recall** in the reported model evaluation.
- **+12.71 percentage points mAP@50** compared with the baseline YOLO approach (81.36% → 94.07%).
- Addressed a **163:1 class imbalance** with targeted oversampling and image augmentation.

The web application supports three inference modes:

- **Local GPU:** runs YOLO and ResNet directly in the browser through ONNX Runtime Web and WebGPU.
- **Local CPU:** runs the same ONNX pipeline through WebAssembly (WASM), without requiring WebGPU.
- **Remote server:** sends camera frames to a FastAPI inference service over WebSockets and receives detection results for visualization.

The local pipeline runs inside a dedicated Web Worker, keeping model execution off the main UI thread. Camera frames remain on the user's device in local modes; remote inference sends frames to the server. The browser uses **six ONNX models totaling approximately 223 MB**, with bounded parallel downloads, sequential session initialization, download progress reporting, and Cache Storage reuse across visits when available. The interface provides live camera input, bounding boxes, classification confidence, and inference timing metrics.

The reported accuracy metrics reflect the model evaluation and are not browser-specific latency or FPS benchmarks.

[Live demo](https://cv.greencat1.tech/) · [Video walkthrough](https://www.youtube.com/watch?v=XS1jED6fzpY) · [Project files](./projects/traffic-sign-detection/) · [Frontend source](./projects/traffic-sign-detection/app/static/front-end/)

### RAG Portfolio Assistant

A retrieval-augmented question-answering application built to search my own code, notebooks, and documentation. The ingestion pipeline handles Markdown, Python, Jupyter notebooks, and PDF files; embeddings are indexed in FAISS and retrieved passages are passed to an LLM served with Ollama.

- **291 source files** indexed into **8,361 chunks**.
- Uses `BAAI/bge-small-en-v1.5` embeddings and FAISS vector search.
- Includes Python AST-based parsing and a Streamlit chat interface.
- Runs as multiple services with Docker Compose.

[Live assistant](https://rag.greencat1.tech/) · [API documentation](https://rag-api.greencat1.tech/docs) · [Project files](./projects/llm-portfolio-assistant/)

## Technical stack and engineering practices

The tools below reflect my project work, experiments, and coursework. Experience varies by technology; the project READMEs show which tools are used in each application.

| Area | Tools and methods |
| --- | --- |
| **Programming languages** | Python, JavaScript (ES6+), TypeScript, SQL |
| **Data processing** | Pandas, NumPy, SciPy, data cleaning, missing-value handling, data wrangling, EDA |
| **Data visualization** | Matplotlib, Seaborn, Plotly, dashboard design |
| **Statistics and probability** | Descriptive statistics, hypothesis testing (t-tests, chi-square), correlation analysis, probability distributions, CLT, bootstrapping, statistical inference |
| **Classical machine learning** | scikit-learn, CatBoost, XGBoost, LightGBM, MLxtend; regression, classification, clustering, dimensionality reduction |
| **Model development** | Feature engineering, cross-validation, hyperparameter tuning, class imbalance handling, oversampling, incremental learning, bias–variance analysis |
| **Model evaluation** | Confusion matrices, precision, recall, F1, ROC-AUC, MSE, MAE, R², validation and model comparison |
| **Explainability** | SHAP, feature importance, model interpretation |
| **Deep learning** | PyTorch, CNNs, ResNet, transfer learning, model fine-tuning |
| **Computer vision** | YOLO / YOLOv7, SSD, OpenCV, Albumentations, bounding boxes, IoU, NMS, mAP, image preprocessing and augmentation |
| **Natural language processing** | NLTK, regular expressions, Hugging Face Transformers, text processing |
| **LLM applications** | Ollama, TinyLlama, Phi-3 Mini, prompt engineering, in-context learning, few-shot prompting, system prompts |
| **RAG and vector search** | FAISS, Sentence-Transformers, BGE embeddings, semantic search, chunking, retrieval-augmented generation; exposure to Chroma, Pinecone, and LangChain |
| **LLM adaptation** | Fine-tuning concepts, PEFT / LoRA, embedding workflows |
| **Document and code parsing** | Python AST, Markdown, Python source, Jupyter notebooks, PDF ingestion and text extraction |
| **Graph analysis** | NetworkX |
| **Backend engineering** | FastAPI, Uvicorn, REST APIs, WebSockets, request validation, API integration |
| **Authentication and API security** | API keys, role-based access control (RBAC), SHA-256 hashing, sliding-window rate limiting |
| **Databases** | SQLite, PostgreSQL, SQL queries, JOINs, aggregations, window functions, database design |
| **Frontend development** | React, JavaScript, TypeScript, HTML5, CSS3, DOM manipulation, asynchronous programming, component-based interfaces, React hooks |
| **Frontend routing and state** | React Router, Context API, Redux |
| **Styling and accessibility** | Sass, Flexbox, CSS Grid, responsive layouts, accessibility (a11y), UI/UX fundamentals |
| **Frontend build tools** | Vite, Webpack, npm, Yarn |
| **Frontend testing and tooling** | Jest, React Testing Library, Chrome DevTools, ESLint, Prettier |
| **Design and prototyping** | Figma |
| **Dashboards and applications** | React dashboards, Streamlit, Plotly, business KPIs, risk segmentation and interactive analytics |
| **Web scraping and HTTP** | BeautifulSoup4, Requests |
| **Model serialization** | pickle, cloudpickle |
| **Containers and services** | Docker, Docker Compose, multi-container applications |
| **Deployment and hosting** | Linux / Ubuntu VPS, Caddy, reverse proxy, HTTPS, Netlify, Vercel, GitHub Pages |
| **Testing and observability** | pytest, unit and integration tests, coverage, Python logging, JSON logs, RotatingFileHandler |
| **Development workflow** | Git, GitHub, branching, Jupyter Notebook, Google Colab, technical documentation and code review |
| **Business and experimentation** | Monthly recurring revenue (MRR), revenue-at-risk modeling, retention scenarios, ROI calculations, A/B testing concepts |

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

Additional course materials and ongoing studies are organized in [`Courses/`](./Courses/). 

Research publications cover **SSD-based traffic-sign detection** and **YOLOv7-based traffic-sign detection**. See [`scientific_publications/`](./scientific_publications/) for the papers and supporting materials.

## Contact

- **Website:** [greencat1.tech](https://greencat1.tech/)
- **Email:** [isazontov1@gmail.com](mailto:isazontov1@gmail.com)
- **Telegram:** [@Hammerschmidt1](https://t.me/Hammerschmidt1)
