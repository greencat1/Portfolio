# Customer Churn Prediction

A telecom churn prediction service built around a CatBoost model and a FastAPI backend. It supports single and batch inference, collection of actual churn labels, model evaluation, and retraining. A separate React dashboard provides a business-facing view of customer risk and revenue exposure.

**Live:** [Dashboard](https://churn.greencat1.tech/) · [FastAPI / Swagger](https://churn-api.greencat1.tech/docs)

## What it does

The service estimates whether a customer is likely to churn and exposes the result through a REST API. Predictions can be reviewed alongside actual labels as new data becomes available. The dashboard turns these outputs into customer lists, risk groups, and retention-planning estimates.

Key capabilities:

- Single-customer and batch prediction.
- API-key authentication with role-based access control and request rate limiting.
- Customer labeling and labeled/unlabeled record tracking in SQLite.
- Model evaluation, artifact management, and full or incremental retraining workflows.
- A read-only analytics interface for churn risk, revenue exposure, outcomes, and model performance.

The FastAPI application includes 23 routes in the documented implementation.

## System design

```text
Browser
  └── React dashboard (HTML, CSS, JavaScript)
        └── HTTPS / Caddy
              └── FastAPI REST API
                    ├── CatBoost + preprocessing pipeline
                    └── Model artifacts and evaluation metrics
```

The hosted React dashboard is served as a static site; the ML API runs separately. The repository also includes an earlier Streamlit dashboard and its Dockerfile. That is part of the project's development history, not the current public UI.

| Layer | Technologies |
| --- | --- |
| Machine learning | Python, CatBoost, scikit-learn preprocessing |
| Backend | FastAPI, Pydantic, REST API |
| Frontend | React, JavaScript, HTML, CSS |
| Storage | SQL DB, serialized model artifacts, JSON metrics |
| Deployment | Docker / Docker Compose, VPS, Caddy |
| Quality and access | pytest, API keys, RBAC, rate limiting |

## Model results

The recorded evaluation for the high-recall CatBoost setup reports approximately:

| Metric | Value |
| --- | ---: |
| Recall | 95.7% |
| Precision | 39% |
| ROC-AUC | 0.84 |
| Accuracy | 71% |

The emphasis is on **recall**: identifying more customers who actually churn, at the cost of more false positives. These are evaluation results, not evidence that the same rates will hold for a different customer population. Metrics may differ between saved model versions; see the JSON files in `metrics/` and the model metrics API for the active artifact.

## Business dashboard

The [Retention OS dashboard](https://churn.greencat1.tech/) uses API data to show:

- **Current MRR (analyzed cohort):** the sum of `MonthlyCharges` for customers in the returned prediction list.
- **MRR at risk:** recurring charges for customers whose predicted churn probability exceeds 50%.
- **High-risk MRR:** the same measure for probabilities above 70%.
- **Probability-weighted exposure:** sum of monthly charges multiplied by each customer's estimated churn probability.
- **Actual outcomes:** labeled churn/stay counts and the recurring charges associated with customers who churned.
- **Model metrics:** accuracy, precision, recall, F1, and ROC-AUC when provided by the API.
- **Retention scenario planner:** illustrative revenue estimates based on adjustable intervention effectiveness and outreach costs.

The scenario planner is **not a record of revenue actually saved**. Its output depends on user-selected assumptions. A true retention uplift or ROI claim would require observed intervention outcomes and a suitable comparison group.

## API

The dashboard reads these existing endpoints:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/label/stats` | Overall and labeled counts |
| `GET` | `/label/unlabeled/list` | Predictions and customer fields |
| `GET` | `/label/labeled/list` | Known churn outcomes |
| `GET` | `/models/full_churn_pipeline_cloud.pkl/metrics` | Metrics for the named model artifact |

Inference routes include `POST /predict` and `POST /predict/batch`. Request bodies and additional administrative endpoints are documented in [Swagger UI](https://churn-api.greencat1.tech/docs).

Example of reading aggregate statistics with an authorized key:

```bash
curl -sS https://churn-api.greencat1.tech/label/stats \
  -H "X-API-Key: YOUR_READ_ONLY_API_KEY"
```

The public demo dashboard uses a client-side demo key. Do not reuse that key for write operations, administrative endpoints, or sensitive customer data.

## Running locally

Clone the repository and start the existing Docker Compose services:

```bash
git clone https://github.com/greencat1/Portfolio.git
cd Portfolio/projects/customer-churn-prediction
docker compose up --build
```

The provided Compose setup may start the original Streamlit UI alongside FastAPI; the newer React site is deployed separately through Caddy. Check the Compose file and environment configuration for the ports, volume mounts, and API keys needed by your checkout.

To run the backend tests from the project directory:

```bash
python -m pytest app/tests -q
```

## Repository layout

```text
customer-churn-prediction/
├── app/                   # API, inference logic, tests, and original dashboard
├── data/                  # Datasets and database-related files
├── documentation/         # Technical notes and analysis
├── models/                # Serialized model artifacts
├── notebooks/             # EDA and modeling experiments
├── presentation/          # Demonstration material
├── Dockerfile.api
├── Dockerfile.dashboard   # Original Streamlit image
├── docker-compose.yml
├── requirements.txt
└── README.md
```

For a breakdown of API modules and internal data flow, see [`app/README.md`](app/README.md).

## Engineering notes

Two design choices matter most in this project:

1. **Recall over precision.** Missing a churner can mean losing an opportunity for outreach, but the resulting false positives also have a cost. The operating threshold should be chosen using a business budget and measured outcomes, not just recall.
2. **Separate model evaluation from business assumptions.** Classifier metrics come from evaluation data; estimated revenue exposure comes from current predictions; retention scenario results come from adjustable assumptions. The dashboard keeps these categories distinct.

Potential next steps include PostgreSQL for multi-user workloads, historical KPI tracking, automated model monitoring, and measuring actual campaign uplift.

## Author

Ivan Sazontov · [GitHub](https://github.com/greencat1) · [Portfolio](https://greencat1.tech/)
