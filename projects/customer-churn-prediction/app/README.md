# Application code (`app/`)

This directory contains the FastAPI service behind the customer churn project: request validation, API-key authentication, prediction and retraining workflows, model management, persistence, and tests.

The public dashboard is now a separate React-based interface served by Caddy. The `dashboard/` directory below contains the earlier Streamlit implementation, which remains useful as a reference if it is still part of the repository.

## Layout

```text
app/
├── main.py                  # FastAPI routes and application setup
├── auth.py                  # API-key authentication and role checks
├── rate_limit.py            # Request rate limiting
├── schemas.py               # Pydantic request/response schemas
├── config.py                # Application settings
├── core/
│   ├── database.py          # SQL connection and schema setup
│   └── key_input.py         # CLI-assisted API-key setup
├── scripts/
│   ├── predict.py           # Single-customer inference
│   ├── predict_batch.py     # Batch inference
│   ├── put_lbl.py           # Label updates and statistics
│   ├── model.py             # Cached model loading
│   ├── model_manager.py     # Model discovery and management
│   ├── retrain.py           # Incremental and full retraining
│   ├── evaluate_model.py    # Evaluation and model comparisons
│   ├── transformers.py     # Custom preprocessing transformers
│   └── init_keys.py         # API-key initialization
├── dashboard/
│   └── dashboard.py         # Original Streamlit dashboard
├── data/
│   ├── DB/                  # SQL database
│   ├── raw/                 # Source dataset
│   ├── processed/           # Processed datasets, if generated
│   └── new_data/            # Incoming prediction/label data
├── models/                  # Serialized model pipelines
├── metrics/                 # Saved evaluation metrics (JSON)
├── logs/                    # Application logs
├── tests/
│   ├── test_auth.py
│   ├── test_integration.py
│   ├── test_rate_limit.py
│   └── test_transformers.py
└── utils/
    └── logger.py           # Logging configuration
```

## Request flow

1. `main.py` defines the routes and validates requests with the schemas in `schemas.py`.
2. `auth.py` and `rate_limit.py` enforce access rules and request limits.
3. The relevant module in `scripts/` runs inference, updates labels, or manages model artifacts.
4. `core/database.py` handles persistence in SQL. Model outputs and evaluation results are stored separately where applicable.

Single-customer and batch prediction use the same preprocessing/model pipeline. The model loader caches the loaded artifact so it does not have to be deserialized for every request.

## Main modules

| File | Responsibility |
| --- | --- |
| `main.py` | API routes, startup setup, and integration of the service modules |
| `auth.py` | API-key verification and role-based authorization |
| `rate_limit.py` | Request throttling |
| `schemas.py` | Input validation and response models |
| `core/database.py` | Database initialization and connections |
| `scripts/predict.py` | Prediction for one customer |
| `scripts/predict_batch.py` | Predictions for multiple customers |
| `scripts/put_lbl.py` | Ground-truth labels, lists, and aggregate statistics |
| `scripts/model_manager.py` | Listing and managing available model artifacts |
| `scripts/retrain.py` | Retraining from newly labeled and existing data |
| `scripts/evaluate_model.py` | Testing and comparing model results |
| `scripts/transformers.py` | Data cleaning and feature preparation |

## API and dashboard data

The hosted dashboard reads the following endpoints:

| Method | Endpoint | Used for |
| --- | --- | --- |
| `GET` | `/label/stats` | Customer and labeling counts |
| `GET` | `/label/unlabeled/list` | Predictions and risk analysis |
| `GET` | `/label/labeled/list` | Actual churn outcomes |
| `GET` | `/models/full_churn_pipeline_cloud.pkl/metrics` | Saved model evaluation metrics |

The API also exposes prediction, labeling, retraining, and administration routes. Check the [live OpenAPI documentation](https://churn-api.greencat1.tech/docs) for the actual request schemas and permissions.

## Data and model artifacts

- `data/DB/churn.db` stores application data, including API keys and customer records.
- `models/` contains serialized pipelines. The `*_cloud.pkl` artifacts are used by the deployed setup described in the project documentation.
- `metrics/` stores evaluation outputs associated with model files.
- `logs/` contains application logs, when file logging is enabled.

The database, API keys, logs, and serialized models need different handling in development and deployment. Do not commit real customer information or operational secrets. Treat pickle/cloudpickle models as trusted artifacts only.

## Tests

From the project root, with the dependencies installed:

```bash
python -m pytest app/tests -q
```

Tests cover authentication, API integration, rate limiting, and preprocessing. Coverage figures should be reported from a current test run rather than hard-coded in the README.

For setup instructions, deployed links, and the model results, see the [project README](../README.md).
