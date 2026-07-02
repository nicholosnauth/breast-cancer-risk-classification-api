# breast-cancer-risk-classification-api
# Breast Cancer Risk Classification API

A machine learning model deployment project. Trains a breast cancer risk classifier on the Wisconsin Diagnostic Breast Cancer dataset, serves it through a FastAPI REST API, containerizes it with Docker, and deploys it to Google Cloud Run.

**Live endpoint:** https://breast-cancer-api-756035774790.us-central1.run.app

## Project structure

```
.
├── nick_nauth_ml.ipynb   # Data exploration, preprocessing, model training and evaluation
├── main.py               # FastAPI application
├── model.pkl             # Trained Logistic Regression model
├── scaler.pkl            # Fitted StandardScaler
├── requirements.txt      # Python dependencies
├── Dockerfile            # Container definition
└── README.md
```

## Model

Two models were trained and compared on the dataset (30 numeric features, 569 samples, binary target: benign/malignant):

| Metric      | Logistic Regression | Random Forest |
|-------------|----------------------|----------------|
| Accuracy    | 0.9737               | 0.9649         |
| Precision   | 0.9722               | 0.9589         |
| Recall      | 0.9859               | 0.9859         |
| F1-score    | 0.9790               | 0.9722         |
| ROC-AUC     | 0.9974               | 0.9953         |

Logistic Regression was selected for deployment.

## Running locally

### 1. Set up the environment

```bash
pip install -r requirements.txt
```

### 2. Run the API

```bash
uvicorn main:app --reload
```

Visit `http://127.0.0.1:8000/docs` for the interactive Swagger UI.

### 3. Run with Docker

```bash
docker build -t breast-cancer-api .
docker run -p 8000:8000 breast-cancer-api
```

## API usage

**Endpoint:** `POST /predict`

**Headers:**
- `Content-Type: application/json`
- `x-api-key: your-secret-key-here`

**Body:**
```json
{
  "features": [12.47, 18.6, 81.09, 481.9, 0.09965, 0.1058, 0.08005, 0.03821, 0.1925, 0.06373, 0.3961, 1.044, 2.497, 30.29, 0.006953, 0.01911, 0.02701, 0.01037, 0.01782, 0.003586, 14.97, 24.64, 96.05, 677.9, 0.1426, 0.2378, 0.2671, 0.1015, 0.3014, 0.0875]
}
```

`features` must contain exactly 30 numeric values, in the same order as the original dataset's feature columns.

**Response:**
```json
{
  "prediction": "benign",
  "probability_benign": 0.8864097500974695
}
```

### Example request

```bash
curl -X POST "https://breast-cancer-api-756035774790.us-central1.run.app/predict" \
  -H "Content-Type: application/json" \
  -H "x-api-key: your-secret-key-here" \
  -d '{"features": [12.47, 18.6, 81.09, 481.9, 0.09965, 0.1058, 0.08005, 0.03821, 0.1925, 0.06373, 0.3961, 1.044, 2.497, 30.29, 0.006953, 0.01911, 0.02701, 0.01037, 0.01782, 0.003586, 14.97, 24.64, 96.05, 677.9, 0.1426, 0.2378, 0.2671, 0.1015, 0.3014, 0.0875]}'
```

## Deployment

Deployed to Google Cloud Run directly from source:

```bash
gcloud run deploy breast-cancer-api --source . --region us-central1 --allow-unauthenticated
```

Cloud Run builds the Docker image via Cloud Build, pushes it to Artifact Registry, and serves it behind a managed HTTPS endpoint. The application reads the `PORT` environment variable at runtime (defaulting to 8080) rather than hardcoding a fixed port, since Cloud Run assigns the listening port dynamically.

## Notes

- The model and scaler are loaded once at application startup, not per-request.
- The `x-api-key` value in the examples above is a placeholder used during development. Replace `API_KEY` in `main.py` with a real secret before using this in any public-facing context, and avoid committing real keys to source control.
