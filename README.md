# CardioAI

CardioAI is a machine learning project that classifies heart disease from 13 tabular features and classifies individual heartbeats from 180-sample ECG windows. A Streamlit interface sends prediction requests to FastAPI, and PostgreSQL stores the results for the prediction history dashboard.

## Datasets

| Dataset | Use in CardioAI | Notebook input |
| --- | --- | --- |
| [UCI Heart Disease — Cleveland subset](https://archive.ics.uci.edu/dataset/45/heart%2Bdisease) | Training and evaluating the heart disease classifier | [`dataset/heart_disease/processed.cleveland.data`](dataset/heart_disease/processed.cleveland.data) is included |
| [PhysioNet MIT-BIH Arrhythmia Database v1.0.0](https://physionet.org/content/mitdb/1.0.0/) | Extracting labeled heartbeat windows and training the ECG CNN | Download the WFDB recordings and annotations into `dataset/ecg_arrhythmia/` |

Both notebooks are in [`notebooks/`](notebooks/). The API loads saved models from [`models/`](models/) and can run inference without downloading the training data.

## Run locally

From the repository root, install the application dependencies in a Python virtual environment.

```bash
python -m pip install fastapi uvicorn python-dotenv psycopg2-binary joblib numpy pandas scikit-learn tensorflow streamlit requests
```

Create a PostgreSQL database and add its connection settings to a local `.env` file in the repository root.

```dotenv
DB_HOST=127.0.0.1
DB_PORT=5432
DB_NAME=cardioai
DB_USER=your_postgres_user
DB_PASSWORD=your_postgres_password
```

Run this SQL in the database to enable prediction storage and history.

```sql
CREATE TABLE IF NOT EXISTS prediction_records (
    id BIGSERIAL PRIMARY KEY,
    model_type TEXT NOT NULL,
    input_data JSONB NOT NULL,
    prediction TEXT NOT NULL,
    confidence DOUBLE PRECISION,
    model_name TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
```

Start the API and the interface in separate terminals from the repository root.

```bash
python -m uvicorn api.main:app --reload
```

```bash
python -m streamlit run frontend/app.py
```

Open [the Streamlit app](http://localhost:8501) or [the interactive API docs](http://127.0.0.1:8000/docs).

## API endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Check that the API is running |
| `POST /predict/heart-disease` | Classify a record using 13 input features |
| `POST /predict/ecg` | Classify an ECG window containing exactly 180 finite numeric samples |
| `GET /predictions` | Retrieve up to 100 recent predictions |
