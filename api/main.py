from api.database import get_connection, save_prediction

from psycopg2.extras import RealDictCursor
from fastapi import FastAPI, HTTPException

from api.schemas import HeartDiseaseRequest, ECGRequest
from api.predictor import (
    predict_heart_disease,
    predict_ecg
)


# Create FastAPI application
app = FastAPI(
    title="CardioAI API",
    description="Heart Disease Prediction and ECG Arrhythmia Detection",
    version="1.0.0"
)


# --------------------------------------------------
# 1. Health Check Endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "API is running",
        "project": "CardioAI"
    }


# --------------------------------------------------
# 2. Heart Disease Prediction Endpoint
# --------------------------------------------------


@app.post("/predict/heart-disease")
def heart_disease_prediction(request: HeartDiseaseRequest):

    try:
        # Step 1: Convert request into dictionary
        features = request.dict()

        # Step 2: Generate prediction
        result = predict_heart_disease(features)

        # Step 3: Save prediction in PostgreSQL
        record_id = save_prediction(
            model_type="heart_disease",
            input_data=features,
            prediction=result["prediction"],
            confidence=result.get("probability"),
            model_name="heart_disease_model"
        )

        # Step 4: Add database record ID to API response
        result["record_id"] = record_id

        # Step 5: Return result to frontend
        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )



# --------------------------------------------------
# 3. ECG Arrhythmia Prediction Endpoint
# --------------------------------------------------


@app.post("/predict/ecg")
def ecg_prediction(request: ECGRequest):

    try:
        # Step 1: Validate ECG samples
        if len(request.ecg_samples) != 180:
            raise HTTPException(
                status_code=400,
                detail="Exactly 180 ECG samples are required."
            )

        # Step 2: Generate ECG prediction
        result = predict_ecg(request.ecg_samples)

        # Step 3: Save prediction in PostgreSQL
        record_id = save_prediction(
            model_type="ecg_arrhythmia",
            input_data={
                "ecg_samples": request.ecg_samples
            },
            prediction=result["predicted_class"],
            confidence=result.get("confidence"),
            model_name="ecg_arrhythmia_model"
        )

        # Step 4: Add database record ID
        result["record_id"] = record_id

        # Step 5: Return result
        return result

    except HTTPException:
        raise

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@app.get("/predictions")
def get_predictions():
    connection = None

    try:
        connection = get_connection()

        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("""
                SELECT
                    id,
                    model_type,
                    input_data,
                    prediction,
                    confidence,
                    model_name,
                    created_at
                FROM prediction_records
                ORDER BY created_at DESC
                LIMIT 100;
            """)

            records = cursor.fetchall()

        return {
            "count": len(records),
            "predictions": records
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if connection is not None:
            connection.close()

