
from api.database import save_prediction

test_input = {
    "age": 55,
    "sex": 1,
    "cp": 2,
    "chol": 250
}

try:
    record_id = save_prediction(
        model_type="heart_disease",
        input_data=test_input,
        prediction=1,
        confidence=0.92,
        model_name="heart_disease_model"
    )

    print("Prediction saved successfully!")
    print("Record ID:", record_id)

except Exception as e:
    print("Error saving prediction:", e)
