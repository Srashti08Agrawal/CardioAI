import pandas as pd
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="CardioAI",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ CardioAI")
st.subheader("Intelligent Heart Disease & Arrhythmia Prediction System")

# FastAPI URL - define BEFORE using it
API_URL = "http://127.0.0.1:8000"

# =====================================
# DASHBOARD SUMMARY
# =====================================

st.divider()
st.header("CardioAI Dashboard")

try:
    response = requests.get(
        f"{API_URL}/predictions",
        timeout=10
    )

    response.raise_for_status()

    dashboard_data = response.json()
    dashboard_predictions = dashboard_data["predictions"]

    total_predictions = len(dashboard_predictions)

    heart_disease_count = sum(
        1 for record in dashboard_predictions
        if record["model_type"] == "heart_disease"
    )

    ecg_count = sum(
        1 for record in dashboard_predictions
        if record["model_type"] == "ecg_arrhythmia"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Predictions",
        total_predictions
    )

    col2.metric(
        "Heart Disease Tests",
        heart_disease_count
    )

    col3.metric(
        "ECG Tests",
        ecg_count
    )


    st.subheader("Prediction Distribution")

    chart_data = {
        "Model": ["Heart Disease", "ECG Arrhythmia"],
        "Total Predictions": [
            heart_disease_count,
            ecg_count
        ]
    }

    import pandas as pd

    chart_df = pd.DataFrame(chart_data)

    st.bar_chart(
        chart_df,
        x="Model",
        y="Total Predictions"
    )

except requests.exceptions.RequestException:
    st.warning("Unable to load dashboard statistics. Check whether FastAPI is running.")


st.markdown("---")

# FastAPI URL
API_URL = "http://127.0.0.1:8000"

st.header("Heart Disease Prediction")
st.write("Enter the patient's health attributes below.")

with st.form("heart_disease_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=1, max_value=120, value=55)
        sex = st.selectbox("Sex", [0, 1])
        cp = st.selectbox("Chest Pain Type (cp)", [1, 2, 3, 4])
        trestbps = st.number_input("Resting Blood Pressure", value=140)
        chol = st.number_input("Cholesterol", value=250)

    with col2:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
        restecg = st.selectbox("Resting ECG", [0, 1, 2])
        thalach = st.number_input("Maximum Heart Rate", value=150)
        exang = st.selectbox("Exercise Induced Angina", [0, 1])

    with col3:
        oldpeak = st.number_input("Oldpeak", min_value=0.0, value=1.0)
        slope = st.selectbox("Slope", [1, 2, 3])
        ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3])
        thal = st.selectbox("Thal", [3, 6, 7])

    submitted = st.form_submit_button("Predict Heart Disease")

    if submitted:

        input_data = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }

        try:
            response = requests.post(
                f"{API_URL}/predict/heart-disease",
                json=input_data,
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()

                st.subheader("Prediction Result")

                if result["prediction"] == 1:
                    st.error(result["result"])
                else:
                    st.success(result["result"])

                st.write(
                    f"Model Confidence: {result['probability'] * 100:.2f}%"
                )

            else:
                st.error(f"API Error: {response.text}")

        except requests.exceptions.RequestException as e:
            st.error(f"Could not connect to FastAPI: {e}")

st.markdown("---")

st.header("ECG Arrhythmia Detection")
ecg_samples =[
    -0.32499998807907104, -0.32499998807907104, -0.3199999928474426, -0.32499998807907104, -0.33000001311302185, -0.3449999988079071, -0.32499998807907104, -0.32499998807907104, -0.32499998807907104, -0.3199999928474426, -0.32499998807907104, -0.33000001311302185, -0.33500000834465027, -0.3050000071525574, -0.3100000023841858, -0.29499998688697815, -0.2849999964237213, -0.28999999165534973, -0.24500000476837158, -0.23000000417232513, -0.20999999344348907, -0.23000000417232513, -0.24500000476837158, -0.24500000476837158, -0.22499999403953552, -0.1899999976158142, -0.1550000011920929, -0.14499999582767487, -0.15000000596046448, -0.1550000011920929, -0.15000000596046448, -0.14000000059604645, -0.12999999523162842, -0.11999999731779099, -0.125, -0.14000000059604645, -0.14499999582767487, -0.15000000596046448, -0.1550000011920929, -0.15000000596046448, -0.17499999701976776, -0.20000000298023224, -0.23999999463558197, -0.2800000011920929, -0.32499998807907104, -0.36000001430511475, -0.3799999952316284, -0.38999998569488525, -0.3799999952316284, -0.3799999952316284, -0.3700000047683716, -0.3799999952316284, -0.39500001072883606, -0.41499999165534973, -0.39500001072883606, -0.39500001072883606, -0.3799999952316284, -0.3700000047683716, -0.375, -0.38999998569488525, -0.38499999046325684, -0.3799999952316284, -0.36500000953674316, -0.375, -0.3700000047683716, -0.4000000059604645, -0.38499999046325684, -0.3700000047683716, -0.375, -0.3700000047683716, -0.3700000047683716, -0.36000001430511475, -0.35499998927116394, -0.35499998927116394, -0.36500000953674316, -0.3700000047683716, -0.3700000047683716, -0.35499998927116394, -0.30000001192092896, -0.20999999344348907, -0.08500000089406967, 0.05000000074505806, 0.23499999940395355, 0.4000000059604645, 0.5899999737739563, 0.7749999761581421, 0.9150000214576721, 1.024999976158142, 1.100000023841858, 1.159999966621399, 1.1799999475479126, 1.090000033378601, 0.9599999785423279, 0.824999988079071, 0.7099999785423279, 0.574999988079071, 0.4099999964237213, 0.2549999952316284, 0.14499999582767487, 0.0949999988079071, 0.004999999888241291, -0.10499999672174454, -0.19499999284744263, -0.24500000476837158, -0.2849999964237213, -0.32499998807907104, -0.375, -0.4300000071525574, -0.4699999988079071, -0.4950000047683716, -0.5049999952316284, -0.5199999809265137, -0.550000011920929, -0.5600000023841858, -0.550000011920929, -0.5400000214576721, -0.5199999809265137, -0.5400000214576721, -0.5400000214576721, -0.550000011920929, -0.5450000166893005, -0.5299999713897705, -0.5149999856948853, -0.5299999713897705, -0.5299999713897705, -0.5350000262260437, -0.5450000166893005, -0.5249999761581421, -0.5149999856948853, -0.5099999904632568, -0.5249999761581421, -0.5350000262260437, -0.5199999809265137, -0.5099999904632568, -0.5049999952316284, -0.5099999904632568, -0.5249999761581421, -0.5350000262260437, -0.5350000262260437, -0.5149999856948853, -0.5099999904632568, -0.5149999856948853, -0.5199999809265137, -0.5299999713897705, -0.5450000166893005, -0.5350000262260437, -0.5249999761581421, -0.5149999856948853, -0.5299999713897705, -0.5350000262260437, -0.5299999713897705, -0.5149999856948853, -0.5199999809265137, -0.5299999713897705, -0.5249999761581421, -0.5149999856948853, -0.5199999809265137, -0.4950000047683716, -0.47999998927116394, -0.49000000953674316, -0.48500001430511475, -0.4950000047683716, -0.4699999988079071, -0.4699999988079071, -0.44999998807907104, -0.4449999928474426, -0.4300000071525574, -0.4350000023841858, -0.41999998688697815, -0.4000000059604645, -0.375, -0.3700000047683716, -0.36000001430511475, -0.3499999940395355, -0.33000001311302185, -0.30000001192092896, -0.25999999046325684, -0.25, -0.23999999463558197, -0.23499999940395355
]

st.write("Total ECG samples:", len(ecg_samples))

ecg_text = st.text_area(
    "ECG Signal (180 comma-separated values)",
    value=", ".join(map(str, ecg_samples)),
    height=150
)
if st.button("Predict ECG Arrhythmia"):

    try:
        # Convert pasted values into a list of floats
        cleaned_text = ecg_text.strip().strip("[]")
        ecg_samples = [
            float(value.strip())
            for value in cleaned_text.split(",")
            if value.strip()
        ]

        if len(ecg_samples) != 180:
            st.error(
                f"Expected exactly 180 values, but received {len(ecg_samples)}."
            )

        else:
            response = requests.post(
                f"{API_URL}/predict/ecg",
                json={"ecg_samples": ecg_samples},
                timeout=30
            )

            if response.status_code == 200:
                result = response.json()

                st.subheader("ECG Prediction Result")

                st.success(
                    f"Predicted Heartbeat Class: {result['predicted_class']}"
                )

                st.write(
                    f"Model Confidence: {result['confidence'] * 100:.2f}%"
                )

                st.info(
                    "N = Normal, S = Supraventricular ectopic, "
                    "V = Ventricular ectopic, F = Fusion, Q = Unknown"
                )

            else:
                st.error(f"API Error: {response.text}")

    except ValueError:
        st.error("Please enter valid numerical ECG values.")

    except requests.exceptions.RequestException as e:
        st.error(f"Could not connect to FastAPI: {e}")


st.caption(
    "CardioAI is an educational project. Predictions are not medical diagnoses."
)


        

# =====================================
# PREDICTION HISTORY
# =====================================

st.divider()
st.header("Prediction History")

if st.button("Load / Refresh Prediction History"):

    try:
        response = requests.get(
            f"{API_URL}/predictions",
            timeout=10
        )

        response.raise_for_status()

        history_data = response.json()
        predictions = history_data["predictions"]

        if predictions:

            filter_option = st.selectbox(
                "Filter predictions by model",
                [
                    "All Predictions",
                    "Heart Disease",
                    "ECG Arrhythmia"
                ]
            )

            if filter_option == "Heart Disease":
                filtered_predictions = [
                    record for record in predictions
                    if record["model_type"] == "heart_disease"
                ]

            elif filter_option == "ECG Arrhythmia":
                filtered_predictions = [
                    record for record in predictions
                    if record["model_type"] == "ecg_arrhythmia"
                ]

            else:
                filtered_predictions = predictions

            history_rows = []

            for record in filtered_predictions:
                history_rows.append({
                    "ID": record["id"],
                    "Model Type": record["model_type"],
                    "Prediction": record["prediction"],
                    "Confidence": record["confidence"],
                    "Model Name": record["model_name"],
                    "Created At": record["created_at"]
                })

            st.success(
                f"Showing {len(filtered_predictions)} predictions"
            )

            st.dataframe(
                history_rows,
                use_container_width=True
            )

        else:
            st.info("No prediction history found.")

    except requests.exceptions.RequestException as e:
        st.error(f"Could not fetch prediction history: {e}")

    except Exception as e:
        st.error(f"Something went wrong: {e}")

