from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


FEATURE_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type_H",
    "Type_L",
    "Type_M",
]

MODEL_DIR = Path(__file__).resolve().parents[1] / "src" / "models"


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_DIR / "random_forest_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    return model, scaler


st.set_page_config(page_title="Predictive Maintenance")
st.title("Predictive Maintenance")
st.write(
    "Estimate machine failure risk from operating conditions using the trained "
    "Random Forest model."
)

with st.form("machine_inputs"):
    machine_type = st.selectbox("Machine type", ["L", "M", "H"])
    air_temp, process_temp = st.columns(2)
    with air_temp:
        air_temperature = st.number_input(
            "Air temperature (K)", min_value=0.0, value=298.1, step=0.1
        )
    with process_temp:
        process_temperature = st.number_input(
            "Process temperature (K)", min_value=0.0, value=308.6, step=0.1
        )

    rotational_speed, torque, tool_wear = st.columns(3)
    with rotational_speed:
        speed = st.number_input(
            "Rotational speed (rpm)", min_value=0, value=1551, step=1
        )
    with torque:
        torque_value = st.number_input(
            "Torque (Nm)", min_value=0.0, value=42.8, step=0.1
        )
    with tool_wear:
        wear = st.number_input("Tool wear (min)", min_value=0, value=0, step=1)

    submitted = st.form_submit_button("Predict failure risk", type="primary")

if submitted:
    model, scaler = load_model()
    machine_type_values = {
        "Type_H": int(machine_type == "H"),
        "Type_L": int(machine_type == "L"),
        "Type_M": int(machine_type == "M"),
    }
    input_data = pd.DataFrame(
        [
            {
                "Air temperature [K]": air_temperature,
                "Process temperature [K]": process_temperature,
                "Rotational speed [rpm]": speed,
                "Torque [Nm]": torque_value,
                "Tool wear [min]": wear,
                **machine_type_values,
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    scaled_input = scaler.transform(input_data)
    prediction = int(model.predict(scaled_input)[0])
    failure_class_index = list(model.classes_).index(1)
    failure_probability = float(
        model.predict_proba(scaled_input)[0][failure_class_index]
    )

    st.metric("Estimated failure probability", f"{failure_probability:.1%}")
    if prediction == 1:
        st.error("The model predicts a machine failure.")
    else:
        st.success("The model predicts normal operation.")
    st.caption(
        "This is a model estimate, not a guarantee. Use it alongside "
        "maintenance procedures and other machine diagnostics."
    )