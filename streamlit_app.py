"""
Appliances Energy Predictor - Streamlit web app (Lab Task 4, Question 3)

Loads the saved ANN and the saved preprocessing objects, validates the user's
input, applies the SAME preprocessing as training and shows the prediction.

Run locally:   streamlit run streamlit_app.py
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Student details (edit the registration number here, it is used in the footer)
# ----------------------------------------------------------------------------
STUDENT = {
    "name": "Abu Huzaifa Sabir",
    "reg_no": "ENTER-REG-NO",
    "section": "BSAI-5A",
    "task": "Lab Task 4",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

st.set_page_config(page_title="Appliances Energy Predictor", page_icon="⚡", layout="wide")

# Friendly names and units for the model inputs (from the dataset description)
LABELS = {
    "lights": "Lights energy use (Wh)",
    "T1": "Kitchen temperature (°C)", "RH_1": "Kitchen humidity (%)",
    "T2": "Living room temperature (°C)", "RH_2": "Living room humidity (%)",
    "T3": "Laundry room temperature (°C)", "RH_3": "Laundry room humidity (%)",
    "T4": "Office temperature (°C)", "RH_4": "Office humidity (%)",
    "T5": "Bathroom temperature (°C)", "RH_5": "Bathroom humidity (%)",
    "T6": "Outside (north side) temperature (°C)", "RH_6": "Outside (north side) humidity (%)",
    "T7": "Ironing room temperature (°C)", "RH_7": "Ironing room humidity (%)",
    "T8": "Teenager room temperature (°C)", "RH_8": "Teenager room humidity (%)",
    "T9": "Parents room temperature (°C)", "RH_9": "Parents room humidity (%)",
    "T_out": "Outside temperature, weather station (°C)",
    "Press_mm_hg": "Pressure (mm Hg)",
    "RH_out": "Outside humidity (%)",
    "Windspeed": "Wind speed (m/s)",
    "Visibility": "Visibility (km)",
    "Tdewpoint": "Dew point (°C)",
}

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]

GROUPS = [
    ("Lights", ["lights"]),
    ("Indoor temperatures", ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"]),
    ("Indoor humidity", ["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"]),
    ("Outdoor conditions", ["T6", "RH_6", "T_out", "RH_out", "Press_mm_hg", "Windspeed", "Visibility", "Tdewpoint"]),
]


# ----------------------------------------------------------------------------
# Loading the saved model and preprocessing objects
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_resources():
    with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
        meta = json.load(f)
    preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.pkl"))
    y_scaler = joblib.load(os.path.join(MODEL_DIR, "target_scaler.pkl"))

    # Preferred: the saved Keras model (needs TensorFlow, e.g. when running locally).
    # Fallback: the same trained weights evaluated with NumPy, so the deployed app
    # does not need to install TensorFlow. Both give the same predictions.
    try:
        from tensorflow import keras
        keras_model = keras.models.load_model(os.path.join(MODEL_DIR, "energy_ann.keras"))

        def predict_scaled(x):
            return keras_model.predict(x, verbose=0).ravel()

        engine = "Keras (TensorFlow)"
    except Exception:
        params = np.load(os.path.join(MODEL_DIR, "model_params.npz"))
        acts = meta["layer_activations"]
        n_layers = len(acts)
        weights = [(params["W%d" % i], params["b%d" % i]) for i in range(n_layers)]
        funcs = {
            "relu": lambda z: np.maximum(0, z),
            "tanh": np.tanh,
            "sigmoid": lambda z: 1 / (1 + np.exp(-z)),
            "linear": lambda z: z,
        }

        def predict_scaled(x):
            a = x
            for (w, b), act in zip(weights, acts):
                a = funcs[act](a @ w + b)
            return a.ravel()

        engine = "NumPy (saved weights)"

    return meta, preprocessor, y_scaler, predict_scaled, engine


meta, preprocessor, y_scaler, predict_scaled, engine = load_resources()
NUMERIC = meta["numeric_features"]
FEATURES = NUMERIC + meta["categorical_features"]  # same column order as training
DAY_NAMES = meta["day_names"]
STATS = meta["target_stats"]


def allowed_range(col):
    """Training range widened by 10 percent, used to reject unrealistic input."""
    lo, hi = meta["ranges"][col]
    span = hi - lo
    lo, hi = lo - 0.1 * span, hi + 0.1 * span
    if col.startswith("RH"):
        lo, hi = max(lo, 0.0), min(hi, 100.0)
    if meta["ranges"][col][0] >= 0:
        lo = max(lo, 0.0)
    return lo, hi


def predict_wh(values):
    """Same steps as training: DataFrame in training column order -> scaler/encoder -> ANN -> Wh."""
    row = pd.DataFrame([values], columns=FEATURES)
    processed = preprocessor.transform(row)
    scaled = predict_scaled(processed)
    wh = y_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()[0]
    return max(float(wh), 0.0)


# ----------------------------------------------------------------------------
# Session-state helpers for the sample / clear buttons
# ----------------------------------------------------------------------------
def widget_key(col):
    return "in_" + col


def fill_sample(which):
    sample = meta["samples"][which]["row"]
    for col in NUMERIC:
        if col in ("hour", "month"):
            continue
        st.session_state[widget_key(col)] = float(sample[col])
    st.session_state["in_hour"] = int(sample["hour"])
    st.session_state["in_month"] = MONTH_NAMES[int(sample["month"]) - 1]
    st.session_state["in_day"] = sample["day_of_week"]


def clear_form():
    for col in NUMERIC:
        if col not in ("hour", "month"):
            st.session_state[widget_key(col)] = None
    st.session_state["in_hour"] = None
    st.session_state["in_month"] = None
    st.session_state["in_day"] = None


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def home_page():
    st.title("⚡ Appliances Energy Predictor")
    st.write(
        "This app uses an **Artificial Neural Network (ANN)** trained on the Appliances Energy "
        "Prediction dataset to estimate how much energy the appliances in a house will use "
        "during a 10-minute interval."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Task type", "Regression")
    c2.metric("Predicts", "Appliance energy (Wh)")
    c3.metric("Input features", len(FEATURES))

    st.subheader("About the model")
    st.markdown(
        "- **Architecture:** input layer → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, linear)\n"
        "- **Training:** Adam optimizer, mean squared error loss, early stopping\n"
        "- **Preprocessing:** median imputation, standard scaling of numeric features, "
        "one-hot encoding of the day of the week\n"
        "- **Inputs:** indoor temperature and humidity of 9 locations, outdoor weather, lights energy, "
        "and the hour, month and day of the week"
    )
    m = meta["test_metrics"]
    st.subheader("Test-set performance")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", "%.1f Wh" % m["MAE"])
    c2.metric("RMSE", "%.1f Wh" % m["RMSE"])
    c3.metric("R²", "%.3f" % m["R2"])
    st.caption(
        "Energy use of appliances is noisy (it depends on what people do in the house), "
        "so the predictions are estimates, not exact values."
    )
    st.info("Open **Predict** in the sidebar to enter values and get a prediction.")


def predict_page():
    st.title("Predict appliance energy use")
    st.write("Fill in **all** the fields, or load a sample row to try the app.")

    b1, b2, b3 = st.columns(3)
    low = meta["samples"]["low"]["actual"]
    high = meta["samples"]["high"]["actual"]
    b1.button("Load low-usage sample (actual %.0f Wh)" % low, on_click=fill_sample, args=("low",), use_container_width=True)
    b2.button("Load high-usage sample (actual %.0f Wh)" % high, on_click=fill_sample, args=("high",), use_container_width=True)
    b3.button("Clear all", on_click=clear_form, use_container_width=True)

    values = {}
    with st.form("predict_form"):
        st.subheader("Time")
        t1, t2, t3 = st.columns(3)
        values["hour"] = t1.number_input("Hour of day (0-23)", value=None, step=1, key="in_hour", placeholder="e.g. 18")
        month_name = t2.selectbox("Month", MONTH_NAMES, index=None, key="in_month", placeholder="Choose a month")
        values["day_of_week"] = t3.selectbox("Day of week", DAY_NAMES, index=None, key="in_day", placeholder="Choose a day")

        for title, cols in GROUPS:
            st.subheader(title)
            grid = st.columns(4)
            for i, col in enumerate(cols):
                values[col] = grid[i % 4].number_input(
                    LABELS[col], value=None, key=widget_key(col), placeholder="e.g. %.1f" % meta["defaults"][col],
                    format="%.2f", step=None,
                )
        submitted = st.form_submit_button("Predict", type="primary")

    if not submitted:
        return

    # ---- validation with clear error messages -------------------------------
    errors = []
    if month_name is None:
        errors.append("Month is required. Please choose a month.")
    values["month"] = (MONTH_NAMES.index(month_name) + 1) if month_name else None

    if values["day_of_week"] is None:
        errors.append("Day of week is required. Please choose a day.")

    if values["hour"] is None:
        errors.append("Hour of day is required and cannot be empty.")
    elif not 0 <= values["hour"] <= 23:
        errors.append("Hour of day must be between 0 and 23 (you entered %s)." % values["hour"])

    for col in NUMERIC:
        if col in ("hour", "month"):
            continue
        v = values[col]
        if v is None:
            errors.append("%s is required and cannot be empty." % LABELS[col])
            continue
        if not np.isfinite(v):
            errors.append("%s must be a finite number." % LABELS[col])
            continue
        lo, hi = allowed_range(col)
        if not lo <= v <= hi:
            errors.append("%s must be between %.1f and %.1f (you entered %s)." % (LABELS[col], lo, hi, v))

    if errors:
        st.error("Please fix the following before predicting:")
        for e in errors:
            st.markdown("- " + e)
        return

    # ---- prediction -----------------------------------------------------------
    prediction = predict_wh(values)

    st.success("Prediction complete")
    r1, r2 = st.columns([1, 2])
    r1.metric("Predicted appliance energy use", "%.1f Wh" % prediction)
    if prediction < STATS["q1"]:
        level = "lower than usual"
    elif prediction > STATS["q3"]:
        level = "higher than usual"
    else:
        level = "typical"
    r2.markdown(
        "**This is %s** compared with the dataset (median %.0f Wh, middle 50%% of readings between %.0f and %.0f Wh).\n\n"
        "On the test set the model's average error was about **%.0f Wh**, so treat the result as an estimate."
        % (level, STATS["median"], STATS["q1"], STATS["q3"], meta["test_metrics"]["MAE"])
    )


# ----------------------------------------------------------------------------
# Navigation and footer
# ----------------------------------------------------------------------------
page = st.sidebar.radio("Navigation", ["Home", "Predict"])
st.sidebar.caption("Inference engine: " + engine)

if page == "Home":
    home_page()
else:
    predict_page()

st.divider()
st.caption(
    "%(name)s | %(reg_no)s | %(section)s | %(task)s" % STUDENT
)
