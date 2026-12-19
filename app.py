"""
Appliances Energy Predictor - Flask web application (Lab Task 4, Question 3)

Loads the saved ANN and the saved preprocessing objects, validates the form input,
applies the SAME preprocessing as training, and shows the prediction.

Run locally:   python app.py        then open http://127.0.0.1:5000
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

# ----------------------------------------------------------------------------
# Student details (edit the registration number here, it appears in the footer)
# ----------------------------------------------------------------------------
STUDENT = "Abu Huzaifa Sabir | ENTER-REG-NO | BSAI-5A | Lab Task 4"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

app = Flask(__name__)

# ----------------------------------------------------------------------------
# Load the saved model and preprocessing objects
# ----------------------------------------------------------------------------
with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
    META = json.load(f)

preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.pkl"))  # imputer + scaler + one-hot encoder
y_scaler = joblib.load(os.path.join(MODEL_DIR, "target_scaler.pkl"))     # converts predictions back to Wh

# Preferred: the saved Keras model (needs TensorFlow, e.g. on your own computer).
# Fallback: the same trained weights evaluated with NumPy, so the deployed app does
# not need TensorFlow. Both give the same predictions.
try:
    from tensorflow import keras

    _keras_model = keras.models.load_model(os.path.join(MODEL_DIR, "energy_ann.keras"))

    def predict_scaled(x):
        return _keras_model.predict(x, verbose=0).ravel()

    ENGINE = "Keras (TensorFlow)"
except Exception:
    _params = np.load(os.path.join(MODEL_DIR, "model_params.npz"))
    _acts = META["layer_activations"]
    _weights = [(_params["W%d" % i], _params["b%d" % i]) for i in range(len(_acts))]
    _funcs = {
        "relu": lambda z: np.maximum(0, z),
        "tanh": np.tanh,
        "sigmoid": lambda z: 1 / (1 + np.exp(-z)),
        "linear": lambda z: z,
    }

    def predict_scaled(x):
        a = x
        for (w, b), act in zip(_weights, _acts):
            a = _funcs[act](a @ w + b)
        return a.ravel()

    ENGINE = "NumPy (saved weights)"

NUMERIC = META["numeric_features"]
FEATURES = NUMERIC + META["categorical_features"]  # same column order as training
DAY_NAMES = META["day_names"]
STATS = META["target_stats"]

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]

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

GROUPS = [
    ("Lights", ["lights"]),
    ("Indoor temperatures", ["T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"]),
    ("Indoor humidity", ["RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_7", "RH_8", "RH_9"]),
    ("Outdoor conditions", ["T6", "RH_6", "T_out", "RH_out", "Press_mm_hg", "Windspeed", "Visibility", "Tdewpoint"]),
]
GROUPS_WITH_LABELS = [(title, [(c, LABELS[c], META["defaults"][c]) for c in cols]) for title, cols in GROUPS]


def sample_for_form(which):
    """A real test-set row, converted into the values the HTML form uses."""
    row = dict(META["samples"][which]["row"])
    row["month"] = MONTH_NAMES[int(row["month"]) - 1]
    return row


SAMPLES = {"low": sample_for_form("low"), "high": sample_for_form("high")}
SAMPLE_ACTUAL = {k: META["samples"][k]["actual"] for k in ("low", "high")}


@app.context_processor
def inject_globals():
    return {"student": STUDENT}


# ----------------------------------------------------------------------------
# Validation and prediction
# ----------------------------------------------------------------------------
def allowed_range(col):
    """Training range widened by 10 percent, used to reject unrealistic input."""
    lo, hi = META["ranges"][col]
    span = hi - lo
    lo, hi = lo - 0.1 * span, hi + 0.1 * span
    if col.startswith("RH"):
        lo, hi = max(lo, 0.0), min(hi, 100.0)
    if META["ranges"][col][0] >= 0:
        lo = max(lo, 0.0)
    return lo, hi


def validate_form(form):
    """Return (values_in_training_order, error_messages)."""
    values, errors = {}, []

    # hour (whole number 0-23)
    raw = form.get("hour", "").strip()
    if raw == "":
        errors.append("Hour of day is required and cannot be empty.")
    else:
        try:
            hour = float(raw)
            if not np.isfinite(hour) or not hour.is_integer() or not 0 <= hour <= 23:
                raise ValueError
            values["hour"] = int(hour)
        except ValueError:
            errors.append("Hour of day must be a whole number from 0 to 23 (you entered '%s')." % raw)

    # month (selected by name)
    month = form.get("month", "").strip()
    if month == "":
        errors.append("Month is required. Please choose a month.")
    elif month not in MONTH_NAMES:
        errors.append("Month is not valid. Please choose a month from the list.")
    else:
        values["month"] = MONTH_NAMES.index(month) + 1

    # day of week (categorical, selected by name)
    day = form.get("day_of_week", "").strip()
    if day == "":
        errors.append("Day of week is required. Please choose a day.")
    elif day not in DAY_NAMES:
        errors.append("Day of week is not valid. Please choose a day from the list.")
    else:
        values["day_of_week"] = day

    # all other numeric features
    for col in NUMERIC:
        if col in ("hour", "month"):
            continue
        label = LABELS[col]
        raw = form.get(col, "").strip()
        if raw == "":
            errors.append("%s is required and cannot be empty." % label)
            continue
        try:
            number = float(raw)
        except ValueError:
            errors.append("%s must be a number (you entered '%s')." % (label, raw))
            continue
        if not np.isfinite(number):
            errors.append("%s must be a finite number." % label)
            continue
        lo, hi = allowed_range(col)
        if not lo <= number <= hi:
            errors.append("%s must be between %.1f and %.1f (you entered %s)." % (label, lo, hi, raw))
            continue
        values[col] = number

    return values, errors


def predict_wh(values):
    """Same steps as training: DataFrame in training column order -> imputer/scaler/encoder -> ANN -> Wh."""
    row = pd.DataFrame([[values[c] for c in FEATURES]], columns=FEATURES)
    processed = preprocessor.transform(row)
    scaled = predict_scaled(processed)
    wh = y_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()[0]
    return max(float(wh), 0.0)


def form_context(form, errors):
    return dict(
        groups=GROUPS_WITH_LABELS, month_names=MONTH_NAMES, day_names=DAY_NAMES,
        form=form, errors=errors, samples=SAMPLES, sample_actual=SAMPLE_ACTUAL,
        default_hour=18,
    )


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("home.html", metrics=META["test_metrics"], n_features=len(FEATURES), engine=ENGINE)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", **form_context({}, []))

    values, errors = validate_form(request.form)
    if errors:
        return render_template("predict.html", **form_context(request.form, errors))

    prediction = predict_wh(values)
    if prediction < STATS["q1"]:
        level, css = "lower than usual", "low"
    elif prediction > STATS["q3"]:
        level, css = "higher than usual", "high"
    else:
        level, css = "typical", "typical"

    return render_template(
        "result.html",
        prediction=round(prediction, 1), level=level, css=css, stats=STATS,
        mae=round(META["test_metrics"]["MAE"]),
        hour=values["hour"], month=MONTH_NAMES[values["month"] - 1], day=values["day_of_week"],
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
