"""
Appliances Energy Prediction with an Artificial Neural Network (REGRESSION)

Student : Abu Huzaifa Sabir
Section : BSAI-5A
Task    : Lab Task 4 - Question 1 (build and train an ANN)
                       Question 2 (activation / loss / optimizer experiments)

Run from this folder:   python train_model.py

The script
  1. loads data/energydata_complete.csv and explores it,
  2. preprocesses it (missing values, one-hot encoding, scaling),
  3. trains the main ANN (Question 1) and evaluates it on the test set,
  4. saves the model and preprocessing objects into model/ for the Streamlit app,
  5. runs the 18-model comparison (Question 2) on the SAME train/validation/test split.

Graphs are shown on screen and also saved as PNG files in outputs/.
"""

import os
import json
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)  # always run from the folder that contains this file

DATA_PATH = os.path.join("data", "energydata_complete.csv")
MODEL_DIR = "model"
OUT_DIR = "outputs"
SEED = 42
SHOW_PLOTS = os.environ.get("NO_SHOW_PLOTS") != "1"

try:
    import matplotlib
    if not SHOW_PLOTS:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import joblib
    import sklearn
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
except ImportError as exc:
    sys.exit("Missing library: " + str(exc) + "\nInstall everything with:  pip install -r requirements-train.txt")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def show_and_save(fig, filename):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, filename), dpi=150)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


# =============================================================================
# QUESTION 1 - BUILD AND TRAIN AN ANN MODEL
# =============================================================================
print("=" * 70)
print("QUESTION 1 - BUILD AND TRAIN AN ANN MODEL (REGRESSION)")
print("=" * 70)

# ---- 1. Load and explore the data -------------------------------------------
df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)
print("\nColumns:")
print(list(df.columns))
print("\nData types:")
print(df.dtypes)
print("\nFirst 5 rows:")
print(df.head().to_string())
print("\nStatistical summary of the target (Appliances, Wh):")
print(df["Appliances"].describe())
print("\nMissing values per column (total = %d):" % df.isnull().sum().sum())
print(df.isnull().sum()[df.isnull().sum() > 0] if df.isnull().sum().sum() else "No missing values found.")
print("Duplicate rows:", df.duplicated().sum())

# ---- 2. Target, features and why an ANN suits this dataset -------------------
TARGET = "Appliances"
print("\nTarget variable :", TARGET, "(energy use of appliances in Wh, continuous -> REGRESSION)")
print(
    "\nWhy an ANN is suitable:\n"
    "  - about 19,700 samples, enough data to train a neural network\n"
    "  - 25+ numeric inputs (temperatures, humidity, weather, lights, time of day)\n"
    "  - the relationship between weather, room conditions, time and energy use is\n"
    "    non-linear and noisy, which a multi-layer network with ReLU can model\n"
    "  - the target is continuous, so a single linear output neuron fits the task"
)

# ---- 3. Feature engineering and cleaning ------------------------------------
df["date"] = pd.to_datetime(df["date"])
df["hour"] = df["date"].dt.hour
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.day_name()  # categorical feature -> one-hot encoded

# rv1 and rv2 are random numbers added by the dataset authors (no information),
# and "date" is replaced by hour / month / day_of_week.
df = df.drop(columns=["date", "rv1", "rv2"])

CATEGORICAL = ["day_of_week"]
NUMERIC = [c for c in df.columns if c not in CATEGORICAL + [TARGET]]
FEATURES = NUMERIC + CATEGORICAL

X = df[FEATURES]
y = df[TARGET]
print("\nInput features (%d): %s" % (len(FEATURES), FEATURES))

# ---- 4. Train / test split (the same split is reused in Question 2) ----------
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
print("\nTrain+validation rows:", len(X_train_full), "| Test rows:", len(X_test))

# ---- 5. Preprocessing: missing values, encoding, scaling ---------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ]
)

# fit on training data only, then apply the same transformation to the test data
X_train_full_p = preprocessor.fit_transform(X_train_full)
X_test_p = preprocessor.transform(X_test)

# the target is also scaled (helps training); predictions are converted back to Wh
y_scaler = StandardScaler()
y_train_full_s = y_scaler.fit_transform(y_train_full.values.reshape(-1, 1)).ravel()

# validation set carved out of the training data (used for monitoring only)
X_train_p, X_val_p, y_train_raw, y_val_raw = train_test_split(
    X_train_full_p, y_train_full.values, test_size=0.2, random_state=SEED
)
y_train_s = y_scaler.transform(y_train_raw.reshape(-1, 1)).ravel()
y_val_s = y_scaler.transform(y_val_raw.reshape(-1, 1)).ravel()
y_test_raw = y_test.values

INPUT_DIM = X_train_p.shape[1]
print("Input size after encoding and scaling:", INPUT_DIM,
      "(%d numeric + %d one-hot day columns)" % (len(NUMERIC), INPUT_DIM - len(NUMERIC)))
print("Train / validation / test rows: %d / %d / %d" % (len(X_train_p), len(X_val_p), len(X_test_p)))


def build_model(activation="relu", optimizer="adam", loss="mean_squared_error", hidden=(64, 32)):
    """Input layer -> hidden Dense layers -> 1 linear output neuron (regression)."""
    model = keras.Sequential(
        [layers.Input(shape=(INPUT_DIM,))]
        + [layers.Dense(n, activation=activation) for n in hidden]
        + [layers.Dense(1, activation="linear")]
    )
    model.compile(optimizer=optimizer, loss=loss, metrics=["mae"])
    return model


def evaluate_in_wh(model, X_data, y_raw):
    """Predict, convert back to Wh and compute MAE / RMSE / R2."""
    pred_s = model.predict(X_data, verbose=0).ravel()
    pred = y_scaler.inverse_transform(pred_s.reshape(-1, 1)).ravel()
    return {
        "MAE": mean_absolute_error(y_raw, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_raw, pred))),
        "R2": r2_score(y_raw, pred),
    }, pred


# ---- 6. Build the ANN --------------------------------------------------------
keras.utils.set_random_seed(SEED)
model = build_model()

print("\nANN MODEL SUMMARY")
model.summary()
print("Layers: input layer + 2 hidden Dense layers (64 and 32 neurons, ReLU) + 1 output layer (1 neuron, linear)")
print("Neurons: %d input + 64 + 32 + 1 output = %d" % (INPUT_DIM, INPUT_DIM + 64 + 32 + 1))
print("Loss: mean squared error | Optimizer: Adam | Metric: MAE")

# ---- 7. Train ----------------------------------------------------------------
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

print("\nTRAINING")
history = model.fit(
    X_train_p, y_train_s,
    validation_data=(X_val_p, y_val_s),
    epochs=100, batch_size=64,
    callbacks=[early_stop], verbose=2,
)
print("Epochs run:", len(history.history["loss"]), "(early stopping on validation loss)")

# ---- 8. Evaluate on the test set ---------------------------------------------
test_metrics, test_pred = evaluate_in_wh(model, X_test_p, y_test_raw)
baseline_mae = mean_absolute_error(y_test_raw, np.full_like(y_test_raw, y_train_full.mean(), dtype=float))

print("\nQUESTION 1 - TEST SET RESULTS (in Wh)")
print("Test MAE  : %.2f Wh   (average absolute error)" % test_metrics["MAE"])
print("Test RMSE : %.2f Wh   (penalises large errors)" % test_metrics["RMSE"])
print("Test R2   : %.4f      (1.0 = perfect, 0.0 = no better than predicting the mean)" % test_metrics["R2"])
print("Baseline MAE if we always predicted the training mean: %.2f Wh" % baseline_mae)
print("Note: accuracy is for classification, so regression metrics are used here.")

# ---- 9. Graphs ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(history.history["loss"], label="Training loss")
axes[0].plot(history.history["val_loss"], label="Validation loss")
axes[0].set_title("Training and validation loss (MSE, scaled target)")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE"); axes[0].legend()
axes[1].plot(history.history["mae"], label="Training MAE")
axes[1].plot(history.history["val_mae"], label="Validation MAE")
axes[1].set_title("Training and validation MAE (scaled target)")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("MAE"); axes[1].legend()
show_and_save(fig, "q1_training_curves.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(y_test_raw, test_pred, s=6, alpha=0.35)
lim = [0, max(y_test_raw.max(), test_pred.max())]
axes[0].plot(lim, lim, "r--", label="Perfect prediction")
axes[0].set_title("Actual vs predicted energy use (test set)")
axes[0].set_xlabel("Actual (Wh)"); axes[0].set_ylabel("Predicted (Wh)"); axes[0].legend()
axes[1].hist(y_test_raw - test_pred, bins=60)
axes[1].set_title("Prediction errors (actual - predicted)")
axes[1].set_xlabel("Error (Wh)"); axes[1].set_ylabel("Count")
show_and_save(fig, "q1_actual_vs_predicted.png")

# ---- 10. Save the model and preprocessing objects for the Streamlit app -------
model.save(os.path.join(MODEL_DIR, "energy_ann.keras"))
joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.pkl"))
joblib.dump(y_scaler, os.path.join(MODEL_DIR, "target_scaler.pkl"))

# plain NumPy copy of the weights (lets the app run without TensorFlow when deployed)
params = {}
for i, layer in enumerate(model.layers):
    w, b = layer.get_weights()
    params["W%d" % i] = w
    params["b%d" % i] = b
np.savez(os.path.join(MODEL_DIR, "model_params.npz"), **params)

# metadata used by the app (feature order, valid ranges, sample rows, statistics)
ranges = {c: [float(X[c].min()), float(X[c].max())] for c in NUMERIC}
defaults = {c: float(X[c].median()) for c in NUMERIC}


def sample_row(target_value):
    idx = (y_test - target_value).abs().idxmin()
    row = X_test.loc[idx]
    out = {c: (int(row[c]) if c in ("hour", "month", "lights") else float(row[c])) for c in NUMERIC}
    out["day_of_week"] = str(row["day_of_week"])
    return {"row": out, "actual": float(y_test.loc[idx])}


metadata = {
    "target": TARGET,
    "numeric_features": NUMERIC,
    "categorical_features": CATEGORICAL,
    "day_names": [str(c) for c in preprocessor.named_transformers_["cat"].named_steps["onehot"].categories_[0]],
    "ranges": ranges,
    "defaults": defaults,
    "layer_activations": [l.get_config().get("activation", "linear") for l in model.layers],
    "samples": {
        "low": sample_row(float(np.percentile(y, 10))),
        "high": sample_row(float(np.percentile(y, 95))),
    },
    "target_stats": {
        "mean": float(y.mean()), "median": float(y.median()),
        "q1": float(y.quantile(0.25)), "q3": float(y.quantile(0.75)),
        "min": float(y.min()), "max": float(y.max()),
    },
    "test_metrics": {k: float(v) for k, v in test_metrics.items()},
}
with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)

# pin the scikit-learn version used here so the deployed apps can unpickle the preprocessor
with open("requirements.txt", "w") as f:
    f.write("flask\ngunicorn\nstreamlit\nnumpy\npandas\nscikit-learn==%s\njoblib\n" % sklearn.__version__)

print("\nSaved to model/:", sorted(os.listdir(MODEL_DIR)))
print("requirements.txt updated with scikit-learn==" + sklearn.__version__)


# =============================================================================
# QUESTION 2 - ACTIVATION, LOSS AND OPTIMIZER EXPERIMENTS
# =============================================================================
print("\n" + "=" * 70)
print("QUESTION 2 - ACTIVATION, LOSS AND OPTIMIZER EXPERIMENTS")
print("=" * 70)
print(
    "Same data split, same architecture (64-32-1), same seed, batch size 64, at most 50\n"
    "epochs with early stopping. Only the activation, loss and optimizer change.\n"
    "Both losses are regression losses; classification losses are not used.\n"
    "Models are compared on test MAE / RMSE / R2 in Wh, because MSE and MAE values\n"
    "cannot be compared with each other directly.\n"
)

ACTIVATIONS = ["relu", "tanh", "sigmoid"]
LOSSES = ["mean_squared_error", "mean_absolute_error"]
OPTIMIZERS = ["sgd", "rmsprop", "adam"]

results = []
curves = {}

run = 0
total = len(ACTIVATIONS) * len(LOSSES) * len(OPTIMIZERS)
for activation in ACTIVATIONS:
    for loss_name in LOSSES:
        for optimizer in OPTIMIZERS:
            run += 1
            keras.utils.set_random_seed(SEED)
            m = build_model(activation, optimizer, loss_name)
            stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
            h = m.fit(
                X_train_p, y_train_s,
                validation_data=(X_val_p, y_val_s),
                epochs=50, batch_size=64, callbacks=[stop], verbose=0,
            )
            val_m, _ = evaluate_in_wh(m, X_val_p, y_val_raw)
            test_m, _ = evaluate_in_wh(m, X_test_p, y_test_raw)
            best_ep = int(np.argmin(h.history["val_loss"]))
            results.append({
                "Activation": activation,
                "Loss": loss_name,
                "Optimizer": optimizer,
                "Epochs": len(h.history["loss"]),
                "Train Loss": h.history["loss"][best_ep],
                "Val Loss": h.history["val_loss"][best_ep],
                "Val RMSE (Wh)": val_m["RMSE"],
                "Test MAE (Wh)": test_m["MAE"],
                "Test RMSE (Wh)": test_m["RMSE"],
                "Test R2": test_m["R2"],
            })
            curves[(activation, loss_name, optimizer)] = {
                "loss": h.history["loss"], "val_loss": h.history["val_loss"],
                "val_mae": h.history["val_mae"],
            }
            print("[%2d/%d] %-8s %-20s %-8s -> test RMSE %.2f Wh, R2 %.3f (%d epochs)"
                  % (run, total, activation, loss_name, optimizer,
                     test_m["RMSE"], test_m["R2"], len(h.history["loss"])))
            keras.backend.clear_session()

results_df = pd.DataFrame(results)
results_df.to_csv(os.path.join(OUT_DIR, "q2_results.csv"), index=False)

print("\nQUESTION 2 COMPARISON TABLE (sorted by test RMSE, lower is better)")
table = results_df.sort_values("Test RMSE (Wh)").reset_index(drop=True)
print(table.round(4).to_string())

best = table.iloc[0]
print("\nBEST CONFIGURATION (lowest test RMSE)")
print("Activation:", best["Activation"], "| Loss:", best["Loss"], "| Optimizer:", best["Optimizer"])
print("Test MAE %.2f Wh | Test RMSE %.2f Wh | Test R2 %.4f" % (best["Test MAE (Wh)"], best["Test RMSE (Wh)"], best["Test R2"]))
best_val = results_df.loc[results_df["Val RMSE (Wh)"].idxmin()]
print("Lowest validation RMSE: %s + %s + %s (%.2f Wh)"
      % (best_val["Activation"], best_val["Loss"], best_val["Optimizer"], best_val["Val RMSE (Wh)"]))

print("\nAVERAGE TEST RMSE PER CHOICE (averaged over the other two factors)")
for col in ["Activation", "Loss", "Optimizer"]:
    print(results_df.groupby(col)["Test RMSE (Wh)"].mean().round(2).to_string())
    print()

# ---- Graph 1: test RMSE of all configurations -------------------------------
labels = [
    "%s\n%s\n%s" % (r["Activation"], r["Loss"].replace("mean_", "").replace("_error", ""), r["Optimizer"])
    for _, r in table.iterrows()
]
fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(range(len(table)), table["Test RMSE (Wh)"], color="#3b82f6")
ax.set_xticks(range(len(table)))
ax.set_xticklabels(labels, rotation=90, fontsize=7)
ax.set_title("Test RMSE of all 18 configurations (lower is better)")
ax.set_xlabel("Activation / loss / optimizer"); ax.set_ylabel("Test RMSE (Wh)")
show_and_save(fig, "q2_rmse_all_configs.png")

# ---- Graph 2: validation MAE curves, changing one factor at a time -----------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
for opt in OPTIMIZERS:
    axes[0].plot(curves[("relu", "mean_squared_error", opt)]["val_mae"], label=opt)
axes[0].set_title("Optimizers (relu, MSE)")
for act in ACTIVATIONS:
    axes[1].plot(curves[(act, "mean_squared_error", "adam")]["val_mae"], label=act)
axes[1].set_title("Activations (MSE, Adam)")
for ls in LOSSES:
    axes[2].plot(curves[("relu", ls, "adam")]["val_mae"], label=ls)
axes[2].set_title("Losses (relu, Adam)")
for ax in axes:
    ax.set_xlabel("Epoch"); ax.legend()
axes[0].set_ylabel("Validation MAE (scaled target)")
show_and_save(fig, "q2_validation_curves.png")

# ---- Graph 3: training vs validation loss of the best configuration ----------
bc = curves[(best["Activation"], best["Loss"], best["Optimizer"])]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(bc["loss"], label="Training loss")
ax.plot(bc["val_loss"], label="Validation loss")
ax.set_title("Best configuration: %s + %s + %s" % (best["Activation"], best["Loss"], best["Optimizer"]))
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()
show_and_save(fig, "q2_best_config_loss.png")

print("Done. Graphs and q2_results.csv are in the outputs/ folder.")
print("Next: python app.py   (Flask web app, then open http://127.0.0.1:5000)")
