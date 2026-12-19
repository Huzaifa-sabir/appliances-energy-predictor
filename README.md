# Appliances Energy Predictor (ANN + Flask)

An Artificial Neural Network that predicts the **energy use of appliances in a house (Wh, per 10 minutes)** from indoor temperature and humidity, outdoor weather, lights energy and the time of day. It is a **regression** problem. The trained model is served through a **Flask** web app.

- **Dataset:** Appliances Energy Prediction (UCI Machine Learning Repository) - https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
- **File used:** `data/energydata_complete.csv` (19,735 rows, 29 columns, no missing values)
- **Target:** `Appliances` (Wh)
- **Model:** Input -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1, linear), trained with Adam and mean squared error
- **Live app:** _add your PythonAnywhere link here after deployment_

## Project structure

```
train_model.py          Question 1 (build and train the ANN) and Question 2 (activation / loss / optimizer experiments)
app.py                  Question 3: Flask application (home page, form, validation, prediction)
templates/              HTML pages (base, home, predict, result)
static/style.css        styling
wsgi.py                 entry point for hosting (PythonAnywhere)
streamlit_app.py        optional extra: the same app written in Streamlit
data/                   energydata_complete.csv
model/                  saved model and preprocessing objects used by the apps
outputs/                graphs and the Question 2 results table
requirements.txt        libraries needed to run the web app
requirements-train.txt  libraries needed to run train_model.py (adds TensorFlow and Matplotlib)
```

## Installation

```
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv .venv
.venv\Scripts\activate            (Windows)
pip install -r requirements-train.txt
```

## Train the model (Question 1 and 2)

```
python train_model.py
```

This prints the dataset information, the model summary, the training log, the test results and the 18-model comparison table. Graphs open on screen and are saved in `outputs/`. It also saves the model and preprocessing objects in `model/`.

## Run the Flask web app (Question 3)

```
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## How to use the app

1. Open **Predict** in the top menu.
2. Fill in all the fields, or click **Load low-usage sample** / **Load high-usage sample**.
3. Click **Predict** to see the predicted energy use in Wh.
4. Empty, non-numeric or unrealistic values show a clear error message instead of a prediction.

## Preprocessing used (the app repeats it exactly)

- date -> hour, month and day of week; `rv1`, `rv2` (random columns) and the date are dropped
- median imputation for missing numeric values (the dataset has none)
- `StandardScaler` for numeric features, `OneHotEncoder` for the day of the week
- the target is scaled during training and converted back to Wh for the results

The preprocessing objects are saved in `model/preprocessor.pkl` and `model/target_scaler.pkl`. The app uses the saved Keras model (`model/energy_ann.keras`) when TensorFlow is installed, and otherwise the same weights from `model/model_params.npz` with NumPy, so hosting does not need TensorFlow. Both give the same predictions.

## Deploy on PythonAnywhere (free, no card)

1. Create a free **Beginner** account at https://www.pythonanywhere.com.
2. Open **Consoles -> Bash** and run:
   ```
   git clone https://github.com/<your-github-username>/<your-repo-name>.git
   pip install --user scikit-learn==1.9.1 joblib pandas
   ```
   (Flask and NumPy are already installed there. If the `scikit-learn` install fails, run `pip install --user scikit-learn joblib pandas` instead.)
3. Open the **Web** tab -> **Add a new web app** -> **Manual configuration** -> newest Python version.
4. Click the **WSGI configuration file** link, delete everything and paste (change `<username>` and `<your-repo-name>`):
   ```python
   import sys
   path = '/home/<username>/<your-repo-name>'
   if path not in sys.path:
       sys.path.insert(0, path)

   from app import app as application
   ```
5. Save, go back to the Web tab and click **Reload**. Your app is at `https://<username>.pythonanywhere.com`.
6. Click **Run until 1 month from today** so the app does not pause.

## Optional: Streamlit version

`streamlit_app.py` is the same app written in Streamlit. Run it with `streamlit run streamlit_app.py`. It can be deployed on Streamlit Community Cloud, which only hosts Streamlit apps.

## Author

Abu Huzaifa Sabir - ENTER-REG-NO - BSAI-5A - Lab Task 4
