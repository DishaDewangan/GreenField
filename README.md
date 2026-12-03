# GreenField

GreenField is a Flask web application that provides AI-assisted agricultural
guidance. It combines crop recommendations, soil and plant-disease image
classification, fertilizer guidance, optional weather information, and a
farmer activity dashboard.

## Features

- **Crop recommendation:** recommends crops from N, P, K, temperature,
  humidity, pH, and rainfall inputs.
- **Soil classification:** classifies a soil image and can generate a Grad-CAM
  visualization.
- **Plant disease detection:** classifies a leaf image and provides model
  explanations and related guidance.
- **Fertilizer guidance:** compares current NPK values with crop-specific
  targets.
- **Weather:** looks up current conditions by city when configured; weather
  lookup can fall back to Open-Meteo.
- **Accounts and dashboard:** stores users and recent activity in a local
  SQLite database.
- **Agriculture assistant:** offers local responses and can use an optional
  OpenAI-compatible chat API.

Model predictions are informational, not guaranteed diagnoses or agronomic
advice. Confirm important crop, disease, or chemical decisions with a soil
test and qualified local agricultural guidance.

## Technology

- Python 3.11, Flask, Jinja
- SQLite and Flask-SQLAlchemy
- scikit-learn, pandas, NumPy
- TensorFlow/Keras and PyTorch
- HTML, CSS, and JavaScript

## Requirements

- Python 3.11 is recommended for the pinned ML dependencies.
- Install the packages in `requirements.txt`.
- The exported model artifacts in `model/` are required for prediction
  features. They are included in this project; the largest checkpoint is
  approximately 90 MiB.

## Run locally (Windows PowerShell)

From the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```

Open <http://127.0.0.1:5001>.

The `.env` file is optional for local use. Add `OPEN_WEATHER_APIKEY` to enable
OpenWeatherMap lookups, and configure `LLM_API_KEY` (or `OPENAI_API_KEY` or
`GROQ_API_KEY`) to enable a remote chat provider. The endpoint and model can be
set with `LLM_API_URL` and `LLM_MODEL`. Local chat responses remain available
without an API key.

For a stable Flask session key, set `SECRET_KEY` in the process environment
before starting the app. Do not commit `.env` or other credentials.

## Tests

Run the focused crop recommendation tests with:

```powershell
python -m unittest test_crop_accuracy_display -v
```

The integration tests load the large ML models. The weather tests may also
require network access.

## Project layout

```text
app.py                 Flask routes and model integration
config.py              Project-relative paths and app configuration
model/                 Exported prediction models and evaluation metadata
data/                  Crop recommendation and fertilizer data
Data-processed/        Processed data copies
templates/             Jinja pages
static/                Frontend assets and translations
utils/                 Disease, fertilizer, and model helpers
notebooks/             Model training and evaluation notebooks
GreenField_Project_Documentation_Updated.md
                       Detailed workflows, model notes, and limitations
```

Local databases, uploads, generated visualizations, credentials, the virtual
environment, and the student report are excluded by `.gitignore`.
