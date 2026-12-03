# 🌱 GreenField — AI-Powered Agriculture Assistant

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?style=flat&logo=flask)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?style=flat&logo=sqlite)
![scikit--learn](https://img.shields.io/badge/scikit--learn-Crop%20Recommendation-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Plant%20Disease-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Soil%20Classification-FF6F00?style=flat&logo=tensorflow&logoColor=white)

> GreenField brings crop recommendations, soil and plant-disease image analysis, fertilizer guidance, weather lookups, and a farmer activity dashboard together in one web application.

🐙 **GitHub:** [DishaDewangan/GreenField](https://github.com/DishaDewangan/GreenField)

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Tech Stack](#️-tech-stack)
- [Project Structure](#-project-structure)
- [Application Flow](#-application-flow)
- [Routes and API](#-routes-and-api)
- [Setup and Installation](#️-setup-and-installation)
- [Configuration](#️-configuration)
- [Run and Test](#-run-and-test)
- [Deployment](#-deployment)
- [Models and Limitations](#️-models-and-limitations)

---

## 📖 Overview

**GreenField** is a Flask application that provides AI-assisted agricultural tools. Farmers can submit soil measurements for a crop recommendation, upload soil or leaf images for classification, compare soil nutrient values with crop-specific targets, and review recent activity from a dashboard.

The application uses local exported model files for prediction features. Weather lookup and the remote chat provider are optional integrations; local assistant responses remain available when no chat API is configured.

---

## ✨ Features

### 🌾 Crop recommendation
- Recommends a crop using nitrogen (N), phosphorus (P), potassium (K), temperature, humidity, pH, and rainfall.
- Displays the selected model and available evaluation accuracy.
- Provides an explanation and alternative input scenarios when available.

### 🪨 Soil classification
- Classifies an uploaded soil image using the included Keras model.
- Displays confidence, alternative predictions, and soil information.
- Can generate a Grad-CAM visualization when supported by the model.

### 🍃 Plant disease detection
- Classifies an uploaded plant-leaf image using the included PyTorch model.
- Shows the top prediction and related guidance.
- Can include weather context when a city is provided.

### 🧪 Fertilizer guidance
- Compares entered NPK values against the selected crop's targets.
- Identifies the largest nutrient difference and displays relevant guidance.

### 🌦️ Weather and agriculture assistant
- Looks up current weather by city through OpenWeatherMap when configured, with an Open-Meteo fallback.
- Answers agriculture questions locally and can optionally use an OpenAI-compatible chat API.

### 👩‍🌾 Accounts and dashboard
- Supports account registration, login, and logout.
- Stores recent farmer activity in a local SQLite database.
- Shows recent recommendations and contextual dashboard guidance.

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **Web application** | Python 3.11, Flask, Jinja templates |
| **Data and models** | NumPy, pandas, scikit-learn, TensorFlow/Keras, PyTorch |
| **Database** | SQLite, Flask-SQLAlchemy |
| **Image handling** | Pillow |
| **Frontend** | HTML, CSS, JavaScript |
| **Production server** | Gunicorn (configured in `Procfile`) |

---

## 📂 Project Structure

```text
GreenField/
├── app.py                         # Flask app, routes, model integration
├── config.py                      # Project paths and application config
├── requirements.txt               # Python dependency list
├── Procfile                       # Gunicorn deployment command
├── data/
│   └── fertilizer.csv             # Crop nutrient targets
├── Data-processed/                # Processed dataset files
├── model/
│   ├── BestCropRecommendation.pkl # Crop recommendation model
│   ├── densenet121.keras          # Soil classification model
│   └── best_plant_disease_model.pth # Plant disease model
├── notebooks/                     # Model training and evaluation notebooks
├── static/                        # CSS, JavaScript, images, translations
├── templates/                     # Jinja pages and result views
├── utils/                         # Disease, fertilizer, and model helpers
├── test_*.py                      # Application tests
├── .env.example                   # Optional environment variable template
└── GreenField_Project_Documentation_Updated.md
                                   # Project and model documentation
```

---

## 🔄 Application Flow

```text
Farmer opens GreenField
          ↓
Uses a crop, soil, disease, or fertilizer tool
          ↓
Flask validates the submitted values or image
          ↓
Local model / crop nutrient data generates a result
          ↓
Result is rendered in the browser and activity is saved to SQLite
          ↓
Optional weather lookup or configured chat provider adds context
```

---

## 🔌 Routes and API

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/` | Main page |
| GET | `/signup` | Registration page |
| POST | `/signup` | Create an account |
| GET | `/login` | Login page |
| POST | `/login` | Authenticate a user |
| GET | `/logout` | Log out |
| GET | `/dashboard` | View recent activity (login required) |
| GET | `/crop-recommend` | Crop recommendation form |
| POST | `/crop-predict` | Return a crop recommendation |
| GET, POST | `/soil-predict` | Soil image classification |
| GET | `/fertilizer` | Fertilizer guidance form |
| POST | `/fertilizer-predict` | Calculate crop-specific NPK guidance |
| GET, POST | `/disease-predict` | Plant disease classification page and result |
| POST | `/predict` | Plant disease prediction result |
| POST | `/api/chat` | Agriculture assistant; accepts a JSON message |
| GET | `/api/weather?city=<city>` | Weather lookup by city |

`/crop-predict` accepts form data or JSON with `N`, `P`, `K`, `temperature`, `humidity`, `ph`, and `rainfall`. The chat endpoint accepts JSON with a `message` and an optional `language`.

---

## ⚙️ Setup and Installation

### 1. Get the project

```powershell
git clone https://github.com/DishaDewangan/GreenField.git
cd GreenField
```

### 2. Create a Python environment

Python 3.11 is recommended for the pinned machine-learning dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 3. Install dependencies

The `requirements.txt` currently contains a PyAudio entry that points to a wheel on the original author's computer. That local file will not exist on a fresh checkout, and PyAudio is not imported by the GreenField web app. Remove or replace that `PyAudio @ file:` line in your local dependency file before installing:

```powershell
python -m pip install -r requirements.txt
```

### 4. Set up optional environment variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` only if you want to configure external integrations. Do not commit credentials or a populated `.env` file.

---

## ⚙️ Configuration

| Variable | Purpose |
|----------|---------|
| `SECRET_KEY` | Flask session signing key. If unset, a random development key is generated at startup. Set a stable secret for persistent sessions. |
| `OPEN_WEATHER_APIKEY` | Optional OpenWeatherMap API key. Open-Meteo is used as a fallback for weather lookups. |
| `LLM_API_KEY` | Optional key for the configured chat provider. `OPENAI_API_KEY` and `GROQ_API_KEY` are also recognized. |
| `LLM_API_URL` | Optional OpenAI-compatible chat completions URL. |
| `LLM_MODEL` | Optional chat model name. |
| `FLASK_HOST` | Host address for local startup; defaults to `127.0.0.1`. |
| `PORT` | Port for local startup; defaults to `5001`. |
| `FLASK_DEBUG` | Set to `true` to enable Flask debug mode. |

The application can run without weather or remote chat credentials. Chat responses fall back to the local assistant.

---

## ▶️ Run and Test

Start the application from the project directory:

```powershell
python app.py
```

Open <http://127.0.0.1:5001>.

Run the focused crop recommendation tests:

```powershell
python -m unittest test_crop_accuracy_display -v
```

Other tests are available in `test_disease_weather.py` and `test_model_integrations.py`. Some integration tests load the large ML models, and weather tests may require network access.

---

## 🚀 Deployment

The repository includes a `Procfile` that starts the Flask application with Gunicorn:

```text
web: gunicorn app:app --bind 0.0.0.0:$PORT
```

For a hosting platform that supports Procfiles, configure the Python runtime and install dependencies from `requirements.txt`. Provide `SECRET_KEY` through the platform's environment settings, and add weather or chat credentials only if those integrations are required. The `PyAudio @ file:` dependency reference must be corrected or removed for a clean deployment environment.

---

## ⚠️ Models and Limitations

- The exported crop, soil, and plant-disease model files are stored in `model/`; the largest model file is approximately 90 MiB.
- Soil classification requires TensorFlow/Keras and the included Keras artifact. If that model or runtime is unavailable, the soil prediction feature cannot run.
- Model output is informational and is not a guaranteed diagnosis or agronomic recommendation. Confirm important crop, disease, or chemical decisions with soil testing and qualified local agricultural guidance.
- Weather and remote chat features depend on their external services when enabled; local chat responses do not require an API key.
