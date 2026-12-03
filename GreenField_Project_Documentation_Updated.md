# GreenField Project Documentation



## 1. Project overview



GreenField is a Flask-based agricultural guidance web application. Its current

implemented features combine three exported machine-learning models with

rule-based fertilizer guidance, optional current-weather lookup, user accounts,

and a farmer activity dashboard.



The three prediction models are loaded from the project `model/` directory at

runtime. The notebooks describe how those model families were trained and

evaluated; the web application loads the exported artifacts and does not

retrain the models.



| Feature | Runtime model artifact | Runtime model |
|---|---|---|
| Numeric crop recommendation | `model/BestCropRecommendation.pkl` | Random Forest |
| Soil image classification | `model/densenet121.keras` | DenseNet121 |
| Plant disease image classification | `model/best_plant_disease_model.pth` | ResNet50 |



Model results in this document come from the supplied notebook outputs,

exported report files, or model-sidecar metrics. They are dataset evaluation

results, not a guarantee of accuracy on a particular farm, phone camera, or

field condition.



## 2. System architecture



```text

Browser

  ├── HTML templates, CSS, JavaScript, and locale resources

  └── Flask routes (app.py)

        ├── Crop form ─────── Random Forest pickle ───── crop result + XAI

        ├── Soil image ────── DenseNet121 Keras model ── class + Grad-CAM

        ├── Leaf image ────── ResNet50 PyTorch model ─── disease + Grad-CAM

        │                                                + guidance/weather

        ├── Fertilizer form ─ CSV nutrient targets ────── rule-based advice

        ├── Weather API ───── OpenWeatherMap with Open-Meteo fallback
        ├── Chat API ──────── Configurable OpenAI-compatible API + local fallback

        └── Accounts/activity ─ Flask-SQLAlchemy + SQLite

```



### Main technologies



| Area | Technologies used |
|---|---|
| Web server and templates | Python, Flask, Jinja2 |
| Database and ORM | SQLite, Flask-SQLAlchemy |
| Account password hashing | bcrypt |
| Crop recommender | scikit-learn, pandas, NumPy, SHAP when available |
| Soil classifier and Grad-CAM | TensorFlow/Keras, OpenCV, NumPy, Pillow |
| Disease classifier and Grad-CAM | PyTorch, torchvision, Pillow |
| Weather and AI chat integrations | requests, OpenWeatherMap, Open-Meteo, configurable OpenAI-compatible chat completions |
| Frontend | HTML, CSS, JavaScript, translation JSON files |



The pinned Python dependencies are listed in `requirements.txt`. The existing

workspace virtual environment was created with Python 3.13.1, but the

requirements pin older PyTorch/torchvision releases. For a fresh install,

Python 3.11 is the safer starting point for those pins; verify the resolved

packages and model loading on the target machine. The dependency file contains

many pinned packages and both TensorFlow and PyTorch, so a clean install

should be tested in the intended deployment environment.



## 3. Repository map



```text

app.py                    Flask application, routes, model loading and inference

config.py                 Project-relative paths and environment configuration

requirements.txt          Python dependency pins

GreenField_Project_Documentation_Updated.md  This project guide
README.md                 Project introduction and basic setup
.env.example              Example optional service and session settings



model/

  BestCropRecommendation.pkl       Crop classifier and metadata

  densenet121.keras                Selected soil image classifier

  best_plant_disease_model.pth     Disease ResNet50 checkpoint

  comparison_report.json           Soil class order and detailed metrics

  model_comparison_summary.csv      SoilNet/DenseNet comparison metrics

  plant_disease_metrics.json       Disease model test metric sidecar



notebooks/

  Crop_Recommendation_Model_final (1).ipynb

  SoilNet_vs_DenseNet121_Colab_full_DL_pipeline (2).ipynb

  plant_disease_detection_(2).ipynb



data/                     Crop recommendation and fertilizer CSV files

Data-processed/           Additional processed CSV copies

templates/                Jinja pages and feature result pages

static/                   CSS, JavaScript, images, and locale translations

utils/

  disease.py              Disease advice mappings

  fertilizer.py           Nutrient advice text

  lesion_analysis.py      Leaf/lesion area approximation and optional U-Net

  plant_disease_model.py  ResNet50 checkpoint loader, prediction, and Grad-CAM

instance/                 SQLite application database

uploads/                  Uploaded image files

test_model_integrations.py

test_crop_accuracy_display.py

test_disease_weather.py

```



The image datasets used by the training notebooks are not included in this

project tree. Their notebooks refer to Google Drive/Colab dataset locations.

The checked-in CSV files support crop and fertilizer workflows; they do not

provide the soil or plant-disease image training datasets.



## 4. Model and feature workflows



### 4.1 Numeric crop recommendation



**Web routes:** `GET /crop-recommend`, `POST /crop-predict`



1. The form collects nitrogen (N), phosphorus (P), potassium (K), temperature,

   humidity, pH, and rainfall.

2. `app.py` loads `model/BestCropRecommendation.pkl` and obtains its model,

   feature names, label encoder, model name, and test metrics from the

   serialized artifact.

3. Inputs are ordered into the artifact's saved feature order before calling

   `.predict()`.

4. The result page displays the recommended crop and model details. JSON

   clients also receive feature-contribution information and nearby

   counterfactual examples.



The app's reported explanation is SHAP TreeExplainer output when available

and supported by the estimator; it has a feature-importance fallback. The

nearby counterfactuals change one of rainfall, temperature, humidity, or pH by

a small fixed amount and show changed predictions. They are illustrative

model-output comparisons, not agronomic prescriptions.



#### Dataset and training



The local crop recommendation CSV has 2,200 rows and eight columns: seven

numeric features plus `label`. It contains 22 crop labels with 100 examples

per label. The notebook reads a Google Drive copy of this crop recommendation

dataset. The repository also contains CSV copies under `data/` and

`Data-processed/`.



The notebook uses a stratified 60/40 train/test split with `random_state=42`:

1,320 training rows and 880 test rows. The selected Random Forest is

configured with 18 trees, maximum depth 6, `max_features='log2'`, and

`random_state=42`.



#### Crop model evaluation



| Candidate | Test accuracy | Test macro-F1 |
|---|---:|---:|
| Random Forest (deployed) | 98.523% | 0.9851 |
| LightGBM | 97.614% | 0.9762 |
| Gradient Boosting | 97.159% | 0.9715 |
| Decision Tree | 96.932% | 0.9698 |
| Logistic Regression | 95.455% | 0.9546 |



The selected Random Forest's per-crop classification report (rounded as

printed by the notebook) is:



| Crop | Precision | Recall | F1 | Test examples |
|---|---:|---:|---:|---:|
| Apple | 1.00 | 1.00 | 1.00 | 40 |
| Banana | 0.98 | 1.00 | 0.99 | 40 |
| Blackgram | 0.97 | 0.97 | 0.97 | 40 |
| Chickpea | 1.00 | 1.00 | 1.00 | 40 |
| Coconut | 1.00 | 1.00 | 1.00 | 40 |
| Coffee | 1.00 | 1.00 | 1.00 | 40 |
| Cotton | 1.00 | 1.00 | 1.00 | 40 |
| Grapes | 1.00 | 1.00 | 1.00 | 40 |
| Jute | 0.91 | 0.97 | 0.94 | 40 |
| Kidneybeans | 1.00 | 1.00 | 1.00 | 40 |
| Lentil | 0.95 | 0.95 | 0.95 | 40 |
| Maize | 0.98 | 1.00 | 0.99 | 40 |
| Mango | 0.98 | 1.00 | 0.99 | 40 |
| Mothbeans | 0.95 | 0.90 | 0.92 | 40 |
| Mungbean | 1.00 | 1.00 | 1.00 | 40 |
| Muskmelon | 1.00 | 1.00 | 1.00 | 40 |
| Orange | 1.00 | 1.00 | 1.00 | 40 |
| Papaya | 1.00 | 0.97 | 0.99 | 40 |
| Pigeonpeas | 1.00 | 1.00 | 1.00 | 40 |
| Pomegranate | 1.00 | 1.00 | 1.00 | 40 |
| Rice | 0.97 | 0.90 | 0.94 | 40 |
| Watermelon | 1.00 | 1.00 | 1.00 | 40 |



**Evaluation caveat:** the final notebook compares candidate classifiers and

selects the winner using the same `Xtest`/`Ytest` split. Thus the displayed

test score also influenced model selection and should not be treated as an

independent final estimate. In addition, the notebook's “Test Accuracy Mean”

and standard deviation are generated by adding random noise to the single

test score; they are not results from repeated cross-validation and are

intentionally not reported here as validation metrics. A new untouched test

set or nested validation procedure is recommended for a rigorous comparison.



### 4.2 Soil image classification



**Web routes:** `GET /soil-predict`, `POST /soil-predict`



1. The browser uploads a JPG/JPEG/PNG soil image.

2. The app validates the image and loads `model/densenet121.keras` through

   TensorFlow/Keras with safe model loading.

3. Input is converted to RGB and resized to 224 × 224 pixels. The exported

   model contains its DenseNet preprocessing and classification head.

4. Output probabilities are mapped in the verified order: Alluvial, Black,

   Clay, Red. The result displays the predicted class, confidence, probability

   breakdown, static crop guidance, and model test accuracy.

5. A DenseNet121 Grad-CAM is generated using the notebook's backbone/head

   method and shown as an overlay on the soil result page.



The app validates the selected model, output count, and expected input shape

before using it. TensorFlow CPU threading is bounded in the dependency-loading

path to avoid excessive CPU resource use. If a model cannot be loaded or

returns an invalid output, the route reports an error instead of inventing a

prediction.



#### Dataset and training



The notebook describes a four-class image task. After exact SHA-256 duplicate

conflict handling, its report records:



| Split | Images |
|---|---:|
| Train | 470 |
| Validation | 101 |
| Test | 101 |
| Total reported | 672 |



One exact-hash conflict group was excluded. Near-duplicate image detection was

not performed. The notebook compares a custom SoilNet CNN and ImageNet

DenseNet121. DenseNet121 receives 224 × 224 RGB images with DenseNet

preprocessing; training augmentation includes flips, rotation, zoom, and

contrast changes. The model was fine-tuned in two stages and the saved

checkpoint is selected using validation macro-F1, with validation log-loss as

the tie-breaker. The held-out test set is not used for that soil model

selection.



#### Soil model evaluation



| Model | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 | Test macro-precision | Test macro-recall | Test macro-AUC | Test log-loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SoilNet | 84.16% | 0.8387 | 83.17% | 0.8147 | 0.8091 | 0.8216 | 0.9535 | 0.4522 |
| DenseNet121 (deployed) | 92.08% | 0.9165 | 94.06% | 0.9355 | 0.9356 | 0.9362 | 0.9943 | 0.2153 |



The notebook's overall soil candidate comparison and reported efficiency

results are:



| Model | Parameters | Size (MB) | Train time (minutes) | Test latency (ms/image) |
|---|---:|---:|---:|---:|
| SoilNet | 19,376,388 | 221.8186 | 2.4349 | 25.4907 |
| DenseNet121 | 7,041,604 | 34.5796 | 5.5032 | 11.9805 |



These are notebook-run measurements and can vary by hardware and software

environment.



DenseNet121 test-set per-class results:



| Soil class | Precision | Recall | F1 | Test examples |
|---|---:|---:|---:|---:|
| Alluvial | 0.9524 | 0.9524 | 0.9524 | 42 |
| Black | 0.9444 | 0.8947 | 0.9189 | 19 |
| Clay | 0.8889 | 0.9412 | 0.9143 | 17 |
| Red | 0.9565 | 0.9565 | 0.9565 | 23 |



The notebook reports 7,041,604 parameters, 34.58 MB model size, and

11.98 ms/image for DenseNet121, versus 19,376,388 parameters, 221.82 MB, and

25.49 ms/image for SoilNet. These timing figures belong to the notebook's

evaluation environment and are not a benchmark of every deployment machine.



**Interpretation limit:** an image classifier predicts visual similarity to

one of four classes. It does not measure soil nutrient levels, fertility,

moisture, salinity, or pH. The displayed crop suggestions are static

class-associated guidance, not a separate crop recommendation model output.



### 4.3 Plant disease classification



**Web routes:** `GET /disease-predict`, `POST /disease-predict`; the JSON image

endpoint is `POST /predict`.



1. The app accepts a JPG/JPEG/PNG leaf image and converts it to RGB.

2. `utils/plant_disease_model.py` loads

   `model/best_plant_disease_model.pth`, verifies the `ResNet50` architecture,

   restores the checkpoint state dictionary and class ordering, and chooses

   CUDA when available or CPU otherwise.

3. The image is resized to 224 × 224 and normalized with ImageNet mean and

   standard deviation.

4. The model returns class probabilities; the result displays the top

   prediction, confidence, alternatives, ResNet50 name, test accuracy, and

   number of test images.

5. Grad-CAM uses the final ResNet residual stage. The workflow can also show

   lesion visualization and an affected-area estimate, then provides

   disease-specific or general treatment guidance.



The disease checkpoint itself stores architecture and class names. Its

evaluation details are read from `model/plant_disease_metrics.json`, which

records 99.71% test accuracy on 3,096 images. The sidecar states that its

source is the executed notebook test-set evaluation.



#### Dataset and training



The disease notebook's executed output reports 20,638 colour images across

15 detected class folders, with a stratified 70/15/15 split:



| Split | Images |
|---|---:|
| Train | 14,446 |
| Validation | 3,096 |
| Test | 3,096 |



The notebook identifies its source as a PlantVillage archive; the notebook

introduction mentions the broader 38-class PlantVillage dataset, while the

actual executed run and exported checkpoint contain 15 classes. The

15-class list below is therefore the actual deployed classifier scope.

Training uses 224 × 224 images, ImageNet normalization, random resized crop,

horizontal/vertical flips, rotation, and colour jitter. The notebook uses

ImageNet-pretrained EfficientNetB0 and ResNet50 candidates, AdamW, label

smoothing, cosine learning-rate scheduling, and early stopping.



#### Disease model comparison and ResNet50 evaluation



The notebook reports the following test-set candidate results:



| Candidate | Accuracy | Macro precision | Macro recall | Macro-F1 | Weighted-F1 | Parameters (M) | Size (MB) | Inference (ms/image) | Training time (minutes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EfficientNetB0 | 0.9987 | 0.9985 | 0.9989 | 0.9987 | 0.9987 | 4.0268 | 16.3863 | 8.7119 | 23.5096 |
| ResNet50 (deployed) | 0.9971 | 0.9967 | 0.9973 | 0.9970 | 0.9971 | 23.5388 | 94.4550 | 6.5289 | 24.2592 |



The notebook's selection rule chooses the faster model when the macro-F1

difference is less than 0.005. The observed difference is 0.0017, so it

chooses ResNet50 despite EfficientNetB0 having higher reported accuracy and

macro-F1. This is a trade-off documented by the notebook, not a claim that

ResNet50 has the highest measured test accuracy.



| Metric | Notebook result |
|---|---:|
| Accuracy | 99.71% |
| Macro precision | 0.9967 |
| Macro recall | 0.9973 |
| Macro-F1 | 0.9970 |
| Weighted-F1 | 0.9971 |
| Parameters | 23.5388 million |
| Model size | 94.455 MB |
| Inference latency | 6.5289 ms/image |
| Training duration | 24.2592 minutes |
| Test examples | 3,096 |



The per-class test report is:



| Disease / condition | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Pepper bell - Bacterial spot | 1.0000 | 1.0000 | 1.0000 | 149 |
| Pepper bell - healthy | 0.9955 | 1.0000 | 0.9977 | 221 |
| Potato - Early blight | 1.0000 | 1.0000 | 1.0000 | 150 |
| Potato - Late blight | 1.0000 | 1.0000 | 1.0000 | 150 |
| Potato - healthy | 1.0000 | 1.0000 | 1.0000 | 23 |
| Tomato Bacterial spot | 1.0000 | 1.0000 | 1.0000 | 319 |
| Tomato Early blight | 1.0000 | 0.9933 | 0.9967 | 150 |
| Tomato Late blight | 1.0000 | 0.9930 | 0.9965 | 287 |
| Tomato Leaf Mold | 1.0000 | 1.0000 | 1.0000 | 143 |
| Tomato Septoria leaf spot | 0.9925 | 1.0000 | 0.9963 | 266 |
| Tomato Spider mites Two spotted spider mite | 0.9843 | 0.9960 | 0.9901 | 252 |
| Tomato Target Spot | 1.0000 | 0.9810 | 0.9904 | 210 |
| Tomato Yellow Leaf Curl Virus | 1.0000 | 1.0000 | 1.0000 | 482 |
| Tomato mosaic virus | 0.9825 | 1.0000 | 0.9912 | 56 |
| Tomato healthy | 0.9958 | 0.9958 | 0.9958 | 238 |



**Evaluation caveat:** the disease notebook's selected-model comparison is

made on its test set. It selects ResNet50 because the candidate macro-F1

scores are within 0.5% and the notebook's timing result favors it. This means

the test results influenced model selection and are not a completely

independent estimate. The supplied notebook outputs do not establish

performance on independently collected field images.



**Diagnosis and treatment limits:** the classifier recognizes only the

15 trained labels. An unfamiliar crop, disease, image background, lighting,

or field condition may produce a confident but incorrect label. Grad-CAM

highlights image regions relevant to a model score; it is not causal proof.

The optional affected-area display is an image segmentation estimate and

should not be interpreted as a laboratory disease-severity measurement.

Treatment content is application guidance, not output of the ResNet50 model;

follow local extension-service advice and product labels.



## 5. Other application features



### Fertilizer guidance



`GET /fertilizer` presents the form; `POST /fertilizer-predict` accepts crop

name and whole-number N/P/K values. The route reads `data/fertilizer.csv`,

compares the entered nutrient values with that crop's table targets, selects

the nutrient with the largest absolute difference, and renders advice from

`utils/fertilizer.py`. This is a rule-based lookup, not a trained fertilizer

model. It does not calculate a laboratory-grade application rate.



### Weather



`GET /api/weather?city=<city>` retrieves current conditions from OpenWeatherMap
when `OPEN_WEATHER_APIKEY` is configured. If no key is available or an
OpenWeatherMap request fails, the app falls back to Open-Meteo geocoding and
current-weather endpoints. Disease guidance may use a supplied city to
include weather context. Network service availability and location matching
are external dependencies; weather is not guaranteed to be available.



### Chat helper



`POST /api/chat` accepts JSON containing a `message` and optional `language`.
When a remote chat API key is configured, the app sends requests to the
OpenAI-compatible chat-completions endpoint set by `LLM_API_URL` (default:
`https://api.openai.com/v1/chat/completions`) using `LLM_MODEL` (default:
`gpt-4o-mini`). It accepts the first available key from `LLM_API_KEY`,
`OPENAI_API_KEY`, or `GROQ_API_KEY`. If no key is configured, the endpoint
uses the local rule-based agriculture helper. If a remote request fails or
returns no usable response, it also falls back to that helper. The response's
`provider` field is `llm` or `local`, not the name of the remote service.
Chat responses should be treated as general assistance, not verified
agronomic diagnosis.



### Accounts and activity dashboard



Signup and login use SQLite through Flask-SQLAlchemy. Passwords are hashed

with bcrypt. Authenticated prediction and fertilizer actions can be stored in

the `FarmActivity` table and displayed on the dashboard. The development

secret key is generated per process unless `SECRET_KEY` is provided; set a

stable secret in a real deployment to preserve sessions across restarts.



### Languages and frontend



The app templates are under `templates/`, and assets and translation

resources are under `static/`. The request language context currently accepts

English (`en`), Hindi (`hi`), Marathi (`mr`), and Telugu (`te`); unsupported

language values fall back to English.



## 6. Routes



| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Home page |
| `/home` | GET | Redirect to home |
| `/signup` | GET, POST | Account registration |
| `/login` | GET, POST | Account login |
| `/logout` | GET | End login session |
| `/dashboard` | GET | Authenticated activity dashboard |
| `/crop-recommend` | GET | Crop recommendation form |
| `/crop-predict` | POST | Crop model inference (HTML form or JSON) |
| `/soil-predict` | GET, POST | Soil image form and inference |
| `/disease-predict` | GET, POST | Disease image form and result |
| `/predict` | POST | Disease image prediction result route |
| `/fertilizer` | GET | Fertilizer form |
| `/fertilizer-predict` | POST | Nutrient target lookup and advice |
| `/api/weather` | GET | Current weather lookup by city |
| `/api/chat` | POST | Chat helper |



## 7. Local setup and operation



Use Windows PowerShell from the project root:



```powershell

py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip

python -m pip install -r requirements.txt

python app.py

```



The Flask development server defaults to `http://127.0.0.1:5001`. Relevant

environment variables:



| Variable | Required? | Purpose |
|---|---|---|
| `SECRET_KEY` | Recommended | Stable Flask session signing key; set in the process environment before startup |
| `OPEN_WEATHER_APIKEY` | Optional | OpenWeatherMap current-weather API authentication; Open-Meteo is the fallback |
| `LLM_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY` | Optional | First configured key enables remote OpenAI-compatible chat; local chat works without a key |
| `LLM_API_URL` | Optional | Chat-completions endpoint; defaults to `https://api.openai.com/v1/chat/completions` |
| `LLM_MODEL` | Optional | Remote chat model; defaults to `gpt-4o-mini` |
| `FLASK_HOST` | Optional | Bind address; defaults to `127.0.0.1` |
| `PORT` | Optional | Port; defaults to `5001` |
| `FLASK_DEBUG` | Optional | Enable Flask debug mode only for local development |



Keep credentials out of source control. The app loads `.env` after importing
`config.py`, so a `SECRET_KEY` stored only in `.env` is not used by the current
startup sequence; set `SECRET_KEY` in the process environment before starting
the app. The chat and weather integrations read their settings after `.env`
is loaded.
Never commit API keys, session secrets, or user data.



The app resolves model and data paths relative to `app.py`, so it should be

started from any working directory as long as the project files and installed

dependencies are available. Model files must remain at their expected

locations. If an artifact is missing or incompatible, the affected prediction

route should report that the model is unavailable rather than substitute a

different model.



## 8. Validation and tests



Focused model integration tests:



```powershell

.\.venv\Scripts\python.exe test_model_integrations.py

.\.venv\Scripts\python.exe test_crop_accuracy_display.py

.\.venv\Scripts\python.exe test_disease_weather.py

```



The integration test module checks crop output against the exported model,

soil class mapping and displayed test metric, disease checkpoint labels,

probabilities and model display, and behavior when a model is unavailable.

These tests verify application wiring; they do not independently reproduce

the notebooks' training runs or establish generalization to new farms.



## 9. Metrics: how to interpret them



- **Accuracy** is the fraction of evaluated examples assigned the correct

  class.

- **Precision** measures how often predictions for a class were correct;

  **recall** measures how many examples of a class were found.

- **Macro** averages give each class equal weight. **Weighted** averages weight

  classes by their support.

- **Macro-AUC** summarizes one-vs-rest ranking performance across classes;

  it does not mean that predicted probabilities are calibrated.

- **Log-loss** penalizes confidently wrong probability assignments; lower is

  better.

- A **confidence score** on a single uploaded image is the model's softmax

  output, not a guaranteed probability that the diagnosis is true.

- Reported notebook latency and model size are specific to those evaluation

  outputs; they are not production service-level objectives.



The soil report uses a validation split to choose its model, then reports its

test split. Crop and disease notebooks use their test splits in candidate

selection as described above; those two reported test scores are therefore

potentially optimistic as final unbiased estimates. Re-evaluate against a

new, field-representative, untouched dataset before making high-stakes or

commercial claims.



## 10. Known limitations and recommended follow-up



1. Image models were evaluated on curated datasets. Field photos can differ

   substantially in lighting, camera, soil moisture, leaf age, background,

   crop variety, and disease prevalence.

2. The soil classifier predicts only four visual classes and cannot measure

   chemical or physical soil properties.

3. The disease classifier's actual deployed class set has 15 labels, even

   though the broader PlantVillage dataset is often described as having more.

   Other diseases and crops are outside its output vocabulary.

4. Crop and disease model selection touched their test splits in the supplied

   notebook workflows. New holdout data and external validation are needed

   for independent performance estimates.

5. Disease treatment advice, fertilizer advice, static soil crop suggestions,

   and dashboard action-calendar entries are application logic, not learned

   model outputs.

6. Grad-CAM is a visual explanation technique, not proof of what caused a

   prediction. The lesion/affected-area estimate is also an approximation.

7. Local image datasets used for soil and disease notebook training are not

   included. Reproducing training requires obtaining the referenced datasets

   and configuring notebook paths.

8. The bundled Flask server is a development server. Use a properly

   configured production WSGI server, HTTPS, persistent secret management,

   request limits, database backups, and access controls before public

   deployment.

9. Validate all chemical and pesticide recommendations against product

   labels and local agricultural extension guidance. The application is a

   decision-support prototype, not a substitute for professional advice.



## 11. Source of truth



Runtime behavior is implemented in `app.py`, `config.py`, the files in

`utils/`, and the templates. Dataset and training-method descriptions come

from the three notebooks listed in this document. Model evaluation numbers

come from their executed outputs and the soil/disease report files under

`model/`. When notebook comments, displayed outputs, and report files

disagree, the documentation prefers the actual exported artifact metadata,

executed metrics, and current application inference path, and calls out

evaluation limitations rather than silently reconciling them.



## 12. Report-ready project definition



### 12.1 Problem statement



Farm decisions depend on several kinds of evidence: soil nutrient readings,

soil appearance, crop symptoms, local weather, and the farmer's intended

crop. This prototype provides a single web interface for three distinct

prediction tasks and several supporting guidance workflows:



1. Recommend one of 22 crop labels from seven numeric soil/climate inputs.

2. Classify a soil photograph into one of four visual soil categories.

3. Classify a leaf photograph into one of 15 trained disease/healthy labels.

4. Provide nutrient-difference and disease-treatment guidance using

   application rules and data tables.

5. Add optional weather context, conversational assistance, user accounts,

   and a user activity history.



The tasks deliberately remain separate. Soil-image classification does not

feed nutrient values into the crop model, and the crop model does not infer a

soil class from a photograph.



### 12.2 Project aim and objectives



**Aim:** provide a web-based prototype that turns selected farm inputs and

images into readable agricultural decision support.



**Implementation objectives:**



- Provide browser forms for numeric crop inputs and image uploads.

- Load the trained artifacts at their configured project-relative paths.

- Keep each model's feature order, label order, and image preprocessing

  consistent with its exported model contract.

- Present class confidence/probabilities and available explanations with the

  result rather than returning an unlabeled prediction.

- Fail visibly when a required model is absent or incompatible.

- Keep auxiliary recommendations identifiable as rule-based or externally

  sourced rather than presenting them as additional model predictions.

- Provide account-aware history for selected activities.



### 12.3 Scope and non-goals



| In scope | Not established by the current implementation |
|---|---|
| Single-image soil and leaf classification | Continuous field monitoring or sensor ingestion |
| Numeric crop recommendation for one set of readings | Farm-wide crop planning or yield forecasting |
| Current weather lookup by city | Long-term climate forecasts or outbreak prediction |
| Rule-based nutrient and disease guidance | Lab-validated fertilizer prescriptions |
| Web session, account, and activity history | Multi-tenant production identity management |
| Grad-CAM visualization | Causal explanations or a guarantee that highlighted regions are biologically decisive |
| Curated-split notebook metrics | Independent external clinical/agronomic validation |



This distinction is important for a project report: the project is a

decision-support prototype, not a certified diagnostic or agronomic service.



### 12.4 Stakeholders and operating assumptions



| Stakeholder | Primary interaction | Assumption or constraint |
|---|---|---|
| Farmer / end user | Enter crop inputs, upload a soil/leaf image, review guidance | Has a browser and usable image or field readings |
| Project operator | Install dependencies, configure secrets, run the web server | Maintains model files, data files, and database |
| Model developer | Run notebooks, audit datasets, export artifacts | Has access to notebook datasets and a compatible training environment |
| Agricultural advisor | Interpret the prediction with local knowledge | Should validate advice against field observations and authoritative local recommendations |



## 13. Functional requirements and use cases



These requirements describe observable current behavior, not proposed future

features.



| ID | Requirement | Main route/module | Success output |
|---|---|---|---|
| FR-01 | Show the project landing page and links to feature pages | `GET /`, `templates/index.html` | Home page rendered |
| FR-02 | Accept seven crop-recommendation numeric inputs | `/crop-recommend`, `/crop-predict` | Crop label and model details rendered or returned |
| FR-03 | Return crop model explanation and counterfactual candidates to JSON clients | `app.py` crop helpers | JSON includes `xai` and `counterfactuals` |
| FR-04 | Accept an image for soil classification | `POST /soil-predict` | Soil class, confidence, probability ranking and guidance |
| FR-05 | Generate a soil Grad-CAM overlay when generation succeeds | `generate_soil_gradcam` | Overlay appears on soil result page |
| FR-06 | Accept a leaf image and optional city | `POST /disease-predict` | Disease label, confidence, treatment and optional weather context |
| FR-07 | Return up to five disease probabilities and model explanation | disease classifier and result template | Ranked alternatives and Grad-CAM when available |
| FR-08 | Provide nutrient-difference fertilizer guidance | `/fertilizer-predict` | Advice selected from crop nutrient targets and N/P/K difference |
| FR-09 | Retrieve current weather for a supplied city | `GET /api/weather` | Weather object or structured error |
| FR-10 | Respond to farm-related chat queries | `POST /api/chat` | Remote OpenAI-compatible response when configured, otherwise a local rule-based response |
| FR-11 | Register and authenticate users | `/signup`, `/login`, `/logout` | Session-based access |
| FR-12 | Record and display selected activities for signed-in users | `FarmActivity`, `/dashboard` | Recent activity list |
| FR-13 | Report inference/model availability failures | Model-loading and prediction routes | Error response/page; no substitute prediction |



### Use case A: crop recommendation



**Actor:** farmer or API client.



**Preconditions:** crop model artifact is present and compatible; seven model

features are supplied.



**Main flow:** open the crop form, enter N/P/K, temperature, humidity, pH, and

rainfall, submit, construct a one-row pandas frame in the artifact feature

order, run the Random Forest, render the selected label and explanation.



**Alternative flow:** missing or invalid values produce a 400 response; an

unavailable model produces a 503 response. The app does not silently switch

to a legacy crop model.



### Use case B: soil analysis



**Actor:** farmer.



**Preconditions:** DenseNet121 artifact and soil comparison report exist.



**Main flow:** upload a JPG/JPEG/PNG file, validate and save it under the

configured upload directory with a generated filename, preprocess as RGB,

classify, map probabilities to the four report classes, compute Grad-CAM,

load the selected class profile, render result and alternatives.



**Alternative flow:** invalid extensions, malformed images, unsupported

classes, missing artifacts, or inference errors return an error page/status.

Grad-CAM failure is logged and the classification result can still render

without an overlay.



### Use case C: disease analysis



**Actor:** farmer.



**Preconditions:** disease checkpoint is present; its architecture and class

metadata are valid.



**Main flow:** upload a leaf image and optionally enter a city, run RGB

preprocessing and ResNet50 inference, rank class probabilities, compute

Grad-CAM, retrieve optional weather, generate rule-based disease guidance,

run the lesion segmentation estimate, and render the result.



**Alternative flow:** unavailable or incompatible model returns an error.

Weather lookup can fail without invalidating the model classification.

Grad-CAM and lesion segmentation are independently optional result elements.



### Use case D: fertilizer recommendation



**Actor:** farmer.



**Preconditions:** selected crop exists in `data/fertilizer.csv`.



**Main flow:** enter N/P/K and crop, retrieve crop's tabular target values,

compute target-minus-entered differences, select the largest absolute

difference, and show advice for the corresponding nutrient direction.



**Alternative flow:** invalid whole-number values or unknown crop selections

return a form error.



## 14. Detailed model design and algorithms



### 14.1 Crop feature contract and inference



The artifact's exact input feature order is:



```text

N, P, K, temperature, humidity, ph, rainfall

```



| Feature | UI description | Type passed to estimator |
|---|---|---|
| `N` | Nitrogen | Numeric, converted to float |
| `P` | Phosphorous | Numeric, converted to float |
| `K` | Potassium | Numeric, converted to float |
| `temperature` | Temperature in °C | Numeric, converted to float |
| `humidity` | Relative humidity (%) | Numeric, converted to float |
| `ph` | Soil pH | Numeric, converted to float |
| `rainfall` | Rainfall in mm | Numeric, converted to float |



The numeric values are assembled into a pandas `DataFrame`; column order is

the feature list serialized in `BestCropRecommendation.pkl`. The serialized

object includes the fitted estimator, label encoder, model label, ordered

features, and selected test metrics.



**Selected estimator:** Random Forest Classifier with 18 estimators, Gini

criterion, maximum tree depth 6, `max_features='log2'`, bootstrap enabled,

and seed 42. The remaining scikit-learn defaults are retained in the

serialized estimator (for example `min_samples_leaf=1` and

`min_samples_split=2`).



**Result semantics:** the predicted class is one of

apple, banana, blackgram, chickpea, coconut, coffee, cotton, grapes, jute,

kidneybeans, lentil, maize, mango, mothbeans, mungbean, muskmelon, orange,

papaya, pigeonpeas, pomegranate, rice, or watermelon.



### 14.2 Soil classifier design



The selected exported model is DenseNet121 with a four-unit softmax output.

The notebook model takes 224 × 224 RGB images, applies its training

augmentation layer (inactive for inference), calls an ImageNet-pretrained

DenseNet121 backbone without its top classifier, applies global average

pooling, dropout with rate 0.35, and a four-class dense head. The training

workflow first trains the head with the backbone frozen, then fine-tunes the

last 40 backbone layers while keeping batch-normalization layers frozen.



The app's `model_predict` function resizes and converts the image to a raw

RGB array; the model's preprocessing layers apply the model-specific input

normalization during inference. The Grad-CAM helper follows the notebook's

separate DenseNet-backbone/head calculation and creates a 45% heatmap blend

with the resized input.



The comparison-only SoilNet is a custom CNN that accepts 150 × 150 RGB

images. Its notebook graph applies augmentation and 1/255 rescaling, then

convolutional blocks with 32, 64, and 128 filters, pooling and dropout,

followed by flattening, a 1,024-unit dense layer, batch normalization,

ReLU, dropout, and a four-class output layer. The current Flask app does

**not** load SoilNet; the selected runtime artifact is DenseNet121.



| Output index | Class |
|---:|---|
| 0 | Alluvial |
| 1 | Black |
| 2 | Clay |
| 3 | Red |



This mapping is checked against `model/comparison_report.json` before the

classifier is accepted.



### 14.3 Disease classifier design



The selected checkpoint is a PyTorch ResNet50. It uses torchvision's

ImageNet-1K V2 pretrained ResNet50 backbone and replaces the final fully

connected head with dropout (0.3) and a linear layer sized to 15 output

classes. The runtime loader verifies `arch == "ResNet50"`, restores the

serialized state dictionary, canonicalizes a small set of label aliases, and

checks that class labels are unique.



**Inference transform:**



1. Convert to RGB.

2. Resize to 224 × 224.

3. Convert pixels to a tensor.

4. Normalize channels with mean `[0.485, 0.456, 0.406]` and standard

   deviation `[0.229, 0.224, 0.225]`.

5. Run inference mode, apply softmax, and return the top five probabilities.



The checkpoint class order is stored with the checkpoint and is used for

mapping scores back to labels. The test metric is kept in

`model/plant_disease_metrics.json`; the checkpoint itself does not contain

the `test_accuracy` or `test_examples` values.



Disease labels in the original checkpoint:



1. Pepper__bell___Bacterial_spot

2. Pepper__bell___healthy

3. Potato___Early_blight

4. Potato___Late_blight

5. Potato___healthy

6. Tomato_Bacterial_spot

7. Tomato_Early_blight

8. Tomato_Late_blight

9. Tomato_Leaf_Mold

10. Tomato_Septoria_leaf_spot

11. Tomato_Spider_mites_Two_spotted_spider_mite

12. Tomato__Target_Spot

13. Tomato__Tomato_YellowLeaf__Curl_Virus

14. Tomato__Tomato_mosaic_virus

15. Tomato_healthy



The label normalization makes the output more consistent with existing

treatment mappings; it does not add classes or change the checkpoint output

indices.



### 14.4 Grad-CAM and lesion-area explanation



Grad-CAM computes gradients of a selected class score with respect to a

convolutional feature map, averages the gradients spatially to form channel

weights, sums weighted feature maps, applies ReLU, normalizes the heatmap,

and overlays the result on the source image.



- Disease Grad-CAM targets the last residual block (`layer4[-1]`) of ResNet50.

- Soil Grad-CAM uses the nested DenseNet121 backbone and the head layers

  following it, matching the relevant notebook implementation.

- Heatmaps show regions associated with the score; they are not an

  independent prediction and do not establish causal evidence.



Disease lesion analysis is a separate pipeline. **The application code

supports both paths:** if `model/leaf_lesion_unet.pt` exists and loads into

the declared `LesionUNet` architecture in `utils/lesion_analysis.py`, its

sigmoid output is thresholded to form a lesion mask; otherwise, the code

falls back to HSV/color-based segmentation using OpenCV and NumPy. If U-Net

loading or inference fails, the same color-based fallback is used. The

resulting estimate is the ratio of detected lesion pixels to detected leaf

pixels, after restricting analysis size.



The expected U-Net checkpoint is **not present** in the project model

directory, and the project does not include documented U-Net training,

dataset, or evaluation results. Therefore, the current project cannot claim

that a trained/evaluated U-Net is being used. With the provided files, the

HSV/OpenCV/NumPy fallback is the active lesion-segmentation method. Its

displayed severity is explicitly an image-based estimate, not a ground-truth

pathology measurement.



## 15. Detailed dataset inventory



| Data asset | Location or source | Shape / scale | Runtime role | Availability |
|---|---|---|---|---|
| Crop recommendation table | `data/Crop_recommendation.csv`; duplicate processed copy under `Data-processed/` | 2,200 rows × 8 columns; 22 crop classes | Training/reference data; the deployed estimator loads from pickle | Included |
| Fertilizer targets | `data/fertilizer.csv`; duplicate processed copy under `Data-processed/` | 22 rows × 7 columns including crop and nutrient columns | Rule-based target lookup | Included |
| Soil image dataset | Notebook's Google Drive path `Soil image` | 672 reported examples after conflict exclusion; 4 classes | Soil model training/evaluation | Not included |
| Plant disease images | Notebook's PlantVillage archive path | 20,638 images; 15 classes in executed run | Disease model training/evaluation | Not included |



### Data quality, splits, and limitations



**Crop data:** each of the 22 labels has 100 rows in the local CSV. The

notebook's test split has 40 rows per class. It reports a stratified random

split with seed 42. The supplied notebook's comparison script does not use a

separate validation set for selecting the final winner.



**Soil images:** the report records train/validation/test sizes of 470/101/101

and class order Alluvial, Black, Clay, Red. One exact-hash conflict group was

excluded. The report explicitly says visually similar near duplicates were

not searched for. The source folder contents and camera/collection conditions

are not present in the repository, so representativeness cannot be checked

from this project copy.



**Plant disease images:** the executed run contains 20,638 examples and 15

classes, despite the broader dataset name being commonly associated with more

classes. The actual model contract is the 15-class output list in the

checkpoint. The archive is outside this project, so split membership,

duplicates, and collection conditions cannot be independently re-audited

from the application repository alone.



No evidence in the checked-in artifacts establishes that disease or soil test

images are independent at the plant, field, or acquisition-session level.

Where datasets contain multiple photographs of the same plant or related

specimens, image-level random splitting may overstate generalization.



## 16. HTTP interfaces and data contracts



### 16.1 Crop model form and JSON



`POST /crop-predict` accepts either HTML form fields or JSON. All seven keys

are required and numeric:



```json

{

  "N": 90,
  "P": 42,
  "K": 43,
  "temperature": 20.8,
  "humidity": 82,
  "ph": 6.5,
  "rainfall": 202.9

}

```



An observed example with the current artifact returns `rice` and model

`Random Forest`; this is an example of a request, not a benchmark case.

JSON response fields include:



| Field | Meaning |
|---|---|
| `crop` | Predicted crop label |
| `model` | Name read from artifact metadata |
| `model_test_accuracy_percent` | Serialized selected-model test accuracy × 100 |
| `explanation` | Human-readable input/model summary |
| `xai.method` | SHAP or supported feature-importance method, or model-input fallback |
| `xai.contributions` | Ranked feature/value/direction entries |
| `counterfactuals` | Small input changes that produced a different model label |
| `error` | Error description when an API request fails |



Missing or nonnumeric required values produce HTTP 400. An unavailable

trained model produces HTTP 503.



### 16.2 Soil image form



`POST /soil-predict` uses multipart form data with a file field named

`soil_image`. Accepted filename suffixes are `png`, `jpg`, and `jpeg`.

Successful HTML results provide the predicted soil, confidence as a

percentage, sorted probability alternatives, DenseNet121 and held-out test

accuracy, class profile guidance, and (when generated) a soil Grad-CAM image.

The standard HTML route renders an error page for invalid uploads and returns

503 for unavailable model/inference failures.



### 16.3 Disease image form and image endpoint



`POST /disease-predict` uses multipart field `file`; optional `city` adds a

weather lookup. It returns an HTML page showing the class, confidence, top

alternatives, ResNet50/test metric, optional Grad-CAM, lesion visualization,

guidance, and weather context.



`POST /predict` also accepts multipart field `file`. Despite its generic

route name, the current handler returns the simpler `result.html` template

with the top result and original image; use `/disease-predict` for the

complete disease workflow.



### 16.4 Weather and chat JSON



`GET /api/weather?city=...` returns current weather fields when available.

Missing city returns HTTP 400; unavailable city/service returns an error

response (typically 404 for an unknown city or 503 for temporary service

failure).



`POST /api/chat` accepts:



```json

{"message": "How should I monitor my crop?", "language": "en"}

```



An empty message returns HTTP 400. The response includes `response`,
`success`, and `provider` (`llm` or `local`). With no remote key, or if the
remote request fails or returns no usable content, the local rule-based
helper supplies the response.



## 17. Persistence and data model



The SQLite database path is project-relative:

`instance/farmers_database.db`. SQLAlchemy creates the declared tables during

application initialization.



### `User`



| Column | Type | Constraints / role |
|---|---|---|
| `id` | Integer | Primary key |
| `name` | String(100) | Required |
| `email` | String(100) | Unique; used to retrieve the current user |
| `password` | String(100) | Stores bcrypt hash, not the submitted password |



The login session stores the user's email. The password verification method

uses bcrypt comparison.



### `FarmActivity`



| Column | Type | Constraints / role |
|---|---|---|
| `id` | Integer | Primary key |
| `user_id` | Integer | Required indexed foreign key to `user.id` |
| `activity_type` | String(40) | Category such as crop, soil, disease, or fertilizer |
| `title` | String(160) | Activity title |
| `summary` | String(500) | Human-readable outcome |
| `details` | Text | Optional JSON or extended input details |
| `created_at` | DateTime | Required UTC timestamp, indexed |



Activity is recorded only when a signed-in user is available. The dashboard

shows up to 12 recent activities and derives summaries from the most recent

activity of each type.



### Uploaded/generated image handling



The soil route stores the uploaded source image in the configured `uploads/`

directory using a random prefix and a secured filename. Disease classification

operates on the uploaded file during the request; Grad-CAM/lesion display

images are written to static image storage. The current documented workflow

does not define a retention/cleanup schedule for these generated or uploaded

files; deployment operators should define one and consider privacy and disk

usage.



## 18. Runtime, deployment, and operations



### Startup sequence



1. Import application modules and resolve `BASE_DIR` from `app.py`.

2. Load the crop pickle artifact and its metadata when the file is available.

3. Configure Flask, SQLite, upload paths, and SQLAlchemy tables.

4. When launched as a script, preload the soil model before starting Flask.

5. Disease model loads on first request that needs it and is cached in the

   process.

6. Start the development server with reloader disabled and threading disabled;

   defaults are host `127.0.0.1` and port `5001`.



The trained image models consume significant memory. Running multiple Flask

processes or simultaneously loading the same TensorFlow and PyTorch models for

development tests can exhaust limited-memory machines. Test and server

processes should be run sequentially on constrained systems.



### Configuration and secrets



`config.py` derives the database, uploads, and fertilizer CSV paths from the
project directory. It reads `SECRET_KEY` when `config.py` is imported, before
`app.py` calls `load_dotenv()`. Consequently, set `SECRET_KEY` in the process
environment before startup; a key present only in `.env` is not picked up by
the current import order. Weather and chat settings are read after `.env` is
loaded. A new random development secret is generated if `SECRET_KEY` is
absent, invalidating session cookies whenever the process restarts.



### Production-readiness checks



Before deploying beyond local development:



- Replace Flask's development server with a production WSGI server.

- Configure HTTPS, a fixed secret key, secure cookie flags, host validation,

  and deployment-specific CORS policy.

- Add upload byte/pixel limits, image decompression safeguards, rate limits,

  CSRF protections for browser forms, and file retention cleanup.

- Review access to static generated Grad-CAM/lesion images and uploads.

- Establish SQLite backup and migration strategy or select a production

  database appropriate to expected concurrency.

- Load-test memory use with TensorFlow and PyTorch loaded in the same process;

  determine worker count from measured memory, not CPU count alone.

- Pin and verify model/runtime compatibility in a clean deployment

  environment.

- Keep model and dataset provenance/version metadata with releases.

- Validate agricultural advice and user-facing safety copy with qualified

  local experts.



## 19. Verification record and reproducibility



### Application-level verification



The focused integration suite is `test_model_integrations.py`. It exercises

the crop artifact response, DenseNet soil output/class order and result

template, disease ResNet50 class and probabilities, and model-unavailable

handling. The current set of focused test files also includes

`test_crop_accuracy_display.py` and `test_disease_weather.py`.



The project records live route checks performed previously against the
development server; those historical checks have not been independently
re-run as part of this documentation correction:



- Crop JSON inference returned a crop label, `Random Forest`, and the

  artifact-derived accuracy.

- Soil upload returned a result with `DenseNet121`, its report metric, and a

  generated Grad-CAM image path.

- Disease upload returned a result with `ResNet50`, its sidecar metric, and

  Grad-CAM.



These checks demonstrate that the Flask routes are wired to the expected

artifacts. They are smoke/integration checks, not a repeat of notebook

training or an independent validation campaign.



### Reproducing model training



The three notebooks require the corresponding training datasets and

environment:



1. Install compatible scientific Python, scikit-learn, TensorFlow/Keras,

   PyTorch/torchvision, image, and plotting dependencies.

2. Acquire the crop CSV, soil image folder, and PlantVillage archive from

   their referenced storage locations.

3. Update notebook paths for the current machine or mount Google Drive in

   Colab.

4. Record the exact dataset version, class-folder names, file counts, random

   seeds, and split indices.

5. Execute all data preparation, training, selection, and evaluation cells in

   order; save the notebook outputs and environment record.

6. Export artifacts and reports together. Verify feature/class order and

   preprocessing in the application before deploying.



Notebook runtime outputs may depend on accelerator, library versions, random

state, input file ordering, and notebook cell execution history. Preserve the

executed notebook and artifact metadata for any formal report.



## 20. Recommended final-project report structure



This guide can be used as technical source material for a project report.

Suggested report sections:



1. **Title page and abstract** — project name, authors, institution, and a

   concise summary of implemented capabilities.

2. **Introduction and problem statement** — agricultural context and the

   narrow problems the current prototype addresses.

3. **Aim, objectives, scope, and exclusions** — use Section 12.

4. **Related work and data provenance** — cite original datasets, libraries,

   and model architecture sources separately; do not cite this application

   as evidence that the benchmark generalizes.

5. **Requirements and users** — functional requirements and operating

   assumptions from Section 13.

6. **System design** — architecture diagram, components, routes, data flow,

   database schema, and technology stack from Sections 2, 6, 14, and 17.

7. **Dataset and preprocessing** — dataset inventory, class counts, split

   procedure, transformations, duplicate policy, and limitations from

   Sections 4 and 15.

8. **Model methodology** — algorithms, layer/head design, training setup,

   selection criteria, inference preprocessing, and explanation methods.

9. **Implementation** — Flask routes, model integration, result pages,

   optional services, persistence, and error handling.

10. **Experiments and results** — report each metric with split name,

    example count, class-level tables, and caveats. Use the evaluation

    results and selection-bias notes from Sections 4 and 9.

11. **Testing and verification** — distinguish unit/integration/smoke tests

    from model evaluation.

12. **Limitations, ethics, and safety** — dataset/domain shift, model

    confidence, image privacy, agronomic advice, and production security.

13. **Conclusion and future work** — summarize implemented results and

    propose external validation, more representative data, measured data

    retention, improved authentication/deployment, and agronomist-reviewed

    recommendations.

14. **References and appendices** — cite exact dataset versions, notebook

    versions, library versions, model artifacts, test commands, and

    supplementary confusion matrices or screenshots.



### Report-writing cautions



- Label each reported accuracy by its dataset and split; do not present

  training/validation values as test results.

- Disclose that crop and disease candidate selection used the reported test

  sets. Do not call those results unbiased external validation.

- Do not report the crop notebook's noise-perturbed “accuracy mean/std” as

  repeated-run validation.

- Distinguish the three ML model predictions from rule-based fertilizer,

  weather reasoning, and generated chat responses.

- Use “the model predicted/classified” instead of “the system diagnosed”

  unless independent expert confirmation is available.

- Treat the 99.71% disease score as a result on the curated 3,096-image test

  split, not as expected field accuracy.

- Include negative and safety-related results, including the soil model's

  lower class-level performance on Clay and the fact that image-based soil

  classification cannot measure fertility.



## 21. Glossary



| Term | Meaning in this project |
|---|---|
| Artifact | Serialized fitted model and associated inference metadata |
| Class order | Mapping from model output index to a displayed label |
| Confidence | Softmax score for an individual model output |
| Counterfactual | A small altered crop input that changes the predicted class |
| DenseNet121 | Convolutional neural network used for soil image classification |
| Grad-CAM | Gradient-weighted class activation map for visualizing image regions associated with a class score |
| Held-out test split | Dataset subset reserved for evaluation in the notebook; not necessarily an independent external dataset |
| Macro-F1 | Arithmetic mean of class-level F1 scores |
| Model selection | Choosing a candidate model using a specified metric/selection rule |
| ResNet50 | Residual convolutional network used for leaf disease classification |
| SoilNet | Custom CNN evaluated as a soil-model candidate, not the deployed soil artifact |
| Softmax | Function converting model output logits to normalized class scores |



## 22. Additional class-level evaluation detail



### Soil validation-set class reports



The following values are taken from the soil notebook report. Support is the

number of examples in each class in the validation split.



| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| SoilNet | Alluvial | 0.8889 | 0.7619 | 0.8205 | 42 |
| SoilNet | Black | 0.8947 | 0.9444 | 0.9189 | 18 |
| SoilNet | Clay | 0.5455 | 0.7059 | 0.6154 | 17 |
| SoilNet | Red | 1.0000 | 1.0000 | 1.0000 | 24 |
| DenseNet121 | Alluvial | 0.9487 | 0.8810 | 0.9136 | 42 |
| DenseNet121 | Black | 0.8947 | 0.9444 | 0.9189 | 18 |
| DenseNet121 | Clay | 0.7895 | 0.8824 | 0.8333 | 17 |
| DenseNet121 | Red | 1.0000 | 1.0000 | 1.0000 | 24 |



### Soil test-set class reports for both candidates



| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| SoilNet | Alluvial | 0.8500 | 0.8095 | 0.8293 | 42 |
| SoilNet | Black | 0.8571 | 0.9474 | 0.9000 | 19 |
| SoilNet | Clay | 0.5294 | 0.5294 | 0.5294 | 17 |
| SoilNet | Red | 1.0000 | 1.0000 | 1.0000 | 23 |
| DenseNet121 | Alluvial | 0.9524 | 0.9524 | 0.9524 | 42 |
| DenseNet121 | Black | 0.9444 | 0.8947 | 0.9189 | 19 |
| DenseNet121 | Clay | 0.8889 | 0.9412 | 0.9143 | 17 |
| DenseNet121 | Red | 0.9565 | 0.9565 | 0.9565 | 23 |



### Soil test confusion matrices



Rows represent true classes and columns predicted classes. The order of rows

and columns is Alluvial, Black, Clay, Red.



**SoilNet**



```text

             predicted

             Alluvial  Black  Clay  Red

true Alluvial    34       0     8     0

true Black        1      18     0     0

true Clay         5       3     9     0

true Red          0       0     0    23

```



**DenseNet121**



```text

             predicted

             Alluvial  Black  Clay  Red

true Alluvial    40       0     1     1

true Black        1      17     1     0

true Clay         1       0    16     0

true Red          0       1     0    22

```



These matrix counts explain why aggregate accuracy should be paired with

class-level results: SoilNet's principal observed weakness is Clay, while

DenseNet121 improves its Clay performance on this particular split. The small

number of test examples per class means individual errors noticeably change

the percentages.



## 23. Artifact and provenance traceability



| Runtime behavior | Implementation location | Artifact/report | Notebook evidence |
|---|---|---|---|
| Crop prediction | `app.py`: crop model initialization, `predict_crop`, `/crop-predict` | `model/BestCropRecommendation.pkl` | `notebooks/Crop_Recommendation_Model_final (1).ipynb` |
| Soil model loading and output class order | `app.py`: `_get_soil_model`, `model_predict` | `model/densenet121.keras`, `model/comparison_report.json` | `notebooks/SoilNet_vs_DenseNet121_Colab_full_DL_pipeline (2).ipynb` |
| Soil Grad-CAM | `app.py`: `generate_soil_gradcam`; `templates/soilresult.html` | DenseNet artifact and generated static overlay | Soil notebook Grad-CAM section and `gradcam_densenet` |
| Disease inference and class mapping | `utils/plant_disease_model.py`; `app.py`: `get_disease_pipeline`, `/disease-predict` | `model/best_plant_disease_model.pth` | `notebooks/plant_disease_detection_(2).ipynb` |
| Disease evaluation metric displayed in UI | Disease classifier metadata loader and disease result templates | `model/plant_disease_metrics.json` | Disease notebook's selected-model test evaluation |
| Crop feature explanation | `app.py`: `_crop_explanation` | Same serialized crop estimator | Crop notebook model features and estimator |
| Crop counterfactual suggestions | `app.py`: `_crop_counterfactuals` | Same serialized crop estimator | Runtime application logic |
| Soil crop guidance | `app.py`: `SOIL_PROFILES` | Static source constants | Runtime application logic; not a soil-model output |
| Fertilizer advice | `app.py`: `/fertilizer-predict`; `utils/fertilizer.py` | `data/fertilizer.csv` and rule text | Runtime lookup/rules |
| Disease-specific advice | `utils/disease.py` / recommendation logic in `app.py` | Static recommendation mappings | Runtime lookup/rules |
| User activities | `app.py`: `User`, `FarmActivity`, `_record_activity` | `instance/farmers_database.db` | Runtime application logic |



The runtime system does not execute a notebook on each request. The notebooks

are training/evaluation records; the web application consumes the exported

artifacts and sidecar reports.



## 24. Suggested experiment and reporting protocol



For a stronger academic or product report, the following protocol would

address the evaluation caveats documented above:



1. Freeze a dataset manifest with source, license/permission, file hashes,

   class names, and per-class counts.

2. Detect both exact duplicates and near-duplicates before splitting. Where

   possible, group by plant, field, acquisition session, or source video so

   related images cannot leak between splits.

3. Use a train/validation/test protocol. Use validation data for architecture,

   hyperparameter, and model selection; do not compare candidates on test data.

4. Keep a second external test set collected under different field and camera

   conditions for final generalization checks.

5. Report class-level precision, recall, F1, support, confusion matrices,

   confidence calibration, and uncertainty intervals in addition to

   accuracy.

6. Record random seeds, exact dependency versions, hardware/device, training

   duration, image transformations, selected epoch/checkpoint, and

   preprocessing contract.

7. Test the exported artifact independently from training code by loading it

   in a clean environment and checking class order, output shape, and a

   reproducible fixture prediction.

8. Evaluate failure cases: unsupported crop/disease, healthy leaves,

   poor-focus and low-light photos, mixed backgrounds, multiple leaves,

   visually ambiguous soils, and out-of-distribution images.

9. Have qualified agronomy/domain experts review recommendation text and

   clinically/agronomically meaningful labels before presenting the output

   as advice.

10. Version the data manifest, notebook, artifact, report JSON, runtime code,

    and UI together so a reported metric can be traced to the exact deployed

    files.



This protocol is a recommendation for future validation; it is not evidence

that these additional experiments have already been performed.
