


# _________________------------------------------OLD CRop IMage UPLOad Code______________------------------

 
# from __future__ import division, print_function
# import sys
# import os
# import glob
# import re
# import numpy as np

# # Keras
# from keras.models import load_model
# from keras.preprocessing import image

# # Flask utils
# from flask import Flask, redirect, url_for, request, render_template
# from werkzeug.utils import secure_filename
# from gevent.pywsgi import WSGIServer

# # Define a flask app
# app = Flask(__name__)

# MODEL_PATH = 'Model.hdf5'

# # Load your trained model
# print(" ** Model Loading **")
# model = load_model(MODEL_PATH)
# print(" ** Model Loaded **")
# model._make_predict_function()



# def model_predict(img_path, model):
#     img = image.load_img(img_path, target_size=(224, 224))

#     # Preprocessing the image
#     x = image.img_to_array(img)
#     x = np.expand_dims(x, axis=0)

#     x = x/255

#     preds = model.predict(x)
#     d = preds.flatten()
#     j = d.max()
#     li=['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']
#     for index,item in enumerate(d):
#         if item == j:
#             class_name = li[index].split('___')
#     return class_name


# @app.route('/')
# def index():
#     # Main page
#     return render_template('index.html')


# @app.route('/predict', methods=['GET', 'POST'])
# def upload():
#     if request.method == 'POST':
#         # Get the file from post request
#         f = request.files['file']

#         # Save the file to ./uploads
#         basepath = os.path.dirname(__file__)
#         file_path = os.path.join(
#             basepath, 'uploads', secure_filename(f.filename))
#         f.save(file_path)

#         # Make prediction
#         class_name = model_predict(file_path, model)

#         result = str(f"Predicted Crop:{class_name[0]}  Predicted Disease:{class_name[1].title().replace('_',' ')}")               
#         return result
#     return None


# if __name__ == '__main__':
#     app.run(debug=True)


# ---------------------------------------New Code  CROP Disease Prediction Code________----------------------------------------------------------------------


from __future__ import division, print_function
import io
import json
import re
import numpy as np
from flask import Flask, request, render_template, jsonify, redirect, url_for ,session , flash, g
from werkzeug.utils import secure_filename
import requests
from PIL import Image
import base64
import uuid
from utils.disease import disease_dic
from utils.fertilizer import fertilizer_dic
from utils.lesion_analysis import analyze_lesions
from markupsafe import Markup
import config
import pickle
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
import bcrypt
import os
import numpy as np
from PIL import Image
tf = None
load_img = img_to_array = None
DepthwiseConv2D = None
import pandas as pd
from dotenv import load_dotenv
from pathlib import Path
from datetime import datetime, timezone
from utils.plant_disease_model import ResNet50PlantDiseaseClassifier
shap = None
pipe = None


#  Firebase auth initialization


# cred = credentials.Certificate("reboot.json")
# # firebase_admin.initialize_app(cred)


# #  firestore client  initilaziation

# db = firestore.client()


# Loading crop recommendation model

BASE_DIR = Path(__file__).resolve().parent
crop_model_dir = BASE_DIR / 'model'
selected_crop_model_path = crop_model_dir / 'BestCropRecommendation.pkl'
crop_recommendation_model = None
crop_recommendation_label_encoder = None
crop_recommendation_feature_names = ('N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall')
crop_recommendation_model_name = 'Trained model unavailable'
crop_recommendation_metrics = {}
crop_recommendation_test_accuracy_percent = None
if selected_crop_model_path.is_file():
    try:
        with selected_crop_model_path.open('rb') as model_file:
            crop_model_artifact = pickle.load(model_file)
        if isinstance(crop_model_artifact, dict) and 'model' in crop_model_artifact:
            loaded_crop_model = crop_model_artifact['model']
            loaded_feature_names = tuple(
                crop_model_artifact.get(
                    'feature_names',
                    getattr(loaded_crop_model, 'feature_names_in_', crop_recommendation_feature_names),
                )
            )
        else:
            raise ValueError("Crop model artifact must include its model metadata.")
        if not hasattr(loaded_crop_model, 'predict'):
            raise ValueError("Crop model artifact does not contain a prediction model.")
        if not loaded_feature_names:
            raise ValueError("Crop model artifact does not declare its input features.")
        loaded_metrics = crop_model_artifact.get('metrics', {})
        test_accuracy = loaded_metrics.get('test_accuracy')
        if test_accuracy is not None:
            test_accuracy = float(test_accuracy)
            if not np.isfinite(test_accuracy) or not 0 <= test_accuracy <= 1:
                raise ValueError("Crop model test accuracy must be between 0 and 1.")

        crop_recommendation_model = loaded_crop_model
        crop_recommendation_label_encoder = crop_model_artifact.get('label_encoder')
        crop_recommendation_model_name = crop_model_artifact.get('model_name', 'Selected crop model')
        crop_recommendation_metrics = loaded_metrics
        crop_recommendation_feature_names = loaded_feature_names
        if test_accuracy is not None:
            crop_recommendation_test_accuracy_percent = test_accuracy * 100
    except (OSError, pickle.PickleError, EOFError, AttributeError, ImportError, TypeError, ValueError) as exc:
        app.logger.exception("Unable to load crop recommendation model: %s", exc)

labels = ['Chalky Soil', 'Mary Soil', 'Sand', 'Slit Soil', 'Alluvial Soil', 'Black Soil', 'Clay Soil', 'Red Soil']
SOIL_CLASSES = ('Alluvial', 'Black', 'Clay', 'Red')
SOIL_MODEL_PATH = BASE_DIR / 'model' / 'densenet121.keras'
SOIL_MODEL_REPORT_PATH = BASE_DIR / 'model' / 'comparison_report.json'
soil_model_name = None
soil_model_test_accuracy = None

# Load models with custom_objects to handle layer name issues
def _load_tensorflow_dependencies():
    global tf, load_img, img_to_array, DepthwiseConv2D
    if tf is not None:
        return True
    try:
        import tensorflow as tensorflow_module
        from tensorflow.keras.utils import load_img as keras_load_img, img_to_array as keras_img_to_array
        from tensorflow.keras.layers import DepthwiseConv2D as keras_depthwise_conv2d
    except ImportError:
        return False
    try:
        tensorflow_module.config.threading.set_intra_op_parallelism_threads(2)
        tensorflow_module.config.threading.set_inter_op_parallelism_threads(1)
    except (AttributeError, RuntimeError):
        pass
    tf = tensorflow_module
    load_img = keras_load_img
    img_to_array = keras_img_to_array
    DepthwiseConv2D = keras_depthwise_conv2d
    return True


def load_model_safely(model_path):
    """Load model with error handling for layer name issues"""
    if not _load_tensorflow_dependencies() or not Path(model_path).is_file():
        return None
    custom_objects = {}
    if DepthwiseConv2D is not None:
        class CompatibleDepthwiseConv2D(DepthwiseConv2D):
            @classmethod
            def from_config(cls, layer_config):
                layer_config = dict(layer_config)
                layer_config.pop('groups', None)
                return super().from_config(layer_config)

        custom_objects['DepthwiseConv2D'] = CompatibleDepthwiseConv2D
    try:
        return tf.keras.models.load_model(
            model_path,
            compile=False,
            custom_objects=custom_objects,
            safe_mode=True,
        )
    except Exception as exc:
        app.logger.exception("Could not load soil model %s: %s", model_path, exc)
        return None

soil_model = None

# Load the model once and reuse it
SoilNet = None


def _get_soil_model():
    global SoilNet, soil_model_name, soil_model_test_accuracy
    if SoilNet is None:
        if not SOIL_MODEL_PATH.is_file():
            app.logger.error("Soil model file is missing: %s", SOIL_MODEL_PATH)
            return None
        if not SOIL_MODEL_REPORT_PATH.is_file():
            app.logger.error("Soil model class/metric report is missing: %s", SOIL_MODEL_REPORT_PATH)
            return None

        try:
            report = json.loads(SOIL_MODEL_REPORT_PATH.read_text(encoding='utf-8'))
            if report.get('selected_model') != 'DenseNet121':
                raise ValueError("Soil report does not select the DenseNet121 model.")
            if tuple(report.get('classes_in_output_order', ())) != SOIL_CLASSES:
                raise ValueError("Soil model class order does not match the app labels.")
            soil_metrics = report['models']['densenet121']['test']
            reported_accuracy = float(soil_metrics['accuracy'])
            if not 0 <= reported_accuracy <= 1:
                raise ValueError("Soil test accuracy must be between 0 and 1.")
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            app.logger.exception("Unable to validate soil model report %s: %s", SOIL_MODEL_REPORT_PATH, exc)
            return None

        candidate_model = load_model_safely(SOIL_MODEL_PATH)
        if candidate_model is None:
            return None
        if candidate_model.output_shape[-1] != len(SOIL_CLASSES):
            app.logger.error(
                "Soil model has %s outputs; expected %d classes.",
                candidate_model.output_shape,
                len(SOIL_CLASSES),
            )
            return None
        if candidate_model.input_shape[1:] != (224, 224, 3):
            app.logger.error(
                "Soil model expects input shape %s; expected (224, 224, 3).",
                candidate_model.input_shape,
            )
            return None

        SoilNet = candidate_model
        soil_model_name = 'DenseNet121'
        soil_model_test_accuracy = reported_accuracy
        app.logger.info("Loaded soil prediction model DenseNet121 from %s", SOIL_MODEL_PATH)
    return SoilNet

# Soil types and corresponding crop recommendations
classes = {
    0: "Alluvial Soil:-{ Rice, Wheat, Sugarcane, Maize, Cotton, Soyabean, Jute }",
    1: "Black Soil:-{ Virginia, Wheat, Jowar, Millets, Linseed, Castor, Sunflower }",
    2: "Clay Soil:-{ Rice, Lettuce, Chard, Broccoli, Cabbage, Snap Beans }",
    3: "Red Soil:-{ Cotton, Wheat, Pulses, Millets, Oil Seeds, Potatoes }"
}

SOIL_PROFILES = {
    'Alluvial': {
        'summary': 'Usually fertile and easy to cultivate, with good potential for cereals and field crops.',
        'behavior': 'Often drains reasonably well, but the exact sand, silt, clay, and nutrient balance varies by field.',
        'crops': ['Rice', 'Wheat', 'Sugarcane', 'Maize', 'Cotton', 'Soybean', 'Jute'],
        'actions': ['Check drainage before planting water-heavy crops.', 'Add compost or well-rotted manure to maintain structure.', 'Confirm NPK and pH before applying fertilizer.'],
    },
    'Black': {
        'summary': 'Often holds moisture well and can support deep-rooted crops when drainage is managed.',
        'behavior': 'Can become sticky when wet and hard when dry, so avoid working it when saturated.',
        'crops': ['Wheat', 'Jowar', 'Millets', 'Linseed', 'Castor', 'Sunflower'],
        'actions': ['Wait until the soil is workable before tilling.', 'Use drainage channels where water stands.', 'Confirm NPK and pH before applying fertilizer.'],
    },
    'Clay': {
        'summary': 'Fine-textured soil that can retain water and nutrients but may drain slowly.',
        'behavior': 'Compaction and waterlogging are the main risks, especially after heavy rain.',
        'crops': ['Rice', 'Lettuce', 'Chard', 'Broccoli', 'Cabbage', 'Snap beans'],
        'actions': ['Improve drainage and avoid walking on wet beds.', 'Add organic matter gradually to improve structure.', 'Confirm NPK and pH before applying fertilizer.'],
    },
    'Red': {
        'summary': 'Often well-drained and suitable for crops that tolerate lower moisture retention.',
        'behavior': 'May need organic matter and balanced nutrients to improve water and nutrient holding.',
        'crops': ['Cotton', 'Wheat', 'Pulses', 'Millets', 'Oilseeds', 'Potatoes'],
        'actions': ['Use mulch to reduce moisture loss.', 'Add compost to improve water retention.', 'Confirm NPK and pH before applying fertilizer.'],
    },
}


def build_soil_explanation(prediction, confidence, alternatives=None):
    """Create a simple, soil-specific explanation for the result page."""
    confidence_value = float(confidence or 0) * 100
    alternatives = alternatives or []
    top_alternative = alternatives[0]['label'] if alternatives else None

    explanation_map = {
        'Alluvial': 'Alluvial soil typically shows a mixed, fertile profile with a smoother grain and moderate moisture retention. The model likely favored this class because the image texture and tonal pattern match fertile alluvial soil more closely than the alternatives.',
        'Black': 'Black soil often looks darker and denser, with stronger moisture retention and a heavier texture. In image-based screening, this often appears as a dark, compact surface with less visible grain contrast, which is why the model favored Black soil.',
        'Clay': 'Clay soil is typically fine-textured, dense, and slow-draining. The model is likely interpreting the darker, compact, and moisture-rich appearance as clay, which is why the prediction is leaning toward Clay soil over the other classes.',
        'Red': 'Red soil often appears lighter or reddish with a more open texture and lower moisture retention. The model likely favored Red soil because the image tone and surface pattern were more consistent with a drained, iron-rich soil profile than the denser alternatives.',
    }

    base = explanation_map.get(prediction, 'The model selected this soil type because the image texture and color pattern most closely matched the visual signature of this class.')

    if top_alternative:
        return f"{base} The top alternative was {top_alternative} soil at {alternatives[0]['score']}%, which means the prediction is still fairly specific but not perfectly certain."

    return f"{base} Current confidence is {confidence_value:.0f}%, so this is a model-based estimate rather than a lab-confirmed soil test."


# app = Flask(__name__)
# API key for OpenWeatherMap
# weather_api_key =''

load_dotenv()  # Load environment variables from .env

weather_api_key = os.getenv("OPEN_WEATHER_APIKEY")

def get_weather_data(latitude, longitude, api_key=weather_api_key):
    if api_key:
        url = f"https://api.openweathermap.org/data/2.5/weather?lat={latitude}&lon={longitude}&appid={api_key}&units=metric"
        try:
            response = requests.get(url, timeout=8)
            if response.status_code == 200:
                data = response.json()
                main = data.get('main', {})
                wind = data.get('wind', {})
                return {
                    'temperature': main.get('temp'),
                    'humidity': main.get('humidity'),
                    'pressure': main.get('pressure'),
                    'wind_speed': wind.get('speed', 0)
                }
        except (requests.RequestException, KeyError, TypeError, ValueError):
            pass

    try:
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
                "timezone": "auto",
            },
            timeout=8,
        )
        if response.status_code != 200:
            return None
        data = response.json()
        current = data.get('current') or {}
        return {
            'temperature': current.get('temperature_2m'),
            'humidity': current.get('relative_humidity_2m'),
            'pressure': None,
            'wind_speed': current.get('wind_speed_10m', 0)
        }
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return None


def _get_weather_from_open_meteo(city):
    """No-key fallback for current weather using Open-Meteo."""
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en"},
            timeout=8,
        )
        geo.raise_for_status()
        locations = geo.json().get("results") or []
        if not locations:
            return None, "That city could not be found. Check the spelling and try again."
        location = locations[0]
        latitude = location.get("latitude")
        longitude = location.get("longitude")

        forecast = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
                "timezone": "auto",
            },
            timeout=8,
        )
        forecast.raise_for_status()
        data = forecast.json()
        current = data.get("current") or {}
        weather_code = current.get("weather_code")
        codes = {
            0: "Clear sky",
            1: "Mainly clear",
            2: "Partly cloudy",
            3: "Overcast",
            45: "Foggy",
            48: "Depositing rime fog",
            51: "Light drizzle",
            53: "Moderate drizzle",
            55: "Dense drizzle",
            61: "Slight rain",
            63: "Moderate rain",
            65: "Heavy rain",
            71: "Light snow",
            73: "Moderate snow",
            75: "Heavy snow",
            80: "Rain showers",
            81: "Heavy showers",
            82: "Violent showers",
        }
        return {
            "success": True,
            "city": location.get("name", city),
            "temperature": current.get("temperature_2m"),
            "humidity": current.get("relative_humidity_2m"),
            "description": codes.get(weather_code, "Weather conditions available"),
            "wind_speed": current.get("wind_speed_10m"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }, None
    except (requests.RequestException, TypeError, ValueError):
        return None, "Weather data is temporarily unavailable. Please try again later."


def get_weather_by_city(city):
    """Fetch current weather for an explicitly supplied city."""
    api_key = os.getenv("OPEN_WEATHER_APIKEY", "")
    if api_key:
        try:
            response = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"q": city, "appid": api_key, "units": "metric"},
                timeout=8,
            )
            if response.status_code == 404:
                return None, "That city could not be found. Check the spelling and try again."
            response.raise_for_status()
            data = response.json()
            main = data.get("main", {})
            wind = data.get("wind", {})
            weather = (data.get("weather") or [{}])[0]
            return {
                "success": True,
                "city": data.get("name", city),
                "temperature": main.get("temp"),
                "feels_like": main.get("feels_like"),
                "humidity": main.get("humidity"),
                "description": weather.get("description"),
                "wind_speed": wind.get("speed"),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }, None
        except (requests.RequestException, TypeError, ValueError):
            return _get_weather_from_open_meteo(city)

    return _get_weather_from_open_meteo(city)


recommendations = {
    'Apple___Apple_scab': {
        'fertilizer': 'Copper-based Fungicide',
        'details': 'Apply 150ml per plant if high humidity.',
        'application_method': 'Mix with water and spray.'
    },
    'Apple___Black_rot': {
        'fertilizer': 'Copper-based Fungicide',
        'details': 'Apply 150ml per plant if high humidity.',
        'application_method': 'Mix with water and spray.'
    },
    'Apple___Cedar_apple_rust': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Blueberry___healthy': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Cherry_(including_sour)___Powdery_mildew': {
        'fertilizer': 'Sulfur-based Fungicide',
        'details': 'Use 100g per plant if high temperature.',
        'application_method': 'Dilute in 1L of water and spray thoroughly.'
    },
    'Cherry_(including_sour)___healthy': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Corn_(maize)___Common_rust_': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Corn_(maize)___Northern_Leaf_Blight': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Corn_(maize)___healthy': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Grape___Black_rot': {
        'fertilizer': 'Copper-based Fungicide',
        'details': 'Apply 150ml per plant if high humidity.',
        'application_method': 'Mix with water and spray.'
    },
    'Grape___Esca_(Black_Measles)': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Grape___healthy': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Orange___Haunglongbing_(Citrus_greening)': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Peach___Bacterial_spot': {
        'fertilizer': 'Copper-based Fungicide',
        'details': 'Apply 150ml per plant if high humidity.',
        'application_method': 'Mix with water and spray.'
    },
    'Peach___healthy': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Pepper,_bell___Bacterial_spot': {
        'fertilizer': 'Copper + Mancozeb spray',
        'details': 'Use a copper-based spray plus a preventive fungicide during warm, humid periods; avoid overhead watering.',
        'application_method': 'Spray on foliage every 7-10 days and remove infected leaves promptly.'
    },
    'Pepper,_bell___healthy': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Potato___Early_blight': {
        'fertilizer': 'Chlorothalonil or Mancozeb',
        'details': 'Early blight is favored by warm, wet weather; keep foliage dry and shorten irrigation intervals.',
        'application_method': 'Apply a protectant fungicide to the foliage and remove lower infected leaves.'
    },
    'Potato___Late_blight': {
        'fertilizer': 'Systemic Fungicide + Copper spray',
        'details': 'Late blight spreads rapidly in cool, moist weather; act quickly to prevent spread.',
        'application_method': 'Use a systemic fungicide on the crop and spray the entire canopy before conditions worsen.'
    },
    'Potato___healthy': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Raspberry___healthy': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Soybean___healthy': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Squash___Powdery_mildew': {
        'fertilizer': 'Sulfur-based Fungicide',
        'details': 'Use 100g per plant if high temperature.',
        'application_method': 'Dilute in 1L of water and spray thoroughly.'
    },
    'Strawberry___Leaf_scorch': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Strawberry___healthy': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    },
    'Tomato___Bacterial_spot': {
        'fertilizer': 'Copper + Mancozeb spray',
        'details': 'Bacterial spot spreads in splashing water and high humidity; sanitize tools and reduce overhead irrigation.',
        'application_method': 'Spray copper-based fungicide on the canopy every 5-7 days and remove diseased leaves.'
    },
    'Tomato___Early_blight': {
        'fertilizer': 'Chlorothalonil or Mancozeb',
        'details': 'Early blight is favored by warm, wet conditions and lower canopy crowding.',
        'application_method': 'Apply a protectant fungicide to the foliage and prune infected lower leaves.'
    },
    'Tomato___Late_blight': {
        'fertilizer': 'Systemic Fungicide + Copper spray',
        'details': 'Late blight can spread rapidly under cool, humid weather; act early to stop outbreaks.',
        'application_method': 'Use a systemic fungicide and spray the whole canopy, especially during wet spells.'
    },
    'Tomato___Leaf_Mold': {
        'fertilizer': 'Copper-based Fungicide',
        'details': 'Leaf mold thrives in dense canopies and high humidity; improve airflow and reduce leaf wetness.',
        'application_method': 'Apply copper spray and thin the canopy to improve ventilation.'
    },
    'Tomato___Septoria_leaf_spot': {
        'fertilizer': 'Chlorothalonil or Copper spray',
        'details': 'Septoria leaf spot spreads from lower leaves upward in moist, crowded fields.',
        'application_method': 'Spray protectant fungicide and remove lower infected leaves to reduce inoculum.'
    },
    'Tomato___Spider_mites Two-spotted_spider_mite': {
        'fertilizer': 'Miticide + balanced nutrition',
        'details': 'Spider mites prefer hot, dry conditions; keep plants hydrated and scout the undersides of leaves.',
        'application_method': 'Use a miticide and wash leaves with water before spraying the plant thoroughly.'
    },
    'Tomato___Target_Spot': {
        'fertilizer': 'Chlorothalonil or Strobilurin fungicide',
        'details': 'Target spot is favored by warm, wet weather and can spread quickly through the canopy.',
        'application_method': 'Apply a protective fungicide and avoid unnecessary overhead irrigation.'
    },
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Viral symptoms are not cured by fertilizer; control vector insects and remove severely infected plants.',
        'application_method': 'Apply balanced nutrition to support plant recovery and manage whiteflies around the field.'
    },
    'Tomato___Tomato_mosaic_virus': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'There is no direct cure for mosaic virus; focus on sanitation and reducing transmission at the field level.',
        'application_method': 'Remove infected plants and sanitize tools, gloves, and work surfaces before handling healthy plants.'
    },
    'Tomato___healthy': {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Apply 50g per plant, every two weeks.',
        'application_method': 'Spread around base.'
    }
}



def _normalize_disease_name(disease_name):
    if disease_name is None:
        return ''
    cleaned = str(disease_name).replace('___', '_').replace('__', '_')
    cleaned = re.sub(r'[^a-z0-9]+', '_', cleaned.lower())
    return cleaned.strip('_')


def _find_recommendation(disease_name):
    if disease_name in recommendations:
        return recommendations[disease_name]

    normalized_name = _normalize_disease_name(disease_name)
    for key, value in recommendations.items():
        if _normalize_disease_name(key) == normalized_name:
            return value
    return None


def generate_fertilizer_recommendation(disease_name, latitude, longitude, api_key, city_name=None, weather_data=None):
    exact_recommendation = _find_recommendation(disease_name)
    recommendation = dict(exact_recommendation) if exact_recommendation else {
        'fertilizer': 'General-purpose Fertilizer',
        'details': 'Use a balanced fertilizer according to the crop label and local agricultural guidance.',
        'application_method': 'Apply around the root zone, avoid wetting diseased leaves, and follow the product label.',
    }

    normalized_name = _normalize_disease_name(disease_name)
    if exact_recommendation is None and 'healthy' in normalized_name:
        recommendation['fertilizer'] = 'General-purpose Fertilizer'
        recommendation['details'] = 'This plant appears healthy; use a balanced nutrient program and keep routine monitoring.'
        recommendation['application_method'] = 'Use the crop label rate, apply evenly around the root zone, and maintain regular irrigation.'
    elif exact_recommendation is None and any(term in normalized_name for term in ('virus', 'mosaic', 'curl', 'yellow')):
        recommendation['fertilizer'] = 'General-purpose Fertilizer'
        recommendation['details'] = 'Follow a balanced nutrition plan and manage vector pressure; virus symptoms are often spread by insects.'
        recommendation['application_method'] = 'Apply nutrients at the root zone and use integrated pest control to reduce transmission.'
    elif exact_recommendation is None and any(term in normalized_name for term in ('blight', 'bacterial', 'spot', 'mildew', 'rust', 'scab', 'mold', 'target', 'leaf_scorch')):
        recommendation['fertilizer'] = 'Copper-based Fungicide'
        recommendation['details'] = 'Apply copper-based protection during high humidity and reduce overhead watering to slow spread.'
        recommendation['application_method'] = 'Mix with water and spray the foliage evenly, especially on new growth.'

    if weather_data is None:
        weather_data = get_weather_data(latitude, longitude, api_key)
    result = dict(recommendation)
    temperature = weather_data.get('temperature') if weather_data else None
    humidity = weather_data.get('humidity') if weather_data else None
    normalized_lower = normalized_name.lower()
    location_label = (city_name or '').strip() or 'your field'
    relevant_weather_terms = ('blight', 'spot', 'mold', 'mildew', 'rust', 'scab', 'target', 'leaf')

    if any(term in normalized_lower for term in relevant_weather_terms):
        if humidity is None:
            humidity = 85
        result['details'] += f' Relative humidity in {location_label} is {humidity}%, so improve airflow and avoid overhead watering.'
    elif temperature is not None and temperature > 30 and 'mildew' in normalized_lower:
        result['details'] += f' Field weather in {location_label} is {temperature} C, so inspect new growth frequently.'

    return result

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg'}




def model_predict(image_path, model):
    """
    Predicts the soil type and suggests crops based on the model prediction.
    Returns a 4-item tuple: (prediction, template_name, confidence, alternatives).
    """
    if model is None or load_img is None or img_to_array is None:
        return "Soil prediction model is unavailable. Please configure a trained model.", None, None, []
    try:
        input_shape = getattr(model, 'input_shape', None)
        image_size = input_shape[1:3] if input_shape and len(input_shape) == 4 else (224, 224)
        image = load_img(image_path, color_mode='rgb', target_size=image_size)
        image = img_to_array(image)
        image = np.expand_dims(image, axis=0)

        probabilities = np.asarray(model.predict(image, verbose=0), dtype=float)[0]
        if probabilities.size != len(SOIL_CLASSES):
            return "Soil model returned an unsupported probability vector.", None, None, []
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
            return "Soil model returned invalid class probabilities.", None, None, []
        total_probability = float(probabilities.sum())
        if not np.isclose(total_probability, 1.0, atol=1e-3):
            return "Soil model returned probabilities that do not sum to 1.", None, None, []

        class_probabilities = []
        for idx, soil_name in enumerate(SOIL_CLASSES):
            score = float(probabilities[idx])
            class_probabilities.append({
                'label': soil_name,
                'score': round(score * 100, 1),
            })

        result = int(np.argmax(probabilities[:len(SOIL_CLASSES)]))
        if result >= len(SOIL_CLASSES):
            return "Soil model returned an unsupported class index.", None, None, []

        prediction = SOIL_CLASSES[result]
        confidence = float(probabilities[result])
        alternatives = sorted(
            class_probabilities,
            key=lambda item: float(item['score']),
            reverse=True,
        )

        return prediction, f"{prediction}.html", confidence, alternatives
    except Exception:
        app.logger.exception("Soil model inference failed for %s.", image_path)
        return "Soil model inference failed. Please try again with a different image.", None, None, []


def generate_soil_gradcam(image_path, model):
    """Generate DenseNet121 Grad-CAM using the soil notebook's backbone/head method."""
    if model is None or tf is None:
        return None

    try:
        import cv2

        original = load_img(image_path, color_mode='rgb', target_size=(224, 224))
        image_array = img_to_array(original)

        backbone = next(
            (
                layer for layer in model.layers
                if isinstance(layer, tf.keras.Model) and 'densenet' in layer.name.lower()
            ),
            None,
        )
        if backbone is None:
            app.logger.warning("DenseNet backbone was not found for soil Grad-CAM.")
            return None

        head = model.layers[model.layers.index(backbone) + 1:]
        x = tf.convert_to_tensor(image_array[None, ...], dtype=tf.float32) / 255.0
        mean = tf.constant([0.485, 0.456, 0.406])
        std = tf.constant([0.229, 0.224, 0.225])
        x = (x - mean) / std

        with tf.GradientTape() as tape:
            tape.watch(x)
            feature_maps = backbone(x, training=False)
            logits = feature_maps
            for layer in head:
                logits = layer(logits, training=False)
            class_index = int(tf.argmax(logits[0]))
            score = logits[:, class_index]

        gradients = tape.gradient(score, feature_maps)
        if gradients is None:
            app.logger.warning("No gradients were produced for soil Grad-CAM.")
            return None

        weights = tf.reduce_mean(gradients, axis=(1, 2))
        cam = tf.reduce_sum(feature_maps * weights[:, None, None, :], axis=-1)[0]
        cam = tf.nn.relu(cam)
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        cam = cam.numpy()
        cam = cv2.resize(cam, (224, 224))
        cam = np.clip(cam, 0.0, 1.0)

        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = np.clip(
            0.55 * (image_array / 255.0) + 0.45 * (heatmap / 255.0),
            0.0,
            1.0,
        )

        gradcam_dir = BASE_DIR / 'static' / 'images'
        gradcam_dir.mkdir(parents=True, exist_ok=True)
        filename = f"soil_gradcam_{uuid.uuid4().hex}.png"
        gradcam_path = gradcam_dir / filename
        cv2.imwrite(
            str(gradcam_path),
            cv2.cvtColor(np.uint8(overlay * 255), cv2.COLOR_RGB2BGR),
        )
        return f"/static/images/{filename}", class_index
    except Exception:
        app.logger.exception("Soil Grad-CAM generation failed.")
        return None


def _crop_explanation(features, crop):
    """Return model-grounded feature contributions with a transparent fallback."""
    global shap
    if shap is None:
        try:
            import shap as shap_module
            shap = shap_module
        except ImportError:
            pass
    feature_names = ('N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall')
    values = {name: float(features[name]) for name in feature_names}
    contributions = []
    method = f'{crop_recommendation_model_name} model inputs'

    if crop_recommendation_model is not None:
        try:
            row = pd.DataFrame([values], columns=feature_names)
            estimator = crop_recommendation_model
            explanation_row = row
            if hasattr(crop_recommendation_model, 'named_steps'):
                steps = crop_recommendation_model.named_steps
                estimator = steps.get('classifier', crop_recommendation_model)
                if estimator is not crop_recommendation_model:
                    explanation_row = crop_recommendation_model[:-1].transform(row)
            if crop_recommendation_label_encoder is not None:
                class_index = int(crop_recommendation_label_encoder.transform([crop])[0])
            else:
                class_index = list(estimator.classes_).index(crop)
            if shap is not None and hasattr(estimator, 'feature_importances_'):
                explanation = shap.TreeExplainer(estimator)(explanation_row)
                shap_values = explanation.values
                impact = shap_values[0, :, class_index] if shap_values.ndim == 3 else shap_values[0]
                method = 'SHAP TreeExplainer'
            else:
                importances = getattr(estimator, 'feature_importances_', None)
                if importances is None:
                    raise AttributeError('Selected model does not expose feature importances.')
                impact = importances * np.array([abs(values[name]) for name in feature_names])
                method = f'{crop_recommendation_model_name} feature importance'
            ranked = np.argsort(np.abs(impact))[::-1]
            for index in ranked[:4]:
                direction = 'supported' if float(impact[index]) >= 0 else 'pulled against'
                contributions.append({
                    'feature': feature_names[index],
                    'value': round(values[feature_names[index]], 2),
                    'direction': direction,
                    'strength': round(float(abs(impact[index])), 2),
                })
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            contributions = []

    if not contributions:
        contributions = [
            {'feature': name, 'value': round(values[name], 2), 'direction': 'used by the model', 'strength': 0}
            for name in feature_names
        ]
    return {'method': method, 'contributions': contributions}


def _crop_counterfactuals(features, current_crop):
    """Search small, understandable input changes that produce a new crop."""
    candidates = []
    base = {name: float(features[name]) for name in ('N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall')}
    for feature, changes in {
        'rainfall': (-30, 30), 'temperature': (-3, 3), 'humidity': (-10, 10), 'ph': (-0.5, 0.5),
    }.items():
        for change in changes:
            trial = dict(base)
            trial[feature] += change
            try:
                crop = predict_crop(trial)
            except (KeyError, TypeError, ValueError, RuntimeError):
                continue
            if crop != current_crop:
                candidates.append({'feature': feature, 'change': change, 'crop': crop, 'value': round(trial[feature], 2)})
    return candidates[:3]


def predict_crop(features):
    """Predict a crop using the currently selected trained model."""
    if crop_recommendation_model is None:
        raise RuntimeError("The trained crop recommendation model is unavailable.")

    values = {
        name: [float(features[name])]
        for name in crop_recommendation_feature_names
    }
    row = pd.DataFrame(values, columns=crop_recommendation_feature_names)
    prediction = crop_recommendation_model.predict(row)[0]
    if crop_recommendation_label_encoder is not None:
        if isinstance(prediction, (int, np.integer)):
            prediction = crop_recommendation_label_encoder.inverse_transform([int(prediction)])[0]
    return str(prediction)


def weather_fetch(city_name):
    """
    Fetch and returns the temperature and humidity of a city.
    :params: city_name
    :return: temperature, humidity or None if there's an issue
    """
    api_key = config.weather_api_key
    base_url = "http://api.openweathermap.org/data/2.5/weather?"

    complete_url = base_url + "appid=" + api_key + "&q=" + city_name
    response = requests.get(complete_url)
    x = response.json()

    if x["cod"] != "404":
        y = x.get("main", {})

        # Safely get the temperature and convert from Kelvin to Celsius
        temp_kelvin = y.get("temp")
        if temp_kelvin is not None:
            try:
                temperature = round(temp_kelvin - 273.15, 2)
            except TypeError as e:
                print(f"Error rounding temperature: {e}")
                temperature = None
        else:
            print(f"Temperature data not found in API response for city: {city_name}")
            temperature = None

        # Safely get the humidity
        humidity = y.get("humidity")
        if humidity is None:
            print(f"Humidity data not found in API response for city: {city_name}")

        # Return only if both temperature and humidity are valid
        if temperature is not None and humidity is not None:
            return temperature, humidity
        else:
            return None
    else:
        print(f"City {city_name} not found or API error occurred")
        return None


# Load the image classification pipeline
def get_disease_pipeline():
    """Load the PlantVillage ResNet50 checkpoint exported by the current notebook."""
    global pipe
    if pipe is None:
        model_path = BASE_DIR / "model" / "best_plant_disease_model.pth"
        try:
            if not model_path.is_file():
                raise FileNotFoundError(f"Disease model file is missing: {model_path}")
            pipe = ResNet50PlantDiseaseClassifier(model_path)
        except Exception as exc:
            app.logger.exception("Unable to load disease model: %s", exc)
            pipe = False
    return pipe if pipe is not False else None


def save_grad_cam(classifier, image, class_index):
    """Save a model-derived explanation image without affecting prediction."""
    generated_dir = BASE_DIR / "static" / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    filename = f"gradcam_{uuid.uuid4().hex}.jpg"
    output_path = generated_dir / filename
    classifier.grad_cam(image, class_index).save(output_path, format="JPEG", quality=92)
    return url_for("static", filename=f"generated/{filename}")


def save_lesion_overlay(image):
    """Save a generated lesion overlay and return its static URL."""
    generated_dir = BASE_DIR / "static" / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    filename = f"lesion_segmentation_{uuid.uuid4().hex}.jpg"
    output_path = generated_dir / filename
    image.save(output_path, format="JPEG", quality=92)
    return url_for("static", filename=f"generated/{filename}")


AGRICULTURE_SYSTEM_PROMPT = (
    "You are GreenField, a careful agriculture assistant. Explain crops, soil, "
    "fertilizer, plant disease, weather, and XAI simply. Separate actual model "
    "predictions from general agricultural advice. Never invent a prediction, "
    "weather value, or certainty. Explain that Grad-CAM highlights image regions "
    "associated with a model decision, not biological proof. Recommend local "
    "agricultural guidance for serious crop failure or chemical use."
)


def _latest_prediction_context():
    context = session.get("prediction_context", {})
    if not isinstance(context, dict):
        return ""
    label = context.get("label")
    confidence = context.get("confidence")
    if not label:
        return ""
    return f"Latest disease model result: {label} ({float(confidence) * 100:.2f}% confidence). Grad-CAM is available."


def _local_chat_reply(message, history):
    text = message.lower()
    context = _latest_prediction_context()
    prior_text = " ".join(
        item.get("content", "").lower()
        for item in history
        if isinstance(item, dict)
    )
    if ("which crops" in text or "what crops" in text or "suitable crops" in text) and "black soil" in prior_text:
        return "For black soil, common options include cotton, soybean, sorghum, wheat, and pulses. Choose among them using rainfall, season, drainage, and a recent soil test."
    if "grad-cam" in text or "gradcam" in text or "highlighted" in text:
        return "Grad-CAM is a visual explanation method. It highlights image regions associated with the model's decision. Those regions explain model behavior; they do not prove that a specific spot caused a disease."
    if "confidence" in text or "95%" in text or "95.72" in text:
        return "A 95% confidence score means this model assigned high probability to its top class for this image. It does not guarantee the diagnosis is correct, and image quality or unfamiliar conditions can still affect the result."
    if "shap" in text:
        return "SHAP explains a tabular prediction by estimating how each input feature moves the result toward or away from a prediction. GreenField's current crop endpoint uses the real Random Forest; SHAP visualizations are a later XAI layer."
    if ("why" in text and ("predict" in text or "result" in text)) or "my disease" in text:
        if context:
            return f"{context} Grad-CAM can show which visual regions influenced that decision. It does not establish biological causation, so use the image explanation alongside field inspection and local advice."
        return "I do not have a current disease result in this chat. Upload a leaf image through Disease Detection first, then I can explain the result and Grad-CAM."
    if "weather" in text or "rain" in text or "fertilizer today" in text:
        city_match = re.search(r"\b(?:in|near|for)\s+([A-Za-z][A-Za-z .'-]{1,50})", message, re.IGNORECASE)
        city = city_match.group(1).strip(" .?!") if city_match else None
        if city:
            weather, error = get_weather_by_city(city)
            if weather:
                return (f"Current weather in {weather['city']}: {weather['temperature']}°C, "
                        f"{weather.get('description') or 'condition unavailable'}, "
                        f"humidity {weather.get('humidity')}%, wind {weather.get('wind_speed')} m/s. "
                        "Rain and wind can affect fertilizer timing, but application should also follow the product label, crop stage, and local agronomic advice.")
            return error
        return "Tell me the city you want checked, for example: 'What is the weather in Hyderabad?' Weather alone is not enough to decide fertilizer timing; crop stage and the product label also matter."
    if "black soil" in text:
        return "Black soil commonly suits cotton, soybean, sorghum, wheat, and pulses. The best choice still depends on rainfall, season, drainage, and a recent soil test."
    if "fertilizer" in text or "nitrogen" in text or "npk" in text:
        return "Use a soil test before choosing fertilizer. N supports leafy growth, P supports roots and early development, and K supports water regulation and resilience. Match rates to the crop, soil, and growth stage."
    if "yellow leaves" in text or "leaf" in text or "pest" in text or "disease" in text:
        return "Yellow leaves can result from nutrient stress, overwatering, poor drainage, pests, or disease. Check the underside of leaves and soil moisture, isolate badly affected material, and use Disease Detection with a clear image for a model result."
    if "crop" in text or "soil" in text or "plant" in text:
        return "Crop choice depends on soil, rainfall, temperature, season, and management. GreenField can provide a model recommendation, but confirm it with a soil test and local agricultural guidance."
    if "hello" in text or text.strip() in {"hi", "hey", "help"}:
        return "I can help with crops, soil, fertilizer, plant health, weather, and GreenField's model explanations. What would you like to know?"
    if history:
        return "I can help with agriculture and explain GreenField results, but I need a little more detail. Mention the crop, soil, location, or prediction you are asking about."
    return "I can help with crops, soil, fertilizer, plant health, weather, and XAI. Please include the crop or location so I can give a useful answer."


def _llm_reply(message, history, language):
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    endpoint = os.getenv("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    messages = [{"role": "system", "content": AGRICULTURE_SYSTEM_PROMPT}]
    if language and language != "en":
        messages[0]["content"] += f" Respond in the user's selected language when practical: {language}."
    if _latest_prediction_context():
        messages[0]["content"] += "\n" + _latest_prediction_context()
    messages.extend(history[-8:])
    messages.append({"role": "user", "content": message})
    response = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "messages": messages, "temperature": 0.3},
        timeout=20,
    )
    response.raise_for_status()
    content = response.json().get("choices", [{}])[0].get("message", {}).get("content")
    return content.strip() if isinstance(content, str) and content.strip() else None

# Check if the uploaded file is allowed
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS



# Define a Flask app
app = Flask(__name__, static_folder=str(BASE_DIR / 'static'))

SUPPORTED_LANGS = {"en", "hi", "mr", "te"}


def get_selected_language():
    requested = request.args.get('lang') or request.cookies.get('preferred_lang') or session.get('lang') or 'en'
    lang = requested.lower() if isinstance(requested, str) else 'en'
    if lang not in SUPPORTED_LANGS:
        lang = 'en'
    return lang


@app.before_request
def apply_language_context():
    lang = get_selected_language()
    session['lang'] = lang
    g.lang = lang


# app.secret_key = 'apna_kisan'  # Use a strong secret key
CORS(app)  # Enable CORS if needed
app.config['SQLALCHEMY_DATABASE_URI'] = f"sqlite:///{config.DATABASE_PATH}"
app.config['UPLOAD_FOLDER'] = str(config.UPLOAD_FOLDER)
config.INSTANCE_FOLDER.mkdir(parents=True, exist_ok=True)
config.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
db = SQLAlchemy(app)
app.secret_key = config.SECRET_KEY




class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(100), unique=True)
    password = db.Column(db.String(100))

    def __init__(self,email,password,name):
        self.name = name
        self.email = email
        self.password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
    
    def check_password(self,password):
        return bcrypt.checkpw(password.encode('utf-8'),self.password.encode('utf-8'))


class FarmActivity(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    activity_type = db.Column(db.String(40), nullable=False)
    title = db.Column(db.String(160), nullable=False)
    summary = db.Column(db.String(500), nullable=False)
    details = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), nullable=False, index=True)


def _current_user():
    email = session.get('email')
    return User.query.filter_by(email=email).first() if email else None


def _record_activity(activity_type, title, summary, details=None):
    user = _current_user()
    if not user:
        return
    db.session.add(FarmActivity(
        user_id=user.id,
        activity_type=activity_type,
        title=title,
        summary=summary,
        details=details,
    ))
    db.session.commit()
    


with app.app_context():
    db.create_all()

# Define routes for login, signup, and logout


@app.route('/signup', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        if not name or not email or not password:
            flash('Name, email, and password are required.', 'error')
            return render_template('signup.html'), 400


 
        # Check if the user already exists
        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash('Email address already registered.', 'error')
            return render_template('signup.html')

        # Create new user
        new_user = User(name=name, email=email, password=password)
        db.session.add(new_user)
        db.session.commit()

        flash('Registration successful! Please log in.', 'success')
        return redirect('/login')

    return render_template('signup.html')




@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        if not email or not password:
            flash('Enter both your email and password.', 'error')
            return render_template('login.html'), 400

        user = User.query.filter_by(email=email).first()

        if user and user.check_password(password):
            session['email'] = user.email
            flash(f"User {user.email} logged in successfully.", 'success')
            return redirect('/dashboard')
        else:
            flash('Invalid email or password.', 'error')
            return render_template('login.html')

    return render_template('login.html')


@app.route('/dashboard')
def dashboard():
    user = _current_user()
    if user:
        activities = (FarmActivity.query
                      .filter_by(user_id=user.id)
                      .order_by(FarmActivity.created_at.desc())
                      .limit(12).all())
        latest_by_type = {}
        for activity in activities:
            latest_by_type.setdefault(activity.activity_type, activity)

        weather = None
        weather_alerts = []
        disease_activity = latest_by_type.get('disease')
        if disease_activity and disease_activity.details:
            try:
                weather = json.loads(disease_activity.details).get('weather')
            except (TypeError, ValueError):
                weather = None
        if weather:
            humidity = float(weather.get('humidity', 0) or 0)
            temperature = float(weather.get('temperature', 0) or 0)
            if humidity >= 80:
                weather_alerts.append(f"High humidity in {weather.get('city', 'your field')} may increase fungal risk.")
            if temperature >= 35:
                weather_alerts.append('High heat is expected. Check irrigation early and avoid midday spraying.')
            if not weather_alerts:
                weather_alerts.append('Weather conditions look moderate for planned field work.')

        action_calendar = [
            ('Today', 'Check field moisture', 'Use a simple hand check before irrigating.'),
            ('This week', 'Review crop nutrition', 'Compare your latest N/P/K readings before adding fertilizer.'),
            ('Next 7 days', 'Inspect leaves again', 'Take a clear photo from the same field area to compare plant health.'),
        ]
        if latest_by_type.get('disease'):
            action_calendar[2] = ('Next 3 days', 'Recheck affected plants', 'Compare a follow-up image and remove badly affected leaves safely.')

        return render_template(
            'dashboard.html',
            user=user,
            activities=activities,
            latest_by_type=latest_by_type,
            weather=weather,
            weather_alerts=weather_alerts,
            action_calendar=action_calendar,
        )
    
    flash("You need to log in first.", 'warning')
    return redirect('/login')


@app.route('/logout')
def logout():
    session.pop('email', None)
    flash('You have been logged out.', 'info')
    return redirect('/login')


@app.route('/')
def index():
    # Main page (Home)
    return render_template('index.html')


@app.route('/home')
def home():
    # Redirect to index for the Home link
    return redirect(url_for('index'))


@app.route('/api/chat', methods=['POST'])
def chat_api():
    payload = request.get_json(silent=True)
    message = payload.get('message', '').strip() if isinstance(payload, dict) else ''
    language = payload.get('language', 'en') if isinstance(payload, dict) else 'en'
    if not message:
        return jsonify({'response': 'Please enter a question about your farm.', 'success': False}), 400

    history = session.get('chat_history', [])
    if not isinstance(history, list):
        history = []
    history = [item for item in history if isinstance(item, dict) and item.get('role') in {'user', 'assistant'}]
    try:
        response = _llm_reply(message, history, language)
        provider = 'llm' if response else 'local'
        if not response:
            response = _local_chat_reply(message, history)
    except (requests.RequestException, KeyError, TypeError, ValueError):
        provider = 'local'
        response = _local_chat_reply(message, history)

    history.extend([
        {'role': 'user', 'content': message},
        {'role': 'assistant', 'content': response},
    ])
    session['chat_history'] = history[-12:]
    return jsonify({'response': response, 'success': True, 'provider': provider})


@app.route('/api/weather', methods=['GET'])
def weather_api():
    city = request.args.get('city', '').strip()
    if not city:
        return jsonify({'success': False, 'error': 'Enter a city to check its weather.'}), 400
    weather, error = get_weather_by_city(city)
    if not weather:
        error_message = error or 'Weather data is temporarily unavailable. Please try again later.'
        status = 503 if 'unavailable' in error_message.lower() else 404
        return jsonify({'success': False, 'error': error_message}), status
    return jsonify(weather)

@app.route('/crop-recommend')
def crop_recommend():
    title = 'GreenField - Crop Recommendation'
    return render_template('crop.html', title=title)


@app.route('/crop-predict', methods=['POST'])
def crop_prediction():
    payload = request.get_json(silent=True) or request.form
    try:
        crop = predict_crop(payload)
        explanation = _crop_explanation(payload, crop)
        counterfactuals = _crop_counterfactuals(payload, crop)
    except (KeyError, TypeError, ValueError):
        error = 'Provide N, P, K, temperature, humidity, ph, and rainfall.'
        if request.is_json:
            return jsonify({'error': error}), 400
        return render_template('crop.html', title='GreenField - Crop Recommendation', error=error), 400
    except RuntimeError as exc:
        if request.is_json:
            return jsonify({'error': str(exc)}), 503
        return render_template('crop.html', title='GreenField - Crop Recommendation', error=str(exc)), 503
    _record_activity('crop', 'Crop recommendation', f'Recommended crop: {crop}.', json.dumps({'inputs': dict(payload)}))
    result = {
        'crop': crop,
        'model': crop_recommendation_model_name,
        'model_test_accuracy_percent': crop_recommendation_test_accuracy_percent,
        'explanation': f'This recommendation comes from {crop_recommendation_model_name} using N, P, K, temperature, humidity, pH, and rainfall. It is separate from image-based soil classification.'
    }
    if request.is_json:
        result['xai'] = explanation
        result['counterfactuals'] = counterfactuals
        return jsonify(result)
    return render_template(
        'crop-result.html',
        crop=crop,
        explanation=explanation,
        counterfactuals=counterfactuals,
        inputs=dict(payload),
        model_name=result['model'],
        model_test_accuracy_percent=result['model_test_accuracy_percent'],
        title='GreenField - Crop Recommendation',
    )


@app.route('/soil-predict', methods=['GET', 'POST'])
def soil_prediction():
    title = 'GreenField - Soil Prediction'

    if request.method == 'GET':
        return render_template('soil.html', title=title)

    if 'soil_image' not in request.files:
        return render_template('try_again.html', title=title, error_message="No file part in the request.")

    file = request.files['soil_image']
    if file.filename == '':
        return render_template('try_again.html', title=title, error_message="No file selected for uploading.")

    if not allowed_file(file.filename):
        return render_template('try_again.html', title=title,
                               error_message="Allowed file types are png, jpg, jpeg.")

    if file:
        try:
            image = Image.open(file)
            image.verify()
            file.seek(0)
            # Secure and save the file
            filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)

            # Use the model_predict function to predict soil type and recommend crop
            soil_classifier = _get_soil_model()
            if soil_classifier is None:
                return render_template(
                    'try_again.html',
                    title=title,
                    error_message='The trained soil model is unavailable. Check the model file and server logs.',
                ), 503
            predicted_soil, template_name, confidence, alternatives = model_predict(file_path, soil_classifier)
            print(f"Predicted Soil: {predicted_soil}, Template: {template_name}")  # Debugging

            if template_name is None:
                return render_template('try_again.html', title=title,
                                       error_message=predicted_soil), 503

            profile = SOIL_PROFILES.get(predicted_soil)
            if not profile:
                return render_template('try_again.html', title=title,
                                       error_message='The soil model returned an unsupported soil type.'), 503

            soil_explanation = build_soil_explanation(predicted_soil, confidence, alternatives)
            soil_gradcam_url = None
            try:
                gradcam_result = generate_soil_gradcam(file_path, soil_classifier)
                if gradcam_result:
                    soil_gradcam_url, _ = gradcam_result
            except Exception:
                app.logger.exception("Unable to generate soil Grad-CAM.")
            _record_activity('soil', 'Soil image analysis', f'Identified {predicted_soil} soil with {round((confidence or 0) * 100)}% confidence.')
            return render_template(
                'soilresult.html',
                prediction=predicted_soil,
                confidence=round((confidence or 0) * 100),
                alternatives=alternatives,
                profile=profile,
                soil_explanation=soil_explanation,
                soil_gradcam_url=soil_gradcam_url,
                soil_model_name=soil_model_name,
                soil_model_test_accuracy=soil_model_test_accuracy,
                title=title,
            )

        except Exception:
            app.logger.exception("Soil prediction request failed.")
            return render_template(
                'try_again.html',
                title=title,
                error_message='Soil prediction failed. Please try another image.',
            ), 503

    return render_template('try_again.html', title=title, error_message="Something went wrong."), 500



@app.route('/fertilizer')
def fertilizer_recommendation():
    title = 'GreenField - Fertilizer Suggestion'

    return render_template('fertilizer.html', title=title)

@app.route('/fertilizer-predict', methods=['POST'])
def fert_recommend():
    title = 'GreenField - Fertilizer Suggestion'

    crop_name = request.form.get('cropname', '').strip()
    try:
        N = int(request.form.get('nitrogen', ''))
        P = int(request.form.get('phosphorous', ''))
        K = int(request.form.get('pottasium', ''))
    except (TypeError, ValueError):
        return render_template(
            'fertilizer.html', title=title,
            error='Enter whole-number values for nitrogen, phosphorous, and potassium.'
        ), 400
    # ph = float(request.form['ph'])

    df = pd.read_csv(config.FERTILIZER_DATA_PATH)

    crop_rows = df[df['Crop'].astype(str).str.strip().str.lower() == crop_name.lower()]
    if crop_rows.empty:
        return render_template(
            'fertilizer.html', title=title, error='Select a crop from the list.'
        ), 400

    nr = crop_rows['N'].iloc[0]
    pr = crop_rows['P'].iloc[0]
    kr = crop_rows['K'].iloc[0]

    n = nr - N
    p = pr - P
    k = kr - K
    temp = {abs(n): "N", abs(p): "P", abs(k): "K"}
    max_value = temp[max(temp.keys())]
    if max_value == "N":
        if n < 0:
            key = 'NHigh'
        else:
            key = "Nlow"
    elif max_value == "P":
        if p < 0:
            key = 'PHigh'
        else:
            key = "Plow"
    else:
        if k < 0:
            key = 'KHigh'
        else:
            key = "Klow"

    response = Markup(str(fertilizer_dic[key]))

    _record_activity(
        'fertilizer',
        'Fertilizer recommendation',
        f'{crop_name}: {max_value} is the largest nutrient difference.',
        json.dumps({
            'crop': crop_name,
            'nutrients': {'N': int(N), 'P': int(P), 'K': int(K)},
            'targets': {'N': float(nr), 'P': float(pr), 'K': float(kr)},
        }),
    )

    return render_template(
        'fertilizer-result.html',
        recommendation=response,
        crop_name=crop_name,
        nutrient_values={'N': N, 'P': P, 'K': K},
        target_values={'N': nr, 'P': pr, 'K': kr},
        nutrient_differences={'N': float(nr) - N, 'P': float(pr) - P, 'K': float(kr) - K},
        limiting_nutrient=max_value,
        title=title,
    )

# render disease prediction result page


# render disease prediction result page

# @app.route('/disease')
# def disease_prediction():
#     # Disease prediction page
#     return render_template('disease.html')

@app.route('/predict', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected for uploading'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Allowed file types are png, jpg, jpeg'}), 400

    try:
        img = Image.open(file).convert('RGB')
    except (Image.UnidentifiedImageError, OSError):
        return jsonify({'error': 'The uploaded file is not a valid image.'}), 400

    classifier = get_disease_pipeline()
    if classifier is None:
        return jsonify({'error': 'The trained disease model is unavailable.'}), 503
    try:
        prediction = classifier(img)
    except Exception:
        app.logger.exception("Disease model inference failed.")
        return jsonify({'error': 'Disease prediction failed. Please try another image.'}), 503

    if not prediction:
        return jsonify({'error': 'The disease model returned no predictions.'}), 503

    buffered = io.BytesIO()
    img.save(buffered, format='PNG')
    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
    top_prediction = max(prediction, key=lambda item: item['score'])
    return render_template('result.html', prediction=top_prediction, image_base64=img_base64)

@app.route('/disease-predict', methods=['GET', 'POST'])
def disease_prediction():
    title = 'GreenField - Disease Detection'

    if request.method == 'POST':
        if 'file' not in request.files:
            error = 'No file part in the request'
            return render_template('disease.html', title=title, error=error)
        
        file = request.files.get('file')
        if not file or not allowed_file(file.filename):
            error = 'Allowed file types are png, jpg, jpeg'
            return render_template('disease.html', title=title, error=error)

        try:
            # Load the image
            img = Image.open(file).convert('RGB')

            # Convert the image to a base64 string
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

            classifier = get_disease_pipeline()
            if classifier is None:
                error = 'The trained disease model is unavailable. Check the model file and server logs.'
                return render_template('disease.html', title=title, error=error), 503
            prediction = classifier(img)

            # Get the highest probability label
            if prediction:
                top_prediction = max(prediction, key=lambda x: x['score'])
                disease_name = top_prediction['label']
                session['prediction_context'] = {
                    'label': disease_name,
                    'confidence': float(top_prediction['score']),
                }

                city_name = request.form.get('city', '').strip()
                weather_data = None
                if city_name:
                    weather_data, _ = get_weather_by_city(city_name)

                weather_reasoning = []
                if weather_data:
                    humidity = float(weather_data.get('humidity', 0) or 0)
                    temperature = float(weather_data.get('temperature', 0) or 0)
                    weather_reasoning.append(f"This advice uses weather from {weather_data.get('city', city_name)}.")
                    if humidity >= 80:
                        weather_reasoning.append(f"Relative humidity is {humidity:.0f}%, so improve airflow and avoid overhead watering.")
                    elif humidity <= 40:
                        weather_reasoning.append(f"Relative humidity is {humidity:.0f}%, so monitor soil moisture and irrigation needs.")
                    if temperature >= 35:
                        weather_reasoning.append(f"Temperature is {temperature:.1f}°C, so avoid midday spraying and check heat stress.")
                    elif temperature <= 10:
                        weather_reasoning.append(f"Temperature is {temperature:.1f}°C, so protect sensitive plants from cold stress.")
                    if not weather_reasoning[1:]:
                        weather_reasoning.append('Temperature and humidity are moderate; continue routine field monitoring.')

                _record_activity(
                    'disease',
                    'Crop health check',
                    f'{disease_name} detected at {(float(top_prediction["score"]) * 100):.0f}% confidence.',
                    json.dumps({'weather': weather_data}) if weather_data else None,
                )

                fertilizer_info = generate_fertilizer_recommendation(
                    disease_name,
                    None,
                    None,
                    weather_api_key,
                    city_name=city_name,
                    weather_data=weather_data,
                )

                gradcam_url = None
                gradcam = getattr(classifier, 'grad_cam', None)
                if callable(gradcam):
                    try:
                        labels = getattr(classifier, 'labels', None)
                        if labels is not None:
                            class_index = labels.index(disease_name)
                        else:
                            label_config = classifier.model.config
                            class_index = label_config.label2id.get(disease_name)
                            if class_index is None:
                                class_index = next(
                                    index for index, label in label_config.id2label.items()
                                    if label == disease_name
                                )
                        gradcam_url = save_grad_cam(classifier, img, int(class_index))
                    except Exception as exc:
                        print(f"Grad-CAM unavailable: {exc}")

                lesion_segmentation_url = None
                lesion_analysis = None
                try:
                    lesion_analysis = analyze_lesions(
                        img,
                        BASE_DIR / "model" / "leaf_lesion_unet.pt",
                    )
                    lesion_segmentation_url = save_lesion_overlay(lesion_analysis["overlay"])
                    if lesion_analysis.get("unet_error"):
                        app.logger.warning(
                            "Lesion U-Net checkpoint unavailable; using color segmentation: %s",
                            lesion_analysis["unet_error"],
                        )
                except Exception:
                    app.logger.exception("Unable to generate lesion segmentation for the uploaded image.")

                return render_template('disease-result.html', 
                                       prediction=top_prediction, 
                                       prediction_options=prediction,
                                       disease_model_name=getattr(classifier, 'model_name', 'Configured classifier'),
                                       disease_test_accuracy=getattr(classifier, 'test_accuracy', None),
                                       disease_test_examples=getattr(classifier, 'test_examples', None),
                                       fertilizer=fertilizer_info,
                                       weather=weather_data,
                                       weather_reasoning=weather_reasoning,
                                       image_base64=img_base64, 
                                       gradcam_url=gradcam_url,
                                       lesion_segmentation_url=lesion_segmentation_url,
                                       lesion_analysis=lesion_analysis,
                                       title=title)
            else:
                error = 'No predictions made. Please try again with a different image.'
                return render_template('disease.html', title=title, error=error)
        
        except Exception:
            app.logger.exception("Disease prediction request failed.")
            error = 'Disease prediction failed. Please try again with a different image.'
            return render_template('disease.html', title=title, error=error), 503

    classifier = get_disease_pipeline()
    return render_template(
        'disease.html',
        title=title,
        disease_model_name=getattr(classifier, 'model_name', 'Configured classifier') if classifier else None,
        disease_test_accuracy=getattr(classifier, 'test_accuracy', None) if classifier else None,
        disease_test_examples=getattr(classifier, 'test_examples', None) if classifier else None,
    )


if __name__ == '__main__':
    _get_soil_model()
    app.run(
        host=os.getenv('FLASK_HOST', '127.0.0.1'),
        port=int(os.getenv('PORT', '5001')),
        debug=os.getenv('FLASK_DEBUG', '').lower() == 'true',
        use_reloader=False,
        threaded=False,
    )
