import os
import json
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_from_directory
from src.utils import load_artifact, setup_logger

# Initialize logger
logger = setup_logger("app", "reports/pipeline.log")

app = Flask(__name__)

# Load model artifacts
MODEL_DIR = "models"
try:
    model = load_artifact(os.path.join(MODEL_DIR, "best_model.pkl"))
    preprocessor = load_artifact(os.path.join(MODEL_DIR, "preprocessor.pkl"))
    engineer = load_artifact(os.path.join(MODEL_DIR, "engineer.pkl"))
    logger.info("Successfully loaded best model and preprocessor for Unemployment Analysis app.")
except Exception as e:
    logger.error(f"Error loading model artifacts: {e}. Please ensure train.py and evaluate.py have run.")
    model, preprocessor, engineer = None, None, None

# Load lookup table for state coordinates/zones
try:
    cleaned_path = os.path.join("dataset", "Unemployment_Cleaned_Enriched.csv")
    if os.path.exists(cleaned_path):
        df_lookup = pd.read_csv(cleaned_path)
        # Create map: State -> {Zone, longitude, latitude}
        state_map = df_lookup.groupby('Region').agg({
            'Zone': 'first',
            'longitude': 'mean',
            'latitude': 'mean'
        }).to_dict('index')
        logger.info("Successfully built state mapping profiles from enriched CSV.")
    else:
        state_map = {}
        logger.warning(f"Enriched CSV not found at {cleaned_path}. State mapping will fallback.")
except Exception as e:
    logger.error(f"Error loading state mapping profiles: {e}")
    state_map = {}

@app.route("/")
def home():
    """Render the dashboard containing economic charts and model metrics."""
    metrics = {"mean_absolute_error": 0.0, "r2_score": 0.0}
    try:
        metrics_path = "reports/evaluation_metrics.json"
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                metrics = json.load(f)
    except Exception as e:
        logger.warning(f"Could not load evaluation metrics: {e}")
        
    return render_template("index.html", metrics=metrics)

@app.route("/predict", methods=["POST"])
def predict():
    """Endpoint to run predictive regression on unemployment inputs."""
    if not model or not preprocessor:
        return jsonify({"error": "Predictive model not loaded on server."}), 500
        
    try:
        data = request.get_json()
        region = data.get("region")
        area = data.get("area")
        employed = float(data.get("employed"))
        participation = float(data.get("participation"))
        year = int(data.get("year"))
        month = int(data.get("month"))
        
        # Determine Zone, longitude, latitude dynamically using lookup
        profile = state_map.get(region, {"Zone": "Unknown", "longitude": 78.9, "latitude": 20.5})
        zone = profile["Zone"]
        longitude = profile["longitude"]
        latitude = profile["latitude"]
        
        # Structure into input DataFrame matching model columns
        input_df = pd.DataFrame([{
            "Region": region,
            "Area": area,
            "Zone": zone,
            "Estimated Employed": employed,
            "Estimated Labour Participation Rate (%)": participation,
            "Year": year,
            "Month": month
        }])
        
        # Preprocess features using column transformer
        transformed_data = preprocessor.transform(input_df)
        
        # Get feature names from preprocessor to align with columns expected by model
        cat_encoder = preprocessor.named_transformers_['cat']
        encoded_cat_names = cat_encoder.get_feature_names_out(['Region', 'Area', 'Zone']).tolist()
        feature_names = ['Estimated Employed', 'Estimated Labour Participation Rate (%)', 'Year', 'Month'] + encoded_cat_names
        
        transformed_df = pd.DataFrame(transformed_data, columns=feature_names)
        
        # Run prediction
        predicted_rate = float(model.predict(transformed_df)[0])
        
        response = {
            "region": region,
            "area": area,
            "zone": zone,
            "longitude": longitude,
            "latitude": latitude,
            "month": month,
            "year": year,
            "predicted_rate": max(0.0, predicted_rate) # Ensure non-negative predictions
        }
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error during inference API call: {e}")
        return jsonify({"error": str(e)}), 400

@app.route("/visuals/<path:filename>")
def static_visuals(filename):
    """Endpoint to serve visual assets (confusion matrices, SHAP, trends)."""
    return send_from_directory("visuals", filename)

if __name__ == "__main__":
    # Host on port 5002 as proposed in the implementation plan
    app.run(host="0.0.0.0", port=5002, debug=True)
