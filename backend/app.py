
import os
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify

# Define the inverse transformation function
def inverse_transform_predictions(log_predictions):
    """
    Applies the inverse of np.log1p transformation (i.e., np.expm1) to predictions.
    The results are rounded to two decimal places.
    """
    return np.expm1(log_predictions).round(2)

# --- Model Loading ---
# Ensure the model directory and path are consistent with serialization
model_dir = '/content/drive/My Drive/PGP-AIML/mod7/Project_1/' # This should be the path where you saved your model
model_path = os.path.join(model_dir, 'superkart_sales_model.joblib')

# Load the serialized model
try:
    model = joblib.load(model_path)
    print(f"Model loaded successfully from: {model_path}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None # Set model to None if loading fails

# --- Flask Application ---
app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    return jsonify({"status": "ok"}), 200

@app.route("/v1/predict", methods=["POST"])
def predict():
    """
    Online inference endpoint for single prediction.
    Expects JSON input with features.
    """
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        data = request.get_json(force=True)
        # Convert input to DataFrame, ensuring correct order of columns
        input_df = pd.DataFrame([data])

        # Predict and inverse transform
        log_prediction = model.predict(input_df)[0]
        actual_prediction = inverse_transform_predictions(log_prediction)

        return jsonify({"predicted_sales": actual_prediction}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/v1/predictbatch", methods=["POST"])
def predict_batch():
    """
    Batch inference endpoint for multiple predictions.
    Expects a CSV file input.
    """
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file part in the request"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400

        if file:
            # Read CSV directly into a DataFrame
            input_df = pd.read_csv(file)

            # Predict and inverse transform
            log_predictions = model.predict(input_df)
            actual_predictions = inverse_transform_predictions(log_predictions)

            # Return predictions as a dictionary where key is index and value is prediction
            return jsonify({str(i): pred for i, pred in enumerate(actual_predictions)}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860)
