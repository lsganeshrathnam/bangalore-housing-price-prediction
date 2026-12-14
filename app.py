from flask import Flask, request, jsonify
import pickle
import json
import pandas as pd

app = Flask(__name__)

# Load the model, its feature columns, and the preprocessing fitted during training
model = pickle.load(open("bangalore_price_model.pkl", "rb"))
data_columns = json.load(open("columns.json", "r"))["data_columns"]
pre = pickle.load(open("preprocessing.pkl", "rb"))

known_locations = set(pre["location_encoder"].classes_)
known_availability = set(pre["availability_encoder"].classes_)
known_area_types = set(pre["area_type_encoder"].classes_)


def build_features(data):
    """Turn a request into the exact feature row the model was trained on."""
    sqft = float(data["sqft"])
    bath = float(data["bath"])
    bhk = float(data["bhk"])

    # Training grouped rare locations into "Other", so unknown ones map there too
    location = str(data["location"]).strip()
    location_used = location if location in known_locations else "Other"

    availability = data.get("availability", pre["defaults"]["availability"])
    area_type = data.get("area_type", pre["defaults"]["area_type"])
    if availability not in known_availability:
        raise ValueError(f"unknown availability: {availability!r}")
    if area_type not in known_area_types:
        raise ValueError(f"unknown area_type: {area_type!r}")

    # Same label encoding + one-hot encoding as the training script
    categories = pd.DataFrame({
        "availability": pre["availability_encoder"].transform([availability]),
        "area_type": pre["area_type_encoder"].transform([area_type]),
        "location": pre["location_encoder"].transform([location_used]),
    })
    encoded = pre["onehot_encoder"].transform(categories).toarray()

    # Same scaling of the numeric features as the training script
    numeric = pd.DataFrame([[sqft, bhk, bath]], columns=["sqft", "bhk", "bath"])
    scaled = pre["scaler"].transform(numeric)

    row = list(scaled[0]) + list(encoded[0])
    return pd.DataFrame([row], columns=data_columns), location_used


@app.route("/")
def home():
    return "Bangalore House Price Prediction API Running"


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}

    missing = [k for k in ("sqft", "bath", "bhk", "location") if k not in data]
    if missing:
        return jsonify({"error": f"missing fields: {', '.join(missing)}"}), 400

    try:
        features, location_used = build_features(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    prediction = model.predict(features)[0]

    return jsonify({
        "predicted_price_lakhs": round(float(prediction), 2),
        "location_used": location_used,
    })


if __name__ == "__main__":
    app.run(debug=True)
