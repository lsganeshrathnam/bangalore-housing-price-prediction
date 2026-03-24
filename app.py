from flask import Flask, request, jsonify
import pickle
import json
import numpy as np

app = Flask(__name__)

# Load model and columns
model = pickle.load(open("bangalore_price_model.pkl", "rb"))
data_columns = json.load(open("columns.json", "r"))

@app.route("/")
def home():
    return "Bangalore House Price Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    sqft = data["sqft"]
    bath = data["bath"]
    bhk = data["bhk"]
    location = data["location"]

    # Load correct columns
    with open("columns.json", "r") as f:
        columns = json.load(f)["data_columns"]

    x = np.zeros(len(columns))

    # Fill numeric values
    if "sqft" in columns:
        x[columns.index("sqft")] = sqft
    if "bath" in columns:
        x[columns.index("bath")] = bath
    if "bhk" in columns:
        x[columns.index("bhk")] = bhk

    # Handle encoded features (IMPORTANT)
    # Your model uses OneHotEncoder → feature names like:
    # availability_x, area_type_y, location_z

    # Try to find matching location column
    for col in columns:
        if f"location_{location}" in col:
            x[columns.index(col)] = 1

    prediction = model.predict([x])[0]

    return jsonify({
        "predicted_price_lakhs": float(round(prediction, 2))
    })
if __name__ == "__main__":
    app.run(debug=True)