from flask import Flask, request, jsonify
import joblib
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load model
model = joblib.load("language_model.pkl")

@app.route("/detect", methods=["POST"])
def detect():
    data = request.get_json()
    text = data.get("text", "")
    
    if not text:
        return jsonify({"error": "No text provided"}), 400
    
    lang = model.predict([text])[0]
    return jsonify({"language": lang})

if __name__ == "__main__":
    app.run(debug=True)
import os
app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
import joblib

if not os.path.exists("language_model.pkl"):
    from train_model import model
    joblib.dump(model, "language_model.pkl")
