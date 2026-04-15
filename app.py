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
    