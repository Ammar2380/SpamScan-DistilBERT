
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from transformers import pipeline
import os

app = Flask(__name__)
CORS(app)

# Securely get token from Space Secrets
hf_token = os.environ.get("HF_TOKEN")

LOCAL_MODEL_DIR = "./spam-classifier"
HF_MODEL_ID     = "AmmarJamali/spam-email-classifier"

MODEL_PATH = LOCAL_MODEL_DIR if os.path.isdir(LOCAL_MODEL_DIR) else HF_MODEL_ID

print(f"Loading model from: {MODEL_PATH}")
# Added the token parameter here
classifier = pipeline(
    "text-classification",
    model=MODEL_PATH,
    token=hf_token, 
    truncation=True,
    max_length=512,
)
print("Model loaded successfully ✓")



@app.route("/")
def index():
    """Serve the frontend HTML page."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_PATH})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Request body (JSON):
        { "text": "Congratulations! You won a free iPhone..." }

    Response (JSON):
        {
          "label":      "spam",
          "confidence": 0.9987,
          "is_spam":    true
        }
    """
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Request body must contain a 'text' field."}), 400

    text = data["text"].strip()
    if not text:
        return jsonify({"error": "Text cannot be empty."}), 400

    result     = classifier(text)[0]
    label      = result["label"].lower()    
    confidence = round(result["score"], 4)

    return jsonify({
        "label":      label,
        "confidence": confidence,
        "is_spam":    label == "spam",
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))   
    app.run(host="0.0.0.0", port=port, debug=False)
