from flask import Flask, render_template, request, jsonify, send_from_directory
import pickle, json, os, re

app = Flask(__name__, static_folder="static", template_folder="templates")

# File paths
MODEL_PATH = "models/spam_model.pkl"
VECT_PATH = "models/vectorizer.pkl"
METRICS_PATH = "metrics.json"
USAGE_PATH = "usage_stats.json"

# IMPORTANT: Minimal preprocessing to match training behavior
def clean_text(text):
    return text.lower().strip()

# Load pickles safely
def load_pickle(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None

model = load_pickle(MODEL_PATH)
vectorizer = load_pickle(VECT_PATH)

# Create JSON default if not exists
def ensure_json(path, default):
    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(default, f, indent=2)
    with open(path, "r") as f:
        data = json.load(f)

    for k, v in default.items():
        if k not in data:
            data[k] = v

    with open(path, "w") as f:
        json.dump(data, f, indent=2)

    return data

ensure_json(METRICS_PATH, {"accuracy": None, "precision": None, "recall": None, "f1": None})
ensure_json(USAGE_PATH, {"total_predictions": 0, "last_predictions": []})

@app.route("/")
def index():
    model_present = model is not None and vectorizer is not None
    return render_template("index.html", model_present=model_present)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json or request.form

    if not data:
        return jsonify({"error": "No input received"}), 400

    text = data.get("message")
    if not text:
        return jsonify({"error": "No 'message' field provided"}), 400

    if model is None or vectorizer is None:
        return jsonify({"error": "Model or vectorizer not found on server."}), 500

    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])

    pred = int(model.predict(X)[0])      # Ensure numeric result

    prob = None
    if hasattr(model, "predict_proba"):
        prob = float(max(model.predict_proba(X)[0]))

    label = "Spam" if pred == 1 else "Ham"

    # Update usage stats
    with open(USAGE_PATH, "r") as f:
        usage = json.load(f)

    usage["total_predictions"] += 1
    usage["last_predictions"].insert(0, {"text": text[:150], "label": label})
    usage["last_predictions"] = usage["last_predictions"][:20]

    with open(USAGE_PATH, "w") as f:
        json.dump(usage, f, indent=2)

    return jsonify({"label": label, "probability": prob, "cleaned": cleaned})

@app.route("/dashboard")
def dashboard():
    metrics = ensure_json(METRICS_PATH, {"accuracy": None, "precision": None, "recall": None, "f1": None})
    usage = ensure_json(USAGE_PATH, {"total_predictions": 0, "last_predictions": []})
    return render_template("dashboard.html", metrics=metrics, usage=usage)

@app.route('/static/<path:filename>')
def custom_static(filename):
    return send_from_directory(app.static_folder, filename)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
