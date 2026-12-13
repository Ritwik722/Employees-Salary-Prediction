from pathlib import Path
from flask import Flask, render_template, request, jsonify
import joblib

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "employee_salary_model.joblib"
DATA_PATH = BASE_DIR / "data" / "employee_data.csv"

app = Flask(__name__)
_model = None
_model_info = None

def load_or_train_model():
    """Load the saved estimator, or train it automatically on first startup."""
    global _model, _model_info

    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        _model = bundle["model"]
        _model_info = bundle.get("metrics", {})
        return

    # First launch: train automatically; no separate train_model.py command needed.
    from train_model import train_and_save
    bundle = train_and_save(DATA_PATH, MODEL_PATH)
    _model = bundle["model"]
    _model_info = bundle.get("metrics", {})

load_error = None
try:
    load_or_train_model()
except Exception as exc:
    # Keep Flask available so the browser can display a useful setup message.
    load_error = str(exc)

@app.get("/")
def home():
    return render_template("index.html", model_ready=_model is not None, setup_error=load_error)

@app.get("/api/health")
def health():
    return jsonify({
        "status": "ready" if _model is not None else "setup_required",
        "model": _model_info,
        "message": "Model loaded." if _model is not None else load_error
    }), (200 if _model is not None else 503)

@app.post("/api/predict")
def predict():
    if _model is None:
        return jsonify({
            "error": "The model is not ready.",
            "details": load_error or "Add the required CSV dataset and restart the app."
        }), 503

    payload = request.get_json(silent=True) or request.form
    try:
        age = float(payload.get("Age"))
        hire_year = float(payload.get("Hire_Year"))
        if not (age > 0 and 1900 <= hire_year <= 2100):
            raise ValueError("Age must be positive and Hire Year must be between 1900 and 2100.")
        if age > 100:
            raise ValueError("Age must be 100 or below.")

        prediction = float(_model.predict([[age, hire_year]])[0])
        return jsonify({"predicted_salary": round(prediction, 2), "currency": "dataset units"})
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc) or "Enter valid numeric values."}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Check the server logs."}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
