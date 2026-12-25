import json
import math
import os
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request


ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "artifacts" / "sentiment_model.joblib"))
METRICS_PATH = Path(os.environ.get("METRICS_PATH", ROOT / "artifacts" / "metrics.json"))
MAX_REVIEW_LENGTH = 10_000


def load_metrics(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def create_app(model=None, metrics=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 128_000
    app.config["SENTIMENT_MODEL"] = model
    app.config["MODEL_METRICS"] = metrics

    if app.config["SENTIMENT_MODEL"] is None and MODEL_PATH.is_file():
        app.config["SENTIMENT_MODEL"] = joblib.load(MODEL_PATH)
    if app.config["MODEL_METRICS"] is None:
        app.config["MODEL_METRICS"] = load_metrics(METRICS_PATH)

    @app.get("/")
    def index():
        model_metrics = app.config["MODEL_METRICS"] or {}
        return render_template(
            "index.html",
            model_ready=app.config["SENTIMENT_MODEL"] is not None,
            metrics=model_metrics,
        )

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Request body must be a JSON object containing review text."), 400
        text = payload.get("text", "")
        if not isinstance(text, str) or not text.strip():
            return jsonify(error="Enter a review before analyzing it."), 400
        if len(text) > MAX_REVIEW_LENGTH:
            return jsonify(error=f"Reviews must be {MAX_REVIEW_LENGTH:,} characters or fewer."), 413

        sentiment_model = app.config["SENTIMENT_MODEL"]
        if sentiment_model is None:
            return jsonify(error="The model is not trained yet. Run `python train.py` first."), 503

        sentiment = str(sentiment_model.predict([text])[0]).lower()
        if sentiment not in {"positive", "negative"}:
            return jsonify(error="The model returned an unsupported sentiment label."), 500

        confidence = None
        confidence_label = None
        if hasattr(sentiment_model, "predict_proba"):
            probabilities = sentiment_model.predict_proba([text])[0]
            confidence = float(max(probabilities))
            confidence_label = "Model probability"
        elif hasattr(sentiment_model, "decision_function"):
            score = float(sentiment_model.decision_function([text])[0])
            confidence = 1 / (1 + math.exp(-min(abs(score), 30)))
            confidence_label = "Decision strength"

        return jsonify(
            sentiment=sentiment,
            confidence=round(confidence, 4) if confidence is not None else None,
            confidence_label=confidence_label,
            model_name=(app.config["MODEL_METRICS"] or {}).get("model_name", "Trained classifier"),
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")