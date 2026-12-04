import os
from pathlib import Path

import joblib
from flask import Flask, jsonify, request

from src.preprocess import clean_text

MODEL_PATH = os.environ.get("MODEL_PATH", "models/spam_model.joblib")
MAX_LEN = 5000


def create_app(model_path=MODEL_PATH):
    app = Flask(__name__)

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"{model_path} not found. Run `python -m src.train --data <dataset>` first."
        )
    model = joblib.load(model_path)
    spam_idx = list(model.classes_).index(1)

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "message" not in body:
            return jsonify(error="send JSON like {\"message\": \"...\"}"), 400

        message = body["message"]
        if not isinstance(message, str) or not message.strip():
            return jsonify(error="'message' must be a non-empty string"), 400
        if len(message) > MAX_LEN:
            return jsonify(error=f"'message' is longer than {MAX_LEN} characters"), 400

        proba = model.predict_proba([clean_text(message)])[0]
        p_spam = float(proba[spam_idx])
        is_spam = p_spam >= 0.5

        return jsonify(
            prediction="spam" if is_spam else "not spam",
            is_spam=is_spam,
            confidence=round(p_spam if is_spam else 1 - p_spam, 4),
        )

    @app.errorhandler(404)
    def not_found(_):
        return jsonify(error="not found"), 404

    @app.errorhandler(405)
    def bad_method(_):
        return jsonify(error="method not allowed"), 405

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
