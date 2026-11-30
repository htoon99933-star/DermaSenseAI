import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from ML import BUNDLE, predict_skin_type

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
CORS(app)


@app.route("/", methods=["GET"])
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/<path:filename>", methods=["GET"])
def serve_static_files(filename):
    allowed_files = {"index.html", "style.css", "app.js", "girl.jpg"}
    if filename in allowed_files and os.path.exists(os.path.join(BASE_DIR, filename)):
        return send_from_directory(BASE_DIR, filename)
    return jsonify({"error": "File not found"}), 404


@app.route("/api/info", methods=["GET"])
def api_info():
    return jsonify({
        "service": "DermaSenseAI API",
        "status": "running",
        "feature_cols": BUNDLE["feature_cols"],
        "best_k": BUNDLE["best_k"],
        "best_svm": BUNDLE["best_svm"],
        "test_accuracy": BUNDLE["test_accuracy"],
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    model_name = str(data.get("model", "SVM"))
    result = predict_skin_type(data, model_name=model_name)
    return jsonify(result), 200


if __name__ == "__main__":
    app.run(debug=True, port=5000)
