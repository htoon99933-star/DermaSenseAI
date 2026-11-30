from flask import Flask, request, jsonify
from flask_cors import CORS
from ML import BUNDLE, predict_skin_type  # أو derma_service حسب اسم ملفك

app = Flask(__name__)
CORS(app)


@app.route("/", methods=["GET"])
def home():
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