from flask import Flask, request, jsonify
from flask_cors import CORS
from model import predict_text, predict_image

app = Flask(__name__)
CORS(app)


@app.route("/")
def home():
    return {"status": "AI Moderation API Running 🚀"}


@app.route("/predict", methods=["POST"])
def predict():

    text = request.form.get("text", "")
    image = request.files.get("image")

    text_score, label = predict_text(text)

    image_score = predict_image(image.file) if image else 0

    final_score = max(text_score, image_score)

    if final_score >= 0.85:
        action = "DELETE"
    elif final_score >= 0.60:
        action = "WARNING"
    else:
        action = "OK"

    return jsonify({
        "action": action,
        "final_score": round(final_score, 4),
        "text_score": round(text_score, 4),
        "image_score": round(image_score, 4),
        "label": label
    })


if __name__ == "__main__":
    app.run()