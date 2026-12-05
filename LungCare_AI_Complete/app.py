
from flask import (
    Flask,
    render_template,
    request
)

from PIL import Image, UnidentifiedImageError
from threading import Lock

from model_utils import predict_and_explain

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = (
    10 * 1024 * 1024
)

Image.MAX_IMAGE_PIXELS = 20_000_000

ALLOWED_EXTENSIONS = {
    "png", "jpg", "jpeg"
}

prediction_lock = Lock()


def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


@app.route("/")
def home():

    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:

        return render_template(
            "index.html",
            error="Please upload a CT image."
        ), 400

    file = request.files["file"]

    if not file.filename:

        return render_template(
            "index.html",
            error="No image selected."
        ), 400

    if not allowed_file(file.filename):

        return render_template(
            "index.html",
            error="Upload a JPG, JPEG or PNG image."
        ), 400

    try:

        with Image.open(file.stream) as img:

            if img.format not in {"JPEG", "PNG"}:

                raise ValueError("Unsupported image format")

            if img.width * img.height > 20_000_000:

                raise ValueError("Image is too large")

            image = img.convert("RGB")

        with prediction_lock:

            result = predict_and_explain(image)

        return render_template(
            "index.html",
            result=result
        )

    except (
        UnidentifiedImageError,
        ValueError,
        OSError,
        Image.DecompressionBombError
    ):

        return render_template(
            "index.html",
            error="Invalid or unsupported image."
        ), 400

    except Exception:

        app.logger.exception("Prediction failed")

        return render_template(
            "index.html",
            error="Analysis failed. Check the server logs."
        ), 500


@app.errorhandler(413)
def too_large(error):

    return render_template(
        "index.html",
        error="Image must be smaller than 10 MB."
    ), 413


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
