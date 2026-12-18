"""StomaScope API.

Layout:
    main.py
    templates/index.html
    models/best_stomascope_classifier.keras
    models/best.pt            <- your TRAINED YOLO weights (see note below)

Run:  pip install flask pillow numpy tensorflow ultralytics
      python main.py   ->  http://127.0.0.1:5000
"""
import io
import os

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps

BASE = os.path.dirname(os.path.abspath(__file__))
CLS_PATH = os.path.join(BASE, "models", "best_stomascope_classifier.keras")
# NOTE: models/yolo11n-seg.pt in the repo is the pretrained COCO checkpoint (it detects
# "person", not polyps). Put the weights produced by training (runs/.../weights/best.pt) here.
SEG_PATH = os.path.join(BASE, "models", "best.pt")

# Alphabetical, same order as image_dataset_from_directory used in classifier.ipynb
CLASS_NAMES = ["esophagitis", "normal-cecum", "normal-pylorus",
               "normal-z-line", "polyps", "ulcerative-colitis"]
IMG_SIZE = 384
MAX_BYTES = 15 * 1024 * 1024

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

classifier = None
segmenter = None


def load_models():
    global classifier, segmenter
    if os.path.exists(CLS_PATH):
        import keras
        classifier = keras.models.load_model(CLS_PATH)
    else:
        print(f"[warn] classifier not found: {CLS_PATH}")
    if os.path.exists(SEG_PATH):
        from ultralytics import YOLO
        segmenter = YOLO(SEG_PATH)
    else:
        print(f"[warn] segmenter not found: {SEG_PATH}")


def read_image():
    f = request.files.get("file")
    if f is None:
        return None
    img = Image.open(io.BytesIO(f.read()))
    return ImageOps.exif_transpose(img).convert("RGB")


@app.get("/")
def index():
    return send_from_directory(os.path.join(BASE, "templates"), "index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", models={"classifier": classifier is not None,
                                        "segmenter": segmenter is not None})


@app.post("/api/analyze")
def analyze():
    try:
        img = read_image()
    except Exception:
        return jsonify(error="unreadable image"), 400
    if img is None:
        return jsonify(error="missing form field 'file'"), 400

    w, h = img.size
    out = {"width": w, "height": h, "detections": []}

    if classifier is not None:
        x = np.asarray(img.resize((IMG_SIZE, IMG_SIZE)), dtype="float32")[None]  # raw 0-255
        p = classifier.predict(x, verbose=0)[0]
        out["probs"] = {n: float(v) for n, v in zip(CLASS_NAMES, p)}
        i = int(np.argmax(p))
        out["label"], out["confidence"] = CLASS_NAMES[i], float(p[i])

    if segmenter is not None:
        conf = float(request.args.get("conf", 0.25))
        r = segmenter.predict(img, imgsz=640, conf=conf, verbose=False)[0]
        if r.masks is not None:
            for box, c, poly in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.masks.xy):
                out["detections"].append({
                    "confidence": float(c),
                    "box": [round(v, 1) for v in box],
                    "polygon": [[round(float(px), 1), round(float(py), 1)] for px, py in poly],
                })
    return jsonify(out)


if __name__ == "__main__":
    load_models()
    app.run(host="127.0.0.1", port=5000, debug=False)
