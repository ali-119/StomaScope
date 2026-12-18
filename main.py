"""StomaScope API (FastAPI).

  GET  /         -> the web page (index.html)
  GET  /health   -> health check
  POST /predict  -> image -> JSON: YOLO polyp masks + classifier label for the frame

Files (index.html may sit in templates/ or right next to this file):
    main.py
    templates/index.html
    models/best_stomascope_classifier.keras
    models/best.pt        <- weights from YOLO *training* (not the pretrained yolo11n-seg.pt)

Local:  pip install fastapi uvicorn python-multipart pillow numpy tensorflow ultralytics
        python main.py            -> http://127.0.0.1:8000
Colab:  import main; main.start_in_colab()
"""
import io
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps

try:
    BASE = Path(__file__).resolve().parent
except NameError:  # pasted into a notebook cell
    BASE = Path.cwd()

MODEL_DIR = Path(os.environ.get("STOMA_MODELS", BASE / "models"))
CLS_NAME = "best_stomascope_classifier.keras"
SEG_NAME = "best.pt"

# Alphabetical, same order as image_dataset_from_directory in classifier.ipynb
CLASS_NAMES = ["esophagitis", "normal-cecum", "normal-pylorus",
               "normal-z-line", "polyps", "ulcerative-colitis"]
IMG_SIZE = 384
MAX_UPLOAD_MB = 15
# False: every box carries the label of the WHOLE frame (what the classifier was trained on).
# True : each box carries the label of its own padded crop.
CLASSIFY_CROP = False

CLS_MODEL = None
SEG_MODEL = None
# Temperature scaling for the classifier (>1 softens over-confident 99-100% outputs).
# Fit it on the validation set (calibration cell), then it is read from env STOMA_TEMP
# or from models/temperature.txt. 1.0 = raw model output.
TEMPERATURE = 1.0


def _find(name):
    for p in (MODEL_DIR / name, BASE / name):
        if p.exists():
            return p
    return None


def _load_temperature():
    global TEMPERATURE
    try:
        t = os.environ.get("STOMA_TEMP") or _find("temperature.txt").read_text()
        TEMPERATURE = max(0.5, float(t))
    except Exception:
        TEMPERATURE = 1.0
    print(f"[info] classifier temperature = {TEMPERATURE}")


def load_models():
    global CLS_MODEL, SEG_MODEL
    if CLS_MODEL is None:
        p = _find(CLS_NAME)
        if p:
            import keras
            CLS_MODEL = keras.models.load_model(p)
            _load_temperature()
        else:
            print(f"[warn] classifier not found: {CLS_NAME}")
    if SEG_MODEL is None:
        p = _find(SEG_NAME)
        if p:
            from ultralytics import YOLO
            m = YOLO(str(p))
            if "person" in [str(v) for v in m.names.values()]:
                print("[warn] best.pt is the pretrained COCO checkpoint, not your polyp model. Ignoring it.")
            else:
                SEG_MODEL = m
        else:
            print(f"[warn] segmenter not found: {SEG_NAME}")


@asynccontextmanager
async def lifespan(_):
    load_models()
    yield


app = FastAPI(title="StomaScope API", version="1.0", lifespan=lifespan)


def open_image(raw: bytes) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")


def classify(img: Image.Image):
    import tensorflow as tf
    # same resize as image_dataset_from_directory (bilinear), raw 0-255 pixels
    x = tf.image.resize(np.asarray(img, dtype="float32"), (IMG_SIZE, IMG_SIZE)).numpy()[None]
    p = CLS_MODEL.predict(x, verbose=0)[0].astype("float64")
    if TEMPERATURE != 1.0:
        z = np.log(np.clip(p, 1e-12, 1.0)) / TEMPERATURE
        p = np.exp(z - z.max())
        p /= p.sum()
    return p


def analyze(img: Image.Image, conf: float) -> dict:
    w, h = img.size
    out = {"width": w, "height": h, "detections": []}

    frame_label = None
    if CLS_MODEL is not None:
        p = classify(img)
        i = int(np.argmax(p))
        out["probs"] = {n: float(v) for n, v in zip(CLASS_NAMES, p)}
        out["label"], out["confidence"] = CLASS_NAMES[i], float(p[i])
        frame_label = (out["label"], out["confidence"])

    if SEG_MODEL is not None:
        r = SEG_MODEL.predict(img, imgsz=640, conf=conf, verbose=False)[0]
        if r.masks is not None:
            for box, c, poly in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.masks.xy):
                det = {
                    "confidence": float(c),
                    "box": [round(v, 1) for v in box],
                    "polygon": [[round(float(px), 1), round(float(py), 1)] for px, py in poly],
                }
                label = frame_label
                if CLS_MODEL is not None and CLASSIFY_CROP:
                    x1, y1, x2, y2 = box
                    pw, ph = (x2 - x1) * 0.2, (y2 - y1) * 0.2
                    crop = img.crop((max(0, x1 - pw), max(0, y1 - ph), min(w, x2 + pw), min(h, y2 + ph)))
                    pc = classify(crop)
                    j = int(np.argmax(pc))
                    label = (CLASS_NAMES[j], float(pc[j]))
                if label:
                    det["label"], det["label_confidence"] = label
                out["detections"].append(det)
    return out


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    for p in (BASE / "templates" / "index.html", BASE / "index.html"):
        if p.exists():
            return p.read_text(encoding="utf-8")
    raise HTTPException(status_code=404, detail="index.html not found")


@app.get("/health")
def health():
    return {"status": "ok", "classifier_loaded": CLS_MODEL is not None,
            "segmentation_loaded": SEG_MODEL is not None,
            "temperature": TEMPERATURE}


@app.post("/predict")
def predict(image: UploadFile = File(...), conf: float = Form(0.25, ge=0.01, le=0.99)):
    raw = image.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_MB} MB")
    if CLS_MODEL is None and SEG_MODEL is None:
        raise HTTPException(status_code=503, detail="No model is loaded")
    try:
        img = open_image(raw)
    except Exception:
        raise HTTPException(status_code=400, detail="Unreadable image")
    return analyze(img, conf)


# ---------------------------------------------------------------- run
_server = None
_thread = None


def start_in_colab(port: int = 8000):
    """Run the server in a background thread and open the page (Google Colab)."""
    global _server, _thread
    import requests
    import uvicorn

    if _server is not None:
        _server.should_exit = True
        for _ in range(20):
            if not _thread.is_alive():
                break
            time.sleep(0.5)

    _server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning"))
    _thread = threading.Thread(target=_server.run, daemon=True)
    _thread.start()

    base = f"http://localhost:{port}"
    for _ in range(120):
        try:
            if requests.get(base + "/health", timeout=2).status_code == 200:
                break
        except Exception:
            time.sleep(0.5)
    else:
        raise RuntimeError("The server did not start; check the output above.")
    print("Server is ready:", requests.get(base + "/health").json())

    from google.colab import output
    try:
        output.serve_kernel_port_as_window(port, path="/", anchor_text="Open StomaScope in a new tab (click here)")
        output.serve_kernel_port_as_iframe(port, path="/", height=1000)
    except Exception as e:
        from google.colab.output import eval_js
        print("Automatic display failed:", e)
        print("Open this address manually:", eval_js(f"google.colab.kernel.proxyPort({port})"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
