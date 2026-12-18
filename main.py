"""StomaScope API (FastAPI).

  GET  /         -> the web page (templates/index.html)
  GET  /health   -> health check
  POST /predict  -> image -> JSON: classifier label for the frame + YOLO polyp masks

Files:
    main.py
    templates/index.html
    models/best_stomascope_classifier.keras
    models/best.pt   <- weights from YOLO *training*
                        (/content/runs/stomascope_yolo_seg/weights/best.pt),
                        NOT the pretrained yolo11n-seg.pt

Local:  pip install -r requirements.txt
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
from fastapi.middleware.cors import CORSMiddleware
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
POLYP_LABEL = "polyps"  # every YOLO detection is a polyp, so the box says so

CLS_MODEL = None
SEG_MODEL = None
_lock = threading.Lock()  # Keras / YOLO predict are not guaranteed thread-safe


def _find(name):
    for p in (MODEL_DIR / name, BASE / name):
        if p.exists():
            return p
    return None


def load_models():
    global CLS_MODEL, SEG_MODEL
    if CLS_MODEL is None:
        p = _find(CLS_NAME)
        if p:
            import keras
            CLS_MODEL = keras.models.load_model(p)
        else:
            print(f"[warn] classifier not found: {CLS_NAME}")
    if SEG_MODEL is None:
        p = _find(SEG_NAME)
        if p:
            from ultralytics import YOLO
            m = YOLO(str(p))
            names = [str(v).lower() for v in m.names.values()]
            if not any("polyp" in n for n in names):
                print(f"[warn] {SEG_NAME} has classes {names}, not 'polyp'. "
                      "It looks like a pretrained checkpoint. Ignoring it.")
            else:
                SEG_MODEL = m
        else:
            print(f"[warn] segmenter not found: {SEG_NAME} (put the trained best.pt in models/)")


@asynccontextmanager
async def lifespan(_):
    load_models()
    yield


app = FastAPI(title="StomaScope API", version="1.1", lifespan=lifespan)
# The page can talk to an API on another origin (?api=http://host:port)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def open_image(raw: bytes) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")


def classify(img: Image.Image):
    x = np.asarray(img.resize((IMG_SIZE, IMG_SIZE)), dtype="float32")[None]  # raw 0-255
    with _lock:
        return CLS_MODEL.predict(x, verbose=0)[0]


def analyze(img: Image.Image, conf: float) -> dict:
    w, h = img.size
    out = {"width": w, "height": h, "detections": []}

    if CLS_MODEL is not None:
        p = classify(img)
        i = int(np.argmax(p))
        out["probs"] = {n: float(v) for n, v in zip(CLASS_NAMES, p)}
        out["label"], out["confidence"] = CLASS_NAMES[i], float(p[i])

    if SEG_MODEL is not None:
        with _lock:
            r = SEG_MODEL.predict(img, imgsz=640, conf=conf, verbose=False)[0]
        if r.masks is not None:
            for box, c, poly in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.masks.xy):
                out["detections"].append({
                    "label": POLYP_LABEL,
                    "label_confidence": float(c),
                    "confidence": float(c),
                    "box": [round(v, 1) for v in box],
                    "polygon": [[round(float(px), 1), round(float(py), 1)] for px, py in poly],
                })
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
            "segmentation_loaded": SEG_MODEL is not None}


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

    load_models()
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

    try:
        from google.colab import output
    except ImportError:  # plain Jupyter, not Colab
        print(f"Open in your browser: http://127.0.0.1:{port}")
        return
    try:
        output.serve_kernel_port_as_window(port, path="/", anchor_text="Open StomaScope in a new tab (click here)")
        output.serve_kernel_port_as_iframe(port, path="/", height=1000)
    except Exception as e:
        from google.colab.output import eval_js
        print("Automatic display failed:", e)
        print("Open this address manually:", eval_js(f"google.colab.kernel.proxyPort({port})"))


def _in_running_loop() -> bool:
    """True inside Colab / Jupyter, where an asyncio loop is already running."""
    import asyncio
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


if __name__ == "__main__":
    if _in_running_loop():
        start_in_colab()  # notebook: run the server in a background thread
    else:
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
