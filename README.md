<p align="center">
  <b>English</b> | <a href="README.fa.md">فارسی</a>
</p>

<p align="center">
  <img width="100%" alt="StomaScope banner" src="images/banner.png" />
</p>

<h1 align="center">StomaScope</h1>

<p align="center">
  <b>Intelligent detection, localization and classification of gastric lesions in endoscopic images</b><br>
  A YOLO11 polyp segmenter and an EfficientNetB3 frame classifier, served together through a FastAPI web application with an interactive viewer.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/YOLO11-Ultralytics-00B7C3?style=flat-square" alt="YOLO11">
  <img src="https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License: MIT">
  <img src="https://img.shields.io/badge/Purpose-Educational%20Use%20Only-lightgrey?style=flat-square" alt="Educational use only">
</p>

> **Notice.** StomaScope is a research and educational project. It is not a medical device and must not be used for diagnosis, screening decisions, or any clinical purpose. See [Limitations and Responsible Use](#limitations-and-responsible-use).

---

## Table of Contents

1. [Overview](#overview)
2. [Key Features](#key-features)
3. [System Architecture](#system-architecture)
4. [Models and Methodology](#models-and-methodology)
5. [Datasets](#datasets)
6. [Results](#results)
7. [Getting Started](#getting-started)
8. [Web Interface](#web-interface)
9. [API Reference](#api-reference)
10. [Project Structure](#project-structure)
11. [Limitations and Responsible Use](#limitations-and-responsible-use)
12. [Roadmap](#roadmap)
13. [License](#license)
14. [Author](#author)

---

## Overview

A single question such as "is there something wrong in this endoscopy frame?" actually contains two different tasks: deciding **what the frame shows** (which anatomical landmark or disease) and deciding **where the lesion is** (its exact outline). StomaScope handles them with two specialised models and presents both answers on the same image.

Given one endoscopic image, the system:

1. **Classifies the whole frame** into one of six gastrointestinal categories with a fine-tuned EfficientNetB3 (three normal landmarks and three pathological findings).
2. **Segments polyps** with a YOLO11n-seg model and returns a bounding box, a confidence score, and a pixel-level polygon for every detected lesion.
3. **Combines both outputs** in one JSON response and renders them in an interactive viewer with an adjustable mask overlay and confidence filter.

### At a Glance

| Component | Architecture | Input | Output |
|---|---|---|---|
| Classifier | EfficientNetB3 (ImageNet weights, frozen backbone) | 384 x 384 RGB frame | Probabilities over 6 classes |
| Segmenter | YOLO11n-seg (2.85 M parameters) | Frame resized to 640 px | Boxes, polygons, confidence per polyp |
| Serving | FastAPI + single-page UI | Image upload | JSON with labels, probabilities and polygons |

### Frame classes

| Class | Type | Description |
|---|---|---|
| `esophagitis` | Pathological | Inflammation of the esophagus, most commonly caused by reflux of stomach acid. |
| `polyps` | Pathological | Growths in the digestive tract, some of which are precancerous and require identification and removal. |
| `ulcerative-colitis` | Pathological | Inflammatory disease of the colon and rectum causing inflammation, ulcers, and bleeding of the lining. |
| `normal-z-line` | Normal landmark | The boundary between the lining of the esophagus and the lining of the stomach. |
| `normal-pylorus` | Normal landmark | The valve at the end of the stomach that connects it to the small intestine. |
| `normal-cecum` | Normal landmark | The beginning of the large intestine; reaching it indicates a complete colonoscopy. |

---

## Key Features

- **Two complementary models.** One model answers "what is this frame", the other answers "where is the lesion", and each can be loaded and used independently.
- **Pixel-level localization.** Every detected polyp is returned as a bounding box and a polygon, not only as a label.
- **Instance segmentation, not just detection.** YOLO11-seg produces a mask per lesion, so multiple polyps in the same frame are separated.
- **Adjustable operating point.** The `conf` parameter of the API and a confidence slider in the UI let the user trade sensitivity against false alarms.
- **Optional probability calibration.** The classifier supports temperature scaling to soften over-confident outputs, loaded from an environment variable or a `temperature.txt` file.
- **Safe model loading.** If `best.pt` turns out to be the pretrained COCO checkpoint instead of the trained polyp model, the application detects it, prints a warning, and refuses to use it.
- **Graceful degradation.** The service runs with only one of the two models present, and `/health` reports which ones are loaded.
- **Interactive viewer.** Bilingual interface, mask overlay with adjustable opacity, per-class probability ledger, raw JSON inspector, and a clearly labelled demo mode whose numbers do not come from the models.
- **Input handling.** EXIF orientation is respected, every image is converted to RGB, and uploads above 15 MB or unreadable files are rejected with explicit HTTP errors.

---

## System Architecture

```mermaid
flowchart LR
    I["Endoscopic image<br/>JPG / PNG"] --> P["Decode, EXIF fix,<br/>convert to RGB"]
    P --> C["Classifier<br/>EfficientNetB3<br/>384 x 384"]
    P --> S["Segmenter<br/>YOLO11n-seg<br/>imgsz 640"]
    C -- "6-class probabilities<br/>(optional temperature scaling)" --> M["Response assembly"]
    S -- "boxes, polygons,<br/>confidence" --> M
    M --> O["JSON result"]
    O --> U["Interactive viewer<br/>mask overlay, confidence filter"]
```

### How the two outputs are combined

By default every detected polyp carries the label of the **whole frame** (the quantity the classifier was trained on). A runtime flag changes this behaviour.

| Setting | Behaviour |
|---|---|
| `CLASSIFY_CROP = False` (default) | Every box inherits the frame-level label and confidence. |
| `CLASSIFY_CROP = True` | Every box is cropped with 20% padding and classified on its own. |

### Runtime Parameters

| Parameter | Value | Role |
|---|---|---|
| `IMG_SIZE` | 384 | Classifier input resolution |
| `conf` (API field) | 0.25 default, range 0.01 to 0.99 | Minimum detection confidence of the segmenter |
| Segmenter `imgsz` | 640 | Inference resolution of YOLO |
| `MAX_UPLOAD_MB` | 15 | Upload size limit |
| `TEMPERATURE` | 1.0 default, minimum 0.5 | Temperature scaling of the classifier output (1.0 means raw output) |
| `STOMA_MODELS` | `./models` default | Environment variable that overrides the model directory |
| `STOMA_TEMP` | unset | Environment variable that overrides the temperature |

---

## Models and Methodology

### Stage 1: Frame Classifier

| Item | Detail |
|---|---|
| Backbone | EfficientNetB3, ImageNet weights, **frozen** (feature extractor) |
| Head | Global average pooling, batch normalization, dropout 0.3, dense 256 (ReLU), dropout 0.3, dense 6 (softmax) |
| In-model augmentation | Random flip (horizontal and vertical), random rotation (factor 0.2) |
| Parameters | 11,184,693 total, 398,086 trainable |
| Task | 6-class classification |
| Input | 384 x 384, raw 0-255 pixels (normalization is handled inside the EfficientNet graph) |
| Optimizer | Adam, learning rate 1e-5, sparse categorical cross-entropy |
| Batch size and epochs | 16 and up to 30 (the full 30 epochs were run) |
| Callbacks | `ModelCheckpoint` on validation accuracy, `ReduceLROnPlateau` (factor 0.5, patience 5), `EarlyStopping` on validation loss (patience 8, best weights restored) |
| Split | 70% train (4,200 images), remaining 30% divided into validation and test by batch; seed 10 |

Training and validation curves over the 30 epochs are shown below. Validation accuracy rises quickly in the first ten epochs and then plateaus around 0.87, while validation loss keeps decreasing slowly.

<p align="center">
  <img src="images/classification-training-curves.png" alt="Classifier training curves" width="55%"><br>
  <sub>Loss and accuracy per epoch for the training and validation sets.</sub>
</p>

### Stage 2: Polyp Segmenter

| Item | Detail |
|---|---|
| Architecture | YOLO11n-seg (Ultralytics), initialised from `yolo11n-seg.pt` |
| Size | 114 layers, 2,849,467 parameters, 9.7 GFLOPs (fused) |
| Task | Instance segmentation, single class (`polyp`) |
| Training | Up to 50 epochs, image size 640, batch 16, early-stopping patience 10 |
| Outcome of training | Stopped at epoch 28, best weights from epoch 18, total training time 0.132 hours on a Tesla T4 |
| Label conversion | Binary mask, external contours, contours under 50 px area dropped, polygon simplified with `approxPolyDP` (epsilon = 0.1% of the perimeter), coordinates normalized to YOLO segmentation format |
| Split | 80 / 20 random split with seed 42: 800 training and 200 validation images (206 validation instances) |
| Inference speed | 0.9 ms preprocessing, 12.9 ms inference, 2.5 ms post-processing per image (T4 GPU) |

### Why two models?

A segmentation model trained only on polyp images cannot say whether a frame is a healthy landmark, and a classifier cannot draw an outline. Combining them gives the viewer both a semantic label and a precise location, and the two can be improved independently.

---

## Datasets

| Dataset | Used for | Size | Notes |
|---|---|---|---|
| Kvasir v2 (Kaggle mirror) | Classifier | 6,000 images, 6 classes, 1,000 images per class | Two of the eight original classes (`dyed-lifted-polyps`, `dyed-resection-margins`) were not used. The six classes are perfectly balanced. |
| Kvasir-SEG | Segmenter | 1,000 polyp images with 1,000 masks and 1,071 annotated polyps | Images vary strongly in size (333 unique resolutions). Every image contains at least one polyp. |

<p align="center">
  <img src="images/classification-dataset-samples.png" alt="Sample images per class" width="88%"><br>
  <sub>One example frame from each of the six classifier classes.</sub>
</p>

<table>
  <tr>
    <td align="center"><img src="images/classification-class-distribution.png" alt="Class distribution" width="100%"><br><sub>Classifier data: 1,000 images in each class</sub></td>
    <td align="center"><img src="images/segmentation-image-size-distribution.png" alt="Image size distribution" width="100%"><br><sub>Kvasir-SEG: scatter of image widths and heights</sub></td>
  </tr>
</table>

<p align="center">
  <img src="images/segmentation-image-mask-overlay.png" alt="Images with polyp masks overlaid" width="88%"><br>
  <sub>Kvasir-SEG images with their ground-truth polyp masks overlaid in green.</sub>
</p>

**Data handling decisions and findings**

- Exploratory analysis found **no corrupted files** in either dataset, and all 1,000 Kvasir-SEG image and mask pairs have **identical dimensions**.
- Image sizes are heterogeneous (the most common size covers only 78 of 1,000 images), so all images are resized at training time instead of being used at native resolution.
- Some mask files contain intermediate grey values near 0 and near 255 (a compression artifact), which is handled by contour extraction followed by an area filter.
- The Kvasir-SEG annotations come with both masks and bounding boxes (`polyp` is the only label), and masks were converted into polygon labels for YOLO.

---

## Results

All figures below are taken from the training notebooks in this repository.

### Frame Classifier (test split, 904 images)

| Metric | Value |
|---|:---:|
| Accuracy (from the classification report) | 0.8485 |
| Macro F1 | 0.8411 |
| Weighted F1 | 0.8448 |
| Test loss (Keras `evaluate`) | 0.3502 |

| Class | Precision | Recall | F1 | Support |
|---|:---:|:---:|:---:|:---:|
| esophagitis | 0.8391 | 0.5328 | 0.6518 | 137 |
| normal-cecum | 0.8981 | 0.8981 | 0.8981 | 157 |
| normal-pylorus | 0.8916 | 0.9548 | 0.9221 | 155 |
| normal-z-line | 0.6768 | 0.8816 | 0.7657 | 152 |
| polyps | 0.9353 | 0.8609 | 0.8966 | 151 |
| ulcerative-colitis | 0.8981 | 0.9276 | 0.9126 | 152 |
| **Macro average** | 0.8565 | 0.8427 | 0.8411 | 904 |

<p align="center">
  <img src="images/classification-confusion-matrix.png" alt="Classifier confusion matrix" width="62%"><br>
  <sub>Confusion matrix on the test split. The dominant error is esophagitis predicted as normal-z-line (59 images).</sub>
</p>

**Reading the confusion matrix.** The most frequent mistake is that **59 of 137 esophagitis images are predicted as `normal-z-line`**, which also explains the lower precision of `normal-z-line`. This is clinically plausible, because esophagitis is located right at the esophagus and stomach junction that the Z-line marks, so the two classes look visually similar. The other four classes are recognised with F1 above 0.89.

### Polyp Segmenter (validation split, 200 images, 206 polyps)

| Metric | Mask | Box |
|---|:---:|:---:|
| Precision | 0.853 | 0.885 |
| Recall | 0.904 | 0.879 |
| mAP@50 | 0.936 | 0.934 |
| mAP@50-95 | 0.698 | 0.694 |

<p align="center">
  <img src="images/segmentation-predictions.png" alt="Segmentation predictions" width="85%"><br>
  <sub>Predictions of the trained model on validation images (confidence threshold 0.25). Boxes carry the detection confidence, filled regions are the predicted polyp masks.</sub>
</p>

The first example shows how the model behaves with several candidates in one frame: the lesion is found at confidence 0.78, while a larger region on the right is proposed with low confidence (0.27), which the viewer's confidence slider can hide.

---

## Getting Started

### Requirements

- Python 3.10 or newer
- A GPU is recommended but not required for inference
- Dependencies are listed in [`requirements.txt`](requirements.txt): `fastapi`, `uvicorn`, `python-multipart`, `pillow`, `numpy`, `tensorflow`, `ultralytics`, `requests`

### Model Files

| File | Size | Purpose |
|---|---|---|
| `models/best_stomascope_classifier.keras` | about 49 MB | EfficientNetB3 frame classifier |
| `models/best.pt` | about 6 MB | YOLO11n-seg polyp segmenter (weights from training, not the pretrained checkpoint) |
| `models/temperature.txt` (optional) | tiny | Temperature value for calibrated classifier probabilities |

### Option A: Local machine

```bash
git clone https://github.com/ali-119/StomaScope.git
cd StomaScope
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Then open `http://127.0.0.1:8000` in a browser.

### Option B: Google Colab

```python
!git clone https://github.com/ali-119/StomaScope.git
%cd StomaScope
!pip install -q -r requirements.txt

import main
main.start_in_colab()
```

`start_in_colab()` starts the server in a background thread, waits for `/health`, and opens the page in a new tab and in an inline frame.

### Configuration

| Variable | Example | Effect |
|---|---|---|
| `STOMA_MODELS` | `/data/models` | Directory that contains the model files |
| `STOMA_TEMP` | `1.4` | Temperature for the classifier (values above 1 soften over-confident outputs) |

---

## Web Interface

The interface is a single HTML page (`templates/index.html`) that talks to the `/predict` endpoint.

- **Viewer.** The uploaded image is shown with the predicted polyp polygons and labelled boxes.
- **Overlay controls.** A switch turns the mask overlay on and off, a slider sets its opacity, and a second slider sets the minimum confidence of the displayed detections.
- **Classification panel.** The top predicted class is shown together with the probabilities of all six classes, and a warning is displayed when the top confidence is low.
- **Raw JSON.** The exact response of the API can be expanded for inspection.
- **Connection panel.** The API address can be changed and tested, which allows the page to be used against a remote backend.
- **Demo mode.** If no backend is available the page can display a synthetic example, which is clearly marked with a badge stating that the numbers did not come from the models.
- **Languages.** The interface can be switched between languages with one button.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web interface |
| `GET` | `/health` | Reports which models are loaded and the active temperature |
| `POST` | `/predict` | Runs classification and segmentation on one image |
| `GET` | `/docs` | Interactive OpenAPI documentation (FastAPI default) |

### `POST /predict`

Multipart form fields:

| Field | Type | Constraint |
|---|---|---|
| `image` | file | JPG or PNG, up to 15 MB |
| `conf` | float | 0.01 to 0.99, default 0.25 |

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "image=@frame.jpg" \
  -F "conf=0.25"
```

Example response (abridged, illustrative values):

```json
{
  "width": 720,
  "height": 576,
  "probs": {
    "esophagitis": 0.01,
    "normal-cecum": 0.02,
    "normal-pylorus": 0.01,
    "normal-z-line": 0.01,
    "polyps": 0.93,
    "ulcerative-colitis": 0.02
  },
  "label": "polyps",
  "confidence": 0.93,
  "detections": [
    {
      "confidence": 0.87,
      "box": [412.0, 301.5, 598.2, 470.8],
      "polygon": [[420.1, 310.4], [455.3, 305.0], [590.7, 380.2]],
      "label": "polyps",
      "label_confidence": 0.93
    }
  ]
}
```

| Status | Meaning |
|---|---|
| `400` | The file could not be read as an image |
| `413` | The file is larger than 15 MB |
| `503` | Neither model could be loaded |

Box coordinates and polygon points are in pixels of the **original** image.

---

## Project Structure

```text
StomaScope/
├── main.py                              # FastAPI application and Colab launcher
├── templates/
│   └── index.html                       # Single-page web interface
├── models/                              # Deployable model artifacts
│   ├── best_stomascope_classifier.keras
│   └── best.pt
├── Algorithms/                          # Training notebooks
│   ├── classifier.ipynb                 # EfficientNetB3 6-class classifier
│   └── yolo_seg.ipynb                   # YOLO11n-seg polyp segmenter
├── EDA/                                 # Exploratory data analysis
│   ├── classifier (Kvasir_v2).ipynb
│   └── Kvasir_seg.ipynb
├── images/                              # Figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Limitations and Responsible Use

This section documents known weaknesses so that results are interpreted correctly.

**Intended use.** Education, coursework, portfolio demonstration, and research prototyping of endoscopic image analysis.

**Out of scope.** Clinical diagnosis, patient triage, screening programmes, or any decision that affects a real person's care.

**Known limitations**

- **The segmenter has only seen polyps.** Kvasir-SEG contains no negative frames, so the model was never trained or evaluated on images without a polyp. The false-positive rate on healthy frames is **unknown** and may be higher than the validation precision suggests.
- **Frame-level label for every lesion.** By default each detected polyp inherits the label of the whole frame. The label is therefore a property of the image, not of the individual lesion.
- **Random splits, not patient-level splits.** Both datasets are split randomly by image, and no patient identifiers are available in the files used here. Frames from the same examination can appear in different partitions, so reported scores may be optimistic.
- **Test partition of the classifier.** The validation and test sets of the classifier are obtained by taking and skipping batches of the same held-out 30%, rather than from fixed file lists. Treat the test figures as indicative until a fixed, file-level split is used.
- **Weak spot between esophagitis and the Z-line.** Recall for esophagitis is 0.53, with most errors going to `normal-z-line`.
- **Frozen classifier backbone.** Only the head was trained; fine-tuning of the upper EfficientNet blocks has not been explored.
- **Limited data and a single source.** One public dataset per task, recorded with specific equipment. Generalization to other scopes, hospitals, lighting conditions, and populations has not been measured.
- **Over-confident probabilities.** Softmax outputs of the classifier are not calibrated by default. The optional temperature scaling needs a value fitted on a validation set.
- **No demographic or subgroup analysis.**

---

## Roadmap

- [ ] Replace the batch-based split with fixed, file-level train / validation / test lists and report confidence intervals
- [ ] Evaluate the segmenter on frames **without** polyps to measure the false-positive rate
- [ ] Unfreeze and fine-tune the top blocks of EfficientNetB3 to reduce the esophagitis and Z-line confusion
- [ ] Fit and ship the temperature value for calibrated probabilities
- [ ] Add Grad-CAM explanations for the classifier
- [ ] Per-lesion classification of crops as the default instead of a frame-level label
- [ ] Validate on an external dataset to measure domain shift
- [ ] Containerize the service with Docker and add automated tests and CI
- [ ] Export the models to ONNX for lighter deployment

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

## Acknowledgements

- Kvasir v2: a gastrointestinal tract dataset (Kaggle mirror by plhalvorsen)
- Kvasir-SEG: a segmented polyp dataset
- Ultralytics YOLO11
- TensorFlow / Keras, FastAPI, OpenCV, scikit-learn

---

## Author

**Author:** Ali  
**Field:** Data Science & Machine Learning Student  
**Email:** ali.hz87980@gmail.com  
**GitHub:** [ali-119](https://github.com/ali-119)
