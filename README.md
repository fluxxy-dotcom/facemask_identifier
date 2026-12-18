# Real-Time Face Mask Compliance Checker (YOLOv8 Extension)

**CSC 126 Final Project (Option 1)** — Caraga State University, College of Computing and Information Sciences

Extends the CSC 126 midterm Flask + OpenCV project (`Haar cascade + 68-point LBF landmarks + YCrCb skin segmentation`) with a custom-trained **YOLOv8** object detection pipeline while preserving the midterm baseline for side-by-side comparison.

## What Was Added
- `train_and_infer_yolov8.py` — Clean, rubric-aligned script covering dataset inspection (`data.yaml`, splits, labels), YOLOv8 training (20–50 epochs), validation metrics (`P`, `R`, `mAP50`, inference speed), and inference on unseen images/videos.
- `yolo_detector.py` — Modular YOLOv8 wrapper that loads `models/best.pt`, maps dataset class labels to compliance statuses (`MASK ON`, `MASK BELOW NOSE`, `NO MASK`, `CHECK MASK`), and reports confidence scores + inference latency.
- `app.py`, `templates/index.html`, `static/app.js` — Updated web interface with a **Detector selector** (`YOLOv8` vs `OpenCV Landmarks`), automatic fallback to OpenCV if `models/best.pt` is not yet present, and confidence/inference-time overlays.
- `FINAL_PROJECT_DOCUMENTATION.md` — Ready-to-fill documentation template aligned with the 100-point rubric.

## Setup
```bash
pip install -r requirements.txt
```

## Quick Workflow
1. **Inspect your exported YOLOv8 dataset:**
   ```bash
   python train_and_infer_yolov8.py --mode inspect --data dataset/data.yaml
   ```
2. **Train & validate (recommended on Google Colab GPU for 20–50 epochs):**
   ```bash
   python train_and_infer_yolov8.py --mode train --data dataset/data.yaml --variant yolov8s.pt --epochs 35 --imgsz 640 --batch 16
   ```
   This automatically copies `best.pt` to `models/best.pt`.
3. **Test `best.pt` on new student-captured images or videos:**
   ```bash
   python train_and_infer_yolov8.py --mode infer --weights models/best.pt --source test_samples/ --conf 0.35
   ```
4. **Run the extended web app:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000`. If `models/best.pt` exists, **YOLOv8** is selected by default; otherwise it runs in **Midterm OpenCV** mode.

## Project Structure
```
app.py                          Flask web server (YOLOv8 + OpenCV modes)
yolo_detector.py                YOLOv8 wrapper & class-label mapper
train_and_infer_yolov8.py       Training, evaluation & unseen-data inference script
maskcore.py                     Midterm OpenCV skin-segmentation logic (preserved)
facekit.py                      Midterm face detector/tracker helpers (preserved)
templates/index.html            Web UI with detector toggle
static/app.js                   Camera loop, confidence labels & inference ms readout
static/style.css                Stylesheet (preserved)
models/                         Place trained best.pt here
test_samples/                   Place new student-captured images/videos here
FINAL_PROJECT_DOCUMENTATION.md  Rubric-aligned report template
```
