# CSC 126 — Final Project Documentation
**Real-Time Face Mask Compliance Checker (YOLOv8 Extension)**
Caraga State University • College of Computing and Information Sciences
1st Semester, 2026–2027

**Project Option:** Option 1 – Continue the Midterm Project
**Group Members (max 4):**
1. [Member 1 Full Name]
2. [Member 2 Full Name]
3. [Member 3 Full Name]
4. [Member 4 Full Name]

**YouTube Video Link (Public or Unlisted, ≤ 20 min):** [Paste YouTube URL]

---

## 1. Extension Summary (Midterm → Final)
In the midterm project, face mask compliance was evaluated using OpenCV Haar cascades, 68-point LBF facial landmarks, and adaptive YCrCb skin segmentation. For the final project, the system was extended with a custom-trained **YOLOv8 object detection pipeline** (`train_and_infer_yolov8.py` and `yolo_detector.py`) integrated into the existing Flask web application (`app.py`), with a mode toggle allowing live comparison between **YOLOv8** and the **Midterm OpenCV** baseline.

## 2. Dataset Source, Version & Preparation (Part 1 — 40 pts)
- **Dataset Name:** [Dataset Name]
- **Source Link:** [Roboflow / Kaggle / Public URL]
- **License:** [e.g., CC BY 4.0 / Public Domain]
- **Format:** YOLOv8 (bounding-box annotations)
- **Total Images:** [e.g., 1,200 images]
- **Classes (`data.yaml`):** [e.g., `with_mask`, `without_mask`, `mask_weared_incorrect`]
- **Split:** Train: [X] | Valid: [Y] | Test: [Z]

### Preprocessing & Augmentation Applied
| Step | Setting | Why It Is Appropriate for Face Mask Detection |
|---|---|---|
| Auto-Orient | Enabled | Fixes rotated mobile/webcam photos before training. |
| Resize | 640×640 | Standard YOLOv8 input size; balances small-face detail and Colab speed. |
| Horizontal Flip | Enabled | Masks and faces are horizontally symmetric across camera angles. |
| Brightness / Exposure | [e.g., ±15%] | Simulates indoor/outdoor lighting shifts where skin segmentation struggled. |
| Blur / Noise (optional) | [e.g., up to 1.0 px] | Improves robustness to webcam motion blur. |

## 3. Model Selection & Training Configuration (Part 2 — 30 pts)
- **Selected YOLOv8 Variant:** `[yolov8n.pt / yolov8s.pt / yolov8m.pt]`
- **Why Suitable:** [Explain accuracy vs. real-time speed trade-off and GPU/CPU constraints.]
- **Epochs:** [20–50, e.g., 35] *(note any deviation and reason)*
- **Image Size (`imgsz`):** 640
- **Batch Size:** 16
- **Training Command:**
  ```bash
  python train_and_infer_yolov8.py --mode train --data dataset/data.yaml --variant yolov8s.pt --epochs 35 --imgsz 640 --batch 16
  ```

### Validation Metrics (`best.pt`)
| Metric | Value | Interpretation |
|---|---|---|
| **Precision (P)** | [0.XXX] | Share of predicted mask/no-mask boxes that were actually correct. |
| **Recall (R)** | [0.XXX] | Share of real faces/masks in the validation set that were detected. |
| **mAP50** | [0.XXX] | Overall detection accuracy at IoU ≥ 0.50 across all classes. |
| **mAP50-95** | [0.XXX] | Stricter localization + classification score across IoU 0.50–0.95. |
| **Inference Speed** | [XX.X ms/image] | Model inference latency (compare against preprocess & postprocess times). |

*(Insert readable screenshots of validation output, `results.png`, and `confusion_matrix.png`.)*

## 4. Testing on New Student-Captured Data (Part 2 — 30 pts)
All test samples below were captured separately from the training dataset using [phone/webcam].

| Sample | Scenario | Ground Truth | Predicted Class | Confidence | Notes / Error Analysis |
|---|---|---|---|---|---|
| 1 | Front, mask worn properly | `with_mask` | [pred] | [XX%] | [notes] |
| 2 | Front, mask below nose | `mask_weared_incorrect` | [pred] | [XX%] | [notes] |
| 3 | Front, no mask | `without_mask` | [pred] | [XX%] | [notes] |
| 4 | Low light / side angle | [truth] | [pred] | [XX%] | [missed or false detection?] |
| 5 | Multi-person frame | [truth] | [pred] | [XX%] | [notes] |

### Model Limitations Observed
- [Example: Lower confidence on extreme side profiles or heavy backlighting]
- [Example: Confusion between skin-colored masks and `without_mask` or hands near face]
- [Example: CPU vs. GPU real-time FPS difference in webcam deployment]

## 5. Video Recording Checklist (≤ 20 minutes)
- [ ] Introduce group members and Option 1 extension from midterm
- [ ] Show dataset version creation, preprocessing, and augmentation
- [ ] Explore downloaded YOLOv8 folder (`train/`, `valid/`, `test/`, `labels/`, `data.yaml`, sample boxes)
- [ ] Justify YOLOv8 variant and show training code (fast-forward long epochs)
- [ ] Present readable metrics screenshot (`P`, `R`, `mAP50`, inference speed) and training graphs
- [ ] Demo `best.pt` on new student-captured images/videos (live app or `infer` output)
- [ ] Explain confidence scores, errors/missed detections, and model limitations
- [ ] Upload to YouTube as **Public** or **Unlisted** and submit **only the link** by Dec 20, 2026 (11:59 PM)
