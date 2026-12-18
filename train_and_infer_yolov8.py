"""
CSC 126 - Graphics and Visual Computing | Final Project (Option 1)
YOLOv8 Training, Evaluation, and Inference Script

Covers:
  - Instruction #4: Explore YOLOv8 dataset structure (data.yaml, splits, labels)
  - Instruction #5: Select a YOLOv8 variant (n, s, m, l, x) & train 20-50 epochs
  - Instruction #6: Validate and report Precision, Recall, mAP50, mAP50-95, speed
  - Instruction #7: Run inference using best.pt on unseen student-captured media

Quick usage (Google Colab or local terminal):
  1. Inspect dataset:
     python train_and_infer_yolov8.py --mode inspect --data dataset/data.yaml

  2. Train + evaluate (example: YOLOv8s for 35 epochs at 640px):
     python train_and_infer_yolov8.py --mode train --data dataset/data.yaml \
         --variant yolov8s.pt --epochs 35 --imgsz 640 --batch 16

  3. Test best.pt on unseen student-captured images or videos:
     python train_and_infer_yolov8.py --mode infer --weights runs/detect/mask_yolov8s/weights/best.pt \
         --source test_samples/ --conf 0.35 --save-dir runs/final_test
"""
import argparse
import shutil
import time
from pathlib import Path

import yaml


# ----------------------------------------------------------------------------
# 1. Dataset Exploration (Instruction #4)
# ----------------------------------------------------------------------------
def inspect_dataset(data_yaml_path: str) -> dict:
    """Print dataset configuration, class names, and train/val/test counts."""
    yaml_path = Path(data_yaml_path).resolve()
    if not yaml_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("=" * 64)
    print("DATASET INSPECTION")
    print("=" * 64)
    print(f"data.yaml : {yaml_path}")
    print(f"Classes   : {cfg.get('nc', 'unknown')} -> {cfg.get('names', {})}")

    base = yaml_path.parent
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if not rel:
            print(f"  {split:<5}: (not specified)")
            continue
        split_dir = (base / rel).resolve()
        if not split_dir.exists():
            # Roboflow exports sometimes use ../train/images relative paths
            alt_dir = (base / Path(rel).name / "images").resolve()
            split_dir = alt_dir if alt_dir.exists() else split_dir

        if split_dir.exists():
            imgs = [p for p in split_dir.rglob("*") if p.suffix.lower() in img_exts]
            label_dir = split_dir.parent / "labels"
            lbls = list(label_dir.glob("*.txt")) if label_dir.exists() else []
            print(f"  {split:<5}: {len(imgs):>5} images | {len(lbls):>5} label files | {split_dir}")
        else:
            print(f"  {split:<5}: path not found ({split_dir})")

    print("=" * 64)
    return cfg


# ----------------------------------------------------------------------------
# 2. Model Training & Evaluation (Instructions #5 and #6)
# ----------------------------------------------------------------------------
def train_model(
    data_yaml_path: str,
    variant: str = "yolov8n.pt",
    epochs: int = 35,
    imgsz: int = 640,
    batch: int = 16,
    patience: int = 15,
    project: str = "runs/detect",
    name: str = "facemask_yolov8",
    device: str = "",
    copy_to_models: bool = True,
) -> Path:
    """Train a YOLOv8 variant, validate best.pt, and print rubric metrics."""
    from ultralytics import YOLO

    if not (20 <= epochs <= 50):
        print(
            f"[Note] Rubric recommends 20-50 epochs (requested: {epochs}). "
            "Be sure to explain any deviation in your documentation and video."
        )

    inspect_dataset(data_yaml_path)

    print(f"\n[Training] Variant={variant} | epochs={epochs} | imgsz={imgsz} | batch={batch}")
    model = YOLO(variant)
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        project=project,
        name=name,
        exist_ok=True,
        device=device or None,
        plots=True,          # saves results.png, confusion_matrix.png, PR/F1 curves
        pretrained=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    print(f"\n[Saved] Best weights: {best_pt}")

    # Copy best.pt into models/best.pt so the Flask web app picks it up automatically
    if copy_to_models and best_pt.exists():
        models_dir = Path(__file__).resolve().parent / "models"
        models_dir.mkdir(exist_ok=True)
        shutil.copy2(best_pt, models_dir / "best.pt")
        print(f"[App Sync] Copied best.pt -> {models_dir / 'best.pt'}")

    # Run validation on best.pt for clean rubric screenshots
    print("\n" + "=" * 64)
    print("VALIDATION METRICS (best.pt)")
    print("=" * 64)
    best_model = YOLO(str(best_pt))
    metrics = best_model.val(data=data_yaml_path, imgsz=imgsz, split="val", plots=True)

    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    speed = metrics.speed  # dict: preprocess, inference, postprocess (ms/image)

    print(f"Precision (P)     : {p:.4f}")
    print(f"Recall (R)        : {r:.4f}")
    print(f"mAP50             : {map50:.4f}")
    print(f"mAP50-95          : {map50_95:.4f}")
    print(
        "Speed (ms/image)  : "
        f"preprocess={speed.get('preprocess', 0):.1f}ms | "
        f"inference={speed.get('inference', 0):.1f}ms | "
        f"postprocess={speed.get('postprocess', 0):.1f}ms"
    )
    print(f"Plots saved in    : {save_dir}")
    print("=" * 64)
    return best_pt


# ----------------------------------------------------------------------------
# 3. Inference on Unseen Student-Captured Images / Videos (Instruction #7)
# ----------------------------------------------------------------------------
def run_inference(
    weights_path: str,
    source: str,
    conf: float = 0.35,
    iou: float = 0.45,
    imgsz: int = 640,
    save_dir: str = "runs/final_test",
):
    """Run best.pt on unseen images/videos and log detections + confidence."""
    from ultralytics import YOLO

    weights = Path(weights_path)
    if not weights.exists():
        raise FileNotFoundError(f"Weight file not found: {weights}")

    src = Path(source)
    if not src.exists():
        raise FileNotFoundError(f"Test source not found: {src}")

    model = YOLO(str(weights))
    out_path = Path(save_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 64)
    print(f"INFERENCE ON UNSEEN DATA | weights={weights.name} | source={src}")
    print("=" * 64)

    t0 = time.perf_counter()
    results = model.predict(
        source=str(src),
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(out_path.parent),
        name=out_path.name,
        exist_ok=True,
        stream=True,
    )

    total_items = 0
    for r in results:
        total_items += 1
        item_name = Path(r.path).name
        speed = getattr(r, "speed", {}) or {}
        inf_ms = float(speed.get("inference", 0.0))
        if r.boxes is None or len(r.boxes) == 0:
            print(f"[{total_items:02d}] {item_name} | No detections (inference: {inf_ms:.1f}ms)")
            continue

        preds = []
        for box in r.boxes:
            cls_id = int(box.cls.item())
            label = model.names.get(cls_id, str(cls_id))
            score = float(box.conf.item())
            preds.append(f"{label} ({score:.2%})")
        print(f"[{total_items:02d}] {item_name} | {', '.join(preds)} | inference: {inf_ms:.1f}ms")

    elapsed = time.perf_counter() - t0
    print("-" * 64)
    print(f"Processed {total_items} item(s) in {elapsed:.2f}s")
    print(f"Annotated outputs saved to: {out_path}")
    print("=" * 64)


def parse_args():
    parser = argparse.ArgumentParser(
        description="CSC 126 Final Project — YOLOv8 Face Mask Training & Inference"
    )
    parser.add_argument(
        "--mode",
        choices=("inspect", "train", "infer"),
        default="train",
        help="Pipeline step to run.",
    )
    parser.add_argument("--data", default="dataset/data.yaml", help="Path to data.yaml")
    parser.add_argument(
        "--variant",
        default="yolov8n.pt",
        choices=("yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"),
        help="YOLOv8 variant (n=fastest, s=balanced, m/l/x=higher accuracy, heavier).",
    )
    parser.add_argument("--epochs", type=int, default=35, help="Training epochs (rubric: 20-50).")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image resolution.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience.")
    parser.add_argument("--device", default="", help="e.g. '0' for GPU, 'cpu', or '' for auto.")
    parser.add_argument("--name", default="facemask_yolov8", help="Run folder name.")
    parser.add_argument("--weights", default="models/best.pt", help="Path to trained best.pt.")
    parser.add_argument("--source", default="test_samples", help="Unseen image, folder, or video.")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--save-dir", default="runs/final_test", help="Inference output folder.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "inspect":
        inspect_dataset(args.data)
    elif args.mode == "train":
        train_model(
            data_yaml_path=args.data,
            variant=args.variant,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            name=args.name,
            device=args.device,
        )
    elif args.mode == "infer":
        run_inference(
            weights_path=args.weights,
            source=args.source,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            save_dir=args.save_dir,
        )
