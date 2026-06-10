#!/usr/bin/env python3
"""
Fine-tune YOLOv8 on a custom dataset.

Expected dataset layout (from image labeler YOLO export):
    dataset/
      images/        ← frame JPEGs
      labels/        ← one .txt per image (YOLO format)
      classes.txt    ← one class name per line

Or provide a pre-built data.yaml directly with --data.

Workflow:
  1. Extract frames:
       python3 ../frame-extractor/extract_frames.py <video> --interval 2
  2. Annotate frames in labeler.html,
     export YOLO zip, unzip into dataset/
  3. Run this script:
       python3 finetune.py --dataset dataset/ --model yolov8n.pt --epochs 50

Usage:
    python3 finetune.py [options]
"""

import argparse
import shutil
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

# ── Dataset preparation ───────────────────────────────────────────────────────

def prepare_dataset(dataset_dir: Path, val_split: float) -> Path:
    """
    Takes a flat dataset/ with images/ labels/ classes.txt and:
      - Splits into train/val
      - Writes data.yaml
    Returns path to data.yaml.
    """
    images_dir  = dataset_dir / "images"
    labels_dir  = dataset_dir / "labels"
    classes_file = dataset_dir / "classes.txt"

    if not images_dir.exists():
        sys.exit(f"Error: {images_dir} not found")
    if not labels_dir.exists():
        sys.exit(f"Error: {labels_dir} not found")
    if not classes_file.exists():
        sys.exit(f"Error: {classes_file} not found")

    classes = [l.strip() for l in classes_file.read_text().splitlines() if l.strip()]
    if not classes:
        sys.exit("Error: classes.txt is empty")

    images = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    if not images:
        sys.exit(f"Error: no images found in {images_dir}")

    # shuffle deterministically
    import random
    random.seed(42)
    random.shuffle(images)

    n_val   = max(1, int(len(images) * val_split))
    n_train = len(images) - n_val
    val_imgs   = images[:n_val]
    train_imgs = images[n_val:]

    print(f"  Dataset  : {len(images)} images  →  train={n_train}  val={n_val}")
    print(f"  Classes  : {classes}\n")

    # create split dirs
    for split in ("train", "val"):
        (dataset_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (dataset_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    def copy_split(imgs, split):
        for img in imgs:
            shutil.copy2(img, dataset_dir / split / "images" / img.name)
            lbl = labels_dir / (img.stem + ".txt")
            dst = dataset_dir / split / "labels" / (img.stem + ".txt")
            if lbl.exists():
                shutil.copy2(lbl, dst)
            else:
                dst.write_text("")   # empty label = no annotations

    copy_split(train_imgs, "train")
    copy_split(val_imgs,   "val")

    data_yaml = dataset_dir / "data.yaml"
    data = {
        "path": str(dataset_dir.resolve()),
        "train": "train/images",
        "val":   "val/images",
        "nc":    len(classes),
        "names": classes,
    }
    data_yaml.write_text(yaml.dump(data, default_flow_style=False))
    print(f"  data.yaml → {data_yaml}\n")
    return data_yaml


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    data_yaml: Path,
    model_name: str,
    epochs: int,
    imgsz: int,
    batch: int,
    lr: float,
    output_dir: Path,
    freeze: int,
) -> None:
    print(f"  Base model : {model_name}")
    print(f"  Epochs     : {epochs}   imgsz={imgsz}   batch={batch}   lr={lr}")
    if freeze:
        print(f"  Frozen layers: {freeze} (backbone only, head trains freely)")
    print()

    model = YOLO(model_name)

    results = model.train(
        data      = str(data_yaml),
        epochs    = epochs,
        imgsz     = imgsz,
        batch     = batch,
        lr0       = lr,
        freeze    = freeze if freeze > 0 else None,
        project   = str(output_dir),
        name      = "finetune",
        exist_ok  = True,
        verbose   = True,
        patience  = 20,       # early stopping
        save      = True,
        plots     = True,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n{'─'*60}")
    print(f"  Training complete.")
    print(f"  Best model : {best}")
    print(f"  Use with  : python3 pipeline.py <video> --model {best}")
    print(f"{'─'*60}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 on a custom dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset", type=Path, default=None,
        help="Dataset directory with images/ labels/ classes.txt",
    )
    parser.add_argument(
        "--data", type=Path, default=None,
        help="Path to an existing data.yaml (skips dataset preparation)",
    )
    parser.add_argument(
        "--model", default="yolov8n.pt",
        help="Base model — preset (yolov8n.pt, …) or path to existing .pt checkpoint (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Training epochs (default: 50)",
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="Training image size (default: 640)",
    )
    parser.add_argument(
        "--batch", type=int, default=16,
        help="Batch size (default: 16; reduce if OOM)",
    )
    parser.add_argument(
        "--lr", type=float, default=0.001,
        help="Initial learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--freeze", type=int, default=10,
        help="Freeze first N backbone layers (default: 10; 0 = train all)",
    )
    parser.add_argument(
        "--val-split", type=float, default=0.15,
        help="Fraction of images reserved for validation (default: 0.15)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs"),
        help="Directory for training runs (default: runs/)",
    )

    args = parser.parse_args()

    if args.data is None and args.dataset is None:
        sys.exit("Error: provide --dataset <dir> or --data <data.yaml>")

    print(f"\n{'─'*60}")
    print("  YOLOv8 Fine-tuning")
    print(f"{'─'*60}\n")

    if args.data:
        data_yaml = args.data
        if not data_yaml.exists():
            sys.exit(f"Error: {data_yaml} not found")
        print(f"  Using existing data.yaml: {data_yaml}\n")
    else:
        if not args.dataset.exists():
            sys.exit(f"Error: dataset directory not found: {args.dataset}")
        data_yaml = prepare_dataset(args.dataset, args.val_split)

    train(
        data_yaml  = data_yaml,
        model_name = args.model,
        epochs     = args.epochs,
        imgsz      = args.imgsz,
        batch      = args.batch,
        lr         = args.lr,
        output_dir = args.output_dir,
        freeze     = args.freeze,
    )


if __name__ == "__main__":
    main()
