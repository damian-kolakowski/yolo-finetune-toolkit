# YOLO Fine-tuning Toolkit

Generic workflow for fine-tuning a YOLOv8 model on your own object classes:
extract frames from video, annotate them, then train.

![demo](demo.png)

**Performance gains:** on the same source footage, ball-detection coverage
across frames improved from ~4.3% (stock COCO `sports_ball`) to ~99.7% with
the fine-tuned model combined with the pipeline's motion-blend / batch /
MOG2-crop multi-pass detection.

## Tooling

Fine-tuning runs and model observability are tracked with
[wildedge.dev](https://wildedge.dev/).

## Workflow

1. **Extract frames from a video**

   ```bash
   python3 extract_frames.py <video> --interval 2 --output frames/
   ```

2. **Annotate frames**

   Open `labeler.html` in a browser, load the extracted frames, draw
   bounding boxes, and assign labels. Export as YOLO format — this produces
   a zip with:

   ```
   images/        ← frame JPEGs
   labels/        ← one .txt per image (YOLO format)
   classes.txt    ← one class name per line
   ```

   Unzip the export into a `dataset/` directory here.

3. **Fine-tune YOLOv8**

   ```bash
   python3 finetune.py --dataset dataset/ --model yolov8n.pt --epochs 50
   ```

   To continue training from a previous checkpoint:

   ```bash
   python3 finetune.py --dataset dataset/ --model runs/detect/finetune/weights/best.pt --epochs 50
   ```

   The trained model is saved to `runs/detect/finetune/weights/best.pt`.

## finetune.py options

| Flag | Default | Description |
|---|---|---|
| `--dataset` | — | Dataset directory with `images/`, `labels/`, `classes.txt` |
| `--data` | — | Path to an existing `data.yaml` (skips dataset prep) |
| `--model` | `yolov8n.pt` | Base model — preset name or path to a `.pt` checkpoint |
| `--epochs` | `50` | Training epochs |
| `--imgsz` | `640` | Training image size |
| `--batch` | `16` | Batch size (reduce if OOM) |
| `--lr` | `0.001` | Initial learning rate |
| `--freeze` | `10` | Freeze first N backbone layers (`0` = train all) |
| `--val-split` | `0.15` | Fraction of images reserved for validation |
| `--output-dir` | `runs/` | Directory for training runs |

## Origin: volleyball ball detection

This toolkit was originally built to fine-tune YOLOv8 for detecting the
volleyball in match footage, where the stock COCO `sports ball` class misses
small/fast-moving balls.

Two rounds of this process improved validation mAP50 from `0.335` to
`0.895`. The resulting `best.pt` (single class `Ball`, class id `0`) is used
in `video-detector/pipeline.py` via `--ball-model`, where it's merged with
the base model's COCO `sports_ball` detections (highest-confidence wins).

