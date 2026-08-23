# Vision-Based Trash Detection using YOLOv8

A single-class ("trash") object detector trained with YOLOv8 to identify
litter in street-level images and video, for potential use in
automated litter monitoring.

## What this does

1. **`create_yaml.py`** — generates the YOLO dataset config (`data.yaml`) for a single-class detection task
2. **`train.py`** — trains a YOLOv8 model on the labeled trash dataset
3. **`predict_images.py`** — runs inference over a folder of images, saving annotated outputs and detection labels
4. **`live_monitoring.py`** — runs real-time detection over a video stream/file, displaying and saving the annotated output

## Results

Trained for 300 epochs on YOLOv8n. Real, unmodified metrics from `results.csv`:

| Metric | Best (epoch 232) | Final (epoch 300) |
|--------|-------------------|---------------------|
| Precision | 0.671 | 0.753 |
| Recall | 0.495 | 0.447 |
| mAP50 | 0.545 | 0.531 |
| mAP50-95 | 0.397 | 0.390 |

See `training_curves.png` for the full validation-metric and loss
curves across all 300 epochs. Precision improved substantially over
training while recall plateaued and drifted down slightly in later
epochs, precision/recall didn't move together, which is a real,
disclosed trade-off in this run, not a fully optimized result. A
natural next step (noted for future work) would be threshold tuning
or class-imbalance handling to recover recall without sacrificing
the precision gains.

`output_detected.mp4` is a sample annotated output from
`live_monitoring.py` showing detection on real street footage.

## Method notes

- Single class ("trash"), so this detects presence/location of litter, not litter type/category.
- Dataset and trained weights are not included in this repo (see `.gitignore`) due to size; `results.csv` (the full training log) and `training_curves.png` are included so the reported metrics are independently checkable.

## Running it

```bash
pip install -r requirements.txt
python create_yaml.py --dataset_path path/to/your/dataset
python train.py --data path/to/your/dataset/data.yaml --epochs 300
python predict_images.py --model runs/detect/train/weights/best.pt --images path/to/images --out path/to/output
python live_monitoring.py --model runs/detect/train/weights/best.pt --video path/to/video.mp4
```

## Stack

Python, Ultralytics YOLOv8, OpenCV
