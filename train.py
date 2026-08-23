"""
Trains a YOLOv8 object detector on the single-class 'trash' dataset.

The original training run was launched via the Ultralytics CLI:
    yolo detect train data=dataset/AllTrash/data.yaml model=yolov8n.pt \
        epochs=300 imgsz=640

This script wraps the equivalent call in Python for reproducibility.
Trained for 300 epochs; results.csv in this repo is the real,
unmodified training log from that run.
"""

from ultralytics import YOLO
import argparse


def train(data_yaml: str, epochs: int = 300, imgsz: int = 640, model_size: str = "yolov8n.pt"):
    model = YOLO(model_size)
    model.train(data=data_yaml, epochs=epochs, imgsz=imgsz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/AllTrash/data.yaml")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    train(args.data, args.epochs, args.imgsz)
