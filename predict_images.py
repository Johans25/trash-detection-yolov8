"""Runs the trained YOLOv8 model over a folder of images and saves annotated results."""

from ultralytics import YOLO
import os
import argparse


def predict_folder(model_path: str, image_folder: str, output_folder: str):
    model = YOLO(model_path)
    os.makedirs(output_folder, exist_ok=True)
    model.predict(source=image_folder, save=True, save_txt=True,
                  project=output_folder, name="results", exist_ok=True)
    print("Image prediction completed. Check the folder:", output_folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/detect/train/weights/best.pt")
    parser.add_argument("--images", default="dataset/input")
    parser.add_argument("--out", default="dataset/output")
    args = parser.parse_args()
    predict_folder(args.model, args.images, args.out)
