"""Runs YOLOv8 trash detection over a video file, displaying and saving annotated output."""

from ultralytics import YOLO
import cv2
import argparse


def run_video_detection(model_path: str, video_path: str, output_path: str = "output_detected.mp4"):
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, imgsz=640, conf=0.25)
        annotated_frame = results[0].plot()

        cv2.imshow("YOLOv8 Trash Detection", annotated_frame)
        out.write(annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="runs/detect/train/weights/best.pt")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--out", default="output_detected.mp4")
    args = parser.parse_args()
    run_video_detection(args.model, args.video, args.out)
