"""Baseline pretrained COCO YOLOv8 demo script (pre-custom-training sanity check)."""

import math
from pathlib import Path
import cv2
import cvzone
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH = REPO_ROOT / "blimp_detection" / "videos" / "CERN_blimp01.mp4"
WEIGHTS_PATH = REPO_ROOT / "YOLO_weights" / "yolov8l.pt"

CLASS_NAMES = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
    "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


def main() -> None:
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {VIDEO_PATH}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(WEIGHTS_PATH if WEIGHTS_PATH.exists() else "yolov8l.pt"))
    model.to(device)
    print(f"Device: {model.device}")

    try:
        while True:
            success, img = cap.read()
            if not success:
                break

            for r in model(img, stream=True):
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w, h = x2 - x1, y2 - y1
                    conf = math.ceil(float(box.conf[0]) * 100) / 100
                    cls = int(box.cls[0])
                    if CLASS_NAMES[cls] == "person":
                        cvzone.cornerRect(img, (x1, y1, w, h))
                        cvzone.putTextRect(
                            img,
                            f"{CLASS_NAMES[cls]} {conf:.2f} | x:{x1 + w / 2:.1f} y:{y1 + h / 2:.1f}",
                            (max(60, x1), max(35, y1)),
                            scale=1,
                            thickness=1,
                        )

            cv2.imshow("COCO Baseline Demo", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
