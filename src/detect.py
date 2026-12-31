"""Real-time single-camera CERN WINDRIDER blimp detection using YOLOv8."""

import argparse
import math
from pathlib import Path
import cv2
import cvzone
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = REPO_ROOT / "runs" / "detect" / "train (new_blimp_600_100_54)" / "weights" / "best.pt"
CLASS_NAMES = ["blimp"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real-time YOLOv8 blimp detection on a webcam or video.")
    parser.add_argument("--source", type=str, default="0", help="Webcam index (e.g. 0) or path to video file")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS), help="Path to trained YOLO weights")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--center-origin", action="store_true",
                        help="Report coordinates relative to the frame center instead of top-left")
    parser.add_argument("--save", type=str, default="", help="Optional output video file path (e.g. output.avi)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source

    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {args.source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(args.save, fourcc, fps, (width, height))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(args.weights)
    model.to(device)
    print(f"Running on device: {model.device} | Weights: {args.weights}")

    try:
        while True:
            success, img = cap.read()
            if not success:
                break

            results = model(img, stream=True, conf=args.conf)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w, h = x2 - x1, y2 - y1
                    conf = math.ceil(float(box.conf[0]) * 100) / 100
                    cls = int(box.cls[0])
                    label = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else str(cls)

                    cx, cy = x1 + w / 2, y1 + h / 2
                    if args.center_origin:
                        cx -= width / 2
                        cy -= height / 2

                    cvzone.cornerRect(img, (x1, y1, w, h))
                    cvzone.putTextRect(
                        img,
                        f"{label} {conf:.2f} | x:{cx:.1f} y:{cy:.1f}",
                        (max(60, x1), max(35, y1)),
                        scale=1,
                        thickness=1,
                    )
                    print(f"{label}: conf={conf:.2f} at x={cx:.1f}, y={cy:.1f}")

            if writer is not None:
                writer.write(img)

            cv2.imshow("CERN Blimp Detection", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
