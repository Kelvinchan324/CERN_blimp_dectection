"""Dual-camera YOLOv8 blimp detection and real-time 3D triangulation."""

import argparse
import math
from pathlib import Path
import cv2
import cvzone
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = REPO_ROOT / "runs" / "detect" / "train (new_blimp_600_100_54)" / "weights" / "best.pt"
DEFAULT_VIDEO = REPO_ROOT / "blimp_detection" / "videos" / "CERN_blimp01.mp4"
CLASS_NAMES = ["blimp"]

# Default calibrated camera projection matrices (3x4).
# Update these matrices to match your physical camera intrinsics and extrinsics.
P1 = np.array([
    [5.010e03, 0.000e00, 3.600e02, 0.000e00],
    [0.000e00, 5.010e03, 6.400e02, 0.000e00],
    [0.000e00, 0.000e00, 1.000e00, 0.000e00],
])
P2 = np.array([
    [5.037e03, -9.611e01, -1.756e03, 4.284e03],
    [2.148e02, 5.354e03, 1.918e02, 8.945e02],
    [3.925e-01, 7.092e-02, 9.169e-01, 4.930e-01],
])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-camera YOLOv8 blimp detection with 3D triangulation.")
    parser.add_argument("--source1", type=str, default=str(DEFAULT_VIDEO), help="Camera 1 index or video path")
    parser.add_argument("--source2", type=str, default=str(DEFAULT_VIDEO), help="Camera 2 index or video path")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS), help="Path to trained YOLO weights")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    return parser.parse_args()


def open_source(src: str) -> cv2.VideoCapture:
    source = int(src) if src.isdigit() else src
    cap = cv2.VideoCapture(source)
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {src}")
    return cap


def main() -> None:
    args = parse_args()
    cap1 = open_source(args.source1)
    cap2 = open_source(args.source2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model1 = YOLO(args.weights)
    model2 = YOLO(args.weights)
    model1.to(device)
    model2.to(device)
    print(f"Running on device: {model1.device}")

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    def update_plot_3d(x, y, z) -> None:
        ax.clear()
        ax.scatter(x, y, z, c="r", marker="o")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title("Triangulated 3D Blimp Position")

    try:
        while True:
            success1, img1 = cap1.read()
            success2, img2 = cap2.read()
            if not (success1 and success2):
                break

            results1 = model1(img1, stream=True, conf=args.conf)
            results2 = model2(img2, stream=True, conf=args.conf)

            points1, points2 = [], []
            for r1, r2 in zip(results1, results2):
                for box1, box2 in zip(r1.boxes, r2.boxes):
                    x1_1, y1_1, x2_1, y2_1 = map(int, box1.xyxy[0])
                    x1_2, y1_2, x2_2, y2_2 = map(int, box2.xyxy[0])
                    w1, h1 = x2_1 - x1_1, y2_1 - y1_1
                    w2, h2 = x2_2 - x1_2, y2_2 - y1_2

                    conf1 = math.ceil(float(box1.conf[0]) * 100) / 100
                    conf2 = math.ceil(float(box2.conf[0]) * 100) / 100
                    cls1, cls2 = int(box1.cls[0]), int(box2.cls[0])

                    c1 = (x1_1 + w1 / 2, y1_1 + h1 / 2)
                    c2 = (x1_2 + w2 / 2, y1_2 + h2 / 2)

                    cvzone.cornerRect(img1, (x1_1, y1_1, w1, h1))
                    cvzone.putTextRect(
                        img1,
                        f"{CLASS_NAMES[cls1]} {conf1:.2f} | x:{c1[0]:.1f} y:{c1[1]:.1f}",
                        (max(60, x1_1), max(35, y1_1)),
                        scale=1,
                        thickness=1,
                    )
                    cvzone.cornerRect(img2, (x1_2, y1_2, w2, h2))
                    cvzone.putTextRect(
                        img2,
                        f"{CLASS_NAMES[cls2]} {conf2:.2f} | x:{c2[0]:.1f} y:{c2[1]:.1f}",
                        (max(60, x1_2), max(35, y1_2)),
                        scale=1,
                        thickness=1,
                    )

                    points1.append(c1)
                    points2.append(c2)

            if points1 and points2:
                pts1 = np.array(points1, dtype=np.float64).T
                pts2 = np.array(points2, dtype=np.float64).T
                X = cv2.triangulatePoints(P1, P2, pts1, pts2)
                X /= X[3]
                print("Triangulated 3D points:", X[:3].T)
                update_plot_3d(X[0], X[1], X[2])
                plt.pause(0.001)

            cv2.imshow("Blimp Detection - Cam 1", img1)
            cv2.imshow("Blimp Detection - Cam 2", img2)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
