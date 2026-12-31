"""Train a YOLOv8 model for CERN WINDRIDER blimp detection."""

import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO_ROOT / "blimp_detection" / "dataset" / "data.yaml"
DEFAULT_MODEL = REPO_ROOT / "YOLO_weights" / "yolov8n.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on the CERN Blimp dataset.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA), help="Path to dataset data.yaml")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL if DEFAULT_MODEL.exists() else "yolov8n.pt"),
                        help="Pretrained YOLO weights (.pt) or model YAML")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=1080, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    return parser.parse_args()


def main() -> None:
    torch.multiprocessing.freeze_support()
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
    )


if __name__ == "__main__":
    main()
