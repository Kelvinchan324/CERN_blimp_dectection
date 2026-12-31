"""Automated webcam image capture utility for building custom YOLO datasets."""

import argparse
import os
import time
import uuid
import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture labeled images from a webcam for YOLO training.")
    parser.add_argument("--label", type=str, default="blimp", help="Class label name")
    parser.add_argument("--count", type=int, default=20, help="Number of images to capture")
    parser.add_argument("--wait", type=float, default=5.0, help="Initial delay in seconds before capture starts")
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between consecutive captures")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument("--output", type=str, default=os.path.join("dataset", "images", "collected_images"),
                        help="Output root folder")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_dir = os.path.join(args.output, args.label)
    os.makedirs(save_dir, exist_ok=True)

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open camera index {args.camera}")

    print(f"Collecting {args.count} images for '{args.label}' in {args.wait}s (press 'q' to stop)...")
    time.sleep(args.wait)

    try:
        for idx in range(args.count):
            ret, frame = capture.read()
            if not ret:
                print("Warning: failed to read frame from camera.")
                break

            image_name = os.path.join(save_dir, f"{args.label}.{uuid.uuid1()}.jpg")
            cv2.imwrite(image_name, frame)
            cv2.imshow("Dataset Capture", frame)
            print(f"[{idx + 1}/{args.count}] Saved {image_name}")

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            time.sleep(args.interval)
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
