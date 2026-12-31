# CERN WINDRIDER Blimp Detection & 3D Localization

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-3D%20Triangulation-5C3EE8?logo=opencv&logoColor=white)
![CERN](https://img.shields.io/badge/CERN-ALICE%20Cavern-0053A1)

**Author:** Kelvin Chan Chi Kit ([Portfolio](https://kelvinchanchikit.com/) · [GitHub](https://github.com/Kelvinchan324))  
**Result Videos (CERNBox):** https://cernbox.cern.ch/s/EieIIwDQ6TYMoNk

Real-time visual detection and multi-camera **3D triangulation** pipeline for tracking the **CERN WINDRIDER blimp** inside the **ALICE detector cavern**, built with custom-trained **YOLOv8** models and OpenCV projective geometry. Developed during a CERN Summer Student research project supporting aerial radiation mapping with an onboard **ADVACAM MiniPIX Timepix3** pixel detector.

---

## Detection Showcase (ALICE Cavern & Multi-Camera Flight Lab)

![YOLOv8 Validation Predictions on CERN ALICE Cavern and Multi-View Lab Footage](docs/results/val_predictions.jpg)

*Validation predictions from the best custom YOLOv8n model (`imgsz=1080`, 754-image dataset) detecting the silver WINDRIDER blimp inside the ALICE detector cavern (top-left) and across synchronized 4-camera indoor tracking views.*

---

## System Architecture

```mermaid
flowchart LR
    A["Synchronized Cameras<br/>(2–4 Views / Video)"] --> B["Custom YOLOv8 Detector<br/>(best.pt · imgsz=1080)"]
    B --> C["2D Bounding-Box<br/>Centroids (u, v)"]
    C --> D["Multi-View Triangulation<br/>(OpenCV DLT / SVD N-View)"]
    E["Calibrated Projection<br/>Matrices (P1 … Pn)"] --> D
    D --> F["Real-Time 3D Blimp<br/>Position (X, Y, Z)"]
    G["MiniPIX Timepix3<br/>ToT Calibration"] -.-> F
```

### Core Capabilities
- **Custom YOLOv8 Blimp Detector (`src/detect.py`):** Real-time webcam or video inference outputting bounding boxes, confidence scores, and pixel coordinates (top-left or frame-centered origin), with optional video recording.
- **Multi-Camera 3D Triangulation (`src/detect_triangulate_2cam.py`, `src/tools/triangulation_nviews.py`):** Combines 2D YOLO detections across calibrated camera views using OpenCV `cv2.triangulatePoints` (2-view) and linear SVD triangulation (`triangulate_nviews`, N-view) with live 3D Matplotlib visualization.
- **3D Camera Geometry Simulator (`src/tools/triangulation_geometry_sim.py`):** Models 3D camera planes, pitch/yaw/roll extrinsics, ray intersections, and triangulation error spheres for camera placement design.
- **Dataset & Training Pipeline (`src/capture_dataset.py`, `src/train.py`):** End-to-end automated webcam frame collection, Label Studio / LabelImg annotation workflow, and GPU-accelerated YOLOv8 training.
- **MiniPIX Timepix3 Calibration (`src/tools/minipix_tot_calibration.py`):** 4-parameter ADVACAM MiniPIX Timepix3 energy vs. Time-over-Threshold (ToT) calibration curve (Jakůbek 2011) for correlating 3D blimp trajectory with radiation dose measurements.

---

## Model Benchmarks & Iterative Training Results

The detector was iteratively scaled from a 14-image proof of concept to a **754-image custom dataset** (`600 train / 100 val / 54 test`) spanning both ALICE cavern and multi-camera test-hall conditions. All runs trained `yolov8n.pt` for 100 epochs:

| Experiment Run | Dataset Split (`train / val / test`) | Image Size | Best Epoch | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train254 (old_blimp_12_1_1)` | 12 / 1 / 1 *(initial baseline)* | 640 | 100 | 0.3% | 100.0% | 33.2% | 10.6% |
| `train8 (old_blimp_184_30_10)` | 184 / 30 / 10 | 1080 | 60 | 99.4% | 100.0% | 99.5% | **85.2%** |
| `train9 (old_blimp_287_70_24)` | 287 / 70 / 24 | 1080 | 83 | 99.97% | 100.0% | 99.5% | 81.8% |
| **`train (new_blimp_600_100_54)`** *(recommended)* | **600 / 100 / 54** | **1080** | **71** | **99.98%** | **100.0%** | **99.5%** | **81.9%** |
| `train3 (roboflow_dataset)` | Roboflow benchmark | 640 | 38 | 99.89% | 100.0% | 99.5% | 99.5% |

### Training Curves & Evaluation Diagnostics (`new_blimp_600_100_54`)

![YOLOv8 Training and Validation Metrics](docs/results/training_curves.png)

| Precision–Recall Curve (`mAP@0.5 = 0.995`) | Normalized Confusion Matrix |
| :---: | :---: |
| ![Precision-Recall Curve](docs/results/pr_curve.png) | ![Normalized Confusion Matrix](docs/results/confusion_matrix.png) |

---

## Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Kelvinchan324/CERN_blimp_dectection.git
cd CERN_blimp_dectection

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

> **GPU Acceleration (Recommended):** Install CUDA-enabled PyTorch matching your GPU driver before running training or real-time inference:
> ```bash
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
> ```

### 2. Run Single-Camera Blimp Detection
```bash
# Live webcam (device 0) using the best trained weights
python src/detect.py --source 0

# Run on a recorded cavern video and save annotated output
python src/detect.py --source blimp_detection/videos/CERN_blimp01.mp4 --save output.avi

# Report blimp coordinates centered around (0, 0) at frame center
python src/detect.py --source 0 --center-origin
```
Press `q` in the preview window to stop.

### 3. Run Dual-Camera 3D Triangulation
Configure your calibrated $3 \times 4$ camera projection matrices `P1` and `P2` inside [`src/detect_triangulate_2cam.py`](src/detect_triangulate_2cam.py), then run:
```bash
# Live dual webcams
python src/detect_triangulate_2cam.py --source1 0 --source2 1

# Or synchronized video files
python src/detect_triangulate_2cam.py --source1 path/to/cam1.mp4 --source2 path/to/cam2.mp4
```

### 4. Train a New YOLOv8 Model
```bash
python src/train.py --data blimp_detection/dataset/data.yaml --epochs 100 --imgsz 1080
```

### 5. Auxiliary Tools
```bash
# Automated webcam dataset capture
python src/capture_dataset.py --label blimp --count 50 --interval 2

# N-view SVD vs. OpenCV 2-view triangulation accuracy & speed benchmark
python src/tools/triangulation_nviews.py

# 3D camera frustum & ray-intersection error sphere simulator
python src/tools/triangulation_geometry_sim.py

# ADVACAM MiniPIX Timepix3 Energy vs. ToT calibration curve
python src/tools/minipix_tot_calibration.py
```

---

## Repository Structure

```text
CERN_blimp_dectection/
├── README.md
├── requirements.txt
├── docs/
│   ├── SETUP_AND_LABELING.md              # Step-by-step IDE, Label Studio & LabelImg guide
│   ├── figures/                           # Screenshots for the setup & labeling guide
│   └── results/                           # Curated YOLOv8 validation & metric plots
├── src/
│   ├── train.py                           # YOLOv8 model training CLI
│   ├── detect.py                          # Real-time single-camera blimp detection CLI
│   ├── detect_triangulate_2cam.py         # Dual-camera detection + 3D triangulation
│   ├── detect_demo_coco.py                # Pretrained COCO baseline demo
│   ├── capture_dataset.py                 # Automated webcam dataset image collector
│   └── tools/
│       ├── triangulation_nviews.py        # Multi-view SVD & OpenCV triangulation benchmark
│       ├── triangulation_geometry_sim.py  # 3D camera orientation & error-sphere simulator
│       ├── minipix_tot_calibration.py     # ADVACAM MiniPIX Timepix3 Energy–ToT calibration
│       └── labelimg_launcher.ipynb        # Notebook launcher for LabelImg
├── blimp_detection/
│   ├── dataset/                           # Custom blimp dataset (data.yaml, train/valid/test)
│   └── videos/                            # Sample CERN blimp test footage
├── runs/detect/                           # Saved Ultralytics training runs, curves & weights
└── YOLO_weights/                          # Pretrained base YOLOv8 / YOLOv9 checkpoints
```

---

## Detailed Setup & Labeling Guide

For an illustrated walkthrough covering PyCharm / VS Code setup, automated photo collection, **Label Studio** and **LabelImg** bounding-box annotation, and YOLO dataset formatting, see [**`docs/SETUP_AND_LABELING.md`**](docs/SETUP_AND_LABELING.md).

---

## References
- Ultralytics YOLOv8 Documentation — https://docs.ultralytics.com/
- J. Jakůbek, *"Precise energy calibration of pixel detector working in time-over-threshold mode,"* *Nuclear Instruments and Methods in Physics Research Section A*, Vol. 633, Suppl. 1, pp. S262–S266 (2011)
- OpenCV Multi-View Geometry (`cv2.triangulatePoints`) — https://docs.opencv.org/
