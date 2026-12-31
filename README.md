<div align="center">

# CERN Windreiter Blimp Detection & 3D Localization

*Real-time YOLOv8 detection and multi-camera 3D triangulation for CERN's autonomous indoor inspection blimp inside the ALICE detector cavern.*

[![RESEARCH REPORT](https://img.shields.io/badge/PAPER-CERN%20EP%20R%26D%20REPORT%202024-EF4444?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](paper/cern-aerial-robotics-hep-report-2024.pdf)
[![RESULT VIDEOS](https://img.shields.io/badge/RESULT%20VIDEOS-CERNBOX-0EA5E9?style=for-the-badge&logo=cern&logoColor=white)](https://cernbox.cern.ch/s/EieIIwDQ6TYMoNk)
<br/>
[![YOLOV8](https://img.shields.io/badge/YOLOv8-99.5%25%20mAP%400.5-10B981?style=for-the-badge&logo=yolo&logoColor=white)](#detection-showcase-alice-cavern--multi-camera-flight-lab)
[![OPENCV](https://img.shields.io/badge/OPENCV-3D%20TRIANGULATION-7C3AED?style=for-the-badge&logo=opencv&logoColor=white)](#system-architecture)
[![LICENSE](https://img.shields.io/badge/LICENSE-MIT-3B82F6?style=for-the-badge)](LICENSE)

</div>

---

**Author:** Kelvin Chan Chi Kit ([Portfolio](https://kelvinchanchikit.com/) · [GitHub](https://github.com/Kelvinchan324))  
**Supervisors:** Francesco Mazzei, Paolo Francesco Scaramuzzino & Corrado Gargiulo (CERN EP–DT / EP R&D)  
**Research Report (PDF):** [**Advancements on Aerial Robotic Systems and Sensor Technologies for Future HEP Detectors (2024)**](paper/cern-aerial-robotics-hep-report-2024.pdf)  
**Result Videos (CERNBox):** https://cernbox.cern.ch/s/EieIIwDQ6TYMoNk

Real-time visual detection and multi-camera **3D triangulation** pipeline for tracking the **CERN EP R&D / Windreiter** Lighter-than-Air (LtA) indoor blimp inside the **ALICE detector cavern**, built with custom-trained **YOLOv8** models and OpenCV projective geometry. Developed as part of the **CERN Summer Student 2024** research project supporting autonomous aerial inspection and real-time radiation mapping with a 41 g onboard **ADVACAM MiniPIX Timepix3** silicon pixel detector.

---

## Research Paper

> **Advancements on Aerial Robotic Systems and Sensor Technologies for Future HEP Detectors**  
> *Chan Chi Kit — CERN EP R&D Summer Student Project Report, 2024*  
> Supervisors: Francesco Mazzei (CERN, University of Rome Tor Vergata), Paolo Francesco Scaramuzzino (CERN), Corrado Gargiulo (CERN)  
> **[Read Full Report (PDF, 29 pages)](paper/cern-aerial-robotics-hep-report-2024.pdf)**

**Abstract:**  
The European Organization for Nuclear Research (CERN) has pioneered the development of a robotic Lighter-than-Air (LtA) Unmanned Aerial Vehicle (UAV), specifically an indoor blimp (developed with Windreiter), aimed at mitigating radiation exposure risks for human personnel and optimizing detector uptime in future High Energy Physics (HEP) caverns. Because the blimp has a strict 200 g payload budget in a GNSS-denied environment, this report presents (1) the evolution of a deep-learning YOLOv8 blimp detection model integrated into an external multi-camera 3D triangulation localization system, and (2) the hardware/software integration and Time-over-Threshold (ToT) energy calibration of a 41 g ADVACAM MiniPIX Timepix3 hybrid silicon pixel detector ($256 \times 256$ pixels, $55\,\mu\text{m}$ pitch, $500\,\mu\text{m}$ Si) interfaced via Raspberry Pi alongside the blimp's onboard Arduino Nano 33 IoT flight electronics.

---

## Detection Showcase (ALICE Cavern & Multi-Camera Flight Lab)

![YOLOv8 Validation Predictions on CERN ALICE Cavern and Multi-View Lab Footage](docs/results/val_predictions.jpg)

*Validation predictions from the best custom YOLOv8n model (`20240808-py`, `imgsz=1080`, 754-image dataset) detecting the silver Windreiter blimp inside the ALICE detector cavern (top-left) and across synchronized 4-camera Windreiter flight-hall views.*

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

The detector was iteratively scaled from generic online blimp datasets to a **754-image domain-specific dataset** (`600 train / 100 val / 54 test`) captured inside the **CERN ALICE cavern** and **Windreiter's test facility**. All local runs trained `yolov8n.pt` for 100 epochs (corresponding to Table 1 & Appendix A of the [research report](paper/cern-aerial-robotics-hep-report-2024.pdf)):

| Report Model ID | Repo Run Folder | Dataset (`train / val / test`) | Image Size | Best Epoch | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Real-World Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `20240731-py` | `train3 (roboflow_dataset)` | 5595 / 69 / 230 *(generic)* | 640 | 38 | 99.89% | 100.0% | 99.5% | 99.5% | High validation score, but severe false positives (chairs/walls) in real indoor video |
| `20240802-py` | `train254 (old_blimp_12_1_1)` | 12 / 1 / 1 *(ALICE cavern)* | 640 | 100 | 0.3% | 100.0% | 33.2% | 10.6% | First cavern-specific test; low confidence & loses track on rapid motion |
| `20240806-py` | `train8 (old_blimp_184_30_10)` | 184 / 30 / 10 *(ALICE + Windreiter)* | 1080 | 60 | 99.4% | 100.0% | 99.5% | **85.2%** | Stable tracking (~0.9 conf) in bright ALICE cavern; struggled in dark/partial views |
| `20240807-py` | `train9 (old_blimp_287_70_24)` | 287 / 70 / 24 *(ALICE + Windreiter)* | 1080 | 83 | 99.97% | 100.0% | 99.5% | 81.8% | Generalizes cleanly across both 2022 ALICE cavern & 2024 Windreiter blimp designs |
| **`20240808-py`** *(recommended)* | **`train (new_blimp_600_100_54)`** | **600 / 100 / 54** *(ALICE + Windreiter)* | **1080** | **71** | **99.98%** | **100.0%** | **99.5%** | **81.9%** | **Best overall recall on partially occluded & low-light blimp views (~0.9 conf)** |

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
├── paper/
│   └── cern-aerial-robotics-hep-report-2024.pdf  # CERN EP R&D Summer Student Report (2024)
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

## Citation

If you reference this code or report, please cite:

```bibtex
@techreport{chan2024cernblimp,
  author      = {Chan, Chi Kit},
  title       = {Advancements on Aerial Robotic Systems and Sensor Technologies for Future HEP Detectors},
  institution = {CERN, Experimental Physics R\&D Programme (EP R\&D)},
  type        = {Summer Student Project Report},
  year        = {2024},
  note        = {Supervisors: Francesco Mazzei, Paolo Francesco Scaramuzzino, and Corrado Gargiulo}
}
```

## References
- F. Mazzei, L. Teofili, et al., *"Mission analysis, dynamics and robust control of an indoor blimp in a CERN detector magnetic environment,"* *Frontiers in Robotics and AI*, Vol. 10 (2023)
- Ultralytics YOLOv8 Documentation — https://docs.ultralytics.com/
- J. Jakůbek, *"Precise energy calibration of pixel detector working in time-over-threshold mode,"* *Nuclear Instruments and Methods in Physics Research Section A*, Vol. 633, Suppl. 1, pp. S262–S266 (2011)
- OpenCV Multi-View Geometry (`cv2.triangulatePoints`) — https://docs.opencv.org/
