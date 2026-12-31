# Environment Setup, Data Collection & Image Labeling Guide

This guide walks through setting up the Python environment, collecting custom blimp images, annotating bounding boxes in **Label Studio** or **LabelImg**, and preparing a YOLO-format dataset for training.

---

## 1. IDE & Python Environment Setup

Recommended tools: **VS Code** or **PyCharm Community Edition** with **Python 3.10+**.

- Download PyCharm Community Edition from JetBrains: https://www.jetbrains.com/pycharm/download/
- Download Visual Studio Code: https://code.visualstudio.com/download

### Installing Packages via Terminal (Recommended)
```bash
git clone https://github.com/Kelvinchan324/CERN_blimp_dectection.git
cd CERN_blimp_dectection

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install CUDA-enabled PyTorch:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### Configuring the Interpreter in PyCharm
1. Open the cloned repository in PyCharm.
2. Go to **File → Settings** (`Ctrl+Alt+S`) → **Project → Python Interpreter**.
3. Select your Python 3.10+ virtual environment and verify all dependencies from `requirements.txt` are installed.

![Python Interpreter Settings in PyCharm](figures/image.png)

---

## 2. Automated Image Collection with Webcam

Use [`src/capture_dataset.py`](../src/capture_dataset.py) to automatically capture blimp images from a webcam or cavern camera at regular intervals:

```bash
python src/capture_dataset.py --label blimp --count 20 --wait 5 --interval 2
```

![Custom Photo Capture Parameters](figures/image-6.png)

Press `q` in the preview window at any time to stop capturing early.

---

## 3. Image Labeling

You can annotate bounding boxes using either **Label Studio** *(recommended)* or **LabelImg**.

### Option A: Label Studio (Recommended)
1. Install and launch Label Studio from a terminal:
   ```bash
   pip install label-studio
   label-studio
   ```
   ![Label Studio Browser Interface](figures/image-1.png)

2. Click **Create** to start a new project, name it, and click **Save**.
3. Click **Import** and upload your collected blimp images.

   ![Project View in Label Studio](figures/image-3.png)

4. Open **Settings → Labeling Interface → Browse Templates → Object Detection with Bounding Boxes** and add the class label `Blimp`.

   ![Labeling Interface Configuration](figures/image-5.png)

5. Click **Label All Tasks**, press `1` to select `Blimp`, draw the bounding box around the blimp, and click **Submit** to advance through the dataset.

   ![Bounding-Box Annotation in Label Studio](figures/image-4.png)

6. Click **Export → YOLO** to download the labeled images and `.txt` label files.

### Option B: LabelImg
1. Open [`src/tools/labelimg_launcher.ipynb`](../src/tools/labelimg_launcher.ipynb) in VS Code and run the cells to install and launch LabelImg.

   ![LabelImg GUI](figures/image-2.png)

2. Click **Open Dir** and select your image folder.
3. Switch the output format to **YOLO** (`Ctrl+Y`) on the left toolbar.
4. Useful shortcuts:
   - `W` — draw bounding box
   - `A` / `D` — previous / next image
   - `Ctrl+S` — save current annotation

---

## 4. Dataset Preparation

Split your labeled images and `.txt` annotations into `train` (~70%), `valid` (~20%), and `test` (~10%) under `blimp_detection/dataset/`:

```text
blimp_detection/dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Ensure `blimp_detection/dataset/data.yaml` points to your split directories and lists your class names:
```yaml
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 1
names: ['Blimp']
```

---

## 5. Training & Reviewing Metrics

Run [`src/train.py`](../src/train.py):
```bash
python src/train.py --data blimp_detection/dataset/data.yaml --epochs 100 --imgsz 1080
```

During training, Ultralytics prints device initialization (`cuda` or `cpu`), scans the dataset, and logs epoch-by-epoch box/class/DFL losses and mAP metrics:

![Training Initialization Output](figures/image-7.png)
![Dataset Scanning Output](figures/image-8.png)
![Epoch Training Progress Output](figures/image-9.png)

Trained weights (`best.pt`, `last.pt`) and diagnostic plots (`results.png`, `PR_curve.png`, `F1_curve.png`, `confusion_matrix_normalized.png`) are saved automatically under `runs/detect/`.

For further reading on interpreting YOLO metrics:
- Confusion Matrix & F1-Score Guide: https://www.v7labs.com/blog/confusion-matrix-guide
- YOLO Box / Class / DFL Loss Discussion: https://github.com/ultralytics/yolov5/issues/2180
