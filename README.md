# LungAI – Intelligent Lung Lesion Analysis

**Project Title:** Lung Lesion Segmentation and Classification Using Deep Learning  
**Domain:** Medical Image Analysis, Computer-Aided Detection (CADe/CADx), Thoracic CT Radiology  
**Purpose:** Final-Year B.Tech Academic Project Demonstration

---

## 1. Project Overview

**LungAI** is an end-to-end medical imaging research platform designed to analyze axial chest CT scan slices, segment pulmonary nodules/lesions using a U-Net decoder, classify lesions into three clinical categories (**Benign**, **Malignant**, and **Indeterminate**) using a CNN / Hybrid CNN + Swin Transformer architecture, and generate **Grad-CAM** visual explanations alongside educational clinical management guidance.

### Key Architectural Principles
1. **Strict Academic Honesty & Demo Mode Transparency:**
   - The backend model integration layer (`backend/inference/predict.py`) checks for actual trained PyTorch weights at `backend/checkpoints/lungai_hybrid_best.pth`.
   - When trained weights are absent, the application operates in an explicitly labelled **DEMO MODE** and never presents simulated or algorithmic intensity outputs as genuine clinical predictions.
   - Similarly, `/model-performance` reads actual measured metrics from `backend/checkpoints/training_history.json` and displays **"Model not trained yet"** until training has been executed.
2. **Privacy-Preserving Local Processing:**
   - Uploaded CT scans are validated and processed locally without transmitting patient imagery to paid external third-party AI APIs.
3. **Non-CT Photograph Rejection:**
   - The preprocessing pipeline validates grayscale chromatic channel uniformity (`R ≈ G ≈ B`) and Hounsfield-compatible tissue contrast, rejecting ordinary color consumer photographs.

---

## 2. Project Folder Structure

```text
├── README.md
├── package.json
├── server.ts                              # Full-stack Node/Express bridge & API server (Port 3000)
├── index.html
├── backend/
│   ├── requirements.txt                   # Python dependencies (FastAPI, PyTorch, OpenCV, SimpleITK)
│   ├── app.py                             # FastAPI REST server (/upload, /predict, /segment, /gradcam, /model-performance, /health)
│   ├── preprocessing/
│   │   └── ct_pipeline.py                 # Resizing, HU Lung Windowing, Gaussian Denoising, CLAHE, Normalization
│   ├── models/
│   │   └── architecture.py                # ResNet50+U-Net Joint Model, Hybrid CNN+Swin Transformer, Grad-CAM Hooks
│   ├── training/
│   │   ├── prepare_dataset.py             # LIDC-IDRI & LUNA16 nodule extraction, consensus masks, 70/15/15 split
│   │   └── train.py                       # Dice+BCE & Class-Weighted Focal Loss training loop + Matplotlib plots
│   ├── inference/
│   │   └── predict.py                     # .pth checkpoint loader & inference engine
│   └── checkpoints/                       # Target directory for lungai_hybrid_best.pth & training_history.json
└── src/
    ├── App.tsx                            # Main Medical AI Dashboard & 7 Navigation Sections
    ├── types/
    │   └── lungai.ts                      # TypeScript interfaces for CT scans, segmentation, Grad-CAM, and metrics
    └── utils/
        ├── ctImageProcessor.ts            # Client-side DICOM/Image pixel validation, CLAHE, morphological ROI, Grad-CAM canvas
        └── pdfReportGenerator.ts          # Standards-compliant downloadable PDF diagnostic report generator
```

---

## 3. Dataset Download Instructions (LIDC-IDRI & LUNA16)

### Option A: LUNA16 (Lung Nodule Analysis 2016) — Recommended for Fast Setup
1. Visit the official LUNA16 Zenodo repository:
   - Part 1 (`subset0.zip` to `subset6.zip`): `https://zenodo.org/records/3723295`
   - Part 2 (`subset7.zip` to `subset9.zip`): `https://zenodo.org/records/4121926`
2. Download `annotations.csv` (contains 1,186 radiologist-verified nodules with `seriesuid, coordX, coordY, coordZ, diameter_mm`) and extract at least `subset0.zip`–`subset2.zip` into `./data/raw_luna16/`.

### Option B: LIDC-IDRI (The Cancer Imaging Archive)
1. Visit TCIA LIDC-IDRI collection: `https://www.cancerimagingarchive.net/collection/lidc-idri/`
2. Download the NBIA Data Retriever tool and open the LIDC-IDRI manifest (`.tcia`) along with the Radiologist XML Annotations (containing 1–5 malignancy ratings from up to 4 thoracic radiologists).

---

## 4. How to Prepare the Dataset & Train the Deep Learning Model

### Step 1: Create Python Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
```

### Step 2: Run Dataset Preparation Script
Extracts 2D axial CT slices in standard Lung Window (`WL: -600 HU, WW: 1500 HU`), generates binary lesion segmentation masks, maps radiologist malignancy ratings into **Benign (0)**, **Malignant (1)**, and **Indeterminate (2)**, and creates stratified `train` (70%), `val` (15%), and `test` (15%) splits:
```bash
python -m backend.training.prepare_dataset \
  --raw_dir ./data/raw_luna16 \
  --annotations_csv ./data/raw_luna16/annotations.csv \
  --output_dir ./data/processed_lungai
```

### Step 3: Train the Joint Segmentation + Classification Model
Trains either the lightweight working **ResNet50 + U-Net** (`--arch resnet_unet`) or the advanced **Hybrid CNN + Swin Transformer** (`--arch hybrid_swin`) using **Dice Loss + Binary Cross-Entropy** for segmentation and **Class-Weighted Focal Loss** for 3-class classification:
```bash
python -m backend.training.train \
  --data_dir ./data/processed_lungai \
  --epochs 35 \
  --batch_size 16 \
  --lr 0.0001 \
  --arch resnet_unet
```
Upon completion, the script saves:
- `backend/checkpoints/lungai_hybrid_best.pth` (best validation F1 model weights)
- `backend/checkpoints/training_history.json` (actual measured epoch history, confusion matrix, ROC-AUC, Dice, and IoU)
- `backend/checkpoints/training_curves.png` (Matplotlib accuracy and loss curves)

---

## 5. How to Run the Website Locally

### Option 1: Full-Stack Unified Dev Server (Frontend + Integrated API on Port 3000)
```bash
npm install
npm run dev
```
Open `http://localhost:3000` in your browser.

### Option 2: Running the Python FastAPI Server Alongside React
```bash
# Terminal 1: Start Python FastAPI Server on Port 8000
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Start Web Application on Port 3000
npm run dev
```

---

## 6. Medical Safety Disclaimer

> **Academic Research Prototype Notice:** LungAI is developed strictly as a final-year B.Tech academic research demonstration. It is **not** an FDA/CE-cleared medical device and must **never** be used for clinical diagnosis, prescribing medication, or making autonomous treatment decisions. Always consult a board-certified radiologist, pulmonologist, or oncologist.
