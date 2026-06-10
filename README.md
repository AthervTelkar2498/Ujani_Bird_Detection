# PakshiDrishti — Ujani Dam Bird Intelligence System

> **Version 1.3** | Phase 1: Greater Spotted Eagle (Clanga clanga) & Brahminy Kite
> AI-powered bird detection and behaviour analysis from drone footage
> Location: Ujani Dam, Solapur, Maharashtra, India

---

## 🌟 Project Overview & The "Struggle"

Ujani Dam is a vital wetland ecosystem in Maharashtra, hosting over 22 bird families, including priority species like the Vulnerable Greater Spotted Eagle. Monitoring these birds manually is expensive, time-consuming, and prone to missing cryptic behaviours. 

**The Challenge & Our Struggle:**
While existing systems (like standard YOLO or ResNet classifiers) can detect birds or identify species from cropped images, none could **simultaneously identify the species AND classify their behaviour** in a single efficient forward pass. 

Furthermore, during our initial training phase, we faced a major struggle with **Severe Data Imbalance**. Specifically, ~63.4% of our training images defaulted to the 'perching' class. This caused our initial behaviour classification accuracy to plummet to just **23.9%** overall, as the model became heavily biased towards perching and failed to recognize dynamic actions like diving or scavenging.

**How We Overcame It:**
To solve this, we implemented an **Auto-Relabeling pipeline using OpenAI's CLIP** model to scan, filter, and correctly identify physical poses across all 2,428 images. We aggressively augmented our dataset by downloading **200 targeted images per weak class** (soaring, diving, scavenging, kleptoparasitism) and applied **inverse-frequency class weights** during PyTorch training. This balanced the learning process, pushing our species accuracy to **83.2% (97% for Brahminy Kite)** and putting our behaviour recognition on track to hit our 70%+ accuracy targets.

---

## 🧠 System Architecture & Models

Our core innovation is a **3-Stage Hybrid AI Pipeline** (Detection → Tracking → Classification) that processes 1280x720 drone frames down to rich MongoDB analytics, served to a React live dashboard.

1. **Stage 1: Detection (YOLOv8-S)**
   - **Role:** Finds all birds in the frame.
   - **Details:** Uses Ultralytics YOLOv8-S (pretrained on COCO class 14) to output bounding boxes `[x1, y1, x2, y2]` and confidence scores. Filters at a 0.45 threshold.

2. **Stage 2: Multi-Object Tracking (ByteTrack)**
   - **Role:** Assigns persistent IDs to birds across frames.
   - **Details:** Calculates velocity (px/frame) and trajectory history (last 30 points).

3. **Stage 3: Classification (PakshiBirdNet)**
   - **Role:** Our **Custom Dual-Head CNN** (2.1M parameters). 
   - **Details:** A custom-built architecture with 4 Convolutional Blocks ending in Global Average Pooling. The single backbone splits into two linear heads:
     - **Species Head:** Predicts the bird species (scalable up to 25 species just by changing a constructor parameter).
     - **Behaviour Head:** Predicts 6 behaviours (perching, soaring, ground_foraging, diving_stooping, scavenging, kleptoparasitism).
   - **Confidence Fusion:** We merge YOLO confidence and Species confidence (`0.6 * YOLO_conf + 0.4 * Species_conf`) to yield a final definitive score.

---

## 📊 Training & Image Pipeline

- **Hardware:** Trained locally on an NVIDIA RTX 4050 Laptop GPU (6GB VRAM) using PyTorch 2.3.0 + CUDA 12.1.
- **Time:** The highly optimized PakshiBirdNet trains in just **~7 minutes** (27 epochs, early stopping triggered).
- **Images Dataset:** Sourced from iNaturalist, Wikimedia, and Flickr. During live inference, drone frames are cropped around the YOLO bounding box with 10% padding, converted BGR→RGB, normalized `[0.485,0.456,0.406]`, and resized to **224x224** for the CNN input.

---

## 🚀 Quick Start (All Commands)

```text
STEP 1  →  Install PyTorch CUDA
STEP 2  →  Install backend dependencies
STEP 3  →  Install frontend dependencies
STEP 4  →  Split dataset & Auto-relabel behaviours
STEP 5  →  Train PakshiBirdNet (species + behaviour CNN)
STEP 6  →  Test detection on images (see bounding boxes!)
STEP 7  →  Seed species database
STEP 8  →  Start backend server
STEP 9  →  Start frontend dashboard
```

---

## STEP 1 — Install PyTorch (CUDA GPU)

```powershell
pip install torch==2.3.0+cu121 torchvision==0.18.0+cu121 --index-url https://download.pytorch.org/whl/cu121
```

**Verify GPU:**
```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
```

---

## STEP 2 — Install Backend Dependencies

```powershell
cd "E:\Birds Behaviour\pakshidrishti"
pip install -r backend/requirements.txt
```

---

## STEP 3 — Install Frontend Dependencies

```powershell
cd "E:\Birds Behaviour\pakshidrishti\frontend"
npm install
```

---

## STEP 4 — Prepare Training Dataset

Your bird images are at: `E:\Birds Behaviour\Birds Images Download Script\dataset_birds\Greater_Spotted_Eagle\`

**Split into train/val/test:**
```powershell
cd "E:\Birds Behaviour\pakshidrishti"
python split_dataset.py
```

## STEP 4b — Auto-Relabel Behaviours (CLIP)

Fix the behaviour class imbalance using CLIP before training:
```powershell
cd "E:\Birds Behaviour\pakshidrishti"
python relabel_behaviours_clip.py
```

---

## STEP 5 — Train PakshiBirdNet Model

```powershell
cd "E:\Birds Behaviour\pakshidrishti"
python -m backend.ai.train_classifier
```

**Saved files:**
- `models_weights/pakshi_birdnet.pt` — trained model weights (1.7 MB)
- `models_weights/training_history.json` — epoch metrics

---

## STEP 6 — Test Detection on Images ⭐

### Test on 5 random test images:
```powershell
cd "E:\Birds Behaviour\pakshidrishti"
python test_detect.py --sample 5
```

### Full Pipeline Tiled Mode (Accurate for High-Res):
```powershell
python test_full_pipeline.py --image "E:\Birds Behaviour\ujani 1 img.jpeg" --tiled
```

Outputs are saved in the `test_outputs/` directory with bounding boxes and dual-labels!

---

## STEP 7 — Seed Species Database (MongoDB)

Ensure MongoDB is running locally, then:
```powershell
cd "E:\Birds Behaviour\pakshidrishti"
python -m backend.seed_species
```

---

## STEP 8 — Start Backend Server

```powershell
cd "E:\Birds Behaviour\pakshidrishti"
python -m uvicorn backend.main:app --reload --port 8000
```
- **API Swagger UI:** http://localhost:8000/docs

---

## STEP 9 — Start Frontend Dashboard

Open a **new terminal** (keep backend running):
```powershell
cd "E:\Birds Behaviour\pakshidrishti\frontend"
npm run dev
```
- **Dashboard:** http://localhost:5173

---

## All Commands Summary

| Action | Command |
|---|---|
| **Install PyTorch GPU** | `pip install torch==2.3.0+cu121 torchvision==0.18.0+cu121 --index-url https://download.pytorch.org/whl/cu121` |
| **Install backend deps** | `pip install -r backend/requirements.txt` |
| **Install frontend deps** | `cd frontend && npm install` |
| **Split dataset** | `python split_dataset.py` |
| **Auto-Relabel Behaviours** | `python relabel_behaviours_clip.py` |
| **Train PakshiBirdNet** | `python -m backend.ai.train_classifier` |
| **Test on 5 images** | `python test_detect.py --sample 5` |
| **Seed database** | `python -m backend.seed_species` |
| **Start backend** | `python -m uvicorn backend.main:app --reload --port 8000` |
| **Start frontend** | `cd frontend && npm run dev` |

---

## Behaviour Classes

| # | Behaviour | Description |
|---|---|---|
| 0 | perching | Sitting on branch/pole (most common) |
| 1 | soaring | Flying/gliding in air |
| 2 | ground_foraging | Feeding on the ground |
| 3 | diving_stooping | Dive attack on prey |
| 4 | scavenging | Feeding on dead animals |
| 5 | kleptoparasitism | Stealing prey from other birds |

## AI Models

| Model | Input | Output | Size |
|---|---|---|---|
| YOLOv8-S | 1280×720 frame | Bounding boxes + track_id | ~22 MB |
| PakshiBirdNet | 224×224 crop | Species + behaviour | ~1.7 MB |

## License

Research project — Ujani Dam Authority, Solapur, Maharashtra, India.
