# 🐦 PakshiDrishti — पक्षीदृष्टी

### Ujani Dam Bird Intelligence System

> **Version 1.3** | Phase 1: 19 Species (16 Anatidae + 3 Raptors)
> AI-powered bird detection and behaviour analysis from drone footage
> Location: Ujani Dam, Solapur, Maharashtra, India

---

## 📸 Live Dashboard Screenshots

### Dashboard — Real-time Bird Intelligence Overview
![Dashboard](docs/images/dashboard.png)

### Detection Modal — 37 Birds Detected with Species Count
![Detection Modal](docs/images/detection_modal.png)

### Species Registry — 18 Species with IUCN Status & Detection Counts
![Species Registry](docs/images/species_registry.png)

### Detections List — Upload Sessions with Species Breakdown
![Detections List](docs/images/detections_list.png)

---

## 🌟 Project Overview

Ujani Dam (Bhima River, Solapur) is one of India's most important wetland ecosystems, hosting **22+ bird families**. The **Greater Spotted Eagle** (*Clanga clanga*) — classified as **IUCN Vulnerable** — winters at Ujani from October to March. Manual bird monitoring is time-consuming, expensive, and misses cryptic behaviours.

**PakshiDrishti** (Bird Vision) is an AI-powered system that automates bird species identification and behaviour classification from drone video footage. It uses a **3-Stage Hybrid AI Pipeline**: Detection (YOLOv8-S) → Tracking (ByteTrack) → Classification (PakshiBirdNet / ResNet-18 dual-head CNN).

### Key Innovation
A single-backbone, **dual-head CNN** that simultaneously predicts both **species AND behaviour** from one forward pass — no existing public model does this for Indian wetland birds.

---

## 🧠 System Architecture — 3-Stage Hybrid AI Pipeline

```mermaid
graph TD
    A[Drone Video Frame<br>1280x720] --> B[Stage 1: YOLOv8-S<br>Detection]
    B -->|Bounding Box & Confidence| C[Stage 2: ByteTrack<br>Multi-Object Tracking]
    C -->|Track ID & Velocity| D[Crop & Preprocess<br>224x224 RGB]
    D --> E[Stage 3: PakshiBirdNet<br>Custom Dual-Head CNN]
    
    E -->|Head 1| F[Species ID<br>e.g. Greater Spotted Eagle]
    E -->|Head 2| G[Behaviour ID<br>e.g. Soaring]
    
    F --> H[Confidence Fusion]
    G --> H
    B -.->|YOLO Confidence| H
    
    H --> I[(MongoDB<br>21 Metadata Fields)]
    I --> J[React Live Dashboard<br>Polls every 15s]
    
    classDef model fill:#2b2d42,color:#fff,stroke:#8d99ae,stroke-width:2px;
    classDef db fill:#003049,color:#fff,stroke:#d62828,stroke-width:2px;
    class B,C,E model;
    class I db;
```

### Stage Details

| Stage | Model | Input | Output | Speed |
|---|---|---|---|---|
| **1. Detection** | YOLOv8-S (Ultralytics 8.1.0) | Full frame 1280×720 | Bounding boxes + confidence | ~15-20ms |
| **2. Tracking** | ByteTrack | Detection sequence | Persistent track_id + velocity | ~2ms |
| **3. Classification** | PakshiBirdNet (ResNet-18) | Cropped 224×224 RGB | Species + Behaviour probs | ~5-8ms |

---

## 🤖 AI Models — Why YOLOv8 & ResNet-18?

### YOLOv8-S (Detection)
- **Single-pass architecture** — processes entire frame in one forward pass (~15ms on RTX 4050)
- **50+ FPS** real-time capability vs Faster R-CNN's 5-10 FPS
- Only **11.2M parameters** (22 MB model file) — fits in 6 GB VRAM alongside PakshiBirdNet
- Pretrained on COCO dataset (class 14 = bird) — detects birds out of the box
- Built-in ByteTrack integration for persistent tracking

### PakshiBirdNet (ResNet-18 Dual-Head CNN)
- **Transfer learning** from ImageNet (1.2M images) — already understands feathers, shapes, textures
- **Residual skip connections** solve vanishing gradient problem
- **11.7M parameters** — compact enough to share GPU with YOLOv8-S
- **Custom dual-head** architecture — one backbone, two predictions (species + behaviour)

```mermaid
flowchart LR
    In[Input<br>224x224x3] --> BB[ResNet-18<br>Backbone]
    BB --> GAP[Global Avg Pool<br>512-dim]
    GAP --> DO[Dropout 0.4]
    DO --> FC[Shared FC<br>512→256 ReLU]
    
    FC --> H1[Species Head<br>256→19 Species]
    FC --> H2[Behaviour Head<br>256→6 Behaviours]
    
    H1 --> Out1((Species<br>Softmax))
    H2 --> Out2((Behaviour<br>Softmax))
    
    classDef layers fill:#118ab2,color:#fff,stroke:#073b4c,stroke-width:2px;
    classDef head fill:#ef476f,color:#fff,stroke:#073b4c,stroke-width:2px;
    class BB,GAP,DO,FC layers;
    class H1,H2 head;
```

### High Altitude vs Low Altitude

| Parameter | YOLOv8-S (Detection) | PakshiBirdNet (Classification) |
|---|---|---|
| **High Altitude (>50m)** | Critical — needs tiled inference for tiny birds | Limited — too few pixels for species detail |
| **Low Altitude (<30m)** | Easy detection, high confidence | Excels — rich visual details for 87%+ accuracy |
| **Best For** | Finding WHERE birds are | Identifying WHAT species & WHAT behaviour |

---

## 📊 Training Data — 19 Species from 2 Families

### Family 1: Anatidae (16 Species — Ducks, Geese, Waterfowl)

| # | Species | Train | Total | Disk Size |
|---|---|---|---|---|
| 1 | Bar-headed Goose | 1,061 | 1,062 | 627 MB |
| 2 | Common Pochard | 1,050 | 1,051 | 460 MB |
| 3 | Common Shelduck | 1,050 | 1,051 | 465 MB |
| 4 | Cotton Pygmy-Goose | 1,050 | 1,051 | 537 MB |
| 5 | Eurasian Wigeon | 1,051 | 1,052 | 495 MB |
| 6 | Ferruginous Duck | 1,130 | 1,131 | 465 MB |
| 7 | Gadwall | 1,050 | 1,051 | 505 MB |
| 8 | Garganey | 1,050 | 1,051 | 473 MB |
| 9 | Graylag Goose | 1,054 | 1,055 | 944 MB |
| 10 | Greater White-fronted Goose | 1,050 | 1,051 | 696 MB |
| 11 | Green-winged Teal | 1,050 | 1,051 | 545 MB |
| 12 | Indian Spot-billed Duck | 1,031 | 1,032 | 572 MB |
| 13 | Knob-billed Duck | 907 | 908 | 430 MB |
| 14 | Lesser Whistling-Duck | 1,049 | 1,050 | 595 MB |
| 15 | Mallard | 1,050 | 1,051 | 585 MB |
| 16 | Northern Pintail | 1,050 | 1,051 | 538 MB |

### Family 2: Accipitridae (3 Raptors — Hawks, Eagles, Kites)

| # | Species | Train | Total | Disk Size |
|---|---|---|---|---|
| 17 | Greater Spotted Eagle | 1,250 | 1,251 | 473 MB |
| 18 | Brahminy Kite | 1,250 | 1,251 | 449 MB |
| 19 | Western Marsh Harrier | 1,050 | 1,051 | 465 MB |

### Summary

| Family | Species | Images | Storage |
|---|---|---|---|
| Anatidae | 16 | 16,769 | ~8.93 GB |
| Accipitridae | 3 | 3,553 | ~1.39 GB |
| **TOTAL** | **19** | **20,302** | **~10.32 GB** |

---

## 📈 Training Results

| Metric | Value |
|---|---|
| **GPU** | NVIDIA RTX 4050 Laptop (6 GB VRAM) |
| **Framework** | PyTorch 2.3.0 + CUDA 12.1 |
| **Epochs** | 79 (early stopping, patience=12) |
| **Training Time** | ~2 hours 8 minutes |
| **Species Accuracy** | **87.7%** (314/358 validation) |
| **Best Val Accuracy** | **0.877** |

### Behaviour Classification Accuracy

| Behaviour | Correct | Total | Accuracy |
|---|---|---|---|
| perching | 35 | 108 | 32.4% |
| soaring | 38 | 60 | **63.3%** |
| ground_foraging | 6 | 55 | 10.9% |
| diving_stooping | 4 | 53 | 7.5% |
| scavenging | 13 | 34 | 38.2% |
| kleptoparasitism | 10 | 48 | 20.8% |

---

## 💾 Project Storage (~38 GB)

| Component | Size | Details |
|---|---|---|
| Training splits (19 species) | ~10.32 GB | 20,302 images |
| Anatidae source images | 16.46 GB | 16 species × ~1,000 images |
| Raptor source images | 1.22 GB | 3 species × ~1,000 images |
| Model weights | ~0.20 GB | YOLOv8 (22 MB) + PakshiBirdNet (43 MB) + checkpoint (130 MB) |
| Frontend (React + Vite) | ~0.35 GB | node_modules + source |
| Backend (FastAPI) | ~0.05 GB | Python modules + routers |

---

## 🛠️ Technology Stack

### Backend (Python)
| Package | Version | Role |
|---|---|---|
| FastAPI | 0.110.0 | Async REST API framework |
| Uvicorn | 0.29.0 | ASGI web server |
| Motor | 3.3.2 | Async MongoDB driver |
| PyMongo | 4.6.2 | Sync MongoDB driver |
| Pydantic | 2.6.4 | Data validation & schemas |

### AI / Machine Learning
| Package | Version | Role |
|---|---|---|
| PyTorch | 2.3.0+cu121 | Deep learning framework |
| TorchVision | 0.18.0+cu121 | Pretrained ResNet-18, transforms |
| Ultralytics | 8.1.0 | YOLOv8-S + ByteTrack |
| OpenCV | 4.9.0 | Image/video processing |
| Pillow | 10.3.0 | Image format handling |
| NumPy | 1.26.4 | Numerical operations |

### Frontend (React)
| Package | Version | Role |
|---|---|---|
| React | 18.3.1 | UI component library |
| Vite | 5.4.0 | Dev server & bundler |
| TailwindCSS | 3.4.3 | Utility CSS framework |
| React Router DOM | 6.22.3 | Client-side routing |
| Recharts | 2.12.6 | Charts & data viz |
| Axios | 1.6.8 | HTTP client |
| React Dropzone | 14.2.3 | Drag-and-drop file upload |
| React Hot Toast | 2.4.1 | Toast notifications |
| Lucide React | 0.356.0 | SVG icon library |

### Database & DevOps
| Tool | Version | Role |
|---|---|---|
| MongoDB | 7.0 | Document store (3 collections) |
| Docker Compose | 3.8 | MongoDB containerisation |
| Git | 2.x | Version control (GitHub) |

### Utilities
| Package | Version | Role |
|---|---|---|
| Requests | 2.31.0 | HTTP client for image download |
| icrawler | 0.6.6 | Bulk image web crawler |
| tqdm | 4.66.2 | Progress bars |
| PyYAML | 6.0.1 | YAML config parser |
| openpyxl | 3.1.2 | Excel file reader |
| python-dotenv | 1.0.1 | Environment variable loader |
| aiofiles | 23.2.1 | Async file I/O |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+
- MongoDB 7.0 (via Docker or local)
- NVIDIA GPU with CUDA 12.1

### Setup

```powershell
# 1. Install PyTorch with CUDA
pip install torch==2.3.0+cu121 torchvision==0.18.0+cu121 --index-url https://download.pytorch.org/whl/cu121

# 2. Install backend dependencies
cd "E:\Birds Behaviour\pakshidrishti"
pip install -r backend/requirements.txt

# 3. Install frontend dependencies
cd frontend
npm install
cd ..

# 4. Prepare dataset & auto-relabel behaviours
python split_dataset.py
python relabel_behaviours_clip.py

# 5. Train PakshiBirdNet
python -m backend.ai.train_classifier

# 6. Test detection
python test_detect.py --sample 5

# 7. Seed species database
python -m backend.seed_species

# 8. Start backend (Terminal 1)
python -m uvicorn backend.main:app --reload --port 8000

# 9. Start frontend (Terminal 2)
cd frontend
npm run dev
```

- **API Docs:** http://localhost:8000/docs
- **Dashboard:** http://localhost:5173

---

## 🎯 Behaviour Classes

| # | Behaviour | Description |
|---|---|---|
| 0 | perching | Sitting on branch/pole/rock (most common) |
| 1 | soaring | Flying/gliding with wings spread |
| 2 | ground_foraging | Feeding on the ground — walking, pecking |
| 3 | diving_stooping | Dive attack on prey from air |
| 4 | scavenging | Feeding on dead animals (carrion) |
| 5 | kleptoparasitism | Stealing prey from other birds |

---

## 💪 The Struggle — Data Imbalance

**Problem:** ~63.4% of training images defaulted to 'perching' class → initial behaviour accuracy: only 23.9%.

**Solutions:**
1. **CLIP Auto-Relabelling** — Used OpenAI CLIP to scan 2,428 images and assign correct behaviour labels
2. **Targeted Augmentation** — Downloaded 200 extra images per weak class (soaring, diving, scavenging)
3. **Class Weights** — Applied inverse-frequency weights in CrossEntropyLoss (perching=0.308, scavenging=1.502)

**Result:** Species accuracy pushed to **87.7%**, behaviour on track for 70%+ targets.

---

## 👥 Team

| Member | Role |
|---|---|
| **Atherv Telkar** | Team Leader |
| **Amey Telkar** | AI/ML Development |
| **Abhishek Kamble** | Backend & Database |
| **Rushikesh Chintanpalli** | Frontend & UI |

**Mentor:** Prof. Stuti Ahuja
**Institution:** MIT Vishwaprayag University, Solapur, Maharashtra
**Program:** MCA Semester II | 2026

---

## 📄 License

Research project — Ujani Dam Authority, Solapur, Maharashtra, India.
