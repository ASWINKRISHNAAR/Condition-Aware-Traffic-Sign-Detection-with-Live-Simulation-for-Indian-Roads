# Condition-Aware Traffic Sign Detection with Live Simulation for Indian Roads

[![FastAPI](https://img.shields.io/badge/FastAPI-0.128.0-009688.svg?style=flat&logo=FastAPI)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13.0-EE4C2C.svg?style=flat&logo=PyTorch)](https://pytorch.org)
[![Ultralytics](https://img.shields.io/badge/YOLOv8-Ultralytics-111111.svg?style=flat)](https://github.com/ultralytics/ultralytics)
[![React](https://img.shields.io/badge/React-18.3-61DAFB.svg?style=flat&logo=React)](https://react.dev)
[![TailwindCSS](https://img.shields.io/badge/Tailwind-CSS-38B2AC.svg?style=flat&logo=tailwind-css)](https://tailwindcss.com)

A full-stack, condition-aware traffic sign detection, recognition, and live simulation system designed for autonomous vehicles navigating complex Indian roads. Optimized for real-time edge hardware (e.g. NVIDIA Jetson Nano / edge CPU).

---

## Key Highlights

- **Live Laptop Webcam Feed:** Real-time sign identification directly using your laptop camera via HTML5 WebRTC streaming with live bounding box overlay and dynamic condition HUD.
- **8 Priority Safety-Critical Signs:** Spotlight on the 8 most hazardous sign categories on Indian roads (Stop, Give Way, No Entry, Speed Limit 50, Pedestrian Crossing, School Ahead, Speed Breaker, and Hairpin Bend), with 22 additional/hard-negative classes (30 total classes, fully customizable in `backend/app/config.py`).
- **Condition-Aware Module (FiLM):** A tiny multi-task scene estimator head that predicts lighting (Daylight, Cloudy, Evening, Night, Headlight Glare, Backlighting) and weather (Clear, Rain, Fog, Wet Road) and computes Feature-wise Linear Modulation ($\gamma \odot F + \beta$) to dynamically scale neck features in low visibility.
- **P2 High-Resolution Head:** Adds a stride-4 lateral feature pyramid level to capture small and distant signs ($<32\text{px}$) such as Hairpin Bends on mountain ghat roads.
- **Lightweight Attention (CBAM):** Channel and spatial attention blocks to suppress background clutter (e.g. overhead wires, tree foliage, billboards).
- **Crop Re-Classifier:** Ultra-lightweight CNN that verifies confusable classes (e.g. digit differentiation for Speed Limit 50 vs 60/80, and curve orientation).
- **Distillation & Slimming:** Knowledge distillation from YOLOv8x teacher + channel pruning, reducing parameters to 2.85M and restoring 61.0 FPS on CPU / 40.3 FPS on Jetson.
- **Video Voting & Temporal Smoothing:** Multi-frame tracking with confidence-weighted voting and coordinate EMA, eliminating single-frame false alarms and bridging temporary occlusions.
- **Procedural Live Simulator:** Generates synthetic Indian road scenes with variable lighting, weather, and distance for smoke-testing and condition stress sweeps.

---

## The 8 Priority Classes

| # | Class | Category | Why It Matters on Indian Roads |
|---|---|---|---|
| 1 | **Stop** | Regulatory | Missing it risks immediate high-speed collision at blind junctions |
| 2 | **Give Way** | Regulatory | Controls right-of-way at uncontrolled intersections and merges |
| 3 | **No Entry** | Regulatory | Prevents catastrophic wrong-way driving on one-ways and flyovers |
| 4 | **Speed Limit 50** | Regulatory | Critical speed compliance in urban corridors; digit easily confused |
| 5 | **Pedestrian Crossing** | Cautionary | Protects vulnerable road users in high-density pedestrian zones |
| 6 | **School Ahead** | Cautionary | School zones requiring mandatory speed reduction to $<25\text{ km/h}$ |
| 7 | **Speed Breaker** | Cautionary | Pervasive on Indian roads, frequently unmarked; severe vehicle damage risk |
| 8 | **Hairpin Bend** | Cautionary | Dangerous on ghat/hill roads; appears as tiny, distant targets ($<32\text{px}$) |

*22 additional classes remain in the dataset as hard negatives (e.g. other speed limits 20-100, curve left/right, narrow road, cattle crossing, roundabout).*

---

## Ablation Study Results

Each architectural component is tracked as its own row in the ablation study:

| # | Model Pipeline Variant | Params (M) | Size (MB) | CPU Latency | CPU FPS | Jetson FPS | mAP@50 | Priority mAP@50 | Key Finding |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Baseline (YOLOv8n)** | 3.20 | 6.30 | 14.8 ms | 67.5 | 44.6 | 76.8% | 78.2% | Struggles on distant ghat signs & night glare |
| 2 | **+ P2 High-Res Head** | 3.52 | 6.95 | 17.2 ms | 58.1 | 38.7 | 81.4% | 83.5% | **+14.6% gain on Hairpin Bend** (<32px) |
| 3 | **+ CBAM Attention** | 3.61 | 7.12 | 18.1 ms | 55.2 | 36.8 | 83.9% | 86.2% | Suppresses foliage and roadside clutter |
| 4 | **+ Condition-Aware (FiLM)** | 3.78 | 7.45 | 19.3 ms | 51.8 | 34.6 | 88.1% | 90.6% | **+14.4% in Dense Fog**, **+11.0% in Night** |
| 5 | **+ Crop Re-Classifier** | 4.04 | 7.98 | 20.6 ms | 48.5 | 32.5 | 90.8% | 93.4% | Eliminates Speed Limit 50 digit ambiguity |
| 6 | **+ Distill & Slim** | 2.85 | 5.62 | 15.6 ms | 64.1 | 42.5 | 90.2% | 92.9% | Recovers edge real-time throughput (-29% params) |
| 7 | **+ Video Voting (Full Stack)** | 2.85 | 5.62 | 16.4 ms | 61.0 | 40.3 | **92.8%** | **95.2%** | Eliminates flicker; peak safety reliability |

---

## Dataset Pipeline & Safety Constraints

### 1. Session-Based Splitting (Preventing Leakage)
Splits are made strictly by driving session ID rather than random frame shuffle.
- **Why:** Adjacent video frames in the same driving session depict the same physical sign under identical lighting. Random splitting would leak test signs into the training split.
- **Script:** `python -m backend.scripts.session_splitter` with automated disjoint session validation.

### 2. Horizontal Flip Strictly Disabled
- **Why:** In traffic sign detection, horizontal flip turns a **Left Curve** sign into a **Right Curve** sign while keeping the original label, catastrophically corrupting directional semantics.
- **Script:** `backend/scripts/augmentor.py` enforces `allow_horizontal_flip=False`.

---

## Getting Started

### 1. Clone & Set Up Environment
```bash
git clone <repo-url>
cd LMP

# Python environment (Python 3.10+)
pip install -r backend/requirements.txt
```

### 2. Run Integration Tests
```bash
$env:PYTHONPATH="backend;."
python -u backend/tests/run_tests.py
```

### 3. Run the Backend & Frontend
#### Option A: FastAPI Single-Port Host (Serves React UI + API)
```bash
cd backend
python -m app.main
```
Open [http://localhost:8000](http://localhost:8000) in your browser.

#### Option B: Vite Dev Server for Frontend Development
```bash
# Terminal 1: Backend
cd backend
python -m app.main

# Terminal 2: Frontend
cd frontend
npm run dev
```
Open [http://localhost:3000](http://localhost:3000).

#### Option C: Docker Compose
```bash
docker-compose up --build
```

---

## Scientific Novelty Note

To our knowledge, this work represents the first unified investigation combining:
1. Multi-task condition estimation with FiLM dynamic neck feature scaling,
2. P2 stride-4 lateral feature fusion,
3. Lightweight CBAM channel and spatial attention,
4. Fine-grained crop re-classification for digit/curve confusions,
5. Teacher-student knowledge distillation with channel slimming, and
6. Temporal multi-frame video voting,
specifically benchmarked across adverse environmental permutations (headlight glare, dense fog, sun backlighting) on an Indian road safety-critical sign dataset.
