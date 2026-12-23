# DigitVision — Ordered System Workflow

**CNN Image Classification and Streamlit Application**  
Student: **Nitin S.** | Institution: **UNLOX** | Batch: **November 2026**

---

## Visual Boxed Workflow Diagram

![DigitVision System Workflow Diagram](report/workflow_diagram.png)

---

## GitHub Mermaid Flowchart

```mermaid
flowchart TD
    subgraph P1["PHASE 1 — Offline CNN Training & Evaluation (train_model.py)"]
        A["1. Load MNIST Dataset\n70,000 grayscale 28x28 images\n54k Fit | 6k Val | 10k Test"]
        B["2. Normalize & Augment\nfloat32 [0, 1], shape (N,28,28,1)\nShift +-8%, Rot +-21.6 deg, Zoom +-10%"]
        C["3. Build & Train CNN (8 Epochs)\n3x Conv2D + MaxPool + ReLU\nFlatten -> Dropout -> Dense(128) -> Softmax(10)"]
        D["4. Evaluate & Safe Save\n99.34% Test Acc | 0.0215 Loss\ndigitvision_model.keras + report/"]
        A --> B --> C --> D
    end

    subgraph P2["PHASE 2 — Real-Time Streamlit Web Application (app.py)"]
        E["5. Cached Model Startup\n@st.cache_resource load\nVerify (28,28,1) -> (10)"]
        F["6. User Image Upload\nPNG / JPG / JPEG\nValidate size, format & contrast"]
        G["7. MNIST Preprocessing\nEXIF -> Alpha -> Gray -> Invert\nCrop -> 20x20 centered on 28x28"]
        H["8. CNN Prediction & Dashboard\nDigit Card + Confidence Bar\n0-9 Prob Chart, Explanation & Table"]
        E --> F --> G --> H
    end

    D -->|"digitvision_model.keras (10.31 MB)"| E
```

---

## Boxed Text Flowchart (Steps 1–8 in Order)

```text
╔══════════════════════════════════════════════════════════════╗
║   PHASE 1: OFFLINE CNN TRAINING & EVALUATION (train_model.py)║
╚══════════════════════════════════════════════════════════════╝
┌──────────────────────────────────────────────────────────────┐
│ 1. Load MNIST Dataset                                        │
│    70,000 grayscale images (28×28 px, digits 0–9)            │
│    Split: 54,000 Train | 6,000 Val | 10,000 Test             │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ 2. Normalize & Augment                                       │
│    float32 scaled to [0, 1], shape (N, 28, 28, 1)            │
│    Train-only: Shift ±8% | Rotation ±21.6° | Zoom ±10%       │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ 3. Build & Train CNN (8 Epochs on CPU)                       │
│    Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(128) │
│    → Flatten → Dropout(0.4) → Dense(128) → Dropout(0.3)      │
│    → Dense(10, Softmax) | Adam(1e-3), batch_size=128         │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ 4. Evaluate & Safe Model Save                                │
│    Test Acc: 99.34% | Loss: 0.0215 | Macro F1: 0.9934        │
│    Validate temp file → digitvision_model.keras + report/    │
└──────────────────────────────┬───────────────────────────────┘
                               │  (10.31 MB saved Keras model)
                               ▼
╔══════════════════════════════════════════════════════════════╗
║     PHASE 2: REAL-TIME STREAMLIT WEB APPLICATION (app.py)    ║
╚══════════════════════════════════════════════════════════════╝
┌──────────────────────────────────────────────────────────────┐
│ 5. Cached Model Startup                                      │
│    @st.cache_resource loads digitvision_model.keras once     │
│    Verifies input (None, 28, 28, 1) → output (None, 10)      │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ 6. User Image Upload & Validation                            │
│    Accepts PNG, JPG, JPEG (≤10 MB, ≥8 px, ≤25M px)           │
│    Rejects empty, corrupted, or blank low-contrast images    │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ 7. MNIST Alignment Preprocessing (preprocess_image)          │
│    EXIF rotate → Flatten alpha → Grayscale → Auto-invert bg  │
│    Noise filter (≤25% max) → Crop → Fit 20×20 on 28×28       │
│    Normalize float32 [0, 1] → Reshape (1, 28, 28, 1)         │
└──────────────────────────────┬───────────────────────────────┘
                               ▼
┌──────────────────────────────────────────────────────────────┐
│ 8. CNN Prediction & Dashboard Output                         │
│    • Predicted Digit Card (0–9)                              │
│    • Confidence Bar (High ≥90% | Medium 60–89% | Low <60%)   │
│    • 0–9 Probability Bar Chart & Expandable 10-Row Table     │
│    • Plain-Language Runner-Up Explanation                    │
└──────────────────────────────────────────────────────────────┘
```

---

## Ordered File Execution Flow

| Order | File / Folder | Role in Workflow |
|---|---|---|
| **1** | `requirements.txt` | Installs pinned Python dependencies (`tensorflow`, `streamlit`, `numpy`, `pillow`, `matplotlib`, `scikit-learn`). |
| **2** | `train_model.py` | Trains the CNN on MNIST, saves metrics/plots to `report/`, and exports `digitvision_model.keras`. |
| **3** | `digitvision_model.keras` | Saved & verified 10-class Keras CNN model (10.31 MB). |
| **4** | `app.py` | Launches the multi-page DigitVision Streamlit web dashboard (`streamlit run app.py`). |
| **5** | `Nitin_S_CNN_Streamlit_Code.py` | Standalone combined single-file version containing both training (`--epochs 8`) and the Streamlit UI. |
| **6** | `report/` & `screenshots/` | Stores `workflow_diagram.png`, evaluation plots, live UI screenshots, and `Nitin_S_CNN_Streamlit_Project_Report.pdf`. |
