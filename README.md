# CNN Image Classification and Streamlit Application — DigitVision

**DigitVision – CNN-Based Handwritten Digit Recognition System**  
**Student:** Nitin S. | **Batch:** November 2026 | **Institution:** UNLOX | **Project Type:** Individual Minor Project | **Submission Date:** 23 December 2026

---

## Abstract
DigitVision is an end-to-end deep-learning project that recognizes handwritten digits (0–9). A Convolutional Neural Network (CNN) is trained on the MNIST dataset using TensorFlow/Keras and deployed through an interactive Streamlit web dashboard. Users upload a PNG, JPG, or JPEG image of a single handwritten digit; the application validates and preprocesses it into MNIST format, runs the CNN, and displays the predicted digit, confidence score, probability distribution across all 10 classes, and a plain-language explanation. The trained model achieved **99.34% test accuracy** (loss **0.0215**, macro F1 **0.9934**) on the 10,000-image MNIST test set.

## Problem Statement
Handwritten digits vary widely in stroke style, thickness, slant, size, and background. User-supplied images also differ from MNIST's clean, centered, white-on-black `28×28` format. DigitVision solves this with a learned CNN classifier paired with an inference preprocessing pipeline and an accessible web UI.

## Objectives
- Train and evaluate a CNN on MNIST (0–9) using accuracy, loss, confusion matrix, and per-class precision/recall/F1.
- Align uploaded images (color, white background, transparent PNGs, uneven margins) to MNIST `(1, 28, 28, 1)` format.
- Deploy the saved model (`digitvision_model.keras`) in a responsive multi-page Streamlit dashboard with cached loading.
- Handle invalid image uploads and missing/incompatible model files gracefully with clear error messages.

## Technologies Used
| Technology | Version | Purpose |
|---|---|---|
| Python | 3.14 | Programming language |
| TensorFlow / Keras | 2.22.1 / 3.16.0 | CNN building, training, saving, and loading |
| Streamlit | 1.69.0 | Interactive multi-page web application |
| NumPy | 2.5.5 | Numerical array handling |
| Pillow | 13.0.0 | Image validation, conversion, cropping, and resizing |
| Matplotlib | 3.11.2 | Probability bar chart, training curves, and confusion matrix |
| scikit-learn | 1.10.0 | Confusion matrix and classification report |

## Dataset
- **Dataset:** MNIST Handwritten Digit Dataset (`tf.keras.datasets.mnist`)
- **Samples:** 70,000 grayscale images (`28×28×1`, white digit on black background), 10 digit classes (`0–9`)
- **Split Used:** 54,000 fit / 6,000 validation (from the 60,000 training set) / 10,000 test

## CNN Architecture (`digitvision_cnn`)
Input `(28, 28, 1)` → output 10 softmax probabilities (**896,906 trainable parameters**; 2,690,720 total saved params incl. Adam optimizer state in the 10.31 MB `.keras` file).

| # | Layer | Output Shape | Parameters |
|---|---|---|---|
| 1 | Conv2D 32, 3×3, ReLU, same | `(None, 28, 28, 32)` | 320 |
| 2 | MaxPooling2D 2×2 | `(None, 14, 14, 32)` | 0 |
| 3 | Conv2D 64, 3×3, ReLU, same | `(None, 14, 14, 64)` | 18,496 |
| 4 | MaxPooling2D 2×2 | `(None, 7, 7, 64)` | 0 |
| 5 | Conv2D 128, 3×3, ReLU, same | `(None, 7, 7, 128)` | 73,856 |
| 6 | Flatten | `(None, 6272)` | 0 |
| 7 | Dropout 0.4 | `(None, 6272)` | 0 |
| 8 | Dense 128, ReLU | `(None, 128)` | 802,944 |
| 9 | Dropout 0.3 | `(None, 128)` | 0 |
| 10 | Dense 10, Softmax | `(None, 10)` | 1,290 |

## Image Preprocessing (`preprocess_image()` in `app.py`)
1. Validate file is readable PNG/JPEG (≤ 10 MB, ≤ 25M pixels, each side ≥ 8 px).
2. Apply EXIF rotation and flatten transparent PNGs onto a white background.
3. Convert to grayscale and reject blank/low-contrast images (intensity range < 30).
4. Check median border pixel brightness and invert dark-on-light images to white-on-black MNIST format.
5. Threshold faint background noise (≤ 25% of max intensity) and crop to the digit bounding box.
6. Scale the digit to fit inside `20×20` (preserving aspect ratio) and center on a `28×28` black canvas.
7. Cast to `float32`, normalize to `[0, 1]`, and reshape to `(1, 28, 28, 1)`.

## Model Training Procedure (`train_model.py`)
- Optimizer: `Adam(learning_rate=1e-3)` | Loss: `sparse_categorical_crossentropy` | Batch size: `128` | Epochs: `8` (CPU).
- Training-only augmentation: `RandomTranslation(±8%)`, `RandomRotation(0.06 ≈ ±21.6°)`, `RandomZoom(±10%)` (not saved inside the model).
- Safe save workflow: saves to a temporary `.keras` file, reloads and verifies input/output shapes and probability sum, and only then replaces `digitvision_model.keras`.

## Evaluation Results (Measured)
| Metric | Value |
|---|---|
| Test accuracy (10,000 images) | **99.34%** (9,934 correct / 66 misclassified) |
| Test loss | **0.0215** |
| Macro Precision / Recall / F1 | **0.9933 / 0.9934 / 0.9934** |
| Final validation accuracy (Epoch 8) | **99.42%** (val loss `0.0250`) |
| Final training accuracy (Epoch 8, w/ augmentation & dropout) | **98.05%** (loss `0.0617`) |
| End-to-end check (`preprocess_image()` + model on 500 `280×280` PNGs) | **99.4%** (497 / 500) |
| Automated Streamlit `AppTest` PNG uploads | **40 / 40** correct + invalid-input checks passed |

> Note: All measured accuracies are based on MNIST (or MNIST digits re-rendered as PNGs). Unconstrained real-world camera photos were not benchmarked and may achieve lower accuracy without additional real-world training data.

### Project Visuals & Live Application
| Training & Validation Curves | Confusion Matrix |
|---|---|
| ![Training Curves](report/training_curves.png) | ![Confusion Matrix](report/confusion_matrix.png) |

| Live Home Dashboard | Live Digit Recognition Page |
|---|---|
| ![App Home](screenshots/app_home.png) | ![App Recognition](screenshots/app_recognition.png) |

**Sample Test Predictions (Correct vs. Misclassified):**  
![Sample Predictions](report/sample_predictions.png)

**Measured End-to-End Inference Pipeline Output (`sample_digit_7.png` → predicted `7` at `100.00%` / `99.9997%`):**  
![Sample App Output](report/sample_app_output.png)

## Project Report
The formatted 6-page UNLOX academic report is available at [`Nitin_S_CNN_Streamlit_Project_Report.pdf`](Nitin_S_CNN_Streamlit_Project_Report.pdf) (also inside [`report/Nitin_S_CNN_Streamlit_Project_Report.pdf`](report/Nitin_S_CNN_Streamlit_Project_Report.pdf)).

## Repository Structure
```text
CNN-MSDT/
├── app.py                                   # Streamlit web application
├── train_model.py                           # MNIST CNN training & evaluation script
├── Nitin_S_CNN_Streamlit_Code.py            # Combined single-file training + Streamlit app
├── digitvision_model.keras                  # Trained CNN model (10.31 MB)
├── requirements.txt                         # Pinned Python dependencies
├── README.md                                # Repository documentation
├── .gitignore                               # Git ignore rules
├── Nitin_S_CNN_Streamlit_Project_Report.pdf # Final 6-page UNLOX PDF project report
├── report/
│   ├── Nitin_S_CNN_Streamlit_Project_Report.pdf
│   ├── DigitVision_Project_Report.md
│   ├── evaluation.txt
│   ├── model_summary.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── sample_predictions.png
│   └── sample_app_output.png
└── screenshots/
    ├── app_home.png
    └── app_recognition.png
```

## Setup and How to Run
```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

- **Run Streamlit App (modular):**
  ```bash
  streamlit run app.py
  ```
- **Retrain the CNN Model (CPU, ~3–4 minutes for 8 epochs):**
  ```bash
  python train_model.py --epochs 8
  ```
- **Run Combined Single-File Version:**
  ```bash
  python Nitin_S_CNN_Streamlit_Code.py --epochs 8
  streamlit run Nitin_S_CNN_Streamlit_Code.py
  ```

Open `http://localhost:8501`, select **Digit Recognition** from the sidebar, and upload a PNG, JPG, or JPEG image of a single handwritten digit.

## Future Enhancements
- Interactive draw-on-canvas pad for direct sketching.
- Multi-digit segmentation and recognition.
- Center-of-mass alignment and fine-tuning on real-world camera photos.
- Cloud deployment and TensorFlow Lite conversion for mobile devices.
