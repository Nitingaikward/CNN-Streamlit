"""CNN Image Classification and Streamlit Application
DigitVision – CNN-Based Handwritten Digit Recognition System

Student     : Nitin S.
Institution : UNLOX
Batch       : November 2026
Project Type: Individual Minor Project

This single Python file combines:
  1. Complete CNN dataset loading, architecture, training, evaluation, and safe
     model saving (originally in train_model.py).
  2. Complete DigitVision Streamlit web dashboard with image preprocessing,
     cached model loading, prediction, confidence score, probability chart,
     and error handling (originally in app.py).

Usage:
  - Train & evaluate CNN on MNIST:
        python Nitin_S_CNN_Streamlit_Code.py --epochs 8
  - Launch Streamlit web application:
        streamlit run Nitin_S_CNN_Streamlit_Code.py

Input  : (None, 28, 28, 1) float32 in [0, 1] — white digit on black background.
Output : (None, 10) softmax probabilities for digits 0–9.
"""

import argparse
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")  # headless backend: safe for CLI plots and Streamlit worker threads
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import classification_report, confusion_matrix

# ---------------------------------------------------------------- configuration
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "digitvision_model.keras"
TEMP_PATH = BASE_DIR / "digitvision_model.training.keras"
BACKUP_PATH = BASE_DIR / "digitvision_model.backup.keras"
REPORT_DIR = BASE_DIR / "report"

SEED = 42
BATCH_SIZE = 128
VALIDATION_SIZE = 6000  # taken from the 60,000 training images

APP_TITLE = "DigitVision"
APP_SUBTITLE = "CNN-Based Handwritten Digit Recognition System"
PAGES = ["🏠 Home", "🔍 Digit Recognition", "⚙️ How It Works", "ℹ️ About Project"]

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PIXELS = 25_000_000
MIN_SIDE = 8
MNIST_SIZE = 28
DIGIT_BOX = 20  # MNIST digits are fitted into a 20x20 box inside the 28x28 canvas


# ================================================================
# PART 1: CNN DATASET PREPARATION, ARCHITECTURE, TRAINING & EVAL
# ================================================================
def load_data():
    """MNIST (60,000 train / 10,000 test), normalised to float32 in [0, 1], shape (N, 28, 28, 1)."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = (x_train.astype("float32") / 255.0)[..., np.newaxis]
    x_test = (x_test.astype("float32") / 255.0)[..., np.newaxis]
    print(f"Train: {x_train.shape}  Test: {x_test.shape}  Classes: {len(np.unique(y_train))}")
    return x_train, y_train, x_test, y_test


def make_train_dataset(x, y, augment: bool):
    """Batches for training. Light augmentation (small shifts/rotations/zoom) makes the
    model more tolerant of user-uploaded images; it is applied only while training and is
    NOT part of the saved model, so the architecture stays a plain CNN."""
    ds = tf.data.Dataset.from_tensor_slices((x, y)).shuffle(len(x), seed=SEED).batch(BATCH_SIZE)
    if augment:
        aug = tf.keras.Sequential(
            [
                tf.keras.layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=0.0),
                tf.keras.layers.RandomRotation(0.06, fill_mode="constant", fill_value=0.0),
                tf.keras.layers.RandomZoom(0.1, fill_mode="constant", fill_value=0.0),
            ]
        )
        ds = ds.map(lambda a, b: (aug(a, training=True), b), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model() -> tf.keras.Model:
    return tf.keras.Sequential(
        [
            tf.keras.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(10, activation="softmax"),
        ],
        name="digitvision_cnn",
    )


def plot_history(history, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(axes, ("accuracy", "loss"), ("Accuracy", "Loss")):
        ax.plot(history.history[metric], label="Training")
        ax.plot(history.history[f"val_{metric}"], label="Validation")
        ax.set_title(f"Model {title}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_title("Confusion Matrix (MNIST test set)")
    threshold = cm.max() / 2
    for i in range(10):
        for j in range(10):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[i, j] > threshold else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def validate_saved_model(path: Path, x_sample: np.ndarray) -> None:
    """Raise AssertionError if the saved file is not a usable DigitVision model."""
    assert path.is_file() and path.stat().st_size > 0, "saved model file is missing or empty"
    reloaded = tf.keras.models.load_model(path)
    assert tuple(reloaded.input_shape) == (None, 28, 28, 1), f"bad input shape {reloaded.input_shape}"
    assert tuple(reloaded.output_shape) == (None, 10), f"bad output shape {reloaded.output_shape}"
    probs = np.asarray(reloaded(x_sample[:1], training=False)).reshape(-1)
    assert probs.size == 10, f"expected 10 probabilities, got {probs.size}"
    assert np.all(probs >= 0) and abs(float(probs.sum()) - 1.0) < 1e-3, "outputs are not probabilities"
    print(
        f"Validation OK: size={path.stat().st_size / 1024:.0f} KB, "
        f"input={reloaded.input_shape}, output={reloaded.output_shape}, "
        f"sample probabilities sum={probs.sum():.4f}"
    )


def train_and_evaluate(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train the DigitVision CNN on MNIST.")
    parser.add_argument("--epochs", type=int, default=8, help="training epochs (5-10 recommended)")
    parser.add_argument("--no-augment", action="store_true", help="disable training augmentation")
    args = parser.parse_args(argv)

    tf.keras.utils.set_random_seed(SEED)
    print(f"TensorFlow {tf.__version__}, Keras {tf.keras.__version__}")
    gpus = tf.config.list_physical_devices("GPU")
    print("Training on:", "GPU" if gpus else "CPU")

    x_train, y_train, x_test, y_test = load_data()
    x_val, y_val = x_train[-VALIDATION_SIZE:], y_train[-VALIDATION_SIZE:]
    x_fit, y_fit = x_train[:-VALIDATION_SIZE], y_train[:-VALIDATION_SIZE]
    train_ds = make_train_dataset(x_fit, y_fit, augment=not args.no_augment)
    print(f"Fit: {len(x_fit)}  Validation: {len(x_val)}  Test: {len(x_test)}")

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    history = model.fit(train_ds, epochs=args.epochs, validation_data=(x_val, y_val), verbose=2)

    print("\nPer-epoch results:")
    for i in range(args.epochs):
        h = history.history
        print(
            f"  epoch {i + 1:2d}  acc={h['accuracy'][i]:.4f}  loss={h['loss'][i]:.4f}  "
            f"val_acc={h['val_accuracy'][i]:.4f}  val_loss={h['val_loss'][i]:.4f}"
        )

    # Evaluation on the untouched 10,000-image test set.
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}   Test loss: {test_loss:.4f}")
    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)
    print("\nConfusion matrix:\n", cm)
    print("\nClassification report:\n", report)

    REPORT_DIR.mkdir(exist_ok=True)
    plot_history(history, REPORT_DIR / "training_curves.png")
    plot_confusion(cm, REPORT_DIR / "confusion_matrix.png")
    (REPORT_DIR / "evaluation.txt").write_text(
        f"Test accuracy: {test_acc:.4f}\nTest loss: {test_loss:.4f}\n\n"
        f"Confusion matrix:\n{cm}\n\nClassification report:\n{report}",
        encoding="utf-8",
    )
    print(f"Charts and metrics written to {REPORT_DIR}")

    # Save to a temporary file, validate it, and only then replace the real model.
    model.save(TEMP_PATH)
    try:
        validate_saved_model(TEMP_PATH, x_test)
    except Exception as exc:
        print(
            f"\nERROR: the new model failed validation ({exc}). "
            f"{MODEL_PATH.name} was NOT changed.",
            file=sys.stderr,
        )
        TEMP_PATH.unlink(missing_ok=True)
        return 1

    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 0:
        os.replace(MODEL_PATH, BACKUP_PATH)
        print(f"Previous model kept as {BACKUP_PATH.name}")
    os.replace(TEMP_PATH, MODEL_PATH)
    validate_saved_model(MODEL_PATH, x_test)
    print(f"\nSaved trained model to {MODEL_PATH}")
    return 0


# ================================================================
# PART 2: STREAMLIT WEB APPLICATION (DIGITVISION)
# ================================================================
def resolve_model_path() -> Path:
    """Locate digitvision_model.keras next to this script or inside ./DigitVision/."""
    local = BASE_DIR / "digitvision_model.keras"
    if local.is_file() and local.stat().st_size > 0:
        return local
    nested = BASE_DIR / "DigitVision" / "digitvision_model.keras"
    if nested.is_file() and nested.stat().st_size > 0:
        return nested
    return local


@st.cache_resource(show_spinner="Loading CNN model...")
def load_model(path: Path):
    """Load the trained model once and reuse it across reruns and sessions."""
    return tf.keras.models.load_model(path)


def get_model():
    """Return (model, error_message). Exactly one of them is None."""
    model_path = resolve_model_path()
    if not model_path.is_file():
        return None, (
            f"Model file not found: `{model_path.name}`. Place your trained model "
            f"in `{model_path.parent}` (or run `python {Path(__file__).name}`) and restart the app."
        )
    if model_path.stat().st_size == 0:
        return None, (
            f"`{model_path.name}` is empty. Train and export the model first using "
            f"`python {Path(__file__).name}`."
        )
    try:
        model = load_model(model_path)
    except Exception as exc:  # corrupted file, version mismatch, etc.
        return None, (
            f"Could not load `{model_path.name}`: {exc}. "
            "Make sure the local TensorFlow version matches the one used for training."
        )

    # Check that the model matches what the app feeds it: (28, 28, 1) -> 10 classes.
    in_shape, out_shape = model.input_shape, model.output_shape
    if not (isinstance(in_shape, tuple) and isinstance(out_shape, tuple)):
        return None, f"Unsupported model structure (input {in_shape}, output {out_shape})."
    if tuple(in_shape[1:]) != (28, 28, 1):
        return None, f"Model input shape is {in_shape}; the app expects (None, 28, 28, 1)."
    if out_shape[-1] != 10:
        return None, f"Model output shape is {out_shape}; the app expects 10 classes (None, 10)."
    return model, None


def preprocess_image(data: bytes):
    """Convert uploaded image bytes into a model-ready array.

    Returns (array, None) on success, where array has shape (1, 28, 28, 1),
    dtype float32, values in [0, 1], white digit on black background (MNIST format).
    Returns (None, message) if the image is invalid.
    """
    if not data:
        return None, "The uploaded file is empty."
    if len(data) > MAX_FILE_BYTES:
        return None, "The image is larger than 10 MB. Please upload a smaller file."

    # 1. Read with Pillow and verify it is a real, supported image.
    try:
        with Image.open(io.BytesIO(data)) as probe:
            if probe.format not in ("PNG", "JPEG"):
                return None, "Unsupported image format. Please upload a PNG, JPG or JPEG file."
            probe.verify()
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image)
        image.load()
    except Exception:
        return None, "The file could not be read as an image. It may be corrupted."

    width, height = image.size
    if width * height > MAX_PIXELS:
        return None, "The image resolution is too large. Please upload a smaller image."
    if min(width, height) < MIN_SIDE:
        return None, f"The image is too small ({width}×{height}). Minimum side is {MIN_SIDE} pixels."

    # Flatten transparency onto white so transparent PNGs do not turn black.
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba)

    # 2. Grayscale.
    gray = np.asarray(image.convert("L"), dtype=np.float32)

    # Validate content: reject blank / single-colour images.
    if float(gray.max() - gray.min()) < 30:
        return None, "The image looks blank or has too little contrast. Upload a clear digit image."

    # 6. MNIST format is a light digit on a dark background. Decide from the border
    # pixels (almost always background) and invert dark-on-light images.
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if float(np.median(border)) > 127:
        gray = 255.0 - gray

    # Remove faint background noise, then locate the digit.
    gray = gray - gray.min()
    mask = gray > 0.25 * gray.max()
    if not mask.any():
        return None, "No digit could be detected in the image."
    rows, cols = np.where(mask)
    top, bottom, left, right = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    if (bottom - top) < 2 and (right - left) < 2:
        return None, "No digit could be detected in the image."
    digit = Image.fromarray(gray[top:bottom, left:right].astype(np.uint8))

    # 3. Resize: fit the digit in 20x20 keeping aspect ratio, centre on a 28x28 canvas.
    scale = DIGIT_BOX / max(digit.size)
    new_size = (max(1, round(digit.width * scale)), max(1, round(digit.height * scale)))
    digit = digit.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", (MNIST_SIZE, MNIST_SIZE), 0)
    canvas.paste(digit, ((MNIST_SIZE - new_size[0]) // 2, (MNIST_SIZE - new_size[1]) // 2))

    # 4-5. float32 and normalise to [0, 1]; 7. reshape to (1, 28, 28, 1).
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = array.reshape(1, MNIST_SIZE, MNIST_SIZE, 1)

    # 8. Final sanity check before it reaches the model.
    if array.shape != (1, 28, 28, 1) or not np.isfinite(array).all():
        return None, "Preprocessing failed. Please try a different image."
    return array, None


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def card(title: str, body: str) -> None:
    st.markdown(f'<div class="card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def placeholder(text: str) -> None:
    st.markdown(f'<div class="placeholder">{text}</div>', unsafe_allow_html=True)


def predict(model, model_input: np.ndarray) -> np.ndarray:
    """Run the CNN on a (1, 28, 28, 1) array and return 10 class probabilities."""
    output = np.asarray(model(model_input, training=False), dtype=np.float64).reshape(-1)
    if output.size != 10:
        raise ValueError(f"Model returned {output.size} outputs; expected 10 (digits 0–9).")
    # Models ending in softmax already return probabilities; otherwise convert logits.
    if output.min() < 0 or not np.isclose(output.sum(), 1.0, atol=1e-3):
        exp = np.exp(output - output.max())
        output = exp / exp.sum()
    return output


def confidence_level(conf: float):
    if conf >= 0.90:
        return "High", "#16a34a"
    if conf >= 0.60:
        return "Medium", "#f59e0b"
    return "Low", "#dc2626"


def result_card(digit: int, conf: float) -> None:
    st.markdown(
        f'<div class="result-card"><div class="label">Predicted digit</div>'
        f'<div class="digit">{digit}</div><div class="sub">Confidence {conf:.2%}</div></div>',
        unsafe_allow_html=True,
    )


def confidence_bar(conf: float) -> None:
    level, color = confidence_level(conf)
    st.markdown(
        f'<div class="conf-wrap"><div class="conf-head"><span>Confidence score</span>'
        f'<span>{conf:.2%} <span class="badge" style="background:{color}">{level}</span></span></div>'
        f'<div class="conf-track"><div class="conf-fill" style="width:{conf * 100:.1f}%;'
        f'background:{color}"></div></div></div>',
        unsafe_allow_html=True,
    )


def probability_chart(probs: np.ndarray) -> None:
    """Bar chart of the model's probability for each digit; the winner is highlighted."""
    best = int(np.argmax(probs))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    colors = ["#7c3aed" if i == best else "#a5b4fc" for i in range(10)]
    bars = ax.bar(range(10), probs, color=colors)
    for bar, p in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width() / 2, p + 0.02, f"{p:.1%}", ha="center", fontsize=8)
    ax.set_xticks(range(10))
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Digit")
    ax.set_ylabel("Probability")
    ax.set_title("Class probabilities (digits 0–9)")
    ax.grid(axis="y", alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    st.pyplot(fig)
    plt.close(fig)


def explanation(probs: np.ndarray) -> str:
    """Plain-language explanation built from the actual probabilities."""
    order = np.argsort(probs)[::-1]
    best, second = int(order[0]), int(order[1])
    conf, runner = float(probs[best]), float(probs[second])
    text = (
        f"The CNN assigned the highest probability (**{conf:.2%}**) to the digit **{best}**. "
        f"The next most likely digit is **{second}** at {runner:.2%}, "
        f"a gap of {(conf - runner) * 100:.1f} percentage points. "
    )
    if conf >= 0.90:
        text += "The model is very sure of this result."
    elif conf >= 0.60:
        text += "The model is fairly confident, but the runner-up is not negligible."
    else:
        text += (
            "The model is uncertain. Try a clearer image: a single, centered, thick digit "
            "with good contrast and a plain background."
        )
    return text


def empty_probability_chart() -> None:
    """Draw the digits 0–9 axis with no data (no predictions yet)."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.set_xticks(range(10))
    ax.set_xlim(-0.6, 9.6)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Digit")
    ax.set_ylabel("Probability")
    ax.set_title("Class probabilities (digits 0–9)")
    ax.grid(axis="y", alpha=0.3)
    ax.text(4.5, 0.5, "Awaiting prediction", ha="center", va="center", fontsize=12, alpha=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    st.pyplot(fig)
    plt.close(fig)


def run_streamlit_app() -> None:
    st.set_page_config(page_title=f"{APP_TITLE} – {APP_SUBTITLE}", page_icon="🔢", layout="wide")

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .block-container { padding-top: 2rem; max-width: 1200px; }

        .hero {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #06b6d4 100%);
            color: #fff; padding: 2.2rem 2rem; border-radius: 18px; margin-bottom: 1.5rem;
            box-shadow: 0 10px 30px rgba(79, 70, 229, .25);
        }
        .hero h1 { margin: 0; font-size: 2.2rem; font-weight: 700; color: #fff; }
        .hero p  { margin: .5rem 0 0; font-size: 1.05rem; opacity: .92; }

        .card {
            background: rgba(127, 127, 127, .08); border: 1px solid rgba(127, 127, 127, .25);
            border-radius: 14px; padding: 1.2rem 1.3rem; height: 100%;
        }
        .card h4 { margin: 0 0 .4rem; font-weight: 600; }
        .card p  { margin: 0; opacity: .85; font-size: .95rem; line-height: 1.5; }

        .placeholder {
            border: 2px dashed rgba(127, 127, 127, .45); border-radius: 14px;
            padding: 1.6rem 1rem; text-align: center; opacity: .75;
        }
        .step-num {
            display: inline-block; width: 2rem; height: 2rem; line-height: 2rem; text-align: center;
            border-radius: 50%; background: #4f46e5; color: #fff; font-weight: 600; margin-bottom: .5rem;
        }
        .result-card {
            border-radius: 16px; padding: 1.4rem 1rem; text-align: center; color: #fff;
            background: linear-gradient(135deg, #4f46e5, #7c3aed);
            box-shadow: 0 8px 24px rgba(79, 70, 229, .25);
        }
        .result-card .label { font-size: .85rem; letter-spacing: .08em; text-transform: uppercase; opacity: .85; }
        .result-card .digit { font-size: 5rem; font-weight: 700; line-height: 1.1; }
        .result-card .sub   { font-size: .95rem; opacity: .9; }
        .conf-wrap { margin: .3rem 0 .2rem; }
        .conf-head { display: flex; justify-content: space-between; font-weight: 600; margin-bottom: .35rem; }
        .conf-track { height: 14px; border-radius: 8px; background: rgba(127, 127, 127, .25); overflow: hidden; }
        .conf-fill  { height: 100%; border-radius: 8px; }
        .badge { display: inline-block; padding: .15rem .6rem; border-radius: 999px; font-size: .8rem;
                 font-weight: 600; color: #fff; }
        .side-note { font-size: .85rem; opacity: .8; line-height: 1.5; }
        [data-testid="stSidebar"] { border-right: 1px solid rgba(127, 127, 127, .25); }
        @media (max-width: 768px) {
            .result-card .digit { font-size: 3.6rem; }
            .hero { padding: 1.5rem 1.2rem; }
            .hero h1 { font-size: 1.6rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    model, model_error = get_model()

    def page_home() -> None:
        hero(f"🔢 {APP_TITLE}", APP_SUBTITLE)
        st.subheader("Project Overview")
        st.write(
            "DigitVision recognizes handwritten digits (0–9) from images using a Convolutional "
            "Neural Network (CNN) trained on the MNIST dataset. Upload an image of a digit to "
            "see the predicted class, a confidence score and the probability of each digit."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            card("📤 Upload", "Provide a PNG, JPG or JPEG image containing a single handwritten digit.")
        with c2:
            card("🧠 Recognize", "A CNN trained on MNIST analyses the image and classifies the digit.")
        with c3:
            card("📊 Visualize", "Inspect the prediction, its confidence and the probabilities for 0–9.")
        st.info("Open **Digit Recognition** from the sidebar to get started.")

    def page_recognition() -> None:
        hero("🔍 Digit Recognition", "Upload a handwritten digit image to analyse it.")
        if model_error:
            st.error(model_error)

        left, right = st.columns([1, 1], gap="large")

        with left:
            st.subheader("1. Upload Image")
            uploaded = st.file_uploader(
                "Supported formats: PNG, JPG, JPEG",
                type=["png", "jpg", "jpeg"],
                help="Use a single, centered digit for best results.",
            )
            st.subheader("2. Image Preview")
            model_input = None
            if uploaded is not None:
                model_input, prep_error = preprocess_image(uploaded.getvalue())
                if prep_error:
                    st.error(prep_error)
                else:
                    original = ImageOps.exif_transpose(Image.open(io.BytesIO(uploaded.getvalue())))
                    p1, p2 = st.columns(2)
                    p1.image(original, caption=f"Original ({original.width}×{original.height})")
                    p2.image(
                        model_input[0, :, :, 0],
                        caption="Model input (28×28)",
                        clamp=True,
                        width=140,
                    )
            else:
                placeholder("No image uploaded yet.")

        probs = None
        predict_error = None
        if model_input is not None and model is not None:
            try:
                probs = predict(model, model_input)
            except Exception as exc:
                predict_error = f"Prediction failed: {exc}"

        with right:
            st.subheader("3. Prediction Result")
            if probs is not None:
                result_card(int(np.argmax(probs)), float(probs.max()))
            elif predict_error:
                st.error(predict_error)
            else:
                placeholder("Upload a valid image to see the predicted digit.")

            st.subheader("4. Confidence Score")
            if probs is not None:
                confidence_bar(float(probs.max()))
            else:
                placeholder("Confidence score will appear here.")

            st.subheader("5. Probability Distribution")
            if probs is not None:
                probability_chart(probs)
            else:
                empty_probability_chart()

        if probs is not None:
            st.subheader("6. Prediction Explanation")
            st.info(explanation(probs))
            with st.expander("View all class probabilities"):
                st.dataframe(
                    {"Digit": list(range(10)), "Probability": [f"{p:.4%}" for p in probs]},
                    hide_index=True,
                )

    def page_how_it_works() -> None:
        hero("⚙️ How It Works", "From a raw image to a predicted digit in four steps.")
        steps = [
            ("1", "Upload", "You upload a PNG, JPG or JPEG image of a handwritten digit."),
            ("2", "Preprocess", "The image is converted to grayscale, resized to 28×28 pixels and normalized."),
            ("3", "CNN Inference", "Convolution and pooling layers extract features; dense layers classify them."),
            ("4", "Result", "The app reports the predicted digit, confidence and probabilities for 0–9."),
        ]
        cols = st.columns(len(steps))
        for col, (num, title, body) in zip(cols, steps):
            with col:
                st.markdown(f'<span class="step-num">{num}</span>', unsafe_allow_html=True)
                card(title, body)

    def page_about() -> None:
        hero("ℹ️ About Project", f"{APP_TITLE} – {APP_SUBTITLE}")
        st.write(
            "DigitVision is a deep-learning minor project that classifies handwritten digits "
            "with a CNN trained on the MNIST dataset. The trained model is saved as "
            "`digitvision_model.keras` and served through this Streamlit interface."
        )
        c1, c2 = st.columns(2)
        with c1:
            card("📚 MNIST Dataset", "70,000 grayscale images of handwritten digits (60,000 training, 10,000 test), each 28×28 pixels, labelled 0–9.")
        with c2:
            card("🧠 CNN Technology", "A Convolutional Neural Network uses convolution and pooling layers to learn visual features, followed by dense layers that classify the digit.")
        st.write("")
        c3, c4 = st.columns(2)
        with c3:
            card("🐍 Python & TensorFlow", "The model is built, trained and loaded with TensorFlow/Keras. NumPy and Pillow handle image processing.")
        with c4:
            card("🚀 Streamlit Application", "Streamlit provides this interactive web dashboard for uploading images and viewing predictions, confidence and probabilities.")

    with st.sidebar:
        st.markdown(f"## 🔢 {APP_TITLE}")
        st.caption(APP_SUBTITLE)
        st.divider()
        selection = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()
        if model_error:
            st.error("Model not loaded")
        else:
            st.success("Model loaded")
            st.markdown(
                '<div class="side-note"><b>Model:</b> CNN (Keras)<br>'
                "<b>Dataset:</b> MNIST<br>"
                f"<b>Input shape:</b> {model.input_shape}<br>"
                f"<b>Output shape:</b> {model.output_shape}</div>",
                unsafe_allow_html=True,
            )
        st.divider()
        st.markdown(
            '<div class="side-note"><b>Workflow</b><br>1. Upload image<br>2. Preprocess<br>'
            "3. CNN prediction<br>4. View results</div>",
            unsafe_allow_html=True,
        )

    {
        PAGES[0]: page_home,
        PAGES[1]: page_recognition,
        PAGES[2]: page_how_it_works,
        PAGES[3]: page_about,
    }[selection]()


# ================================================================
# DUAL-MODE ENTRY POINT
# ================================================================
def _is_streamlit_run() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if _is_streamlit_run():
    run_streamlit_app()
elif __name__ == "__main__":
    sys.exit(train_and_evaluate())
