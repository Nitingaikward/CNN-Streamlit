"""DigitVision – CNN-Based Handwritten Digit Recognition System (Streamlit UI).

The trained CNN is loaded, uploaded images are preprocessed into MNIST format,
and the model's real predictions are displayed.
"""

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: Streamlit renders figures in a worker thread
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_PATH = Path(__file__).resolve().parent / "digitvision_model.keras"
APP_TITLE = "DigitVision"
APP_SUBTITLE = "CNN-Based Handwritten Digit Recognition System"
PAGES = ["🏠 Home", "🔍 Digit Recognition", "⚙️ How It Works", "ℹ️ About Project"]

st.set_page_config(page_title=f"{APP_TITLE} – {APP_SUBTITLE}", page_icon="🔢", layout="wide")

# ---------------------------------------------------------------- styling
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


# ---------------------------------------------------------------- model
@st.cache_resource(show_spinner="Loading CNN model...")
def load_model():
    """Load the trained model once and reuse it across reruns and sessions."""
    return tf.keras.models.load_model(MODEL_PATH)


def get_model():
    """Return (model, error_message). Exactly one of them is None."""
    if not MODEL_PATH.is_file():
        return None, (
            f"Model file not found: `{MODEL_PATH.name}`. Place your trained model "
            f"in the project root folder (`{MODEL_PATH.parent}`) and restart the app."
        )
    if MODEL_PATH.stat().st_size == 0:
        return None, (
            f"`{MODEL_PATH.name}` is empty. Replace it with the model trained and "
            "exported from Google Colab."
        )
    try:
        model = load_model()
    except Exception as exc:  # corrupted file, version mismatch, etc.
        return None, (
            f"Could not load `{MODEL_PATH.name}`: {exc}. "
            "Make sure the local TensorFlow version matches the one used in Colab."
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


MODEL, MODEL_ERROR = get_model()


# ---------------------------------------------------------------- preprocessing
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PIXELS = 25_000_000
MIN_SIDE = 8
MNIST_SIZE = 28
DIGIT_BOX = 20  # MNIST digits are fitted into a 20x20 box inside the 28x28 canvas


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


# ---------------------------------------------------------------- helpers
def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def card(title: str, body: str) -> None:
    st.markdown(f'<div class="card"><h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def placeholder(text: str) -> None:
    st.markdown(f'<div class="placeholder">{text}</div>', unsafe_allow_html=True)


def predict(model_input: np.ndarray) -> np.ndarray:
    """Run the CNN on a (1, 28, 28, 1) array and return 10 class probabilities."""
    output = np.asarray(MODEL(model_input, training=False), dtype=np.float64).reshape(-1)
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


# ---------------------------------------------------------------- pages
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
    if MODEL_ERROR:
        st.error(MODEL_ERROR)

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
    if model_input is not None and MODEL is not None:
        try:
            probs = predict(model_input)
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
        "DigitVision is a simple deep-learning project that classifies handwritten digits "
        "with a CNN trained on the MNIST dataset in Google Colab. The trained model is "
        "saved as `digitvision_model.keras` and served through this Streamlit interface."
    )
    c1, c2 = st.columns(2)
    with c1:
        card("📚 MNIST Dataset", "70,000 grayscale images of handwritten digits (60,000 training, 10,000 test), each 28×28 pixels, labelled 0–9.")
    with c2:
        card("🧠 CNN Technology", "A Convolutional Neural Network uses convolution and pooling layers to learn visual features, followed by dense layers that classify the digit.")
    st.write("")
    c3, c4 = st.columns(2)
    with c3:
        card("🐍 Python & TensorFlow", "The model is built, trained (in Google Colab) and loaded with TensorFlow/Keras. NumPy and Pillow handle image processing.")
    with c4:
        card("🚀 Streamlit Application", "Streamlit provides this interactive web dashboard for uploading images and viewing predictions, confidence and probabilities.")


# ---------------------------------------------------------------- navigation
with st.sidebar:
    st.markdown(f"## 🔢 {APP_TITLE}")
    st.caption(APP_SUBTITLE)
    st.divider()
    selection = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    if MODEL_ERROR:
        st.error("Model not loaded")
    else:
        st.success("Model loaded")
        st.markdown(
            '<div class="side-note"><b>Model:</b> CNN (Keras)<br>'
            "<b>Dataset:</b> MNIST<br>"
            f"<b>Input shape:</b> {MODEL.input_shape}<br>"
            f"<b>Output shape:</b> {MODEL.output_shape}</div>",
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
