"""Train the DigitVision CNN on MNIST and save it as digitvision_model.keras.

Usage (from the DigitVision folder, with the project's virtual environment active):

    python train_model.py              # 8 epochs
    python train_model.py --epochs 10

The model is first saved to a temporary file, reloaded and validated, and only then
moved over digitvision_model.keras. A previous non-empty model is kept as
digitvision_model.backup.keras.

Input  : (None, 28, 28, 1) float32 in [0, 1]  - white digit on black background,
         exactly what preprocess_image() in app.py produces.
Output : (None, 10) softmax probabilities for digits 0-9.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")  # no display needed; figures are written to files
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "digitvision_model.keras"
TEMP_PATH = BASE_DIR / "digitvision_model.training.keras"
BACKUP_PATH = BASE_DIR / "digitvision_model.backup.keras"
REPORT_DIR = BASE_DIR / "report"

SEED = 42
BATCH_SIZE = 128
VALIDATION_SIZE = 6000  # taken from the 60,000 training images


# ---------------------------------------------------------------- data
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


# ---------------------------------------------------------------- model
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


# ---------------------------------------------------------------- reporting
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
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > threshold else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- validation
def validate_saved_model(path: Path, x_sample: np.ndarray) -> None:
    """Raise AssertionError if the saved file is not a usable DigitVision model."""
    assert path.is_file() and path.stat().st_size > 0, "saved model file is missing or empty"
    reloaded = tf.keras.models.load_model(path)
    assert tuple(reloaded.input_shape) == (None, 28, 28, 1), f"bad input shape {reloaded.input_shape}"
    assert tuple(reloaded.output_shape) == (None, 10), f"bad output shape {reloaded.output_shape}"
    probs = np.asarray(reloaded(x_sample[:1], training=False)).reshape(-1)
    assert probs.size == 10, f"expected 10 probabilities, got {probs.size}"
    assert np.all(probs >= 0) and abs(float(probs.sum()) - 1.0) < 1e-3, "outputs are not probabilities"
    print(f"Validation OK: size={path.stat().st_size / 1024:.0f} KB, "
          f"input={reloaded.input_shape}, output={reloaded.output_shape}, "
          f"sample probabilities sum={probs.sum():.4f}")


# ---------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description="Train the DigitVision CNN on MNIST.")
    parser.add_argument("--epochs", type=int, default=8, help="training epochs (5-10 recommended)")
    parser.add_argument("--no-augment", action="store_true", help="disable training augmentation")
    args = parser.parse_args()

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
        print(f"  epoch {i + 1:2d}  acc={h['accuracy'][i]:.4f}  loss={h['loss'][i]:.4f}  "
              f"val_acc={h['val_accuracy'][i]:.4f}  val_loss={h['val_loss'][i]:.4f}")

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
        print(f"\nERROR: the new model failed validation ({exc}). "
              f"{MODEL_PATH.name} was NOT changed.", file=sys.stderr)
        TEMP_PATH.unlink(missing_ok=True)
        return 1

    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size > 0:
        os.replace(MODEL_PATH, BACKUP_PATH)
        print(f"Previous model kept as {BACKUP_PATH.name}")
    os.replace(TEMP_PATH, MODEL_PATH)
    validate_saved_model(MODEL_PATH, x_test)
    print(f"\nSaved trained model to {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
