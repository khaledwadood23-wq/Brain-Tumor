"""Shared helpers for the Brain Tumor Classification Streamlit app.

Everything that touches models, images or saved results lives here so that the
pages only deal with layout. Key rules this module follows:

* Each model uses the exact preprocessing it was trained with (see PREPROCESSING
  notes below and the source notebooks/scripts they reference).
* Models are loaded lazily, one at a time, and cached with st.cache_resource.
* Metrics are read from the result files saved by the project. Nothing is
  recomputed or invented here.
* Uploaded images are processed in memory only and never written to disk.
"""

from __future__ import annotations

import importlib.util
import io
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow info logs

# --------------------------------------------------------------------------
# Paths (all relative to the project root, so the app runs on any computer)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"
SAMPLES_DIR = APP_DIR / "assets" / "samples"

CNN_DIR = ROOT / "CNN_DNN_Model"
VGG_DIR = ROOT / "VGG-16" / "VGG16_Transfer_Learning"
SVM_DIR = ROOT / "SVM_Model"
EDA_DIR = CNN_DIR / "results" / "eda"

# --------------------------------------------------------------------------
# Classes: every model was trained with this index order
# (alphabetical: LabelEncoder in the SVM and CNN + DNN, explicit list in VGG16)
# --------------------------------------------------------------------------
CLASS_KEYS = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_LABELS = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No Tumor", "pituitary": "Pituitary"}
CLASS_COLORS = {"Glioma": "#E4572E", "Meningioma": "#F2A541", "No Tumor": "#2BA84A", "Pituitary": "#2E86AB"}

IMG_SIZE = 128
ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png")
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
MAX_UPLOAD_MB = 10

DISCLAIMER = (
    "This application is developed for educational and research purposes only. "
    "It is not a medical diagnostic tool and should not be used to make medical decisions. "
    "Always consult a qualified healthcare professional."
)


class AppError(Exception):
    """An error with a message that is safe and friendly to show to the user."""


class ImageValidationError(AppError):
    pass


class ModelUnavailableError(AppError):
    pass


class PredictionError(AppError):
    pass


# --------------------------------------------------------------------------
# Model registry
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str                 # name shown in the app
    subtitle: str
    color: str
    files: tuple[Path, ...]   # every file needed for prediction
    preprocessing: tuple[str, ...]
    input_shape: str
    output: str
    has_probabilities: bool
    report: Path              # saved test classification report
    confusion_png: Path
    curves_png: Path | None
    history_csv: Path | None
    selection_rule: str | None  # how the notebook picked the saved epoch
    source: str


MODELS: dict[str, ModelSpec] = {
    "tensorflow": ModelSpec(
        key="tensorflow",
        name="TensorFlow Model",
        subtitle="VGG16 transfer learning (fine-tuned)",
        color="#2E86AB",
        files=(VGG_DIR / "models" / "vgg16_finetuned" / "best_model.keras",),
        preprocessing=(
            "Decode with OpenCV in color (`cv2.IMREAD_COLOR`) and convert BGR → RGB",
            "Resize to 128 × 128 with `cv2.INTER_AREA`",
            "Apply `keras.applications.vgg16.preprocess_input` (RGB → BGR, subtract ImageNet channel means)",
        ),
        input_shape="(1, 128, 128, 3) float32",
        output="Softmax probabilities for 4 classes",
        has_probabilities=True,
        report=VGG_DIR / "results" / "vgg16_finetuned" / "classification_report.txt",
        confusion_png=VGG_DIR / "results" / "vgg16_finetuned" / "confusion_matrix.png",
        curves_png=VGG_DIR / "results" / "vgg16_finetuned" / "accuracy_loss.png",
        history_csv=VGG_DIR / "results" / "vgg16_finetuned" / "training_history.csv",
        selection_rule="max_val_accuracy",
        source="VGG-16/VGG16_Transfer_Learning/notebooks/brain_tumor_vgg16_finetune.ipynb",
    ),
    "cnn_dnn": ModelSpec(
        key="cnn_dnn",
        name="CNN + DNN Model",
        subtitle="Convolutional network + dense network, trained from scratch",
        color="#0B7A75",
        files=(CNN_DIR / "models" / "best_model.keras",),
        preprocessing=(
            "Decode with OpenCV in color (`cv2.IMREAD_COLOR`) and convert BGR → RGB",
            "Resize to 128 × 128 with `cv2.INTER_AREA`",
            "Scale pixels to [0, 1] (divide by 255)",
        ),
        input_shape="(1, 128, 128, 3) float32",
        output="Softmax probabilities for 4 classes",
        has_probabilities=True,
        report=CNN_DIR / "results" / "classification_report.txt",
        confusion_png=CNN_DIR / "results" / "confusion_matrix.png",
        curves_png=CNN_DIR / "results" / "accuracy_loss.png",
        history_csv=CNN_DIR / "results" / "cnn_dnn_history.csv",
        selection_rule="min_val_loss",
        source="CNN_DNN_Model/src/brain_tumor.py (preprocess_image)",
    ),
    "svm": ModelSpec(
        key="svm",
        name="SVM Model",
        subtitle="HOG features + Support Vector Machine (RBF kernel)",
        color="#7B4FA0",
        files=(SVM_DIR / "models" / "svm_model.pkl", SVM_DIR / "models" / "scaler.pkl",
               SVM_DIR / "models" / "label_encoder.pkl"),
        preprocessing=(
            "Decode with OpenCV in grayscale (`cv2.IMREAD_GRAYSCALE`)",
            "Resize to 128 × 128 with `cv2.INTER_AREA` and scale to [0, 1]",
            "Extract HOG features: 9 orientations, 8 × 8 cells, 2 × 2 blocks, L2-Hys → 8,100 values",
            "Standardise with the saved `StandardScaler`, predict with the saved `SVC`",
        ),
        input_shape="(1, 8100) HOG feature vector",
        output="Class label only (trained without probability estimates)",
        has_probabilities=False,
        report=SVM_DIR / "results" / "classification_report.txt",
        confusion_png=SVM_DIR / "results" / "confusion_matrix.png",
        curves_png=None,
        history_csv=None,
        selection_rule=None,
        source="SVM_Model/src/brain_tumor/preprocessing.py and features.py",
    ),
}

# Additional saved experiments, shown only on request on the comparison page.
EXPERIMENTS = {
    "CNN + DNN baseline (earlier run)": CNN_DIR / "results" / "baseline_81" / "classification_report.txt",
    "VGG16 frozen (before fine-tuning)": VGG_DIR / "results" / "vgg16" / "classification_report.txt",
    "SVM after hyperparameter tuning (model not saved)": SVM_DIR / "results" / "hyperparameter_tuning_report.txt",
}


def missing_files(spec: ModelSpec) -> list[str]:
    return [str(p.relative_to(ROOT)) for p in spec.files if not p.is_file()]


# --------------------------------------------------------------------------
# Image validation (in memory only)
# --------------------------------------------------------------------------
def validate_image(data: bytes, filename: str) -> None:
    """Raise ImageValidationError with a clear message if the upload is not usable."""
    from PIL import Image, UnidentifiedImageError

    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise ImageValidationError("Unsupported file type. Please upload a JPG, JPEG or PNG image.")
    if not data:
        raise ImageValidationError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ImageValidationError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = image.format
            image.verify()                      # detects truncated / corrupted files
        with Image.open(io.BytesIO(data)) as image:
            image.load()                        # verify() does not decode pixels
            width, height = image.size
    except Image.DecompressionBombError as exc:
        raise ImageValidationError("The image has too many pixels to process safely.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError("The file could not be read as an image. It may be corrupted.") from exc
    if image_format not in ALLOWED_PIL_FORMATS:
        raise ImageValidationError(
            f"The file content is {image_format or 'unknown'}, not JPG or PNG. Please upload a JPG, JPEG or PNG image.")
    if min(width, height) < 16:
        raise ImageValidationError("The image is too small to analyse (minimum 16 × 16 pixels).")
    if _decode(data, color=True) is None:
        raise ImageValidationError("OpenCV, which the models were trained with, cannot decode this image.")


def _decode(data: bytes, color: bool):
    import cv2

    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    return cv2.imdecode(np.frombuffer(data, np.uint8), flag)


# --------------------------------------------------------------------------
# Preprocessing: one function per model, matching its training code
# --------------------------------------------------------------------------
def _rgb_128(data: bytes) -> np.ndarray:
    """cv2.imdecode(IMREAD_COLOR) -> RGB -> 128x128 INTER_AREA (uint8).

    Same steps as preprocess_image() in CNN_DNN_Model/src/brain_tumor.py and
    read_image() in the VGG16 notebooks.
    """
    import cv2

    image = _decode(data, color=True)
    if image is None:
        raise PredictionError("The image could not be decoded.")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def preprocess_cnn_dnn(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Returns (model input batch, preview image)."""
    rgb = _rgb_128(data)
    batch = (rgb.astype("float32") / 255.0)[None, ...]
    return batch, rgb


def preprocess_vgg16(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    from keras.applications.vgg16 import preprocess_input

    rgb = _rgb_128(data)
    batch = preprocess_input(rgb.astype("float32")[None, ...])
    return batch, rgb


@st.cache_resource(show_spinner=False)
def _svm_source_modules():
    """Import the SVM project's own preprocessing and HOG code (SVM_Model/src)."""
    modules = {}
    for name in ("preprocessing", "features"):
        path = SVM_DIR / "src" / "brain_tumor" / f"{name}.py"
        if not path.is_file():
            raise ModelUnavailableError(f"Missing SVM source file: {path.relative_to(ROOT)}")
        spec = importlib.util.spec_from_file_location(f"svm_brain_tumor_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[name] = module
    return modules


def preprocess_svm(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Grayscale -> preprocess_image() -> extract_dataset_features() (float32 HOG)."""
    modules = _svm_source_modules()
    gray = _decode(data, color=False)
    if gray is None:
        raise PredictionError("The image could not be decoded.")
    image = modules["preprocessing"].preprocess_image(gray, size=(IMG_SIZE, IMG_SIZE))
    features = modules["features"].extract_dataset_features(np.array([image]))
    return features, image


def hog_visualisation(image: np.ndarray) -> np.ndarray:
    """HOG picture for display only (same parameters as the SVM features)."""
    from skimage import exposure
    from skimage.feature import hog

    _, hog_image = hog(image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                       block_norm="L2-Hys", visualize=True, feature_vector=True)
    return exposure.rescale_intensity(hog_image, in_range="image", out_range=(0, 1))


# --------------------------------------------------------------------------
# Model loading (lazy + cached)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False, max_entries=4)
def _load_keras(path: str):
    try:
        import keras
    except ImportError as exc:
        raise ModelUnavailableError("TensorFlow/Keras is not installed. Run: pip install -r requirements.txt") from exc
    return keras.models.load_model(path, compile=False)


@st.cache_resource(show_spinner=False)
def _load_svm(model_path: str, scaler_path: str, encoder_path: str):
    import joblib

    return {"svm": joblib.load(model_path), "scaler": joblib.load(scaler_path), "encoder": joblib.load(encoder_path)}


def load_model(key: str):
    spec = MODELS[key]
    missing = missing_files(spec)
    if missing:
        raise ModelUnavailableError(
            "The model files are missing: " + ", ".join(missing)
            + ". If you cloned the repository, run `git lfs pull` to download large files.")
    try:
        if key == "svm":
            return _load_svm(*(str(p) for p in spec.files))
        return _load_keras(str(spec.files[0]))
    except AppError:
        raise
    except Exception as exc:  # corrupted file, version mismatch, out of memory ...
        raise ModelUnavailableError(f"{spec.name} could not be loaded ({type(exc).__name__}: {exc}).") from exc


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
@dataclass
class Prediction:
    model_key: str
    label: str                        # display label, e.g. "No Tumor"
    probabilities: dict[str, float] | None
    preview: np.ndarray               # what the model sees (128 x 128)

    @property
    def confidence(self) -> float | None:
        return None if self.probabilities is None else self.probabilities[self.label]


def predict(key: str, data: bytes) -> Prediction:
    model = load_model(key)
    try:
        if key == "svm":
            features, preview = preprocess_svm(data)
            scaled = model["scaler"].transform(features)
            index = model["svm"].predict(scaled)
            label_key = str(model["encoder"].inverse_transform(index)[0])
            return Prediction(key, CLASS_LABELS[label_key], None, preview)

        batch, preview = (preprocess_vgg16 if key == "tensorflow" else preprocess_cnn_dnn)(data)
        expected = tuple(model.input_shape[1:])
        if tuple(batch.shape[1:]) != expected:
            raise PredictionError(f"Input shape {batch.shape[1:]} does not match the model's {expected}.")
        scores = np.asarray(model.predict(batch, verbose=0)[0], dtype="float64")
        probabilities = {CLASS_LABELS[k]: float(s) for k, s in zip(CLASS_KEYS, scores)}
        label = CLASS_LABELS[CLASS_KEYS[int(scores.argmax())]]
        return Prediction(key, label, probabilities, preview)
    except AppError:
        raise
    except Exception as exc:
        raise PredictionError(f"Prediction failed ({type(exc).__name__}: {exc}).") from exc


def svm_probability_support() -> bool | None:
    """True/False from the saved SVC (probability=...), None if it cannot be loaded."""
    try:
        return bool(getattr(load_model("svm")["svm"], "probability", False))
    except AppError:
        return None


# --------------------------------------------------------------------------
# Saved evaluation results (parsed from the project's report files)
# --------------------------------------------------------------------------
_ROW = re.compile(r"^\s*(?P<name>[A-Za-z][A-Za-z ]*?)\s+(?P<p>\d\.\d+)\s+(?P<r>\d\.\d+)\s+(?P<f>\d\.\d+)\s+(?P<s>\d+)\s*$")
_ACC_ROW = re.compile(r"^\s*accuracy\s+(?P<a>\d\.\d+)\s+(?P<s>\d+)\s*$")
_ACC_LINE = re.compile(r"^\s*(?:test\s+)?accuracy\s*:\s*(?P<v>\d+(?:\.\d+)?)\s*(?P<pct>%)?\s*$", re.I)
_CM_ROW = re.compile(r"^\s*(?P<name>Glioma|Meningioma|No Tumor|Pituitary)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
_NAME = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No Tumor", "no tumor": "No Tumor",
         "pituitary": "Pituitary"}


def _decimals(text: str) -> int:
    return len(text.split(".")[1]) if "." in text else 0


@st.cache_data(show_spinner=False)
def read_report(path: str) -> dict | None:
    """Parse a saved classification report. Returns None if the file is missing."""
    file = Path(path)
    if not file.is_file():
        return None
    text = file.read_text(encoding="utf-8", errors="replace")
    per_class, macro, accuracy, accuracy_decimals, support, matrix = [], None, None, 4, None, []
    for line in text.splitlines():
        if (m := _ACC_LINE.match(line)) and accuracy is None:
            value = float(m["v"]) / (100 if m["pct"] else 1)
            accuracy, accuracy_decimals = value, _decimals(m["v"]) + (2 if m["pct"] else 0)
        elif m := _ACC_ROW.match(line):
            support = int(m["s"])
            if accuracy is None:
                accuracy, accuracy_decimals = float(m["a"]), _decimals(m["a"])
        elif m := _ROW.match(line):
            name = m["name"].strip()
            row = {"Class": _NAME.get(name.lower(), name), "Precision": float(m["p"]), "Recall": float(m["r"]),
                   "F1-score": float(m["f"]), "Support": int(m["s"])}
            if name.lower() == "macro avg":
                macro = row | {"decimals": _decimals(m["p"])}
            elif name.lower() != "weighted avg" and len(per_class) < 4:
                per_class.append(row)
        elif m := _CM_ROW.match(line):
            matrix.append([int(m[i]) for i in range(2, 6)])
    if accuracy is None or macro is None:
        return None
    return {
        "accuracy": accuracy, "accuracy_decimals": accuracy_decimals,
        "precision": macro["Precision"], "recall": macro["Recall"], "f1": macro["F1-score"],
        "metric_decimals": macro["decimals"], "support": support,
        "per_class": pd.DataFrame(per_class),
        "confusion": pd.DataFrame(matrix, index=list(CLASS_LABELS.values()), columns=list(CLASS_LABELS.values()))
        if len(matrix) == 4 else None,
        "text": text,
    }


def fmt_pct(value: float | None, decimals_in_source: int = 4) -> str:
    """Format a 0-1 metric as % without adding precision the source does not have."""
    if value is None:
        return "—"
    return f"{value * 100:.{max(decimals_in_source - 2, 0)}f}%"


@st.cache_data(show_spinner=False)
def read_history(path: str | None) -> pd.DataFrame | None:
    if not path or not Path(path).is_file():
        return None
    return pd.read_csv(path, index_col="epoch")


def selected_validation(spec: ModelSpec) -> dict | None:
    """Validation result of the saved epoch, using the notebook's own selection rule."""
    history = read_history(str(spec.history_csv) if spec.history_csv else None)
    if history is None or spec.selection_rule is None:
        return None
    if spec.selection_rule == "min_val_loss":
        epoch, rule = history["val_loss"].idxmin(), "lowest validation loss (ModelCheckpoint)"
    else:
        epoch, rule = history["val_accuracy"].idxmax(), "highest validation accuracy"
    return {"epoch": int(epoch), "val_accuracy": float(history.loc[epoch, "val_accuracy"]),
            "val_loss": float(history.loc[epoch, "val_loss"]), "rule": rule, "epochs": int(history.index.max())}


@st.cache_data(show_spinner=False)
def training_time(key: str) -> str | None:
    """Training time as recorded by the project, or None if it was never recorded."""
    if key == "cnn_dnn":
        log = CNN_DIR / "results" / "run_log.txt"
        if log.is_file():
            raw = log.read_bytes()
            text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", "replace")
            if m := re.search(r"Training time:\s*([\d.]+)\s*minutes", text):
                return f"{m[1]} min (fitting, CPU)"
    if key == "tensorflow":
        timing = VGG_DIR / "results" / "vgg16_finetuned" / "timing.txt"
        if timing.is_file():
            values = dict(re.findall(r"^(.+?)\s*\(s\):\s*([\d.]+)", timing.read_text(encoding="utf-8"), re.M))
            if values:
                return " + ".join(f"{v} s {k.lower()}" for k, v in values.items())
    return None


def test_set_note(report: dict | None) -> str:
    if not report or not report.get("support"):
        return "—"
    return "1,584 (duplicates removed)" if report["support"] == 1584 else f"{report['support']:,} (full Testing folder)"


def sample_images() -> dict[str, Path]:
    if not SAMPLES_DIR.is_dir():
        return {}
    samples = {}
    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and "__" in path.stem:
            class_key, original_name = path.name.split("__", 1)
            samples[f"{CLASS_LABELS.get(class_key, class_key)} ({original_name})"] = path
    return samples


# --------------------------------------------------------------------------
# Shared look and feel
# --------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {background: linear-gradient(120deg, #0F2A3D 0%, #0B5C6B 55%, #0B7A75 100%);
       color: #FFFFFF; padding: 2.2rem 2.4rem; border-radius: 18px; margin-bottom: 1.6rem;
       box-shadow: 0 10px 30px rgba(15, 42, 61, 0.18);}
.hero h1 {color: #FFFFFF; font-size: 2.1rem; margin: 0 0 .4rem 0; line-height: 1.2;}
.hero p {color: #D7EEF0; font-size: 1.05rem; margin: 0;}
.hero .tag {display: inline-block; background: rgba(255,255,255,.14); color: #FFFFFF; border-radius: 999px;
            padding: .2rem .75rem; font-size: .78rem; margin-bottom: .9rem; letter-spacing: .04em;}
.card {background: #FFFFFF; border: 1px solid #DCE7EE; border-radius: 14px; padding: 1.1rem 1.2rem;
       box-shadow: 0 2px 10px rgba(15, 42, 61, 0.05); height: 100%;}
.card .label {color: #5B7083; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; margin: 0;}
.card .value {color: #0F2A3D; font-size: 1.9rem; font-weight: 700; margin: .15rem 0 .1rem 0;}
.card .note {color: #5B7083; font-size: .85rem; margin: 0;}
.card.accent {border-top: 4px solid var(--accent, #0B7A75);}
.best {display: inline-block; background: #E3F4EA; color: #1E7B3C; border-radius: 999px; padding: .1rem .6rem;
       font-size: .75rem; font-weight: 600; margin-left: .3rem;}
.result {border-radius: 14px; padding: 1.2rem 1.3rem; background: #FFFFFF; border: 1px solid #DCE7EE;
         border-left: 6px solid var(--accent, #0B7A75);}
.result .label {color: #5B7083; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; margin: 0;}
.result .value {font-size: 2rem; font-weight: 700; color: #0F2A3D; margin: .1rem 0;}
.disclaimer {background: #FFF7E6; border: 1px solid #F5D9A6; color: #6B4E16; border-radius: 12px;
             padding: .8rem 1rem; font-size: .85rem;}
.small-muted {color: #5B7083; font-size: .85rem;}
</style>
"""


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str, tag: str | None = None) -> None:
    tag_html = f'<span class="tag">{tag}</span><br>' if tag else ""
    st.markdown(f'<div class="hero">{tag_html}<h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, note: str = "", accent: str | None = None, best: bool = False) -> None:
    style = f' style="--accent:{accent}"' if accent else ""
    badge = '<span class="best">Best</span>' if best else ""
    st.markdown(f'<div class="card{" accent" if accent else ""}"{style}><p class="label">{label}{badge}</p>'
                f'<p class="value">{value}</p><p class="note">{note}</p></div>', unsafe_allow_html=True)


def disclaimer_box() -> None:
    st.markdown(f'<div class="disclaimer"><strong>Medical disclaimer.</strong> {DISCLAIMER}</div>',
                unsafe_allow_html=True)
