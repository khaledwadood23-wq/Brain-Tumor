"""
=====================================================================
  Brain Tumor Classification Using a CNN and a Dense Neural Network
=====================================================================
University project - Machine Learning & Neural Networks

Goal    : Classify brain MRI images into 4 classes:
          Glioma, Meningioma, Pituitary, No Tumor
Library : TensorFlow / Keras

How to run (from inside the CNN_DNN_Model folder):
    python src/brain_tumor.py                    -> full pipeline
    python src/brain_tumor.py path/to/my_mri.jpg -> run and predict your image

DISCLAIMER: This is an EDUCATIONAL project only.
            It is NOT a clinical diagnostic system and must never be
            used to make medical decisions.
"""

# =====================================================================
# SECTION 1: IMPORT LIBRARIES
# =====================================================================
import os
import sys
import random
import time
import hashlib  # built into Python - used only to detect duplicate files

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # hide TensorFlow info messages

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save plots as image files (no pop-up windows)
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("TensorFlow version:", tf.__version__)


# =====================================================================
# SECTION 2: PROJECT SETTINGS AND PATHS
# =====================================================================
# All paths are relative to this file, so the script works no matter
# which folder VS Code is opened in.
# This file is in CNN_DNN_Model/src; BASE_DIR is CNN_DNN_Model and the
# dataset is shared by all models in <project root>/data/raw.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(os.path.dirname(BASE_DIR), "data", "raw")
TRAIN_DIR = os.path.join(DATASET_DIR, "Training")
TEST_DIR = os.path.join(DATASET_DIR, "Testing")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
EDA_DIR = os.path.join(RESULTS_DIR, "eda")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.keras")

IMG_SIZE = 128          # every image is resized to 128 x 128
BATCH_SIZE = 64         # number of images the model sees per update step
EPOCHS = 28             # maximum epochs (EarlyStopping can stop earlier)
VALIDATION_SIZE = 0.2   # 20% of the training folder becomes validation data
RANDOM_SEED = 42        # makes the results reproducible

# Reuse the saved model when available. Set to True to train from scratch.
TRAIN_MODEL = not os.path.isfile(MODEL_PATH)

# Path of a NEW MRI image to classify (Section 10).
# Leave it empty ("") to use a random image from the testing set as an example.
# You can also pass the path on the command line: python brain_tumor.py my_image.jpg
NEW_IMAGE_PATH = ""
if len(sys.argv) > 1:
    NEW_IMAGE_PATH = sys.argv[1]

# Folder names used by the dataset, and nicer names for plots
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
DISPLAY_NAMES = {"glioma": "Glioma", "meningioma": "Meningioma",
                 "notumor": "No Tumor", "pituitary": "Pituitary"}
VALID_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]

# Fix all random seeds (Python, NumPy and TensorFlow) for reproducibility
keras.utils.set_random_seed(RANDOM_SEED)

# Create the results folders if they do not exist yet
os.makedirs(EDA_DIR, exist_ok=True)

# ---- Check that the dataset exists before doing anything else ----
if not os.path.isdir(TRAIN_DIR) or not os.path.isdir(TEST_DIR):
    print("\nERROR: Dataset folders not found!")
    print("Expected:", TRAIN_DIR)
    print("     and:", TEST_DIR)
    print("""
How to get the dataset:
  1. Download the "Brain Tumor MRI Dataset" (Masoud Nickparvar) from Kaggle:
     https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
  2. Unzip it.
  3. Put the 'Training' and 'Testing' folders inside 'Brain_Tumor_Classification_Professional/data/raw/'
     so that you have:
        data/raw/Training/glioma, meningioma, notumor, pituitary
        data/raw/Testing/glioma,  meningioma, notumor, pituitary
""")
    sys.exit(1)


# Use the same preprocessing for every image, including new predictions.
def preprocess_image(file_bytes):
    """Convert image bytes to a 128x128 RGB array with pixel values in [0, 1]."""
    if not file_bytes:
        return None
    image = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)        # OpenCV uses BGR -> convert to RGB
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    image = image.astype("float32") / 255.0               # normalize 0-255 -> 0-1
    return image


# =====================================================================
# SECTION 3: EXPLORATORY DATA ANALYSIS (EDA)
# =====================================================================
# EDA means "getting to know the data" before building a model:
# how many images, which classes, sizes, formats, and whether some
# classes have many more images than others (class imbalance).
print("\n" + "=" * 70)
print("SECTION 3: EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# ---- 3.1 Dataset structure ----
print("\n3.1 Dataset structure:")
print("dataset/")
for split in ["Training", "Testing"]:
    split_dir = os.path.join(DATASET_DIR, split)
    print("  " + split + "/")
    for folder in sorted(os.listdir(split_dir)):
        folder_path = os.path.join(split_dir, folder)
        if os.path.isdir(folder_path):
            print("     " + folder + "/  (" + str(len(os.listdir(folder_path))) + " files)")

# ---- 3.2 Scan every file once and collect information about it ----
# For every file we store: split, label, size, channels, format,
# whether it can be opened, and an MD5 "fingerprint" (to find duplicates).
print("\n3.2 Scanning image files...")
records = []
for split in ["Training", "Testing"]:
    split_dir = os.path.join(DATASET_DIR, split)
    for folder in sorted(os.listdir(split_dir)):
        folder_path = os.path.join(split_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        for filename in sorted(os.listdir(folder_path)):
            path = os.path.join(folder_path, filename)
            with open(path, "rb") as f:
                file_bytes = f.read()

            # cv2.IMREAD_UNCHANGED keeps the real number of channels
            image = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_UNCHANGED) if file_bytes else None
            readable = image is not None

            records.append({
                "split": split,
                "label": folder,
                "filename": filename,
                "path": path,
                "data": file_bytes,  # reuse these bytes without reopening the file
                "extension": os.path.splitext(filename)[1].lower(),
                "valid_label": folder in CLASS_NAMES,
                "readable": readable,
                "width": image.shape[1] if readable else np.nan,
                "height": image.shape[0] if readable else np.nan,
                "channels": (1 if image.ndim == 2 else image.shape[2]) if readable else np.nan,
                "file_size_kb": len(file_bytes) / 1024,
                "mean_intensity": image.mean() if readable else np.nan,
                "md5": hashlib.md5(file_bytes).hexdigest(),
            })

df = pd.DataFrame(records)
print("Total files found:", len(df))
print(df[["split", "label", "filename", "width", "height", "channels", "extension"]].head())

# ---- 3.3 Number of images per class ----
print("\n3.3 Number of images per class:")
class_counts = pd.crosstab(df["label"], df["split"], margins=True, margins_name="Total")
class_counts = class_counts[["Training", "Testing", "Total"]]
print(class_counts)

# ---- 3.4 Bar chart of the class distribution ----
plt.figure(figsize=(9, 5))
ax = sns.countplot(data=df, x="label", hue="split", order=CLASS_NAMES,
                   hue_order=["Training", "Testing"], palette=["#2a6fdb", "#f28e2b"])
for container in ax.containers:
    ax.bar_label(container)
ax.set_xticks(range(len(CLASS_NAMES)))
ax.set_xticklabels([DISPLAY_NAMES[c] for c in CLASS_NAMES])
plt.title("Class Distribution (Training vs Testing)")
plt.xlabel("Class")
plt.ylabel("Number of images")
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "class_distribution.png"), dpi=120)
plt.close()
print("Saved: results/eda/class_distribution.png")

# ---- 3.5 Random sample MRI images from each class ----
samples_per_class = 4
fig, axes = plt.subplots(len(CLASS_NAMES), samples_per_class, figsize=(10, 10))
for row, class_name in enumerate(CLASS_NAMES):
    class_files = df[(df["split"] == "Training") & (df["label"] == class_name) & df["readable"]]
    chosen = class_files.sample(samples_per_class, random_state=RANDOM_SEED)
    for col, (data, w, h) in enumerate(zip(chosen["data"], chosen["width"], chosen["height"])):
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        axes[row, col].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[row, col].set_title(DISPLAY_NAMES[class_name] + "\n" + str(int(w)) + "x" + str(int(h)), fontsize=9)
        axes[row, col].axis("off")
plt.suptitle("Random MRI Samples From Each Class (original size shown)")
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "sample_images.png"), dpi=120)
plt.close()
print("Saved: results/eda/sample_images.png")

# ---- 3.6 Image dimensions ----
print("\n3.6 Image dimensions (pixels):")
print(df[["width", "height"]].describe().round(1))
sizes = df["width"].astype("Int64").astype(str) + "x" + df["height"].astype("Int64").astype(str)
print("Number of different image sizes:", sizes.nunique())
print("Most common sizes:")
print(sizes.value_counts().head(5))

plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="width", y="height", hue="label", hue_order=CLASS_NAMES, alpha=0.5, s=20)
plt.title("Image Dimensions (each dot = one image)")
plt.xlabel("Width (pixels)")
plt.ylabel("Height (pixels)")
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "image_dimensions.png"), dpi=120)
plt.close()
print("Saved: results/eda/image_dimensions.png")

# ---- 3.7 Image formats and color channels ----
print("\n3.7 File formats:")
print(df["extension"].value_counts())
print("\nColor channels (1 = grayscale, 3 = color, 4 = color + transparency):")
print(df["channels"].value_counts())

# ---- 3.8 Class imbalance ----
# Imbalance ratio = (largest class) / (smallest class). Close to 1 = balanced.
print("\n3.8 Class imbalance check:")
for split in ["Training", "Testing"]:
    counts = df[df["split"] == split]["label"].value_counts()
    ratio = counts.max() / counts.min()
    verdict = "balanced" if ratio < 1.5 else "IMBALANCED"
    print(split + ": largest/smallest class = " + str(round(ratio, 2)) + " -> " + verdict)

# ---- 3.9 Basic statistical information ----
print("\n3.9 Basic statistics per class (averages):")
stats = df.groupby("label")[["width", "height", "file_size_kb", "mean_intensity"]].mean().round(1)
print(stats)

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="label", y="mean_intensity", order=CLASS_NAMES, color="#2a6fdb")
plt.xticks(range(len(CLASS_NAMES)), [DISPLAY_NAMES[c] for c in CLASS_NAMES])
plt.title("Average Pixel Brightness of Each Image, by Class")
plt.xlabel("Class")
plt.ylabel("Mean pixel intensity (0-255)")
plt.tight_layout()
plt.savefig(os.path.join(EDA_DIR, "pixel_intensity.png"), dpi=120)
plt.close()
print("Saved: results/eda/pixel_intensity.png")

# Save the EDA tables to a text file
with open(os.path.join(EDA_DIR, "eda_summary.txt"), "w") as f:
    f.write("Images per class\n" + class_counts.to_string() + "\n\n")
    f.write("Image dimensions\n" + df[["width", "height"]].describe().round(1).to_string() + "\n\n")
    f.write("Number of different image sizes: " + str(sizes.nunique()) + "\n\n")
    f.write("File formats\n" + df["extension"].value_counts().to_string() + "\n\n")
    f.write("Color channels\n" + df["channels"].value_counts().to_string() + "\n\n")
    f.write("Averages per class\n" + stats.to_string() + "\n")
print("Saved: results/eda/eda_summary.txt")


# =====================================================================
# SECTION 4: DATA CLEANING
# =====================================================================
# We never delete the original files. Instead, bad files are EXCLUDED
# from the list of images the model will use. This keeps the dataset
# safe and every removal is written to results/cleaning_report.txt.
print("\n" + "=" * 70)
print("SECTION 4: DATA CLEANING")
print("=" * 70)
report = []  # lines for the cleaning report

# ---- 4.1 Missing images: every class folder must exist and not be empty ----
print("\n4.1 Checking for missing class folders / missing images...")
for split in ["Training", "Testing"]:
    for class_name in CLASS_NAMES:
        folder_path = os.path.join(DATASET_DIR, split, class_name)
        if not os.path.isdir(folder_path):
            message = "MISSING folder: " + split + "/" + class_name
        elif len(os.listdir(folder_path)) == 0:
            message = "EMPTY folder: " + split + "/" + class_name
        else:
            message = "OK: " + split + "/" + class_name + " (" + str(len(os.listdir(folder_path))) + " files)"
        print("  " + message)
        report.append(message)

# ---- 4.2 Invalid labels and invalid file formats ----
invalid_label_rows = df[~df["valid_label"]]
invalid_format_rows = df[~df["extension"].isin(VALID_EXTENSIONS)]
print("\n4.2 Files in folders that are not one of the 4 classes:", len(invalid_label_rows))
print("    Files that are not images (wrong extension):", len(invalid_format_rows))

# ---- 4.3 Corrupted / unreadable images ----
corrupted_rows = df[~df["readable"]]
print("\n4.3 Corrupted or unreadable images:", len(corrupted_rows))

# Keep only files that have a valid label, a valid format and can be opened
clean_df = df[df["valid_label"] & df["extension"].isin(VALID_EXTENSIONS) & df["readable"]].copy()

# ---- 4.4 Duplicate images ----
# Two files with the same MD5 fingerprint are byte-for-byte identical.
# We handle 3 cases:
#   a) same image saved under DIFFERENT labels  -> label is unclear, remove all copies
#   b) same image in Training AND Testing       -> data leakage! remove it from Training
#   c) same image twice in the same split       -> keep only the first copy
print("\n4.4 Checking for duplicate images (identical files)...")
labels_per_image = clean_df.groupby("md5")["label"].nunique()
conflicting_hashes = labels_per_image[labels_per_image > 1].index
conflict_rows = clean_df[clean_df["md5"].isin(conflicting_hashes)]
clean_df = clean_df[~clean_df["md5"].isin(conflicting_hashes)]
print("  a) Images found under more than one label (removed):", len(conflict_rows))

test_hashes = set(clean_df[clean_df["split"] == "Testing"]["md5"])
leak_mask = (clean_df["split"] == "Training") & clean_df["md5"].isin(test_hashes)
leak_rows = clean_df[leak_mask]
clean_df = clean_df[~leak_mask]
print("  b) Training images that also appear in Testing (removed from Training):", len(leak_rows))

duplicate_mask = clean_df.duplicated(subset=["split", "md5"], keep="first")
duplicate_rows = clean_df[duplicate_mask]
clean_df = clean_df[~duplicate_mask]
print("  c) Repeated copies inside the same split (removed):", len(duplicate_rows))

# ---- 4.5 Dimensions and formats after cleaning ----
print("\n4.5 After cleaning:")
print("  Image widths range from", int(clean_df["width"].min()), "to", int(clean_df["width"].max()), "pixels")
print("  Image heights range from", int(clean_df["height"].min()), "to", int(clean_df["height"].max()), "pixels")
print("  Channels found:", sorted(clean_df["channels"].astype(int).unique().tolist()))
print("  -> Sizes and channels differ, so in Section 5 every image is resized to",
      str(IMG_SIZE) + "x" + str(IMG_SIZE), "and converted to RGB (3 channels).")

# ---- Summary: before vs after cleaning ----
summary = pd.DataFrame({
    "Before cleaning": df.groupby(["split", "label"]).size(),
    "After cleaning": clean_df.groupby(["split", "label"]).size(),
}).fillna(0).astype(int)
summary["Removed"] = summary["Before cleaning"] - summary["After cleaning"]
print("\nCleaning summary:")
print(summary)
print("Total images: before =", len(df), "| after =", len(clean_df), "| removed =", len(df) - len(clean_df))

# Save the cleaning report with the name of every removed file
with open(os.path.join(RESULTS_DIR, "cleaning_report.txt"), "w") as f:
    f.write("DATA CLEANING REPORT\n====================\n\n")
    f.write("Folder check:\n" + "\n".join(report) + "\n\n")
    f.write("Invalid labels: " + str(len(invalid_label_rows)) + "\n")
    f.write("Invalid formats: " + str(len(invalid_format_rows)) + "\n")
    f.write("Corrupted images: " + str(len(corrupted_rows)) + "\n")
    f.write("Duplicates with conflicting labels: " + str(len(conflict_rows)) + "\n")
    f.write("Training images duplicated in Testing (leakage): " + str(len(leak_rows)) + "\n")
    f.write("Duplicates inside the same split: " + str(len(duplicate_rows)) + "\n\n")
    f.write(summary.to_string() + "\n\n")
    f.write("Removed files:\n")
    removed_groups = [("corrupted", corrupted_rows), ("invalid label", invalid_label_rows),
                      ("invalid format", invalid_format_rows), ("conflicting label", conflict_rows),
                      ("also in Testing", leak_rows), ("duplicate", duplicate_rows)]
    for reason, rows in removed_groups:
        for split, label, filename in zip(rows["split"], rows["label"], rows["filename"]):
            f.write("  [" + reason + "] " + split + "/" + label + "/" + filename + "\n")
print("Saved: results/cleaning_report.txt")


# =====================================================================
# SECTION 5: DATA PREPROCESSING
# =====================================================================
# Steps: split train/validation -> read image -> RGB -> resize 128x128
#        -> normalize to [0, 1] -> encode labels as numbers.
#
# We split the cleaned file list before augmentation.
# Only the Training folder supplies examples for fitting and validation.
print("\n" + "=" * 70)
print("SECTION 5: DATA PREPROCESSING")
print("=" * 70)

# ---- 5.1 Split the Training folder into training (80%) and validation (20%) ----
# stratify keeps the same class proportions in both parts.
train_files = clean_df[clean_df["split"] == "Training"]
test_files = clean_df[clean_df["split"] == "Testing"]
train_files, val_files = train_test_split(train_files, test_size=VALIDATION_SIZE,
                                          stratify=train_files["label"],
                                          random_state=RANDOM_SEED)
print("Training images  :", len(train_files))
print("Validation images:", len(val_files))
print("Testing images   :", len(test_files), "(kept aside until evaluation)")

# Check for identical files across splits. Different scans of the same person can still exist.
train_set, val_set, test_set = set(train_files["md5"]), set(val_files["md5"]), set(test_files["md5"])
print("Shared images train/val:", len(train_set & val_set),
      "| train/test:", len(train_set & test_set),
      "| val/test:", len(val_set & test_set))

# ---- 5.2 Encode the class labels as numbers ----
# LabelEncoder turns text labels into integers:
# glioma -> 0, meningioma -> 1, notumor -> 2, pituitary -> 3
label_encoder = LabelEncoder()
label_encoder.fit(CLASS_NAMES)
print("\nLabel encoding:")
for number, name in enumerate(label_encoder.classes_):
    print("  ", number, "->", name)

# ---- 5.3 Load the images and separate features (X) and labels (y) ----
# Only build these arrays when training a new model.
if TRAIN_MODEL:
    X_train = np.array([preprocess_image(data) for data in train_files["data"]])
    y_train = label_encoder.transform(train_files["label"])
    X_val = np.array([preprocess_image(data) for data in val_files["data"]])
    y_val = label_encoder.transform(val_files["label"])

    print("X_train shape:", X_train.shape, "| y_train shape:", y_train.shape)
    print("X_val shape  :", X_val.shape, "| y_val shape  :", y_val.shape)
    print("Pixel value range:", X_train.min(), "to", X_train.max())
else:
    print("Using the saved model. Skipping training arrays.")

# ---- 5.4 Show one image before and after preprocessing ----
example_data = train_files["data"].iloc[0]
original = cv2.imdecode(np.frombuffer(example_data, np.uint8), cv2.IMREAD_COLOR)
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
axes[0].imshow(original)
axes[0].set_title("Original: " + str(original.shape[1]) + "x" + str(original.shape[0]) + ", values 0-255")
axes[1].imshow(preprocess_image(example_data))
axes[1].set_title("Preprocessed: 128x128 RGB, values 0-1")
for axis in axes:
    axis.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "preprocessing_example.png"), dpi=120)
plt.close()
print("Saved: results/preprocessing_example.png")


# =====================================================================
# SECTION 6 + 7: DIMENSIONALITY REDUCTION AND CNN + DNN MODEL
# =====================================================================
# We train one model from scratch. The CNN finds features and the DNN
# combines those features to predict one of the four classes.
model = keras.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    # Data augmentation runs only during training.
    layers.RandomFlip("horizontal"),
    layers.RandomTranslation(0.04, 0.04, interpolation="nearest"),

    # CNN. A stride of 2 halves the image size early to save CPU time.
    layers.Conv2D(16, 5, strides=2, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.BatchNormalization(momentum=0.9),

    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.BatchNormalization(momentum=0.9),

    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.BatchNormalization(momentum=0.9),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.BatchNormalization(momentum=0.9),

    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.BatchNormalization(momentum=0.9),
    layers.Conv2D(128, 3, activation="relu", name="last_conv"),
    layers.BatchNormalization(momentum=0.9),

    # One average per feature map gives 128 inputs to the DNN.
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dense(4, activation="softmax"),
], name="BrainTumorCNN_DNN")

# Adam takes smaller steps near the end of training.
steps_per_epoch = int(np.ceil(len(train_files) / BATCH_SIZE))
learning_rate = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=0.001, decay_steps=EPOCHS * steps_per_epoch, alpha=0.02
)
model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

model.summary()

# Save the summary to a text file
summary_lines = []
model.summary(print_fn=lambda line, **kwargs: summary_lines.append(line))
with open(os.path.join(RESULTS_DIR, "model_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))
print("Saved: results/model_summary.txt")

# ---- Flatten vs Global Average Pooling: parameter comparison ----
height, width, channels = model.get_layer("last_conv").output.shape[1:]
flatten_features = height * width * channels
flatten_dense_params = flatten_features * 128 + 128
gap_dense_params = channels * 128 + 128
print("\nDimensionality reduction with GlobalAveragePooling2D:")
print("  Last Conv2D output         :", height, "x", width, "x", channels)
print("  Features with Flatten      :", f"{flatten_features:,}")
print("  Features with GAP          :", f"{channels:,}")
print("  Dense(128) weights, Flatten:", f"{flatten_dense_params:,}")
print("  Dense(128) weights, GAP    :", f"{gap_dense_params:,}")
print("  -> GAP uses", round(flatten_dense_params / gap_dense_params), "times fewer weights in this layer")
print("  Total model parameters     :", f"{model.count_params():,}")


# =====================================================================
# SECTION 8: MODEL TRAINING
# =====================================================================
# Use only validation loss to decide which model to save.
print("\n" + "=" * 70)
print("SECTION 8: MODEL TRAINING")
print("=" * 70)

history_path = os.path.join(RESULTS_DIR, "cnn_dnn_history.csv")

if TRAIN_MODEL:
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, verbose=1),
        keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_loss",
                                        save_best_only=True),
    ]
    start_time = time.perf_counter()
    history = model.fit(X_train, y_train,
                        validation_data=(X_val, y_val),   # NOT the test set
                        epochs=EPOCHS,
                        batch_size=BATCH_SIZE,
                        callbacks=callbacks,
                        verbose=2)
    print(f"Training time: {(time.perf_counter() - start_time) / 60:.2f} minutes")
    history_df = pd.DataFrame(history.history)
    history_df.index = history_df.index + 1
    history_df.index.name = "epoch"
    history_df.to_csv(history_path)
    print("Saved: results/cnn_dnn_history.csv")
else:
    print("TRAIN_MODEL = False -> skipping training.")
    history_df = pd.read_csv(history_path, index_col="epoch") if os.path.isfile(history_path) else None

# Load the best saved model (the one with the lowest validation loss)
if not os.path.isfile(MODEL_PATH):
    print("ERROR: No saved model found at", MODEL_PATH, "- set TRAIN_MODEL = True and run again.")
    sys.exit(1)
model = keras.models.load_model(MODEL_PATH, compile=False)
print("Loaded best model from models/best_model.keras")

# ---- Accuracy and loss curves ----
if history_df is not None:
    best_epoch = history_df["val_loss"].idxmin()
    print("\nBest epoch:", best_epoch, "| train acc:", round(history_df.loc[best_epoch, "accuracy"], 4),
          "| val acc:", round(history_df.loc[best_epoch, "val_accuracy"], 4))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(history_df.index, history_df["accuracy"], label="Training accuracy", color="#2a6fdb")
    axes[0].plot(history_df.index, history_df["val_accuracy"], label="Validation accuracy", color="#f28e2b")
    axes[0].set_title("Accuracy per Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[1].plot(history_df.index, history_df["loss"], label="Training loss", color="#2a6fdb")
    axes[1].plot(history_df.index, history_df["val_loss"], label="Validation loss", color="#f28e2b")
    axes[1].set_title("Loss per Epoch")
    axes[1].set_ylabel("Loss")
    for axis in axes:
        axis.axvline(best_epoch, color="gray", linestyle="--", label="Best epoch")
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.3)
        axis.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "accuracy_loss.png"), dpi=120)
    plt.close()
    print("Saved: results/accuracy_loss.png")


# =====================================================================
# SECTION 9: MODEL EVALUATION ON THE TESTING SET
# =====================================================================
# This is the first and only time the model sees the Testing images.
# All numbers below are computed from the real predictions.
print("\n" + "=" * 70)
print("SECTION 9: MODEL EVALUATION (TESTING SET)")
print("=" * 70)

X_test = np.array([preprocess_image(data) for data in test_files["data"]])
y_test = label_encoder.transform(test_files["label"])
y_probabilities = model.predict(X_test, verbose=0)
test_loss = keras.losses.sparse_categorical_crossentropy(y_test, y_probabilities).numpy().mean()
y_pred = np.argmax(y_probabilities, axis=1)   # class with the highest probability

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="macro")
recall = recall_score(y_test, y_pred, average="macro")
f1 = f1_score(y_test, y_pred, average="macro")

target_names = [DISPLAY_NAMES[c] for c in label_encoder.classes_]
report_text = classification_report(y_test, y_pred, target_names=target_names, digits=4)

print("Test loss      :", round(test_loss, 4))
print("Test accuracy  :", round(accuracy, 4))
print("Precision (macro avg):", round(precision, 4))
print("Recall    (macro avg):", round(recall, 4))
print("F1-score  (macro avg):", round(f1, 4))
print("\nClassification report:")
print(report_text)

# ---- Confusion matrix ----
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=target_names, yticklabels=target_names)
plt.title("Confusion Matrix (Testing Set)")
plt.xlabel("Predicted class")
plt.ylabel("True class")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=120)
plt.close()
print("Saved: results/confusion_matrix.png")

# ---- Simple explanation generated from the real results ----
per_class_f1 = f1_score(y_test, y_pred, average=None)
best_class = target_names[np.argmax(per_class_f1)]
worst_class = target_names[np.argmin(per_class_f1)]
errors = cm.copy()
np.fill_diagonal(errors, 0)                    # keep only the mistakes
true_idx, pred_idx = np.unravel_index(np.argmax(errors), errors.shape)
explanation = (
    "Summary\n"
    f"- The model classified {accuracy * 100:.2f}% of the {len(y_test)} unseen test images correctly.\n"
    f"- It recognizes '{best_class}' best (F1 = {per_class_f1.max():.3f}) "
    f"and '{worst_class}' worst (F1 = {per_class_f1.min():.3f}).\n"
    f"- The most common error occurred when {errors.max()} '{target_names[true_idx]}' images "
    f"were predicted as '{target_names[pred_idx]}'.\n"
    "- Precision = when the model says a class, how often it is right.\n"
    "- Recall    = of all images of a class, how many the model found.\n"
    "- F1-score  = the balance between precision and recall.\n"
)
print("\n" + explanation)

with open(os.path.join(RESULTS_DIR, "classification_report.txt"), "w") as f:
    f.write("BRAIN TUMOR CNN + DNN - TEST SET RESULTS\n")
    f.write("========================================\n")
    f.write("Test images: " + str(len(y_test)) + "\n")
    f.write(f"Test loss: {test_loss:.4f}\n")
    f.write(f"Accuracy : {accuracy:.4f}\n")
    f.write(f"Precision (macro): {precision:.4f}\n")
    f.write(f"Recall    (macro): {recall:.4f}\n")
    f.write(f"F1-score  (macro): {f1:.4f}\n\n")
    f.write("Classification report:\n" + report_text + "\n")
    f.write("Confusion matrix (rows = true, columns = predicted):\n")
    f.write(pd.DataFrame(cm, index=target_names, columns=target_names).to_string() + "\n\n")
    f.write(explanation)
print("Saved: results/classification_report.txt")


# =====================================================================
# SECTION 10: PREDICT THE CLASS OF A NEW MRI IMAGE
# =====================================================================
print("\n" + "=" * 70)
print("SECTION 10: PREDICTION ON A NEW MRI IMAGE")
print("=" * 70)

true_label = None
if NEW_IMAGE_PATH == "":
    # No image given -> use a random testing image as a demonstration
    random_index = random.randint(0, len(test_files) - 1)
    NEW_IMAGE_PATH = test_files["path"].iloc[random_index]
    true_label = DISPLAY_NAMES[test_files["label"].iloc[random_index]]
    print("No image path given, using a random testing image as an example.")

if not os.path.isfile(NEW_IMAGE_PATH):
    print("ERROR: Image not found:", NEW_IMAGE_PATH)
else:
    with open(NEW_IMAGE_PATH, "rb") as f:
        image = preprocess_image(f.read())
    if image is None:
        print("ERROR: The file could not be read as an image:", NEW_IMAGE_PATH)
    else:
        # The model expects a batch, so (128,128,3) becomes (1,128,128,3)
        probabilities = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
        predicted_index = np.argmax(probabilities)
        predicted_class = DISPLAY_NAMES[label_encoder.classes_[predicted_index]]
        confidence = probabilities[predicted_index] * 100

        print("Image          :", NEW_IMAGE_PATH)
        if true_label is not None:
            print("True class     :", true_label)
        print("Predicted class:", predicted_class)
        print(f"Confidence     : {confidence:.2f}%")
        print("All class probabilities:")
        for name, p in zip(target_names, probabilities):
            print(f"   {name:<11}: {p * 100:6.2f}%")

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        axes[0].imshow(image)
        title = f"Predicted: {predicted_class} ({confidence:.1f}%)"
        if true_label is not None:
            title = "True: " + true_label + "\n" + title
        axes[0].set_title(title)
        axes[0].axis("off")
        axes[1].barh(target_names, probabilities * 100, color="#2a6fdb")
        axes[1].set_xlim(0, 100)
        axes[1].set_xlabel("Probability (%)")
        axes[1].set_title("Model confidence for each class")
        fig.text(0.5, 0.01, "Educational project only - NOT a medical diagnosis.",
                 ha="center", fontsize=9, color="gray")
        plt.tight_layout(rect=(0, 0.04, 1, 1))
        plt.savefig(os.path.join(RESULTS_DIR, "example_prediction.png"), dpi=120)
        plt.close()
        print("Saved: results/example_prediction.png")

print("\nREMINDER: This is an educational classification project,")
print("NOT a clinical diagnostic system. Always consult medical professionals.")
print("\nDone! All outputs are in the 'results' folder.")
