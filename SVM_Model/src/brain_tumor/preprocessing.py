"""
preprocessing.py

Image preprocessing utilities for the
Brain Tumor MRI Classification project.
"""

from pathlib import Path

import cv2
import numpy as np


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def resize_image(image: np.ndarray,
                 size=(128, 128)) -> np.ndarray:
    """
    Resize image.

    Parameters
    ----------
    image : np.ndarray
        Input grayscale image.

    size : tuple
        (width, height)

    Returns
    -------
    np.ndarray
    """

    if image is None:
        raise ValueError("Input image is None.")

    return cv2.resize(
        image,
        size,
        interpolation=cv2.INTER_AREA
    )


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize image to [0,1].

    Parameters
    ----------
    image : np.ndarray

    Returns
    -------
    np.ndarray
    """

    if image is None:
        raise ValueError("Input image is None.")

    image = image.astype(np.float32)
    image /= 255.0

    return image


def preprocess_image(image: np.ndarray,
                     size=(128, 128)) -> np.ndarray:
    """
    Complete preprocessing pipeline.

    Resize
        ↓
    Normalize

    Parameters
    ----------
    image : np.ndarray

    size : tuple

    Returns
    -------
    np.ndarray
    """

    image = resize_image(image, size)

    image = normalize_image(image)

    return image


def load_dataset(data_dir: Path, image_size=(128, 128)):
    """
    Load an entire dataset.

    Parameters
    ----------
    data_dir : Path
        Training or Testing directory.

    image_size : tuple

    Returns
    -------
    X : np.ndarray

    y : np.ndarray
    """

    X = []
    y = []

    corrupted_images = []

    for class_dir in sorted(data_dir.iterdir()):

        if not class_dir.is_dir():
            continue

        for image_path in sorted(class_dir.iterdir()):

            if image_path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                corrupted_images.append(image_path)
                continue

            image = preprocess_image(
                image,
                size=image_size
            )

            X.append(image)
            y.append(class_dir.name)

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    print("=" * 40)
    print(f"Loaded Images : {len(X)}")
    print(f"Classes       : {np.unique(y)}")
    print(f"Corrupted     : {len(corrupted_images)}")
    print("=" * 40)

    return X, y