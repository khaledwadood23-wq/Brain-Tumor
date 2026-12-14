"""
features.py

Feature extraction utilities for the
Brain Tumor MRI Classification project.
"""
import numpy as np
from skimage.feature import hog
from pathlib import Path


def extract_hog(
    image: np.ndarray,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
):
    """
    Extract HOG features from a single image.

    Parameters
    ----------
    image : np.ndarray
        Preprocessed grayscale image.

    Returns
    -------
    np.ndarray
        HOG feature vector.
    """

    features = hog(
        image,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    )

    return features


def extract_dataset_features(images):
    """
    Extract HOG features from an entire dataset.

    Parameters
    ----------
    images : np.ndarray
        Dataset of preprocessed images.

    Returns
    -------
    np.ndarray
        Feature matrix.
    """

    feature_list = []

    for image in images:

        feature_vector = extract_hog(image)

        feature_list.append(feature_vector)

    return np.array(feature_list, dtype=np.float32)