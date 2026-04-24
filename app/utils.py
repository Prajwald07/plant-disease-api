import io
import json
import os
from typing import Dict

import numpy as np
from PIL import Image, UnidentifiedImageError


IMAGE_SIZE = (224, 224)


def load_class_labels(labels_path: str) -> Dict[str, str]:
    """
    Load class labels JSON file.
    Supports either:
    - {"0": "class_name", "1": "another_class", ...}
    - {"class_name": 0, "another_class": 1, ...}
    """
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Class labels file not found: {labels_path}")

    with open(labels_path, "r", encoding="utf-8") as file:
        labels = json.load(file)

    if not isinstance(labels, dict) or len(labels) == 0:
        raise ValueError("Class labels JSON is empty or invalid.")

    first_key = next(iter(labels))

    # If keys are class names and values are indexes, convert to index->class.
    if not str(first_key).isdigit():
        return {str(index): class_name for class_name, index in labels.items()}

    return {str(key): value for key, value in labels.items()}


def preprocess_image_bytes(image_bytes: bytes, target_size: tuple = IMAGE_SIZE) -> np.ndarray:
    """
    Convert uploaded image bytes into a model-ready tensor.
    Returns shape: (1, 224, 224, 3)
    """
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid image file. Please upload a valid image.") from exc

    image = image.resize(target_size)
    image_array = np.array(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)  # Add batch dimension
    return image_array


def preprocess_image_path(image_path: str, target_size: tuple = IMAGE_SIZE) -> np.ndarray:
    """
    Load and preprocess an image from local disk for test.py usage.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with open(image_path, "rb") as file:
        image_bytes = file.read()

    return preprocess_image_bytes(image_bytes=image_bytes, target_size=target_size)


def decode_prediction(probabilities: np.ndarray, class_labels: Dict[str, str]) -> str:
    """
    Convert model output probabilities into a class label.
    """
    if probabilities.ndim != 2 or probabilities.shape[0] != 1:
        raise ValueError("Prediction output shape is invalid. Expected shape (1, num_classes).")

    predicted_index = int(np.argmax(probabilities[0]))
    return class_labels.get(str(predicted_index), f"Unknown class index: {predicted_index}")
