import argparse
import json
import os

import numpy as np
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.models import load_model

IMAGE_SIZE = (224, 224)


def load_class_indices(labels_path: str) -> dict:
    """
    Load class index mapping saved by train.py.
    Expected format: {"ClassName": index}
    """
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Class indices file not found: {labels_path}")

    with open(labels_path, "r", encoding="utf-8") as file:
        class_indices = json.load(file)

    if not isinstance(class_indices, dict) or len(class_indices) == 0:
        raise ValueError("class_indices.json is empty or invalid.")

    return class_indices


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load and preprocess image to match training pipeline.
    Output shape: (1, 224, 224, 3)
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    try:
        image = Image.open(image_path).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid image file. Please provide a valid image path.") from exc

    image = image.resize(IMAGE_SIZE)
    image_array = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Test a trained plant disease model on one image.")
    parser.add_argument("--image", type=str, required=True, help="Path to test image.")
    parser.add_argument("--model_path", type=str, default="model/plant_model.h5", help="Saved model path.")
    parser.add_argument(
        "--labels_path",
        type=str,
        default="model/class_indices.json",
        help="Saved class labels path.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        raise FileNotFoundError(
            f"Model file not found: {args.model_path}. Run train.py first."
        )

    model = load_model(args.model_path)
    class_indices = load_class_indices(args.labels_path)
    index_to_class = {index: class_name for class_name, index in class_indices.items()}
    image_tensor = preprocess_image(args.image)

    probabilities = model.predict(image_tensor, verbose=0)
    predicted_index = int(np.argmax(probabilities[0]))
    predicted_label = index_to_class.get(predicted_index, f"Unknown class index: {predicted_index}")
    confidence = float(np.max(probabilities[0]))

    print(f"Predicted class: {predicted_label}")
    print(f"Confidence: {confidence:.4f}")


if __name__ == "__main__":
    main()
