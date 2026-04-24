import argparse
import json
import os

from tensorflow.keras import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def build_model(num_classes: int, input_shape=(224, 224, 3)) -> Model:
    """
    Build a MobileNetV2 transfer learning model for classification.
    Uses frozen base layers for faster training and lower memory usage.
    """
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_tensor=Input(shape=input_shape),
    )
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="Train plant disease detection model.")
    parser.add_argument("--data_dir", type=str, default="data", help="Path to dataset folder.")
    parser.add_argument("--model_path", type=str, default="model/plant_model.h5", help="Saved model path.")
    parser.add_argument("--labels_path", type=str, default="model/class_indices.json", help="Saved class labels path.")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--validation_split", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(
            f"Data directory not found: {args.data_dir}. "
            "Create class subfolders inside data/ and add images."
        )

    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    os.makedirs(os.path.dirname(args.labels_path), exist_ok=True)

    # Data generator with train-validation split and light augmentation.
    data_gen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=args.validation_split,
        rotation_range=15,
        zoom_range=0.1,
        horizontal_flip=True,
    )

    train_generator = data_gen.flow_from_directory(
        directory=args.data_dir,
        target_size=(224, 224),
        batch_size=args.batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=args.seed,
    )

    val_generator = data_gen.flow_from_directory(
        directory=args.data_dir,
        target_size=(224, 224),
        batch_size=args.batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=args.seed,
    )

    if train_generator.num_classes < 2:
        raise ValueError("At least 2 classes are required in data/ for training.")

    # Save original Keras mapping: {"ClassName": class_index}
    class_labels = train_generator.class_indices
    with open(args.labels_path, "w", encoding="utf-8") as file:
        json.dump(class_labels, file, indent=2)
    print(f"Saved class labels to: {args.labels_path}")

    model = build_model(num_classes=train_generator.num_classes)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint(filepath=args.model_path, monitor="val_accuracy", save_best_only=True),
    ]

    print("\nStarting training...\n")
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )
    print("\nTraining completed.")
    print(f"Best model saved to: {args.model_path}")

    final_train_acc = history.history["accuracy"][-1]
    final_val_acc = history.history["val_accuracy"][-1]
    print(f"Final Training Accuracy: {final_train_acc:.4f}")
    print(f"Final Validation Accuracy: {final_val_acc:.4f}")


if __name__ == "__main__":
    main()
