"""Train a CNN model for facial emotion recognition."""

from __future__ import annotations

import argparse
from pathlib import Path

from utils import (
    EMOTION_LABELS,
    IMAGE_SIZE,
    MODEL_PATH,
    configure_tensorflow_runtime,
    ensure_dir,
    save_labels,
)


def load_training_dependencies() -> None:
    """Import heavier ML dependencies only when training actually starts."""
    global keras, layers, np, pd, plt, tf

    configure_tensorflow_runtime()

    import matplotlib.pyplot as plt
    import keras
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from keras import layers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an emotion detection CNN.")
    parser.add_argument(
        "--dataset",
        type=Path,\

        default=Path("dataset") / "fer2013.csv",
        help="Path to FER2013 CSV or a folder dataset.",
    )
    parser.add_argument("--output", type=Path, default=MODEL_PATH, help="Model output path.")
    parser.add_argument("--labels-output", type=Path, default=Path("model") / "labels.json")
    parser.add_argument("--plots-dir", type=Path, default=Path("plots"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_fer2013_csv(csv_path: Path) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], list[str]]:
    """Load the Kaggle FER2013 CSV with columns emotion, pixels, and Usage."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Download FER2013 and place fer2013.csv in the dataset/ folder."
        )

    data = pd.read_csv(csv_path)
    required_columns = {"emotion", "pixels"}
    if not required_columns.issubset(data.columns):
        raise ValueError(f"FER2013 CSV must contain columns: {sorted(required_columns)}")

    pixels = np.vstack(
        data["pixels"].apply(lambda value: np.fromstring(value, sep=" ", dtype="float32"))
    )
    images = pixels.reshape((-1, IMAGE_SIZE[0], IMAGE_SIZE[1], 1)) / 255.0
    labels = keras.utils.to_categorical(data["emotion"].astype("int32"), num_classes=len(EMOTION_LABELS))

    if "Usage" in data.columns:
        train_mask = data["Usage"] == "Training"
        val_mask = data["Usage"] == "PublicTest"
        test_mask = data["Usage"] == "PrivateTest"
    else:
        rng = np.random.default_rng(42)
        indices = rng.permutation(len(images))
        train_end = int(len(indices) * 0.8)
        val_end = int(len(indices) * 0.9)
        train_mask = indices[:train_end]
        val_mask = indices[train_end:val_end]
        test_mask = indices[val_end:]

    return (
        (images[train_mask], labels[train_mask]),
        (images[val_mask], labels[val_mask]),
        (images[test_mask], labels[test_mask]),
        EMOTION_LABELS.copy(),
    )


def normalize_dataset(dataset: tf.data.Dataset) -> tf.data.Dataset:
    """Convert images from 0-255 to 0-1 and prefetch batches."""
    return (
        dataset.map(lambda images, labels: (tf.cast(images, tf.float32) / 255.0, labels))
        .cache()
        .prefetch(tf.data.AUTOTUNE)
    )


def load_folder_dataset(
    dataset_dir: Path,
    batch_size: int,
    seed: int,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset | None, list[str]]:
    """Load a folder dataset with class subdirectories."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_dir}")

    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "validation"
    if not val_dir.exists():
        val_dir = dataset_dir / "val"
    test_dir = dataset_dir / "test"

    if train_dir.exists():
        if val_dir.exists():
            train_ds = keras.utils.image_dataset_from_directory(
                train_dir,
                color_mode="grayscale",
                image_size=IMAGE_SIZE,
                batch_size=batch_size,
                label_mode="categorical",
                seed=seed,
            )
            class_names = train_ds.class_names
            val_ds = keras.utils.image_dataset_from_directory(
                val_dir,
                color_mode="grayscale",
                image_size=IMAGE_SIZE,
                batch_size=batch_size,
                label_mode="categorical",
                class_names=class_names,
                seed=seed,
            )
        else:
            train_ds = keras.utils.image_dataset_from_directory(
                train_dir,
                color_mode="grayscale",
                image_size=IMAGE_SIZE,
                batch_size=batch_size,
                label_mode="categorical",
                validation_split=0.15,
                subset="training",
                seed=seed,
            )
            class_names = train_ds.class_names
            val_ds = keras.utils.image_dataset_from_directory(
                train_dir,
                color_mode="grayscale",
                image_size=IMAGE_SIZE,
                batch_size=batch_size,
                label_mode="categorical",
                validation_split=0.15,
                subset="validation",
                seed=seed,
            )
    else:
        train_ds = keras.utils.image_dataset_from_directory(
            dataset_dir,
            color_mode="grayscale",
            image_size=IMAGE_SIZE,
            batch_size=batch_size,
            label_mode="categorical",
            validation_split=0.15,
            subset="training",
            seed=seed,
        )
        class_names = train_ds.class_names
        val_ds = keras.utils.image_dataset_from_directory(
            dataset_dir,
            color_mode="grayscale",
            image_size=IMAGE_SIZE,
            batch_size=batch_size,
            label_mode="categorical",
            validation_split=0.15,
            subset="validation",
            seed=seed,
        )

    test_ds = None
    if test_dir.exists():
        test_ds = keras.utils.image_dataset_from_directory(
            test_dir,
            color_mode="grayscale",
            image_size=IMAGE_SIZE,
            batch_size=batch_size,
            label_mode="categorical",
            class_names=class_names,
            seed=seed,
        )

    return (
        normalize_dataset(train_ds),
        normalize_dataset(val_ds),
        normalize_dataset(test_ds) if test_ds is not None else None,
        class_names,
    )


def build_model(num_classes: int, learning_rate: float) -> keras.Model:
    """Create a compact CNN suitable for 48x48 grayscale face images."""
    inputs = keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 1))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.08)(x)

    for filters, dropout in [(32, 0.25), (64, 0.30), (128, 0.35)]:
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(pool_size=2)(x)
        x = layers.Dropout(dropout)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="emotion_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history: keras.callbacks.History, plots_dir: Path) -> Path:
    """Save training accuracy/loss curves."""
    ensure_dir(plots_dir)
    output_path = plots_dir / "training_curves.png"

    accuracy = history.history.get("accuracy", [])
    val_accuracy = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs = range(1, len(loss) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, accuracy, label="Training Accuracy")
    plt.plot(epochs, val_accuracy, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, label="Training Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def main() -> None:
    args = parse_args()
    load_training_dependencies()

    keras.utils.set_random_seed(args.seed)
    ensure_dir(args.output.parent)

    if args.dataset.suffix.lower() == ".csv":
        (x_train, y_train), (x_val, y_val), (x_test, y_test), class_names = load_fer2013_csv(args.dataset)
        train_data = (x_train, y_train)
        val_data = (x_val, y_val)
        test_data = (x_test, y_test)
        steps_per_epoch = None
    else:
        train_data, val_data, test_data, class_names = load_folder_dataset(
            args.dataset,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        steps_per_epoch = None

    model = build_model(num_classes=len(class_names), learning_rate=args.learning_rate)
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=args.output,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            mode="max",
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_data[0] if isinstance(train_data, tuple) else train_data,
        train_data[1] if isinstance(train_data, tuple) else None,
        validation_data=val_data,
        epochs=args.epochs,
        batch_size=args.batch_size if isinstance(train_data, tuple) else None,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
    )

    model.save(args.output)
    save_labels(class_names, args.labels_output)
    plot_path = plot_history(history, args.plots_dir)

    if test_data is not None:
        if isinstance(test_data, tuple):
            test_loss, test_accuracy = model.evaluate(test_data[0], test_data[1], verbose=0)
        else:
            test_loss, test_accuracy = model.evaluate(test_data, verbose=0)
        print(f"Test accuracy: {test_accuracy:.4f}")
        print(f"Test loss: {test_loss:.4f}")

    print(f"Saved model: {args.output}")
    print(f"Saved labels: {args.labels_output}")
    print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    main()
