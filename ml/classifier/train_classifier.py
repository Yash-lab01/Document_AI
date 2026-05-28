"""
Document Classifier — MobileNetV2 Transfer Learning

Architecture:
- Base: MobileNetV2 (pre-trained on ImageNet, ~3.4M params, frozen)
- Custom head: GlobalAvgPool → Dropout(0.3) → Dense(128, ReLU) → Dense(8, Softmax)
- Trainable params: ~70K (frozen base) or ~3.5M (fine-tuned)

Training:
- Dataset: RVL-CDIP subset or custom collected document images
- Input: 224x224 RGB images (first page of each PDF)
- Output: 8 document classes
- Expected accuracy: 85%+ with transfer learning
"""
import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path


# === Document Classes ===
CLASSES = [
    "invoice", "research_paper", "resume", "legal_contract",
    "report", "form", "letter", "other"
]
NUM_CLASSES = len(CLASSES)
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20


def build_classifier(fine_tune_layers: int = 0) -> keras.Model:
    """
    Build the document classifier using MobileNetV2 transfer learning.
    
    Architecture:
        MobileNetV2 (ImageNet) → GlobalAvgPool2D → Dropout(0.3)
        → Dense(128, ReLU) → Dense(8, Softmax)
    
    Total layers: ~155 (base) + 4 (custom head) = ~159
    Trainable params (frozen): ~70K
    Trainable params (fine-tuned last 20 layers): ~1.2M
    
    Args:
        fine_tune_layers: Number of base model layers to unfreeze from the top.
                         0 = fully frozen base (fastest training).
    """
    # Base model — MobileNetV2 pre-trained on ImageNet
    base_model = keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze base model
    base_model.trainable = False

    # Optionally unfreeze top layers for fine-tuning
    if fine_tune_layers > 0:
        base_model.trainable = True
        for layer in base_model.layers[:-fine_tune_layers]:
            layer.trainable = False

    # Build the full model
    model = keras.Sequential([
        # Input preprocessing
        keras.layers.InputLayer(input_shape=(*IMG_SIZE, 3)),

        # Data augmentation (training only)
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.05),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomContrast(0.1),

        # Base model
        base_model,

        # Custom classification head
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ], name="document_classifier")

    return model


def create_data_generators(data_dir: str):
    """
    Create train/validation data generators from a directory structure.
    
    Expected directory layout:
        data_dir/
        ├── invoice/
        │   ├── img1.png
        │   └── img2.png
        ├── research_paper/
        │   └── ...
        └── ...
    """
    train_datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        classes=CLASSES
    )

    val_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        classes=CLASSES
    )

    return train_generator, val_generator


def train(data_dir: str, output_dir: str, epochs: int = EPOCHS, fine_tune: bool = False):
    """
    Train the document classifier.
    
    Args:
        data_dir: Path to directory with class subdirectories
        output_dir: Path to save the trained model
        epochs: Number of training epochs
        fine_tune: If True, unfreeze last 20 layers of MobileNetV2 for fine-tuning
    """
    print(f"\n{'='*60}")
    print(f"  Document Classifier Training")
    print(f"  Classes: {CLASSES}")
    print(f"  Fine-tune: {fine_tune}")
    print(f"{'='*60}\n")

    # Build model
    fine_tune_layers = 20 if fine_tune else 0
    model = build_classifier(fine_tune_layers=fine_tune_layers)

    # Compile
    optimizer = keras.optimizers.Adam(learning_rate=1e-4 if fine_tune else 1e-3)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # Data generators
    train_gen, val_gen = create_data_generators(data_dir)

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True
        )
    ]

    # Train
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks
    )

    # Save final model as SavedModel format
    os.makedirs(output_dir, exist_ok=True)
    model.save(output_dir)
    print(f"\n✅ Model saved to: {output_dir}")

    # Print final metrics
    val_acc = max(history.history.get("val_accuracy", [0]))
    print(f"📊 Best validation accuracy: {val_acc:.4f}")

    return history


def predict(model_path: str, image_path: str):
    """Run inference on a single image."""
    model = keras.models.load_model(model_path)

    img = keras.preprocessing.image.load_img(image_path, target_size=IMG_SIZE)
    img_array = keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)
    class_idx = np.argmax(predictions[0])
    confidence = float(predictions[0][class_idx])

    print(f"Predicted: {CLASSES[class_idx]} ({confidence:.2%})")
    return CLASSES[class_idx], confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Document Classifier")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to training data directory")
    parser.add_argument("--output_dir", type=str, default="./saved_model", help="Output model directory")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Training epochs")
    parser.add_argument("--fine_tune", action="store_true", help="Fine-tune base model layers")

    args = parser.parse_args()
    train(args.data_dir, args.output_dir, args.epochs, args.fine_tune)
