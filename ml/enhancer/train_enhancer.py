"""
Document Quality Enhancer — U-Net Autoencoder
Cleans up scanned documents before OCR.
"""
import os, argparse, cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from pathlib import Path

IMG_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 50

def build_enhancer():
    """U-Net: 3 encoder blocks, bottleneck, 3 decoder blocks with skip connections. ~2M params."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    c1 = keras.layers.Conv2D(64,3,activation="relu",padding="same")(inputs)
    c1 = keras.layers.BatchNormalization()(c1)
    c1 = keras.layers.Conv2D(64,3,activation="relu",padding="same")(c1)
    p1 = keras.layers.MaxPooling2D()(c1)
    c2 = keras.layers.Conv2D(128,3,activation="relu",padding="same")(p1)
    c2 = keras.layers.BatchNormalization()(c2)
    c2 = keras.layers.Conv2D(128,3,activation="relu",padding="same")(c2)
    p2 = keras.layers.MaxPooling2D()(c2)
    c3 = keras.layers.Conv2D(256,3,activation="relu",padding="same")(p2)
    c3 = keras.layers.BatchNormalization()(c3)
    c3 = keras.layers.Conv2D(256,3,activation="relu",padding="same")(c3)
    p3 = keras.layers.MaxPooling2D()(c3)
    bn = keras.layers.Conv2D(512,3,activation="relu",padding="same")(p3)
    bn = keras.layers.Conv2D(512,3,activation="relu",padding="same")(bn)
    u1 = keras.layers.UpSampling2D()(bn)
    u1 = keras.layers.concatenate([u1, c3])
    d1 = keras.layers.Conv2D(256,3,activation="relu",padding="same")(u1)
    d1 = keras.layers.Conv2D(256,3,activation="relu",padding="same")(d1)
    u2 = keras.layers.UpSampling2D()(d1)
    u2 = keras.layers.concatenate([u2, c2])
    d2 = keras.layers.Conv2D(128,3,activation="relu",padding="same")(u2)
    d2 = keras.layers.Conv2D(128,3,activation="relu",padding="same")(d2)
    u3 = keras.layers.UpSampling2D()(d2)
    u3 = keras.layers.concatenate([u3, c1])
    d3 = keras.layers.Conv2D(64,3,activation="relu",padding="same")(u3)
    d3 = keras.layers.Conv2D(64,3,activation="relu",padding="same")(d3)
    outputs = keras.layers.Conv2D(1,1,activation="sigmoid")(d3)
    return keras.Model(inputs, outputs, name="document_enhancer")

def degrade_image(img):
    """Add random noise, blur, rotation to simulate scanned document degradation."""
    out = img.copy()
    if np.random.random() > 0.3:
        out = np.clip(out + np.random.normal(0, np.random.uniform(0.02,0.1), out.shape), 0, 1).astype(np.float32)
    if np.random.random() > 0.4:
        k = np.random.choice([3,5,7])
        out = cv2.GaussianBlur(out, (k,k), 0)
    if np.random.random() > 0.5:
        angle = np.random.uniform(-3, 3)
        h,w = out.shape[:2]
        M = cv2.getRotationMatrix2D((w//2,h//2), angle, 1.0)
        out = cv2.warpAffine(out, M, (w,h), borderValue=1.0)
    return out

def generate_training_data(clean_dir, output_dir, num_aug=5):
    """Generate degraded/clean pairs from clean document images."""
    clean_path, out_c, out_d = Path(clean_dir), Path(output_dir)/"clean", Path(output_dir)/"degraded"
    out_c.mkdir(parents=True, exist_ok=True); out_d.mkdir(parents=True, exist_ok=True)
    files = list(clean_path.glob("*.png")) + list(clean_path.glob("*.jpg"))
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (IMG_SIZE,IMG_SIZE)).astype(np.float32)/255.0
        for i in range(num_aug):
            deg = degrade_image(img)
            name = f"{f.stem}_aug{i}.png"
            cv2.imwrite(str(out_c/name), (img*255).astype(np.uint8))
            cv2.imwrite(str(out_d/name), (deg*255).astype(np.uint8))
    print(f"Generated {len(files)*num_aug} pairs.")

def load_data(data_dir):
    d_files = sorted((Path(data_dir)/"degraded").glob("*.png"))
    c_files = sorted((Path(data_dir)/"clean").glob("*.png"))
    X = np.expand_dims(np.array([cv2.resize(cv2.imread(str(f),0),(IMG_SIZE,IMG_SIZE)).astype(np.float32)/255 for f in d_files]), -1)
    Y = np.expand_dims(np.array([cv2.resize(cv2.imread(str(f),0),(IMG_SIZE,IMG_SIZE)).astype(np.float32)/255 for f in c_files]), -1)
    return X, Y

def train(data_dir, output_dir, epochs=EPOCHS):
    model = build_enhancer()
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["mae"])
    model.summary()
    X, Y = load_data(data_dir)
    s = int(0.85*len(X))
    model.fit(X[:s], Y[:s], validation_data=(X[s:],Y[s:]), batch_size=BATCH_SIZE, epochs=epochs,
              callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=10, restore_best_weights=True)])
    os.makedirs(output_dir, exist_ok=True)
    model.save(output_dir)
    print(f"Model saved to {output_dir}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--output_dir", default="./saved_model")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--generate", default=None, help="Generate data from clean images dir")
    a = p.parse_args()
    if a.generate: generate_training_data(a.generate, a.data_dir)
    else: train(a.data_dir, a.output_dir, a.epochs)
