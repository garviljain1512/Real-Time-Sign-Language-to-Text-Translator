import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split

# ===== DATA PATH (cross-platform) =====
BASE_PATH = os.path.join(os.getcwd(), "asl_data", "train")
MODEL_PATH = os.path.join(os.getcwd(), "asl_model.h5")
LABEL_PATH = os.path.join(os.getcwd(), "labels.npy")

if not os.path.exists(BASE_PATH):
    raise Exception(f"❌ Data folder not found: {BASE_PATH}")

# ===== AUTO DETECT LABELS =====
LABELS = sorted([
    d for d in os.listdir(BASE_PATH)
    if os.path.isdir(os.path.join(BASE_PATH, d))
])

print("Detected labels:", LABELS)

if len(LABELS) < 2:
    raise Exception("❌ Need at least 2 letters to train")

# ===== LOAD DATA =====
X, y = [], []

for idx, label in enumerate(LABELS):
    folder = os.path.join(BASE_PATH, label)
    files = [f for f in os.listdir(folder) if f.endswith(".npy")]

    print(f"{label} samples:", len(files))

    for f in files:
        try:
            data = np.load(os.path.join(folder, f))
            if data.shape[0] == 63:  # safety check
                X.append(data)
                y.append(idx)
        except:
            print("Skipping corrupted file:", f)

X = np.array(X)
y = tf.keras.utils.to_categorical(y, num_classes=len(LABELS))

print("Dataset shape:", X.shape)

# ===== TRAIN TEST SPLIT =====
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===== MODEL =====
model = Sequential([
    Dense(128, activation="relu", input_shape=(63,)),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dense(len(LABELS), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ===== TRAIN =====
model.fit(
    X_train,
    y_train,
    epochs=40,
    batch_size=16,
    validation_data=(X_test, y_test)
)

# ===== SAVE =====
model.save(MODEL_PATH)
np.save(LABEL_PATH, np.array(LABELS))

print("✅ Model + labels saved successfully")
print("Model:", MODEL_PATH)
print("Labels:", LABEL_PATH)
