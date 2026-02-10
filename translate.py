import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import collections
import os

# ===== PATHS (cross-platform) =====
MODEL_PATH = os.path.join(os.getcwd(), "asl_model.h5")
LABEL_PATH = os.path.join(os.getcwd(), "labels.npy")

if not os.path.exists(MODEL_PATH) or not os.path.exists(LABEL_PATH):
    raise Exception("❌ Model or labels file missing. Train model first.")

model = tf.keras.models.load_model(MODEL_PATH)
LABELS = np.load(LABEL_PATH, allow_pickle=True)

# ===== SMOOTHING BUFFER =====
buffer = collections.deque(maxlen=15)

# ===== MEDIAPIPE =====
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# ===== CAMERA =====
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not detected.")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame grab failed")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    try:
        result = hands.process(rgb)
    except Exception as e:
        print("MediaPipe error:", e)
        break

    text = "No Hand"

    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0]
        data = []

        for p in lm.landmark:
            data.extend([p.x, p.y, p.z])

        if len(data) == 63:
            pred = model.predict(np.array([data]), verbose=0)
            idx = np.argmax(pred)
            buffer.append(idx)

            # Majority vote smoothing
            if len(buffer) > 7:
                final = max(set(buffer), key=buffer.count)
                text = str(LABELS[final])

    cv2.putText(frame, text, (40, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

    cv2.imshow("ASL Live Translator", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
