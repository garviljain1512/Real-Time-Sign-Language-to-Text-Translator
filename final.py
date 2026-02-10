import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import collections
import os

MODEL_PATH = os.path.join(os.getcwd(), "asl_model.h5")
LABEL_PATH = os.path.join(os.getcwd(), "labels.npy")

model = tf.keras.models.load_model(MODEL_PATH)
LABELS = np.load(LABEL_PATH, allow_pickle=True)

buffer = collections.deque(maxlen=20)
word = ""
last_letter = ""
stable_count = 0

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.6)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    text = "No Hand"
    confidence_text = ""

    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0]
        data = [v for p in lm.landmark for v in (p.x, p.y, p.z)]

        if len(data) == 63:
            pred = model.predict(np.array([data]), verbose=0)
            conf = np.max(pred)
            idx = np.argmax(pred)

            confidence_text = f"{conf*100:.1f}%"

            if conf > 0.75:
                buffer.append(idx)

            if len(buffer) > 7:
                final = max(set(buffer), key=buffer.count)
                text = str(LABELS[final])

                if text != last_letter:
                    stable_count += 1
                    if stable_count > 7:
                        word += text
                        last_letter = text
                        stable_count = 0
                else:
                    stable_count = 0

    # ===== UI PANEL =====
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (640, 120), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    cv2.putText(frame, "ASL LIVE TRANSLATOR",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)

    cv2.putText(frame, f"Letter: {text}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (0, 255, 0), 2)

    cv2.putText(frame, f"Confidence: {confidence_text}",
                (300, 60), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 0), 2)

    cv2.putText(frame, f"Word: {word}",
                (10, 100), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 100, 100), 2)

    cv2.imshow("ASL Translator Demo", frame)

    # ===== CONTROLS =====
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('c'):
        word = ""
        last_letter = ""
        stable_count = 0
        buffer.clear()

    elif key == ord('b'):
        word = word[:-1]
        last_letter = ""
        stable_count = 0
        buffer.clear()

    elif key == ord(' '):  # SPACE FIX
        word += " "

cap.release()
cv2.destroyAllWindows()
hands.close()
iarz   