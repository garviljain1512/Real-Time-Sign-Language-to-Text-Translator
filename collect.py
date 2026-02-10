import cv2
import mediapipe as mp
import numpy as np
import os

# ===== SETTINGS =====
LABEL = "P"       # Change A-Z here
SAMPLES = 1000

# Portable save path (works on Mac/Windows/Linux)
BASE_PATH = os.path.join(os.getcwd(), "asl_data", "train")
SAVE_PATH = os.path.join(BASE_PATH, LABEL)
os.makedirs(SAVE_PATH, exist_ok=True)

# ===== MEDIAPIPE SETUP =====
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# ===== CAMERA SETUP =====
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not detected. Check permissions or camera index.")
    exit()

count = 0
print(f"Collecting data for letter: {LABEL}")

# ===== MAIN LOOP =====
while cap.isOpened() and count < SAMPLES:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Failed to grab frame")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    try:
        result = hands.process(rgb)
    except Exception as e:
        print("MediaPipe error:", e)
        break

    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0]
        data = []

        for p in lm.landmark:
            data.extend([p.x, p.y, p.z])

        np.save(os.path.join(SAVE_PATH, f"{count}.npy"), np.array(data))
        count += 1

    cv2.putText(frame, f"{LABEL}: {count}/{SAMPLES}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("ASL Data Collection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
print("✅ Data collection finished.")
