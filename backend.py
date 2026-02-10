import base64
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import collections
import os

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

# =========================
# FASTAPI APP
# =========================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# LOAD MODEL + LABELS
# =========================
MODEL_PATH = os.path.join(os.getcwd(), "asl_model.h5")
LABEL_PATH = os.path.join(os.getcwd(), "labels.npy")

if not os.path.exists(MODEL_PATH) or not os.path.exists(LABEL_PATH):
    raise RuntimeError("Model or labels missing")

model = tf.keras.models.load_model(MODEL_PATH)
LABELS = np.load(LABEL_PATH, allow_pickle=True)

# =========================
# MEDIAPIPE HANDS (Mac stable)
# =========================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    model_complexity=0,  # IMPORTANT for macOS
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# =========================
# STATE
# =========================
buffer = collections.deque(maxlen=10)
word = ""

# =========================
# HEALTH CHECK
# =========================
@app.get("/health")
def health():
    return {"status": "ok"}

# =========================
# PREDICTION FUNCTION
# =========================
def predict(frame):
    global word

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    result = hands.process(rgb)
    rgb.flags.writeable = True

    if not result.multi_hand_landmarks:
        return None, word

    lm = result.multi_hand_landmarks[0]
    data = [v for p in lm.landmark for v in (p.x, p.y, p.z)]

    if len(data) != 63:
        return None, word

    pred = model.predict(np.array([data]), verbose=0)
    idx = np.argmax(pred)

    buffer.append(idx)

    if len(buffer) == buffer.maxlen:
        final = max(set(buffer), key=buffer.count)
        letter = str(LABELS[final])
        word += letter
        buffer.clear()
        return letter, word

    return None, word

# =========================
# WEBSOCKET
# =========================
@app.websocket("/translate")
async def translate(ws: WebSocket):
    await ws.accept()
    print("✅ Client connected")

    global word, buffer

    try:
        while True:
            data = await ws.receive_text()

            img_bytes = base64.b64decode(data)
            frame = cv2.imdecode(
                np.frombuffer(img_bytes, np.uint8),
                cv2.IMREAD_COLOR
            )

            if frame is None:
                continue

            letter, current_word = predict(frame)

            await ws.send_json({
                "letter": letter,
                "word": current_word
            })

    except Exception as e:
        print("❌ WebSocket closed:", e)

    finally:
        buffer.clear()
        word = ""
