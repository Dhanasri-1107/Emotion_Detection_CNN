import os
import cv2
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "emotion_model.h5"
)



model = load_model(MODEL_PATH, compile=False)
print("Model Path:", MODEL_PATH)

# Load model safely

MODEL_PATH = r"C:\Users\Prabha\PycharmProjects\Emotion_Deduction\models\emotion_model.h5"

model = load_model(MODEL_PATH, compile=False)


# =========================
# Emotion labels
# =========================
emotion_labels = [
    'Angry',
    'Disgust',
    'Fear',
    'Happy',
    'Neutral',
    'Sad',
    'Surprise'
]

# =========================
# Face detector
# =========================
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# =========================
# Emotion detection function
# =========================
def detect_emotion(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    emotion_name = "No Face"

    for (x, y, w, h) in faces:

        roi = gray[y:y+h, x:x+w]

        roi = cv2.resize(roi, (48, 48))
        roi = roi.astype("float32") / 255.0

        roi = np.expand_dims(roi, axis=-1)
        roi = np.expand_dims(roi, axis=0)

        pred = model.predict(roi, verbose=0)

        emotion_name = emotion_labels[np.argmax(pred)]

        # Draw rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Put text
        cv2.putText(
            frame,
            emotion_name,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    return frame, emotion_name

# =========================
# MAIN PROGRAM (CAMERA)
# =========================
def main():

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print(" Camera not opening!")
        return

    print(" Camera opened successfully. Press 'q' to exit")

    while True:
        ret, frame = cap.read()

        if not ret:
            print(" Frame not received")
            break

        frame, emotion = detect_emotion(frame)

        cv2.imshow("Emotion Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Run
if __name__ == "__main__":
    main()