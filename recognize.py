
import cv2
import numpy as np
import os

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "model/face_model.yml"
LABEL_PATH = "model/labels.npy"

THRESHOLD = 25

# ==========================================
# CHECK MODEL FILES
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Face model not found! Run train_model.py")

if not os.path.exists(LABEL_PATH):
    raise FileNotFoundError("Labels not found! Run train_model.py")

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)

labels = np.load(
    LABEL_PATH,
    allow_pickle=True
).item()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Face detector could not load.")

# ==========================================
# START WEBCAM
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Cannot access webcam.")

print("=" * 45)
print("       FACE RECOGNITION AI")
print("=" * 45)

print("Registered users:", list(labels.values()))
print("LBPH Threshold:", THRESHOLD)
print("Press Q to exit.")
print("=" * 45)

# ==========================================
# LIVE RECOGNITION
# ==========================================

try:

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Unable to capture frame.")
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )

        recognized_count = 0
        unknown_count = 0

        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]

            face = cv2.resize(
                face,
                (200, 200)
            )

            # Predict face
            label_id, confidence = recognizer.predict(face)

            # Recognition decision
            if (
                confidence < THRESHOLD
                and label_id in labels
            ):

                name = str(labels[label_id])
                color = (0, 255, 0)

                recognized_count += 1

            else:

                name = "Unknown"
                color = (0, 0, 255)

                unknown_count += 1

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            # Display name and distance
            cv2.putText(
                frame,
                f"{name} | Distance: {confidence:.1f}",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            # Print prediction
            print(
                f"Prediction: {name} | "
                f"ID: {label_id} | "
                f"Distance: {confidence:.2f}"
            )

        # Display face statistics
        cv2.putText(
            frame,
            f"Recognized: {recognized_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Unknown: {unknown_count}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            "Press Q to Exit",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Day 19 - Face Recognition AI",
            frame
        )

        # Exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    cv2.destroyAllWindows()

    print("\nFace Recognition Stopped!")
