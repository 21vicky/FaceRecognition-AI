
import cv2
import os
import numpy as np

DATASET = "dataset"
MODEL_DIR = "model"

os.makedirs(MODEL_DIR, exist_ok=True)

faces = []
labels = []
label_names = {}

label_id = 0

for person in os.listdir(DATASET):
    person_path = os.path.join(DATASET, person)

    if not os.path.isdir(person_path):
        continue

    label_names[label_id] = person

    for filename in os.listdir(person_path):
        if filename.lower().endswith(".jpg"):
            image_path = os.path.join(person_path, filename)

            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            if image is not None:
                image = cv2.resize(image, (200, 200))
                faces.append(image)
                labels.append(label_id)

    label_id += 1

if not faces:
    raise ValueError("No face images found in dataset!")

recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.train(
    faces,
    np.array(labels, dtype=np.int32)
)

recognizer.save(os.path.join(MODEL_DIR, "face_model.yml"))

np.save(
    os.path.join(MODEL_DIR, "labels.npy"),
    label_names
)

print("Face model trained successfully!")
print("Registered people:", label_names)
print("Training images:", len(faces))
