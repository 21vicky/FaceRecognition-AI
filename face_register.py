
import cv2
import os

# Create dataset folder
os.makedirs("dataset", exist_ok=True)

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

name = input("Enter person's name: ").strip()

if not name:
    print("Name cannot be empty!")
    exit()

# Create person folder
person_folder = os.path.join("dataset", name)
os.makedirs(person_folder, exist_ok=True)

camera = cv2.VideoCapture(0)

count = 0
max_images = 30

print("Look at the camera.")
print("Press SPACE to capture a face.")
print("Press Q to quit.")

while count < max_images:
    ret, frame = camera.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray, 1.1, 5, minSize=(80, 80)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame, (x, y), (x+w, y+h), (0, 255, 0), 2
        )

    cv2.putText(
        frame,
        f"Captured: {count}/{max_images}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Face Registration", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == 32 and len(faces) > 0:
        # Select largest detected face
        x, y, w, h = max(
            faces, key=lambda face: face[2] * face[3]
        )

        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        filename = os.path.join(
            person_folder, f"{count + 1}.jpg"
        )

        cv2.imwrite(filename, face)
        count += 1

        print(f"Saved image {count}/{max_images}")

camera.release()
cv2.destroyAllWindows()

print(f"Registration completed: {count} images saved.")
