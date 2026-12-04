
import streamlit as st
import cv2
import numpy as np
import os
import time

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FaceRecognition AI",
    page_icon="👤",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #17243a);
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

.metric-card {
    background: #202f46;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #34445c;
    text-align: center;
}

.status-card {
    background: #173f32;
    padding: 15px;
    border-radius: 12px;
    text-align: center;
    color: #69f0ae;
}

.unknown-card {
    background: #4b2228;
    padding: 15px;
    border-radius: 12px;
    text-align: center;
    color: #ff8a80;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = "model/face_model.yml"
LABEL_PATH = "model/labels.npy"

# Keep this identical to recognize.py
THRESHOLD = 25

# ==========================================
# LOAD MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):
    st.error("Face model not found! Run train_model.py first.")
    st.stop()

if not os.path.exists(LABEL_PATH):
    st.error("Labels file not found! Run train_model.py first.")
    st.stop()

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
    st.error("Face detection model could not load.")
    st.stop()

# ==========================================
# HEADER
# ==========================================

st.title("👤 FaceRecognition AI")

st.markdown(
    "### Intelligent Face Detection & Recognition System"
)

st.caption(
    "Powered by Python | OpenCV | LBPH | Streamlit"
)

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Control Panel")

camera_enabled = st.sidebar.toggle(
    "Start Camera",
    value=False
)

st.sidebar.markdown("---")

st.sidebar.subheader("👥 Registered Users")

for person in labels.values():
    st.sidebar.write(f"🟢 {person}")

st.sidebar.markdown("---")

st.sidebar.subheader("🎯 Recognition Settings")

st.sidebar.metric(
    "LBPH Threshold",
    THRESHOLD
)

st.sidebar.caption(
    "Lower LBPH distance means a closer match."
)

st.sidebar.markdown("---")

st.sidebar.subheader("📊 Live Debug Information")

debug_placeholder = st.sidebar.empty()

# ==========================================
# METRICS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <h3>🤖 AI Model</h3>
        <h2>LBPH</h2>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <h3>👥 Registered Users</h3>
        <h2>{len(labels)}</h2>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <h3>🎯 Threshold</h3>
        <h2>{THRESHOLD}</h2>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ==========================================
# LIVE CAMERA
# ==========================================

st.subheader("📷 Live Face Recognition")

camera_placeholder = st.empty()
status_placeholder = st.empty()

if camera_enabled:

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        st.error(
            "Unable to access webcam. "
            "Close other applications using your camera."
        )

    else:

        try:
            while True:

                ret, frame = camera.read()

                if not ret:
                    st.error("Unable to capture camera frame.")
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
                debug_results = []

                for (x, y, w, h) in faces:

                    face = gray[y:y+h, x:x+w]

                    face = cv2.resize(
                        face,
                        (200, 200)
                    )

                    label_id, confidence = recognizer.predict(face)

                    # Debug values
                    debug_results.append({
                        "ID": int(label_id),
                        "Name": str(labels.get(label_id, "Unknown")),
                        "Distance": round(float(confidence), 2)
                    })

                    # Recognition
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

                    cv2.putText(
                        frame,
                        f"{name} | {confidence:.1f}",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2
                    )

                # Convert to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                camera_placeholder.image(
                    rgb_frame,
                    channels="RGB",
                    use_container_width=True
                )

                # Live debug
                debug_placeholder.json({
                    "Threshold": THRESHOLD,
                    "Faces detected": len(faces),
                    "Predictions": debug_results
                })

                # Status
                status_placeholder.markdown(
                    f"""
                    <div class="status-card">
                        🟢 Recognized: {recognized_count}
                        &nbsp;&nbsp; | &nbsp;&nbsp;
                        🔴 Unknown: {unknown_count}
                        &nbsp;&nbsp; | &nbsp;&nbsp;
                        👥 Total: {len(faces)}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                time.sleep(0.03)

        except Exception as e:

            st.error(f"Camera error: {e}")

        finally:

            camera.release()
            camera_placeholder.empty()

else:

    st.info(
        "📷 Camera is stopped. "
        "Enable Start Camera in the sidebar to begin."
    )

    debug_placeholder.info(
        "Waiting for camera..."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <center>
        <p>
        Built with Python, OpenCV & Streamlit
        </p>
        <p>
        🚀 Day 19 - 30 Days of AI Learning
        </p>
    </center>
    """,
    unsafe_allow_html=True
)
