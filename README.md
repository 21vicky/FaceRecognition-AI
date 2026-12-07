# 👤 FaceRecognition-AI

An AI-powered Face Detection and Recognition System built using Python, OpenCV, LBPH and Streamlit.

## 🚀 Project Overview

FaceRecognition-AI detects faces through a webcam and identifies registered users using the Local Binary Patterns Histograms (LBPH) algorithm.

It also attempts to classify unregistered faces as **Unknown** using a configurable confidence-distance threshold.

## ✨ Features

- Real-time face detection using OpenCV.
- Face registration with custom names.
- LBPH face recognition.
- Unknown-face classification.
- Live webcam recognition.
- Face count and confidence-distance display.
- Streamlit dashboard with dark UI.
- Model training using registered face images.

## 🛠️ Technologies Used

- Python
- OpenCV
- OpenCV Contrib
- NumPy
- Streamlit
- Pillow

## 📁 Project Structure

```text
FaceRecognition-AI/
│
├── face_detection.py
├── face_register.py
├── train_model.py
├── recognize.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

The `dataset/` and `model/` directories are generated locally and are excluded from GitHub.

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/21vicky/FaceRecognition-AI.git
cd FaceRecognition-AI
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ How to Run

**1. Detect faces**

```bash
python face_detection.py
```

**2. Register a face**

```bash
python face_register.py
```

**3. Train the recognition model**

```bash
python train_model.py
```

**4. Run live recognition**

```bash
python recognize.py
```

**5. Launch Streamlit dashboard**

```bash
streamlit run app.py
```

Register faces locally before training. The trained model is not included in the repository.

## 🧠 Recognition Algorithm

This project uses LBPH (Local Binary Patterns Histograms) for face recognition.

The algorithm compares detected face patterns against registered face data and returns a predicted identity with a distance score.

A configurable threshold is used to classify uncertain matches as Unknown.

## 📊 Current Development Status

- [x] OpenCV face detection
- [x] Face registration
- [x] LBPH model training
- [x] Live webcam recognition
- [x] Unknown-face classification prototype
- [x] Streamlit dashboard
- [ ] Recognition threshold calibration
- [ ] Improved recognition accuracy
- [ ] Final application testing

## 🔒 Privacy Notice

This project processes facial images, which are biometric data. Only register people who have explicitly consented.

Personal face images and trained biometric models should remain local and should not be committed to a public repository.

This project is an educational prototype, not a secure authentication system.

## 👨‍💻 Author

**Vignesh U.**

GitHub: [@21vicky](https://github.com/21vicky)

---

---

📅 Daily Learning Progress

December 6, 2026

- Continued developing FaceRecognition-AI.
- Practiced face detection and recognition using Python and OpenCV.
- Worked on LBPH model training and face classification.
- Continued learning practical AI and Machine Learning concepts.

## Daily Development Log

Date: December 7, 2026

- Reviewed face recognition implementation.
- Verified offline test results.
- Preserved existing model and dataset.
- Real-world accuracy validation pending.

⭐ Part of my 30 Days of AI Learning Challenge.

⭐ Built as part of the 30 Days of AI Learning Challenge.
