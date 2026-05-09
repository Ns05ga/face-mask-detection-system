# 😷 Face Mask Detection System

A complete deep-learning project that detects whether a person is wearing a
face mask in real-time via webcam, on images, or on video files.

Built with **MobileNetV2 Transfer Learning** + **OpenCV DNN face detector**.

---

## 📁 Project Structure

```
face_mask_detection/
├── dataset/
│   ├── with_mask/          ← training images (filled after step 2)
│   └── without_mask/
├── models/                 ← saved model + plots (created at training)
├── screenshots/            ← saved screenshots / demo output
├── src/
│   ├── download_dataset.py ← Step 1: auto-downloads training data
│   ├── train_model.py      ← Step 2: trains MobileNetV2 CNN
│   ├── face_detector.py    ← helper: OpenCV DNN face detector
│   ├── detect_realtime.py  ← Step 3a: live webcam detection
│   ├── detect_image.py     ← Step 3b: run on image / video file
│   ├── evaluate_model.py   ← Step 4: metrics + confusion matrix
│   └── demo_no_webcam.py   ← Smoke test (no webcam or model needed)
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download dataset (~50 MB)
```bash
python src/download_dataset.py
```
This downloads ~7 500 labelled face images from GitHub.

### 3. Train the model (~5–15 min on CPU, ~2 min on GPU)
```bash
python src/train_model.py
```
Saves `models/mask_detector.h5` and `models/training_plot.png`.

### 4a. Real-time webcam detection
```bash
python src/detect_realtime.py
```
| Key | Action |
|-----|--------|
| Q   | Quit   |
| S   | Save screenshot |

### 4b. Detect on an image or video
```bash
python src/detect_image.py --input path/to/photo.jpg
python src/detect_image.py --input path/to/video.mp4 --output out.mp4
```

### 5. Evaluate (accuracy, F1, confusion matrix)
```bash
python src/evaluate_model.py
```

### Smoke test (no webcam or GPU required)
```bash
python src/demo_no_webcam.py
```
Saves a demo result to `screenshots/demo_result.jpg`.

---

## 🧠 Model Architecture

```
Input (224×224×3)
       │
MobileNetV2 (ImageNet pretrained, frozen)
       │
AveragePooling2D (7×7)
       │
Flatten → Dense(128, ReLU) → Dropout(0.5)
       │
Dense(2, Softmax) → [with_mask | without_mask]
```

**Why MobileNetV2?**
- Lightweight (~3.4M parameters) → runs in real time
- Pretrained features capture faces very well
- Only the head is trained → fast convergence

---

## 📊 Expected Performance

| Metric    | Value  |
|-----------|--------|
| Accuracy  | ~98–99% |
| Precision | ~98%   |
| Recall    | ~98%   |
| FPS (CPU) | 15–25  |
| FPS (GPU) | 40–60  |

---

## 🚀 Possible Enhancements

- [ ] Alert system (buzzer / email) when no mask detected
- [ ] Multi-camera / IP-camera support
- [ ] Flask / Streamlit web interface
- [ ] Export to TensorFlow Lite for mobile / Raspberry Pi
- [ ] Add "incorrect mask" as a third class

---

## 📚 References

- MobileNetV2: Howard et al. (2018)
- Dataset: chandrikadeb7/Face-Mask-Detection (GitHub)
- OpenCV DNN Face Detector: res10_300x300_ssd

---

## 🛠️ Requirements

- Python 3.8+
- TensorFlow 2.8+
- OpenCV 4.5+
- A webcam (for real-time detection only)
