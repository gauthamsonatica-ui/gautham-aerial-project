# 📡 Aerial Object Classification & Detection (Bird vs. Drone)

**A deep learning computer vision system that classifies aerial imagery as Bird or Drone using transfer learning (MobileNetV2), with optional real-time object detection via YOLOv8, deployed through an interactive Streamlit application.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![TensorFlow](https://img.shields.io/badge/DL-TensorFlow%2FKeras-FF6F00.svg)](https://www.tensorflow.org/)
[![YOLOv8](https://img.shields.io/badge/Detection-YOLOv8-purple.svg)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B.svg)](https://streamlit.io/)

---

## 📌 Overview

**Aerial Object Classification & Detection** is a computer vision system built to distinguish **birds from drones** in aerial imagery — a distinction critical for security surveillance, wildlife protection, and airspace safety. The project combines a **transfer-learning image classifier (MobileNetV2)** with an **optional YOLOv8 object detector** for real-time localization, and ships as a live, interactive **Streamlit** application.

> **Why it matters:** Reliable Bird/Drone discrimination supports use cases ranging from preventing wind-farm and airport bird collisions to flagging unauthorized drones in restricted airspace — scenarios where a false classification carries real operational risk.

---

## 🎯 Problem Statement

This project develops a deep learning-based solution that **classifies** aerial images into two categories — **Bird** or **Drone** — and optionally performs **object detection** to locate and label these objects in real-world scenes. The solution supports security surveillance, wildlife protection, and airspace safety, where accurate identification between drones and birds is critical.

The approach builds a transfer-learning classification model and optionally implements **YOLOv8** for real-time object detection, with the final solution deployed via **Streamlit** for interactive use.

---

## 🌍 Domain

**Aerial Surveillance · Wildlife Monitoring · Security & Defense Applications**

---

## 🛠️ Skills Demonstrated

- Deep Learning & Computer Vision
- Image Classification & Object Detection
- Transfer Learning (MobileNetV2 / ResNet50 / EfficientNetB0)
- Data Preprocessing & Augmentation
- YOLOv8 (optional real-time object detection)
- Model Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
- Streamlit Deployment

---

## 🚀 Real-Time Business Use Cases

1. **Wildlife Protection** — detect birds near wind farms or airports to prevent accidents
2. **Security & Defense Surveillance** — identify drones in restricted airspace for timely alerts
3. **Airport Bird-Strike Prevention** — monitor runway zones for bird activity
4. **Environmental Research** — track bird populations using aerial footage without misclassification

---

## 📊 Datasets

### Classification Dataset (Binary: Bird / Drone)

| Split | Bird | Drone |
|---|---|---|
| **Train** | 1,414 | 1,248 |
| **Valid** | 217 | 225 |
| **Test** | 121 | 94 |

- **Data type:** RGB images, `.jpg` format
- **Task:** Binary image classification

### Object Detection Dataset (YOLOv8 Format)

- **3,319** images with corresponding YOLOv8-format `.txt` annotations
- Bounding box format: `<class_id> <x_center> <y_center> <width> <height>`
- **Split:** Train (2,662) · Validation (442) · Test (215)

---

## 🏗️ Pipeline Architecture

```
Raw Aerial Image Dataset (train / valid / test)
        │
        ▼
tf.data Pipeline (image_dataset_from_directory)
   ├── Resize → 224×224
   ├── Binary label mode
   └── Shuffle (train only)
        │
        ▼
MobileNetV2 Preprocessing (preprocess_input)
        │
        ▼
Performance Optimization
   ├── .cache()      — RAM-cached tensors
   └── .prefetch()   — AUTOTUNE pipelining
        │
        ▼
Transfer Learning Model
   ├── MobileNetV2 (frozen, ImageNet weights)
   ├── GlobalAveragePooling2D
   ├── Dense(128, relu) → Dropout(0.5)
   └── Dense(1, sigmoid)  — binary output
        │
        ▼
Training
   ├── EarlyStopping (patience=3, restore_best_weights)
   └── ModelCheckpoint (save_best_only, monitor=val_loss)
        │
        ▼
Evaluation
   ├── Test Accuracy
   ├── Confusion Matrix
   └── Classification Report (Precision / Recall / F1)
        │
        ▼
[Optional] YOLOv8 Object Detection
   ├── data.yaml config
   ├── Train / Validate
   └── Bounding-box inference
        │
        ▼
Streamlit Deployment
   ├── Image upload
   ├── Live classification + confidence score
   └── (Optional) YOLOv8 bounding-box visualization
```

---

## 🧠 Model Architecture

**Base classifier:** `MobileNetV2` (ImageNet pretrained, frozen base for fast, lightweight inference)

```
Input (224×224×3)
 → MobileNetV2 (frozen, include_top=False)
 → GlobalAveragePooling2D
 → Dense(128, activation='relu')
 → Dropout(0.5)
 → Dense(1, activation='sigmoid')   # Bird (0) / Drone (1)
```

- **Optimizer:** Adam
- **Loss:** Binary Crossentropy
- **Callbacks:** EarlyStopping + ModelCheckpoint (best `val_loss`)
- **Optional extensions:** Custom CNN from scratch; additional transfer-learning backbones (ResNet50, EfficientNetB0) for model comparison

---

## 📈 Evaluation

- **Test-set accuracy**, confusion matrix, and full classification report (precision, recall, F1-score) generated per class (Bird / Drone)
- Accuracy/loss curves tracked across training epochs
- Multiple architectures (Custom CNN, transfer-learning backbones) compared on accuracy, training time, and generalization before selecting the deployment model

---

## 📱 Streamlit Application

The app (`app.py`) provides a real-time inference dashboard:

- **Image upload** — accepts `.jpg` / `.jpeg` / `.png`
- **Live classification** — runs the trained MobileNetV2 model and returns **Bird** or **Drone** with a confidence score
- **(Optional) YOLOv8 detection overlay** — displays bounding boxes for object localization
- Styled with a custom dark "HUD"-inspired interface for an aerial-surveillance aesthetic

**Run locally:**
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 📁 Repository Structure

```
Aerial-Object-Classification-Detection/
├── notebooks/
│   └── aerial_prediction.ipynb / .py     # Full pipeline: data → training → evaluation
├── app.py                                 # Streamlit web application
├── models/
│   ├── best_mobilenet_model.h5            # Trained classification model
│   └── class_indices.json                  # Class name ↔ index mapping
├── yolov8/                                # (Optional) YOLOv8 training config & weights
│   └── data.yaml
├── requirements.txt
└── README.md
```

---

## ⚙️ Getting Started

### Prerequisites
- Python 3.10+
- GPU recommended for training (CPU sufficient for inference)

### Installation
```bash
git clone https://github.com/<your-username>/Aerial-Object-Classification-Detection.git
cd Aerial-Object-Classification-Detection
pip install -r requirements.txt
```

### Train the Classifier (optional — pretrained weights included)
```bash
python train_classifier.py
```
Generates `best_mobilenet_model.h5` and `class_indices.json`.

### Run the App
```bash
streamlit run app.py
```

---

## 🏷️ Technical Tags

`computer vision` `deep learning` `image classification` `object detection` `cnn` `yolov8` `transfer learning` `mobilenetv2` `data augmentation` `model evaluation` `streamlit deployment` `aerial surveillance ai` `tensorflow` `keras`

---

## 📦 Project Deliverables

- Trained models (Custom CNN, Transfer Learning, YOLOv8 optional)
- Streamlit app for classification/detection
- Scripts & notebooks for preprocessing, training, evaluation
- Model comparison report
- Well-structured, documented GitHub repository

---

## ⏳ Timeline

Completed and submitted within **10 days** of project assignment.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

Project developed as part of the **GUVI × HCL "Skill Up. Level Up"** Data Science / AI-ML capstone program.
