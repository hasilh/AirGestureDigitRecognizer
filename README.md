# Air Gesture Digit Recognizer

A real-time air-writing digit recognition system using:

- OpenCV (Computer Vision)
- MediaPipe (Hand Tracking)
- TensorFlow (CNN Model)

## Features
- Draw digits in air
- Predict using trained CNN
- Collect custom dataset
- Retrain model for improved accuracy

## Controls
- S → Predict
- 0–9 → Save digit to dataset
- C → Clear
- Q → Exit

## Models Included
- train_model.py → MNIST baseline (domain mismatch)
- train_custom.py → Custom dataset model (improved real-world performance)

## How to Run

1. Install dependencies:
   pip install -r requirements.txt

2. Train custom model:
   python train_custom.py

3. Run application:
   python air_draw.py

---

## Project Overview

This project implements a real-time air-writing digit recognition system.

The system works in the following pipeline:

1. Hand Tracking:
   - MediaPipe detects the hand and tracks 21 landmarks.
   - The index fingertip is used as a virtual pen.

2. Air Drawing:
   - OpenCV creates a virtual canvas.
   - When the index finger is raised, lines are drawn on the screen.

3. Image Preprocessing:
   - The drawing is converted to grayscale.
   - The digit region is cropped using a bounding box.
   - Padding is added.
   - The image is resized to 28x28.
   - Colors are inverted to match training format.

4. Digit Prediction:
   - The processed image is passed to a Convolutional Neural Network (CNN).
   - The predicted digit is displayed in real time.

---

## Model Experiments

### 1. Baseline Model (train_model.py)

The first model was trained using the MNIST dataset.

- Dataset: 60,000 clean handwritten digits
- Model: CNN (Conv2D + MaxPooling + Dense + Softmax)
- Accuracy on MNIST test data: ~98%

However, performance on air-drawn digits was poor.

### Why It Failed

The MNIST dataset contains clean, centered, thin-stroke handwritten digits captured under controlled conditions.

Air-drawn digits captured via webcam have:
- Thicker strokes
- Noise
- Different centering
- Different pixel distribution
- Webcam artifacts

This caused a domain mismatch between training data and real input data, leading to degraded real-world accuracy.

---

### 2. Custom Model (train_custom.py)

To solve this issue, a custom dataset was collected using the air-writing system itself.

- Dataset: Air-drawn digits saved from webcam
- Same preprocessing pipeline used during training and prediction
- Model: CNN trained on custom dataset

This significantly improved real-time performance because:

Training domain = Testing domain

The model learned the actual distribution of air-written digits.

---

## Key Learning

This project demonstrates that:

- High benchmark accuracy does not guarantee real-world performance.
- Data relevance is more important than dataset size.
- Domain mismatch can significantly degrade model performance.
- Custom dataset training improves generalization for real-world inputs.
