# Facial Emotion Detection using CNN

A real-time facial emotion detection project using Convolutional Neural Network (CNN), TensorFlow, Keras and OpenCV.

## Project Overview

This project detects human facial emotions using a trained CNN model.

The system uses a webcam to capture the user's face, detects the face using OpenCV Haar Cascade, and predicts the emotion using a CNN model.

## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- CNN
- Haar Cascade

## Project Features

- Real-time webcam emotion detection
- Face detection using OpenCV
- CNN-based emotion classification
- Grayscale image processing
- Real-time emotion prediction

## Project Structure

```text
Emotion_Deduction/
│
├── train.py
├── emotion.py
├── README.md
├── .gitignore
│
├── train/
│   └── Emotion Dataset
│
└── models/
    └── emotion_model.h5
