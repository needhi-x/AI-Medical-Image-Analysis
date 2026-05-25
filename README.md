# AI-Powered Medical Image Analysis System

## Overview
This project is a deep learning-based medical image classification system that detects diseases such as Pneumonia from chest X-ray images using Convolutional Neural Networks (CNN) / Transfer Learning.

It is designed as a **student portfolio project** using public datasets and simulation-based AI, since real hospital data is not accessible.

---

## Problem Statement
Manual diagnosis of medical images:
- Takes time
- Requires expert radiologists
- Can lead to human errors

This AI system helps to:
- Automate image classification
- Assist doctors in decision-making
- Reduce diagnostic time
- Improve accuracy

---

## Industry Use Cases
- Hospitals (Radiology departments)
- Diagnostic labs
- Health-tech AI systems
- Medical research

---

## AI Role
AI is used for:
- Disease detection (Pneumonia / Normal)
- Image feature extraction
- Pattern recognition
- Prediction assistance

---


## Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- CNN / Transfer Learning (MobileNet / ResNet)

---

## Dataset
Public datasets used:
- Chest X-ray Pneumonia Dataset (Kaggle)
- Normal vs Pneumonia labeled images

Classes:
- NORMAL
- PNEUMONIA

---

## Project Workflow
1. Load dataset
2. Preprocess images (resize, normalize)
3. Build CNN model
4. Train model
5. Validate model
6. Predict new images
7. Visualize results

---

## Architecture
Input Image → Preprocessing → CNN Model → Feature Extraction → Classification → Output Prediction

---

## Folder Structure
AI-Medical-Image-Analysis/
│
├── data/
├── src/
├── models/
├── outputs/
├── images/
├── notebooks/
├── docs/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore

---

## Installation

### Create Virtual Environment
```bash
python -m venv venv
```

### Activate Environment
Windows:
```bash
venv\Scripts\activate
```

Mac/Linux:
```bash
source venv/bin/activate
```

### Install Dependencies
pip install -r requirements.txt
---

## Requirements.txt
tensorflow
keras
numpy
opencv-python
matplotlib
scikit-learn
pillow

---

## Run Project
```bash
python main.py
```
---

## Output
- Model predicts: NORMAL or PNEUMONIA
- Shows confidence score
- Displays accuracy graph
- Displays confusion matrix

---

## Results

### Dashboard
![Dashboard](images/dashboard.png)

### Detected Normal
![Dashboard](images/normal_prediction.png)

### Accuracy
![Dashboard](images/accuracy.png)

---
## Future Improvements
- Add Grad-CAM explainability
- Deploy using Streamlit web app
- Improve accuracy using advanced models

--- 

## Learning Outcomes
- CNN model building
- Medical image processing
- Deep learning workflow
- GitHub project deployment
- AI healthcare simulation
---

## Author
Student AI Engineer
Project: AI-Powered Medical Image Analysis System
