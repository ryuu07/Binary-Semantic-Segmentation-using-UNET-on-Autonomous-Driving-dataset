# Binary Semantic Segmentation using U-Net on AIWD6

This project implements **binary semantic segmentation** using a modular deep learning pipeline built with PyTorch. The model is trained on the AIWD6 Dataset, a multi-task autonomous driving dataset containing annotations for segmentation, detection, and classification tasks.

---

## 📌 Overview

This repository demonstrates:

- 🧠 Implementation of **U-Net architecture** for segmentation  
- 🧱 Modular Python codebase (clean, scalable design)  
- 📓 Jupyter Notebook for experimentation & visualization  
- ⚙️ Training, testing, and inference pipelines  
- 📊 Evaluation using **IoU (Intersection over Union)**  

The task focuses on **binary segmentation**, where each pixel is classified as:
- **Foreground (1)**
- **Background (0)**

---

## 📂 Dataset

We use the **AIWD6 Dataset**, which is designed for autonomous driving under **transitional weather conditions**.

👉 Dataset link: https://huggingface.co/datasets/Kondapally/AIWD6

### Key Features:
- 🌦️ Weather transitions (e.g., cloudy → rainy)
- 🖼️ Image resolution: **512×512**
- 📦 ~4,800+ samples
- 🏷️ Supports:
  - Image Classification  
  - Object Detection  
  - **Semantic Segmentation**  
