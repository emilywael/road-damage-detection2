# 🛣️ Road Damage Object Detection with YOLO

An end-to-end computer vision project that trains, compares, and deploys multiple YOLO model versions to detect and localize road damage (cracks, potholes) from images in real time.

![demo](assets/demo.gif)
<!-- Replace with an actual screen recording or screenshot of your app -->

---

## 📌 Project Overview

Road infrastructure monitoring is expensive and slow when done manually. This project explores whether modern YOLO object detectors can automatically identify and localize road damage from images, comparing multiple architectures to find the best accuracy/speed tradeoff for real-world deployment.

**Pipeline:** Data prep → Multi-model training → Hyperparameter tuning → Comparative evaluation → Deployment app

---

## 🎯 Objectives

- Train and compare **3 YOLO architectures** on the same road damage dataset
- Perform hyperparameter tuning on the top-performing model
- Evaluate models on **mAP, Precision, Recall, IoU, inference speed (FPS), and model size**
- Deploy the best model in an interactive web app

---

## 🗂️ Dataset

**[Road Damage Dataset (RDD2022)](https://github.com/sekilab/RoadDamageDetector)**

- Damage classes: Longitudinal Crack, Transverse Crack, Alligator Crack, Pothole
- Annotations converted from Pascal VOC (XML) → YOLO format
- Split: 70% train / 20% val / 10% test

---

## 🤖 Models Compared

| Model | Type | Notes |
|---|---|---|
| YOLOv8n | Anchor-free, CNN-based | Well-established baseline |
| YOLOv10n | NMS-free architecture | Newer, faster inference |
| YOLO11n | Latest Ultralytics release | Best accuracy/speed tradeoff (Ultralytics claims) |

All models trained from COCO-pretrained weights (transfer learning), nano variants for efficient training/inference.

---

## 📊 Results

| Model | mAP50 | mAP50-95 | Precision | Recall | Inference (ms) | FPS | Size (MB) |
|---|---|---|---|---|---|---|---|
| YOLOv8n | — | — | — | — | — | — | — |
| YOLOv10n | — | — | — | — | — | — | — |
| YOLO11n | — | — | — | — | — | — | — |

<!-- Fill in after running the notebook. Add model_comparison.png chart below -->
![comparison chart](assets/model_comparison.png)

### 🔍 Key Findings
- *[Fill in: which model won on accuracy vs. speed]*
- *[Fill in: impact of hyperparameter tuning]*
- *[Fill in: deployment recommendation — best model for real-time use]*

---

## 🚀 Deployment App

Built with **Streamlit** for real-time image-based road damage detection.

### Run locally
```bash
git clone https://github.com/<your-username>/road-damage-detection.git
cd road-damage-detection
pip install -r requirements.txt
streamlit run app.py
```

### Features
- Upload an image and get instant damage detection with bounding boxes
- Adjustable confidence threshold
- Displays detected damage class + confidence score

---

## 🗃️ Project Structure

```
road-damage-detection/
├── notebooks/
│   └── Road_Damage_Detection.ipynb    # training + comparison notebook
├── models/
│   └── best_road_damage_model.pt      # exported best-performing model
├── app/
│   └── app.py                          # Streamlit deployment app
├── assets/
│   ├── demo.gif
│   └── model_comparison.png
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

- **Ultralytics YOLO** (v8, v10, v11)
- **PyTorch**
- **Streamlit**
- **Google Colab** (GPU training)
- **OpenCV / Pillow** (image handling)

---

## 📈 Future Improvements

- Add video/webcam real-time detection mode
- Expand dataset to multiple countries in RDD2022 for better generalization
- Quantize/export to ONNX or TFLite for mobile deployment
- Add severity classification on top of detection

---

## 👤 Author

*[Your name]* — CS student, interested in AI/CV applications for real-world infrastructure problems.

[LinkedIn](#) · [GitHub](#)
