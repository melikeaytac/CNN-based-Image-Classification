# CNN-based Image Classification for Beverage Detection


## Overview

A **real-time object detection and classification system** for smart refrigerator inventory management. Uses YOLOv8 Nano (detection) + MobileNetV3 (classification) to identify 9 beverage types from camera feeds.

**Handles real-world challenges:** varying lighting, partial occlusions, metallic reflections, multiple items per frame.



---

## Dataset & System

### Dataset

| Property | Details |
|----------|---------|
| **Name** | Smart Fridge Dataset |
| **Size** | 10,350 images (after augmentation) |
| **Split** | 70% train, 15% val, 15% test |
| **Classes** | 9 beverage categories (Cola, Fanta, Pepsi, RedBull, Sprite, Ice Tea, etc.) |
| **Format** | YOLO format (416×416 images + annotation labels) |
| **Balance** | Perfectly balanced (no class imbalance) |

**Augmentation:** Gaussian blur, median blur, grayscale, CLAHE to simulate real-world fridge conditions.

### System Architecture

Three-stage ensemble pipeline:
1. **YOLOv8 Nano** → Detects beverages & generates bounding boxes
2. **Crop & Refinement** → Extracts detected regions
3. **CNN Classifier** → Predicts final beverage category

**Hardware:** Dual-camera setup (opposite corners) with confidence-based voting for handling occlusions.

---

## Models & Results

### Models Implemented

| Model | Type | Purpose | Notes |
|-------|------|---------|-------|
| **YOLOv8 Nano** | Detection | Localize beverages | 3.2M params, <50ms inference |
| **MobileNetV3 Small (Scratch)** | Classification | Dataset-specific learning | 2.5M params |
| **MobileNetV3 Small (Pretrained)** | Classification | Transfer learning (frozen backbone) | **✅ RECOMMENDED** |
| **ResNet18 (Pretrained)** | Classification | Feature extraction baseline | 11.2M params |
| **ResNet50 (Scratch)** | Classification | Deep residual network | 25.5M params |

---

## Results & Performance

### Detection Performance (YOLOv8 Nano)

| Metric | Value |
|--------|-------|
| **mAP@0.5** | 0.992 |
| **Precision** | 0.991 |
| **Recall** | 0.993 |
| **F1-Score** | 0.9994 |

### Classification Performance

| Model | Accuracy | Recommended |
|-------|----------|-------------|
| **MobileNetV3 (Pretrained)** | **98.26%** | ✅ YES |
| **MobileNetV3 (Scratch)** | 99.94% | ⚠️ Overfitted |
| **ResNet18 (Pretrained)** | 96.96% | No |
| **ResNet50 (Scratch)** | 99.94% | ⚠️ Overfitted |

**Key Finding:** Models trained from scratch achieve higher accuracy (99.94%) but show signs of overfitting. MobileNetV3 pretrained (98.26%) offers better generalization and is recommended for production.

Per-class performance is balanced across all 9 categories with no class-specific bias.

---

## Quick Start

### Installation

```bash
# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics==8.4.35 opencv-python scikit-learn matplotlib numpy pillow

# Dataset format: YOLO style (images + annotation labels)
# Resize images to 416×416 pixels
```

### Basic Inference

```python
from ultralytics import YOLO
import cv2

# Load models
detector = YOLO('weights/yolov8n.pt')
classifier = torch.jit.load('weights/mobilenet_classifier.pt')

# Detect & classify
image = cv2.imread('test.jpg')
detections = detector(image)

# Extract and classify each detection
for box in detections[0].boxes:
    x1, y1, x2, y2 = box.xyxy[0]
    crop = image[int(y1):int(y2), int(x1):int(x2)]
    # Classify crop...
```

See `AIE5505-Assignment.ipynb` for complete code examples and **read the PDF report for full technical details**.

---

## Key Findings

1. **YOLOv8 Nano is excellent for detection** - mAP@0.5 = 0.992, handles occlusions well

2. **Pretrained models beat from-scratch training** - MobileNetV3 pretrained (98.26%) generalizes better than models trained from scratch (99.94%, signs of overfitting)

3. **Dataset is well-balanced** - Equal class distribution, no bias toward any beverage category

4. **System handles real-world challenges:**
   - Lighting variations (via CLAHE augmentation + pretrained features)
   - Partial occlusions (via dual-camera voting mechanism)
   - Metallic reflections (via augmentation training)

5. **Edge deployment is feasible** - <50ms inference time, small model sizes, fits on Jetson devices

---

## Recommendations

### ⭐ Production Deployment

**Recommended Model Combination:**
```
YOLOv8 Nano (Detection) + MobileNetV3 Pretrained (Classification)
```

**Why?**
- Best generalization (98.26% accuracy)
- Lightweight (2.5M + 3.2M parameters)
- Real-time capable (<50ms per frame)
- Easy edge deployment
- Pretrained features for robustness

### Hardware Setup

- **Primary:** Main camera + NVIDIA Jetson Orin Nano (8GB)
- **Multi-View:** Secondary camera (opposite corner) with confidence-based voting
- **Benefits:** Handles occlusions, reduces false positives, improves robustness

### Future Improvements

1. **Data:** Expand to 15,000+ images with edge cases
2. **Monitoring:** Track detection recall and classification precision
3. **Deployment:** Retrain on real deployment edge cases
4. **Expansion:** Add more classes, track inventory over time

For detailed recommendations and improvement roadmap, **see the PDF report**.

---

## Conclusion

This project successfully demonstrates a **complete real-world deep learning pipeline** for smart refrigerator inventory management. The combination of **YOLOv8 Nano** (mAP@0.5 = 0.992) and **MobileNetV3 Pretrained** (98.26% accuracy) provides optimal balance between accuracy, efficiency, and deployment capability.

**Key Achievements:**
- ✅ Near-perfect object detection (mAP@0.5 = 0.992)
- ✅ High-accuracy classification (98.26%)
- ✅ Real-time inference (< 50ms per frame)
- ✅ Lightweight models for edge deployment
- ✅ Production-ready system

**For detailed technical information, see the accompanying PDF report.**

---

**📁 Project Files:**
- `AIE5505-Assignment.ipynb` - Complete implementation & experiments
- `Assignment_Report-*.pdf` - Detailed academic report with all technical details
- `README.md` - This file
