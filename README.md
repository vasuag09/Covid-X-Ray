# COVID-19 Chest X-Ray Image Classification (Transfer Learning + Grad-CAM Analysis)

This project explores deep learning for medical image classification using the COVID-19 CXR Image Dataset (Kaggle). The aim was to build a multi-class classifier (COVID / Viral Pneumonia / Normal) using CNNs, DenseNet121, and Grad-CAM interpretability.

The final outcome reveals a critical real-world ML lesson:
**Medical imaging models can appear accurate while actually learning dataset artifacts instead of pathology.**

This repo documents the full experimentation process, model development, evaluation, and interpretability results — including the discovery of shortcut learning that led to discontinuing the model (rightfully).

## 📌 Project Summary

- Built baseline CNN models
- Applied extensive data preprocessing and augmentation
- Implemented DenseNet121 transfer learning
- Fine-tuned last layers with very low learning rate
- Used medical-appropriate metrics: Recall, AUC, Accuracy
- Applied Grad-CAM to inspect model behavior
- Found that the model focused on borders and text markers, not lungs
- Concluded the dataset was too unclean for meaningful clinical modeling

This demonstrates a realistic medical ML failure case — and the exact pitfalls researchers face with public COVID datasets.

## 📂 Dataset

**Kaggle:** COVID CXR Image Dataset (Research Version)

Contains three classes:
- COVID
- Normal
- Viral Pneumonia

**Issue identified:**
The images have inconsistent cropping, borders, text overlays ("AP", "R", "L"), scanner noise differences, and unequal acquisition setups. These caused shortcut learning in the model, confirmed by Grad-CAM.

## 🧠 Models Used

### 1. Baseline CNN
- Stacked Conv2D → MaxPool → Dense layers
- L2 regularization, BatchNorm, Dropout
- Trained but showed signs of underfitting and noisy generalization

### 2. DenseNet121 (Transfer Learning)
- `include_top=False`, ImageNet weights
- Grayscale → RGB conversion
- Full training pipeline:
    - Freeze backbone
    - Train top layers
    - Unfreeze last 100 layers
    - Fine-tune with `Adam(lr=1e-5)`

Despite correct methodology, Grad-CAM revealed the model was not learning medically relevant regions.

## 📊 Evaluation Metrics

Used metrics appropriate for medical imaging:
- Accuracy
- Recall (critical for disease detection)
- AUC (class separability)

But metrics alone were misleading without interpretability.

## 🔥 Grad-CAM Interpretability

Grad-CAM revealed shortcut learning:
- High activation on bottom right corners
- High activation on top borders
- Zero activation inside lungs
- Model attending to scanner artifacts, not anatomy

**Example:**
```
[Original X-Ray]   [Heatmap]   [Overlay]
→ Model focuses on bright corner + text instead of lungs
```

This validates that the dataset is unsuitable for a clinically meaningful model without heavy cleaning (cropping, masking text, CLAHE normalization, etc.).

## 🛑 Why the Project Was Stopped

After confirming artifact-driven behavior, continuing training would produce:
- Misleading accuracy
- Clinically invalid predictions
- Unreliable feature learning

Therefore, the decision was made to stop the project — the correct engineering call when a dataset is fundamentally flawed.

This outcome is a realistic and valuable ML experience.

## 🧩 Key Lessons Learned

1. Data quality > model quality
2. Medical datasets often contain hidden biases
3. Transfer learning models quickly exploit shortcuts
4. Grad-CAM is essential for trustworthy ML
5. Not all public COVID datasets are usable
6. Stopping a project early is sometimes the best decision

## 📈 What's Next

To continue developing strong deep learning skills:
- Build a clean CV project (e.g., Pneumonia X-Ray, Food-101, Intel Images)
- Move into RNNs for sequence learning
- Progress toward Transformers and attention-based models
- Focus on NLP / LLM engineering after foundation models

## 📁 Repository Structure

```
.
├── Covid_CXR_Image_Recognition.ipynb  # Main notebook
├── README.md                          # Project documentation
└── /data                              # Dataset (not included)
```

## ⚠️ Disclaimer

This project is **not suitable for clinical use**. Models trained on unclean data can produce dangerously misleading predictions. This work is for educational and research exploration only.
