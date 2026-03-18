# 🧠 Breast Cancer Classification using Dual-Branch CBAM Model

## 📌 Overview

This project presents an end-to-end deep learning pipeline for breast cancer classification using histopathological images from the **BreaKHis dataset**.

The proposed approach combines:

* A custom CNN branch
* A pre-trained MobileNetV2 branch
* CBAM (Convolutional Block Attention Module)

The model is designed to be:

* Efficient and relatively lightweight
* Accurate and well-balanced
* Suitable for experimentation in low-resource environments (GPU recommended)

---

## 🧠 Proposed Architecture

The model follows a **dual-branch design**:

### 🔹 CNN Branch

* Learns fine-grained texture features
* Captures cellular structures and local patterns

### 🔹 MobileNetV2 Branch

* Pretrained on ImageNet
* Extracts global semantic features
* Only last **30 layers are fine-tuned**

### 🔹 CBAM Attention

* Applied to both branches
* Enhances spatial and channel focus

### 🔹 Feature Fusion

* Concatenation of both branches
* Dense layers → Softmax classification

---

### 💡 Key Idea

Combining **local texture + global semantic features** improves classification performance significantly.

---

## 📁 Project Structure

```
breast_cancer_classification/
│
├── data/  # (not included - auto-generated)
│   ├── raw/
│   └── processed/
│
├── models/ # saved models
│   ├── cnn_model.keras
│   ├── dual_model.keras
│   └── mobilenet_model.keras
│
├── outputs/  # training logs 
│   ├── cnn_history.json
│   ├── cnn_class_weights.json
│   ├── dual_history.json
│   ├── dual_class_weights.json
│   ├── mobilenet_history.json
│   └── mobilenet_class_weights.json
│
├── results/ # evaluation outputs
│   ├── cnn_evaluation.json
│   ├── dual_evaluation.json
│   └── mobilenet_evaluation.json
│
├── src/
│   ├── data_preprocessing.py
│   ├── dataset.py
│   ├── augmentation.py
│   ├── model.py
│   ├── model_baselines.py
│   ├── train.py
│   └── eval.py
│
├── Breast_Cancer_Classification_Pipeline.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run (Local)

```bash
python src/data_preprocessing.py
python src/augmentation.py
python src/train.py
python src/eval.py
```

---

## ☁️ Run on Google Colab (Recommended if No GPU)

If your system does not have a GPU, you can run this project using the provided **Google Colab notebook**:

📓 **Breast_Cancer_Classification_Pipeline.ipynb**

---

### ✅ Why use the notebook?

* No local setup required
* Automatically downloads dataset
* Runs full pipeline end-to-end
* Provides **free GPU (Tesla T4)**

---

### 🚀 What the notebook does

The notebook performs:

1. Creates folder structure
2. Downloads dataset using KaggleHub
3. Copies dataset to working directory
4. Installs dependencies
5. Runs:

   * Preprocessing
   * Dataset pipeline
   * Augmentation
   * Training
   * Evaluation

---

### ⚠️ Important Notes

* Notebook uses `/content/...` paths (Colab environment)
* GPU must be enabled manually:

  ```
  Runtime → Change runtime type → GPU
  ```
* Training on CPU will be **very slow**

---

## 📊 Dataset

* **BreaKHis Dataset**
* Classes:

  * 0 → Benign
  * 1 → Malignant
* Magnifications:

  * 40X, 100X, 200X, 400X

---

### 🔽 Dataset Download

```python
kagglehub.dataset_download("ambarish/breakhis")
```

---

### 🔐 Kaggle Setup

1. Go to Kaggle → Account → Create API Token
2. Download `kaggle.json`

Place it in:

* Linux/Mac: `~/.kaggle/kaggle.json`
* Windows: `C:\Users\<username>\.kaggle\kaggle.json`

---

### 📌 Dataset Note

The `data/` folder is **not included in this repository** due to size constraints.

It will be automatically created when you run the pipeline.

- Dataset is downloaded using KaggleHub
- Preprocessing script generates:
  - train/
  - val/
  - test/ splits

No manual dataset setup is required (except Kaggle API configuration).

## 🤖 Model Types

* `"dual"` → CBAM Dual-Branch Model
* `"cnn"` → CNN baseline
* `"mobilenet"` → MobileNetV2 baseline

---

### ⚠️ IMPORTANT

Update `MODEL_TYPE` in BOTH:

```python
# train.py
MODEL_TYPE = "dual"

# eval.py
MODEL_TYPE = "dual"
```

---

## 🔧 Implementation Details

* Dual-input pipeline (same image to both branches)
* ImageNet normalization
* Fine-tuning last 30 layers
* Magnification-aware splitting
* Class weights for imbalance
* Class-specific augmentation
* Fixed random seeds

---

## 📊 Results

### 🔹 Overall

* Accuracy: **94.44%**

### 🔬 Magnification-wise

| Magnification | Accuracy |
| ------------- | -------- |
| 40X           | 95.67%   |
| 100X          | 94.17%   |
| 200X          | 94.27%   |
| 400X          | 93.56%   |

---

### 💡 Observations

* Strong generalization across magnifications
* Best performance at lower magnification
* Balanced false positives and false negatives

---

## 📌 Notes

* Dataset not included in repo
* Large files ignored via `.gitignore`
* GPU strongly recommended

---

## 🧑‍💻 Author

Developed as part of research work in deep learning for medical image analysis.
