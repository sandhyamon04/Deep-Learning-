# 🗑️ Smart Dustbin Overflow Detector

An AI-powered system that detects whether a dustbin is overflowing from a photo, using **MobileNetV2 Transfer Learning** and **Grad-CAM** visual explainability.

---

## 📌 Project Overview

| Property | Details |
|---|---|
| **Model** | MobileNetV2 (Transfer Learning) |
| **Task** | Binary Image Classification |
| **Classes** | Overflow / Not Overflow |
| **Accuracy** | ~98% |
| **Framework** | TensorFlow + Keras |
| **UI** | Streamlit (interactive) + Flask (REST API) |

---

## 🧠 How It Works

1. A dustbin image is uploaded (or taken via camera)
2. The image is resized to **128×128** and normalized
3. MobileNetV2 predicts a score between 0 (safe) and 1 (overflow)
4. **Grad-CAM** highlights the regions the AI used to make the decision
5. Metrics (Precision, Recall, F1, ROC) are displayed to evaluate model quality

---

## 📁 Project Structure

```
dustbin-overflow-detector/
│
├── dustbin_model.h5        ← Trained MobileNetV2 model
├── streamlit_app.py        ← Interactive UI (recommended)
├── app.py                  ← Flask REST API
├── requirements.txt        ← All Python dependencies
├── README.md               ← This file
│
├── templates/
│   └── index.html          ← HTML frontend for Flask
│
└── static/
    └── uploads/            ← Temporary image uploads (auto-cleaned)
```

---

## ⚙️ Setup & Installation

### Step 1 — Clone or download the project

```bash
git clone https://github.com/yourusername/dustbin-overflow-detector.git
cd dustbin-overflow-detector
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Make sure the model file is present

Place `dustbin_model.h5` in the **root folder** of the project (same folder as `streamlit_app.py`).

---

## ▶️ Running the App

### Option A — Streamlit UI (recommended)

```bash
streamlit run streamlit_app.py
```

Then open your browser at: `http://localhost:8501`

### Option B — Flask API

```bash
python app.py
```

Then open: `http://localhost:5000`

To call the prediction endpoint from code:

```python
import requests

with open("dustbin.jpg", "rb") as f:
    response = requests.post("http://localhost:5000/predict", files={"file": f})
    print(response.json())
```

Example response:
```json
{
  "label": "OVERFLOW",
  "confidence": 94.32,
  "raw_score": 0.9432,
  "status": "danger",
  "message": "Dustbin needs immediate attention!"
}
```

---

## 📊 Evaluation Metrics

This project uses four metrics, not just accuracy:

| Metric | Why It Matters Here |
|---|---|
| **Accuracy** | General correctness — but can be misleading on imbalanced data |
| **Precision** | Are the overflow alerts real? (Avoid false alarms) |
| **Recall ⭐** | Are we catching ALL overflows? **(Most important for waste management)** |
| **F1 Score** | Balance between Precision and Recall |
| **ROC-AUC** | Overall model quality across all thresholds |

> **Why Recall matters most:** A missed overflow (False Negative) means garbage piles up on the street — a public health risk. A false alarm (False Positive) just wastes a worker's time. Therefore, **high Recall is the top priority.**

---

## 🔍 Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) produces a **heatmap** showing which parts of the image the AI focused on when making its decision.

- 🔴 **Red/warm areas** → AI focused here strongly
- 🔵 **Blue/cool areas** → AI paid little attention here

This makes the model **interpretable** — you can verify the AI is looking at the bin, not the background.

---

## 🔒 Input Validation

The app validates every uploaded image:
- ✅ Must be `.jpg`, `.jpeg`, or `.png`
- ✅ Must be under 10 MB
- ✅ Must be decodable (not corrupted)
- ✅ Must be at least 10×10 pixels
- ✅ Must be a colour (3-channel) image

Invalid images are rejected with a clear error message.

---

## 🛠️ Technical Details

- **Model architecture:** MobileNetV2 pretrained on ImageNet, fine-tuned for binary classification
- **Input size:** 128×128 RGB
- **Output:** Sigmoid activation → probability of overflow
- **Threshold:** 0.5 (scores > 0.5 = OVERFLOW)
- **Grad-CAM:** Targets the last Conv2D layer, found dynamically by layer type (robust to architecture changes)

---

## 📦 Dependencies

See `requirements.txt`. Key packages:

- `tensorflow` — model loading and inference
- `opencv-python` — image processing
- `streamlit` — interactive web UI
- `scikit-learn` — Precision, Recall, F1, Confusion Matrix, ROC
- `matplotlib` — visualizations

---

## 👤 Author

Built as part of an AI/ML project on smart waste management using computer vision.

---

## 📄 License

MIT License — free to use, modify, and distribute.
