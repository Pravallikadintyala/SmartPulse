# SmartPulse 

**SmartPulse** is an AI-powered web application that analyses ECG (Electrocardiogram) images to detect cardiovascular diseases early. It provides instant, accurate cardiac condition classification using a trained machine learning model — directly from your browser.

---

## How to Start the App

### Prerequisites

Make sure you have **Python 3.8+** installed. Then install the required dependencies:

```bash
pip install flask opencv-python numpy joblib scikit-learn werkzeug
```

### Run the App

```bash
# 1. Navigate to the project folder
cd SmartPulse

# 2. Start the Flask development server
python app.py
```

Then open your browser and visit:

```
http://127.0.0.1:5000
```

The app opens directly on the home page — there is no login or registration step.

---

##  Algorithm Used

### Random Forest Classifier

SmartPulse uses a **Random Forest** ensemble learning algorithm trained on ECG image data.

| Step | Details |
|------|---------|
| **Input** | ECG image (JPG/PNG), resized to 128×128 pixels (grayscale) |
| **Feature Extraction** | Raw pixel values flattened into a 1D feature vector (16,384 features) |
| **Model** | `RandomForestClassifier` with `n_estimators=100`, `random_state=42` |
| **Train/Test Split** | 80% training / 20% testing |
| **Output** | One of 4 cardiac condition classes |

---

##  Detected Conditions

| Condition | Description |
|-----------|-------------|
| **Normal** | Healthy heartbeat with regular rhythm and normal electrical activity |
| **Abnormal Heartbeat** | Signs of arrhythmia — irregular or skipped beats |
| **History of MI** | Evidence of a past myocardial infarction (heart attack) |
| **Myocardial Infarction** | Acute heart attack — requires immediate medical attention |

---

##  Project Structure

```
SmartPulse/
├── app.py                  # Flask web application (routes: / and /predict)
├── ECG_Classifier.py       # Model training script
├── predict_ecg.py          # Standalone script for testing predictions on a single image
├── ecg_rf_model.pkl        # Pre-trained Random Forest model
├── static/
│   └── style.css           # UI design system (interactivity is inline in the templates)
├── templates/
│   ├── index.html          # Home page — hero, about, how-it-works, upload form
│   └── result.html         # Prediction result page
└── uploads/                # Uploaded ECG images (auto-created)
```

---

##  Tech Stack

- **Backend:** Python, Flask
- **ML Model:** scikit-learn (Random Forest)
- **Image Processing:** OpenCV, NumPy
- **Frontend:** HTML5, Vanilla CSS, JavaScript
- **Model Serialization:** joblib

---

> ⚠️ *SmartPulse is a research/demo tool and is not a substitute for professional medical diagnosis. Always consult a qualified cardiologist.*
