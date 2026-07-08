# ⚡ PRISM Quickstart Guide

Get the PRISM Scam Detection System running locally in minutes.

## 📋 Prerequisites

Before starting, ensure you have:
1. **Python 3.8+** installed.
2. **Tesseract OCR** installed on your system if you want to use the Screenshot OCR analysis feature:
   - **Windows**: Install via installer (e.g., from UB Mannheim) and add it to your System PATH or update its path in `src/ocr_scanner.py`.
   - **macOS**: `brew install tesseract`
   - **Linux**: `sudo apt-get install tesseract-ocr`

---

## ⚙️ Setup Instructions

### 1. Set Up Virtual Environment

It is highly recommended to use a virtual environment to manage dependencies:

```bash
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows (cmd):
.venv\Scripts\activate
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On macOS/Linux:
source .venv/bin/activate
```

### 2. Install Dependencies

Install the required core packages using pip:

```bash
pip install -r requirements.txt
```

### 3. Verify Your Environment

PRISM comes with a diagnostic script to check if all dependencies, directories, and model files are ready for execution:

```bash
python verify_setup.py
```

Ensure that the overall status displays `[OK] READY FOR DEMO!`.

---

## 🚀 Running the Platform

Once verified, launch the Flask web application:

### Quick Launch (Windows)
Simply double-click the **`start_PRISM.bat`** file located in the root of the `PRISM` folder.

### Command Line Launch
Run the application server using python:

```bash
python app.py
```

### Accessing the Web UI
Open your browser and navigate to:
- **Main Scam Scanner**: [http://localhost:5000](http://localhost:5000)
- **Analytics Dashboard**: [http://localhost:5000/dashboard](http://localhost:5000/dashboard)

---

## 🛠️ Testing Your Setup

1. **Text Analysis**: Enter a suspicious message on the main page like: `URGENT: Your account has been compromised. Log in here immediately: http://scam-bank-alert.com`.
2. **Screenshot OCR**: Take a screenshot of a suspicious email/SMS and upload it on the "Screenshot" tab.
3. **Deepfake Detector**: Upload an image or video to scan it for synthetic AI generation markers.
4. **Live Dashboard**: Navigate to `/dashboard` to view real-time metrics and charts.
