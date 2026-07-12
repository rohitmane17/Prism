# 🛡️ PRISM: Privacy-First Multilingual Scam Detection System

PRISM is a state-of-the-art cybersecurity and scam detection platform designed to protect users from modern digital threats in real-time. Built with a privacy-first architecture, it processes text, screenshots, URLs, and media entirely in-memory.

## 🚀 Key Features

- **📝 Multilingual Message Analysis**: Fine-tuned multilingual language model (based on `DistilBERT`) capable of identifying scam patterns, urgency tactics, financial fraud, and phishing attempts across 22+ languages (including Hindi, Tamil, Telugu, Bengali, Kannada, and more).
- **📸 Screenshot OCR Scanner**: Upload screenshots of suspicious messages or interfaces to extract text and analyze it using the core AI engine.
- **🔗 Deep URL Scanner**: Analyzes links extracted from messages or entered directly, identifying phishing, deceptive domains, domain age threats, and known blacklists.
- **🎭 Deepfake & AI Image Detector**: Scans images and videos for facial manipulation or generic synthetic AI-generated content (utilizing a combination of a custom-trained EfficientNet-B0 and HuggingFace models).
- **📊 Interactive Real-time Dashboard**: Track scam demographics, trending threat vectors, risk level distributions, and live global cyber threat levels pulled from the SANS Internet Storm Center.
- **🧠 Continuous Active Learning**: Refines and customizes the deepfake detector on user-provided feedback data.
- **🎬 Video Deepfake Detection (scaffolding)**: Architecture ready for frame-by-frame video analysis reusing the existing image detection pipeline.

---

## 🛠️ Tech Stack

- **Backend**: Flask (Python 3.8+)
- **Machine Learning**: PyTorch, Transformers (HuggingFace Hub), Scikit-Learn
- **OCR Engine**: Tesseract OCR (via `pytesseract`)
- **Frontend**: Vanilla CSS (sleek dark mode / glassmorphism UI), Bootstrap 5, Chart.js

---

## 📦 Directory Structure

```text
PRISM/
├── app.py                      # Main Flask application server
├── AGENT_CONTEXT.md            # AI session memory & project context
├── verify_setup.py             # System diagnostics & setup verification
├── requirements.txt            # System dependencies
├── start_PRISM.bat             # Quick launch script (Windows)
├── src/                        # Core backend source modules
│   ├── __init__.py             # Package imports
│   ├── database.py             # SQLite report & URL scanning database
│   ├── deepfake_scanner.py     # AI & Deepfake media analyzer
│   ├── inference.py            # Multilingual NLP text scanner
│   ├── ocr_scanner.py          # Screenshot Tesseract OCR processor
│   ├── url_scanner.py          # Domain age, WHOIS, & safety checker
│   ├── c2pa_scanner.py         # C2PA provenance metadata scanner
│   ├── utils.py                # Helper utilities and feature extractors
│   └── video_detection/        # Video deepfake detection scaffold
│       ├── __init__.py
│       ├── routes.py
│       ├── service.py
│       ├── frame_extractor.py
│       ├── face_cropper.py
│       ├── temporal_analysis.py
│       └── utils.py
├── static/                     # CSS stylesheets, frontend JS & assets
├── templates/                  # Flask Jinja2 HTML templates
├── models/                     # Trained ML model weights and configs
├── uploads/videos/             # Uploaded video files
├── processed/videos/           # Processed video outputs
└── temp/
    ├── frames/                 # Extracted video frames
    └── faces/                  # Cropped face images
```

---

## 🔒 Privacy & Security

PRISM is engineered from the ground up for **absolute privacy**:
1. **Zero Message Logging**: Your raw text inputs and analyzed screenshots are processed completely in-memory and are never written to a permanent disk or database.
2. **Local Inference**: ML inference runs locally on your server or device. No external APIs are called for text or image classification.
3. **Anonymized Metrics**: Only high-level classification counts (scam category, language, timestamp) are stored in the local dashboard database for statistics—completely stripped of personal details.

---

## 🤝 Contributing

Contributions to improve detection accuracy, language coverage, and features are welcome! Please run `python verify_setup.py` to ensure your local environment is fully configured before submitting a pull request.

---

## 🧠 AI Session Context

See `AGENT_CONTEXT.md` for the full project memory — architectural decisions, session history, next steps, and key patterns. Read this file at the start of every AI-assisted session for continuity.
