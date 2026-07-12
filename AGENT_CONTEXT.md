# 🧠 PRISM Agent Context & Session Memory

> This file preserves the state of all AI-assisted development sessions.
> Read this at the beginning of every new session to regain full context.

---

## 📋 Project Overview

**PRISM** — Privacy-First Multilingual Scam Detection System.
A Flask-based cybersecurity platform that detects scams, deepfakes, and AI-generated content across text, images, and video.

**Tech Stack:**
- Backend: Flask (Python 3.8+)
- ML: PyTorch, Transformers (HuggingFace), Scikit-Learn
- OCR: Tesseract
- Frontend: Vanilla CSS (dark mode/glassmorphism), Bootstrap 5, Chart.js
- Database: SQLite

---

## 🏗️ Project Structure

```
prisum/PRISM/
├── app.py                          # Main Flask app — routes, config, blueprint registration
├── AGENT_CONTEXT.md                # THIS FILE — AI session memory
├── requirements.txt
├── src/
│   ├── __init__.py                 # Package imports
│   ├── inference.py                # Scam text classifier (DistilBERT)
│   ├── deepfake_scanner.py         # Image/video deepfake detection (EfficientNet-B0 + autoencoder)
│   ├── ocr_scanner.py              # Tesseract OCR from screenshots
│   ├── url_scanner.py              # URL threat analysis
│   ├── c2pa_scanner.py             # C2PA provenance metadata scanner
│   ├── database.py                 # SQLite reporting & statistics
│   ├── utils.py                    # Language detection, keyword extraction, risk scoring
│   └── video_detection/            # 🆕 Video deepfake detection scaffold (Jul 2026)
│       ├── __init__.py
│       ├── routes.py               # Blueprint: /video, /upload, /status, /result/<id>
│       ├── service.py              # VideoDetectionService orchestration
│       ├── frame_extractor.py      # Uniform + keyframe extraction via OpenCV
│       ├── face_cropper.py         # Face detection (DNN + Haar cascade fallback)
│       ├── temporal_analysis.py    # Temporal aggregation + anomaly scoring
│       └── utils.py                # Extension validation, safe filenames, cleanup, metadata
├── templates/
│   ├── index.html                  # Main UI page
│   └── dashboard.html              # Real-time analytics dashboard
├── static/
│   ├── style.css                   # Dark mode / glassmorphism styles
│   └── script.js                   # Frontend logic
├── models/
│   ├── prism-ai-detector/          # AI image detection model (EfficientNet-B0)
│   ├── prism-scam-detector/        # Scam text classifier (DistilBERT)
│   └── prism-3class-detector/      # 3-class detector (real / AI / deepfake)
├── data/
│   ├── scam_reports.db             # SQLite database
│   └── user_feedback/              # Active learning feedback images
├── uploads/videos/                 # 🆕 Uploaded videos
├── processed/videos/               # 🆕 Processed video outputs
└── temp/
    ├── frames/                     # 🆕 Extracted video frames
    └── faces/                      # 🆕 Cropped face images
```

---

## 🔧 What Was Built (Session: Jul 10, 2026)

### Video Deepfake Detection Scaffolding

**Goal:** Create the project architecture for video deepfake detection WITHOUT implementing the AI model. The future video detection must reuse the existing `deepfake_scanner.py` inference pipeline.

**Key decisions:**
1. **No model duplication** — All frames are fed to `DeepfakeScanner.analyze_image()` via the singleton `get_deepfake_scanner()`
2. **New package**: `src/video_detection/` — clean separation from existing code
3. **Blueprint**: `video_bp` registered at module level in `app.py`
4. **Routes return JSON placeholders** — no inference implemented yet
5. **Config**: 7 new `app.config` entries following existing inline pattern

### Files Created (7 new)

| File | Purpose |
|---|---|
| `src/video_detection/__init__.py` | Package exports |
| `src/video_detection/routes.py` | Flask Blueprint — 4 placeholder endpoints |
| `src/video_detection/service.py` | `VideoDetectionService` — orchestration layer |
| `src/video_detection/frame_extractor.py` | `FrameExtractor` — uniform + keyframe extraction |
| `src/video_detection/face_cropper.py` | `FaceCropper` — DNN + Haar face detection |
| `src/video_detection/temporal_analysis.py` | `TemporalAnalyzer` — aggregation + anomaly detection |
| `src/video_detection/utils.py` | Helpers: allowed extensions, safe filenames, cleanup, metadata |

### Files Modified (2)

| File | Change |
|---|---|
| `app.py` | Added `video_bp` import, 7 config entries, `os.makedirs` for video dirs, blueprint registration, health endpoint update |
| `src/__init__.py` | Added explicit submodule imports |

### Files Protected (NOT touched)

- `src/deepfake_scanner.py` — untouched
- `src/inference.py` — untouched
- All existing Flask routes (`analyze`, `analyze-image`, `analyze-deepfake`, `scan-url`, dashboard, etc.) — untouched
- All templates and static files — untouched
- All training scripts — untouched

---

## 🧠 Model Architecture Recap

### Deepfake/AI Image Detection (from `deepfake_scanner.py`)

**Two architectures supported via `config.txt`:**

1. **`trained_on: real-only` → RealOnlyAnomalyDetector**
   - Frozen EfficientNet-B0 (backbone) → FeatureAutoencoder(1280→512→256→512→1280)
   - MSE reconstruction error + Platt scaling → probability score

2. **`trained_on: real-balanced` → Standard Classifier**
   - EfficientNet-B0 → Dropout(0.3) → Linear(1280→2) → [REAL, FAKE]

**Ensemble:** 60% custom model + 40% HuggingFace (`umm-maybe/AI-image-detector`)

**Facial Deepfake:** Separate HuggingFace pipeline (`dima806/deepfake_vs_real_image_detection`)

### Scam Text Detection (from `inference.py`)
- DistilBERT for sequence classification
- Multilingual: 22+ Indian languages + global languages
- Translate → English → classify pipeline

---

## 🌐 Running the Server

```bash
cd prisum/PRISM
python app.py
```

- **Main App:** http://localhost:5000
- **Dashboard:** http://localhost:5000/dashboard
- **Video APIs:** http://localhost:5000/video
- **Health:** http://localhost:5000/health

---

## 📌 Next Steps (Pending)

1. **Wire up inference** in `VideoDetectionService.process_video()` — call `deepfake_scanner.analyze_image()` per frame
2. **Add unit tests** for video_detection package
3. **Add video upload UI** to the frontend
4. **Caching layer** for video results
5. **Async processing** with job queue for long videos
6. **Real-time progress** endpoint (WebSocket or polling)

---

## 🔑 Important Patterns & Conventions

- **Config:** Inline `app.config['KEY'] = value` in `app.py` (not separate config file)
- **Error handling:** `jsonify({'error': message})` with appropriate HTTP status codes (400/500)
- **Blueprints:** Register at module level (outside `if __name__`) with `url_prefix`
- **Imports:** From the project root (`prisum/PRISM/`) since `sys.path.append` adds `src/`
- **DB:** SQLite at `data/scam_reports.db`, initialized on `database.py` import
- **Logging:** Python `print()` statements (not `logging`) throughout the existing codebase
- **Frontend:** Single-page app with Bootstrap 5, Chart.js, dark glassmorphism theme
- **Active learning:** User feedback → `data/user_feedback/{real,ai}/` → `train_feedback_ai.py`
