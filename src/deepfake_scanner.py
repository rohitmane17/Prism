"""
Deepfake Detection Module for PRISM
Analyzes images and video frames to determine if they are AI-generated or manipulated.
"""

import os
import cv2
import torch
import numpy as np
from PIL import Image
from transformers import pipeline
import tempfile
import c2pa
import json

class FeatureAutoencoder(torch.nn.Module):
    def __init__(self, input_dim=1280, latent_dim=256):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, latent_dim),
            torch.nn.ReLU()
        )
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, input_dim)
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed


class RealOnlyAnomalyDetector(torch.nn.Module):
    def __init__(self, latent_dim=256):
        super().__init__()
        from torchvision import models as tv_models
        self.backbone = tv_models.efficientnet_b0(weights=None)
        self.autoencoder = FeatureAutoencoder(input_dim=1280, latent_dim=latent_dim)

    def forward(self, x):
        features = self.backbone.features(x)
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)
        reconstructed = self.autoencoder(features)
        mse = torch.mean((features - reconstructed) ** 2, dim=1)
        return mse


class DeepfakeScanner:
    CUSTOM_MODEL_DIR = "models/prism-ai-detector"

    def __init__(self):
        """Initialize the authenticity detection models."""
        self.device = 0 if torch.cuda.is_available() else -1
        self._torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("Initializing Authenticity Detection models...")
        try:
            # Model 1: AI Generation Detector
            # Prefer custom-trained local model; fall back to HuggingFace
            self.ai_detector = self._load_ai_detector()

            # Model 2: Facial Deepfake Detector (Specific facial manipulation)
            self.face_detector = pipeline(
                "image-classification",
                model="dima806/deepfake_vs_real_image_detection",
                device=self.device
            )
            print("Authenticity models loaded successfully!")
        except Exception as e:
            print(f"Error loading models: {e}")
            self.ai_detector = None
            self.face_detector = None

    def _load_ai_detector(self):
        """Load both custom model and HF fallback, returning a combined detector."""
        custom_net = None
        hf_pipe    = None
        is_real_only = False
        platt_A = 1.0
        platt_B = 0.0

        # Parse config to see if model is trained only on real images
        config_pt = os.path.join(self.CUSTOM_MODEL_DIR, "config.txt")
        if os.path.exists(config_pt):
            try:
                with open(config_pt) as f:
                    for line in f:
                        if ":" in line:
                            k, v = line.split(":", 1)
                            k, v = k.strip(), v.strip()
                            if k == "trained_on" and v == "real-only":
                                is_real_only = True
                            elif k == "platt_A":
                                platt_A = float(v)
                            elif k == "platt_B":
                                platt_B = float(v)
                print(f"Loaded config: is_real_only={is_real_only}, platt_A={platt_A:.4f}, platt_B={platt_B:.4f}")
            except Exception as e:
                print(f"Failed to parse config: {e}")

        # ── Load calibrated threshold ──────────────────────────────────────────
        threshold_pt = os.path.join(self.CUSTOM_MODEL_DIR, "threshold.txt")
        if os.path.exists(threshold_pt):
            try:
                with open(threshold_pt) as f:
                    self._ai_threshold = float(f.read().strip())
                print(f"Loaded calibrated AI threshold: {self._ai_threshold:.2f}")
            except Exception:
                self._ai_threshold = 0.50
        else:
            self._ai_threshold = 0.50   # safe default

        # ── Load Custom Model ──────────────────────────────────────────────────
        model_pt = os.path.join(self.CUSTOM_MODEL_DIR, "model.pt")
        if os.path.exists(model_pt):
            print(f"Loading custom-trained AI detector from {self.CUSTOM_MODEL_DIR} ...")
            try:
                if is_real_only:
                    custom_net = RealOnlyAnomalyDetector(latent_dim=256)
                else:
                    from torchvision import models as tv_models
                    import torch.nn as nn
                    custom_net = tv_models.efficientnet_b0(weights=None)
                    in_features = custom_net.classifier[1].in_features
                    custom_net.classifier = nn.Sequential(
                        nn.Dropout(p=0.3, inplace=True),
                        nn.Linear(in_features, 2)
                    )
                custom_net.load_state_dict(torch.load(model_pt, map_location="cpu"))
                custom_net.eval()
                custom_net.to(self._torch_device)
                print(f"Custom AI detector loaded! (is_real_only={is_real_only})")
            except Exception as e:
                print(f"Failed to load custom model: {e}")

        # ── Load HuggingFace secondary model ──────────────────────────────────
        print("Loading HuggingFace AI-image-detector (secondary) ...")
        try:
            hf_pipe = pipeline(
                "image-classification",
                model="umm-maybe/AI-image-detector",
                device=self.device
            )
        except Exception as e:
            print(f"Failed to load HF model: {e}")

        # ── Combined predictor using WEIGHTED AVERAGE (not max) ───────────────
        CUSTOM_WEIGHT = 0.60
        HF_WEIGHT     = 0.40

        def combined_predict(image: Image.Image):
            custom_ai_score = None
            hf_ai_score     = None

            # Custom model score
            if custom_net is not None:
                from torchvision import transforms as T
                tf = T.Compose([
                    T.Resize((224, 224)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225]),
                ])
                tensor = tf(image).unsqueeze(0).to(self._torch_device)
                with torch.no_grad():
                    if is_real_only:
                        # Forward pass returns MSE reconstruction error
                        mse_tensor = custom_net(tensor)
                        mse = mse_tensor[0].item()
                        # Apply Platt scaling: p = 1 / (1 + exp(-(A * mse + B)))
                        custom_ai_score = 1.0 / (1.0 + np.exp(-(platt_A * mse + platt_B)))
                    else:
                        import torch.nn.functional as F
                        logits = custom_net(tensor)
                        probs  = F.softmax(logits, dim=1)[0]
                        custom_ai_score = probs[1].item()   # prob of FAKE/AI

            # HuggingFace model score
            if hf_pipe is not None:
                hf_results = hf_pipe(image)
                for res in hf_results:
                    if res['label'].lower() in ('artificial', 'ai', 'fake'):
                        hf_ai_score = res['score']
                        break

            # Weighted average ensemble
            if custom_ai_score is not None and hf_ai_score is not None:
                ai_score = CUSTOM_WEIGHT * custom_ai_score + HF_WEIGHT * hf_ai_score
            elif custom_ai_score is not None:
                ai_score = custom_ai_score
            elif hf_ai_score is not None:
                ai_score = hf_ai_score
            else:
                # No model available — default to real
                return [{"label": "human", "score": 1.0}]

            return [
                {"label": "artificial", "score": ai_score},
                {"label": "human",      "score": 1.0 - ai_score},
            ]

        return combined_predict

    def _make_custom_pipeline(self, net):
        """Wrap EfficientNet so it returns the same format as a HuggingFace pipeline."""
        from torchvision import transforms as T
        import torch.nn.functional as F

        tf = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        device = self._torch_device

        def predict(image: Image.Image):
            tensor = tf(image).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = net(tensor)
                probs = F.softmax(logits, dim=1)[0]
            # Labels: 0=REAL (human), 1=FAKE (artificial)
            return [
                {"label": "human",     "score": probs[0].item()},
                {"label": "artificial","score": probs[1].item()},
            ]

        return predict


    def analyze_image(self, image_data):
        """
        Analyze an image for AI generation vs deepfake vs original content.
        """
        if self.ai_detector is None or self.face_detector is None:
            return {"error": "Detection models not fully loaded", "success": False}
            
        try:
            if isinstance(image_data, bytes):
                import io
                image = Image.open(io.BytesIO(image_data)).convert('RGB')
            elif isinstance(image_data, Image.Image):
                image = image_data.convert('RGB')
            else:
                return {"error": "Invalid image format", "success": False}
                
            # 1. Check for general AI Generation
            ai_results = self.ai_detector(image)
            # Labels for umm-maybe: [{'label': 'artificial', 'score': ...}, {'label': 'human', 'score': ...}]
            ai_score = 0
            for res in ai_results:
                # Model labels are 'artificial' (AI-made) and 'human' (real photo)
                if res['label'].lower() in ('artificial', 'ai', 'fake'):
                    ai_score = res['score']
            
            # 2. Check for Facial Deepfake
            face_results = self.face_detector(image)
            # Labels for dima806: [{'label': 'Fake', 'score': ...}, {'label': 'Real', 'score': ...}]
            face_fake_score = 0
            for res in face_results:
                if 'fake' in res['label'].lower():
                    face_fake_score = res['score']

            # Debug output so issues can be spotted in the server terminal
            print(f"[SCAN] AI score: {ai_score:.3f} | Face-fake score: {face_fake_score:.3f}")
            print(f"[SCAN] AI raw labels: {[(r['label'], round(r['score'],3)) for r in ai_results]}")
            print(f"[SCAN] Face raw labels: {[(r['label'], round(r['score'],3)) for r in face_results]}")

            # ── Tiered Gemini/AI Detection ───────────────────────────────────
            tiered_explanation = ""
            try:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    image.save(tmp.name)
                    tmp_path = tmp.name
                
                tiered_res = detect_ai_image(tmp_path)
                os.remove(tmp_path)
                
                if tiered_res["source"] != "not_detected":
                    # Force AI score to be high
                    ai_score = max(ai_score, 0.99)
                    tiered_explanation = f" (Detected by {tiered_res['method']} as {tiered_res['source']})"
            except Exception as e:
                print(f"[SCAN] Tiered detection error: {e}")

            # ── Classification Logic ─────────────────────────────────────────
            # Use calibrated threshold from training (default 0.50).
            # The face-fake threshold is kept stricter to avoid misclassifying
            # real portrait photos as deepfakes.
            ai_threshold   = getattr(self, '_ai_threshold', 0.50)
            is_fake_face   = face_fake_score > 0.60   # strict: needs clear facial manipulation
            is_ai          = ai_score >= ai_threshold  # calibrated per training run
            is_suspicious  = (ai_score > 0.35 or face_fake_score > 0.40) and not is_fake_face and not is_ai

            if is_fake_face:
                label      = "Deepfake (Manipulated)"
                auth_type  = "deepfake"
                confidence = face_fake_score
                explanation = "Specific facial or bodily manipulations detected, indicating a deepfake."
            elif is_ai:
                label      = "AI-Generated Content"
                auth_type  = "ai_generated"
                confidence = ai_score
                explanation = f"Image shows strong patterns of being synthetically generated by AI.{tiered_explanation}"
            elif is_suspicious:
                label      = "Suspicious Content"
                auth_type  = "suspicious"
                confidence = max(ai_score, face_fake_score)
                explanation = f"Image contains subtle artifacts often found in AI-generated or manipulated media. Exercise caution.{tiered_explanation}"
            else:
                label      = "Original Image"
                auth_type  = "original"
                confidence = 1.0 - max(ai_score, face_fake_score)
                explanation = "No significant AI or deepfake artifacts detected. Content appears authentic."

            return {
                "success": True,
                "label": label,
                "auth_type": auth_type,
                "is_deepfake": bool(is_fake_face or is_ai or is_suspicious),
                "confidence": {
                    "score": round(float(confidence) * 100, 2),
                    "ai_score": round(float(ai_score) * 100, 2),
                    "face_score": round(float(face_fake_score) * 100, 2)
                },
                "explanation": explanation
            }
            
        except Exception as e:
            return {"error": f"Failed to analyze image: {str(e)}", "success": False}

    def analyze_video(self, video_path, num_frames_to_sample=5):
        """
        Analyze a video by extracting and scoring random frames.
        """
        if self.ai_detector is None or self.face_detector is None:
            return {"error": "Detection models not loaded", "success": False}
            
        if not os.path.exists(video_path):
            return {"error": "Video file not found", "success": False}
            
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames <= 0:
                cap.release()
                return {"error": "Could not read video frames", "success": False}
                
            frame_indices = np.linspace(0, total_frames - 1, num_frames_to_sample, dtype=int)
            
            ai_scores = []
            face_scores = []
            valid_frames = 0
            
            for idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret: continue
                    
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                
                # Check AI (fix: model uses 'artificial' label, not 'ai')
                ai_res = self.ai_detector(pil_image)
                for res in ai_res:
                    if res['label'].lower() in ('artificial', 'ai', 'fake'): ai_scores.append(res['score'])
                
                # Check Face
                face_res = self.face_detector(pil_image)
                for res in face_res:
                    if 'fake' in res['label'].lower(): face_scores.append(res['score'])
                
                valid_frames += 1
                
            cap.release()
            
            if valid_frames == 0:
                return {"error": "Failed to extract valid frames", "success": False}
                
            avg_ai_score = sum(ai_scores) / len(ai_scores) if ai_scores else 0
            avg_face_score = sum(face_scores) / len(face_scores) if face_scores else 0
            print(f"[VIDEO SCAN] Avg AI score: {avg_ai_score:.3f} | Avg Face-fake score: {avg_face_score:.3f}")
            
            is_ai = avg_ai_score > 0.5
            is_fake_face = avg_face_score > 0.55
            
            if is_fake_face:
                auth_type = "deepfake"
                label = "Deepfake (Manipulated Video)"
                conf = avg_face_score
                expl = f"AI manipulation detected across {valid_frames} sampled video frames."
            elif is_ai:
                auth_type = "ai_generated"
                label = "AI-Generated Video"
                conf = avg_ai_score
                expl = "Video frames show evidence of being entirely synthetic or AI-generated."
            else:
                auth_type = "original"
                label = "Authentic Video"
                conf = 1.0 - max(avg_ai_score, avg_face_score)
                expl = "Video content appears consistent with authentic photographic recording."
            
            return {
                "success": True,
                "label": label,
                "auth_type": auth_type,
                "is_deepfake": bool(is_fake_face or is_ai),
                "confidence": {
                    "score": round(float(conf) * 100, 2),
                    "ai_score": round(float(avg_ai_score) * 100, 2),
                    "face_score": round(float(avg_face_score) * 100, 2)
                },
                "frames_analyzed": int(valid_frames),
                "explanation": expl
            }
            
        except Exception as e:
            return {"error": f"Failed to analyze video: {str(e)}", "success": False}

# Singleton instance
scanner = None

def get_deepfake_scanner():
    global scanner
    if scanner is None:
        scanner = DeepfakeScanner()
    return scanner

# (Main execution block moved to end of file to ensure all functions are defined before execution)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: detect real file format from bytes (never trust the extension)
# Gemini exports JPEG files named as .png — this fixes that
# ─────────────────────────────────────────────────────────────────────────────
def get_real_format(image_path: str) -> str:
    with open(image_path, "rb") as f:
        header = f.read(12)
    if header[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if header[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "webp"
    return "jpeg"  # safe fallback


# ─────────────────────────────────────────────────────────────────────────────
# TIER 1 — C2PA Metadata
# Catches: original Gemini API images, ChatGPT images (metadata intact)
# Fails when: image was re-saved, screenshotted, or metadata stripped
# ─────────────────────────────────────────────────────────────────────────────
def check_c2pa(image_path: str) -> str | None:
    try:
        from c2pa import Reader, Context
        ctx = Context()
        reader = Reader(image_path, context=ctx)
        data = json.loads(reader.json())

        for manifest in data.get("manifests", {}).values():
            issuer = manifest.get("signature_info", {}).get("issuer", "").lower()
            gen_names = [
                g.get("name", "").lower()
                for g in manifest.get("claim_generator_info", [])
            ]
            if "google" in issuer or "gemini" in issuer or any("google" in n or "gemini" in n or "synthid" in n for n in gen_names):
                return "gemini"
            if "openai" in issuer or any("chatgpt" in n for n in gen_names):
                return "chatgpt"

    except ImportError:
        print("[Tier 1] c2pa-python not installed. Run: pip install c2pa-python")
    except Exception as e:
        print(f"[Tier 1] C2PA error: {e}")
        pass  # No manifest found — move to next tier

    return None


# ─────────────────────────────────────────────────────────────────────────────
# TIER 2 — Visible Gemini Sparkle (✦) Detection
# Catches: images downloaded from Gemini web UI (star not yet removed)
# Fails when: sparkle was cropped or edited out
# ─────────────────────────────────────────────────────────────────────────────
def check_gemini_sparkle(image_path: str) -> bool:
    try:
        img = Image.open(image_path).convert("RGB")
        w, h = img.size

        if w < 200 or h < 200:
            return False  # Image too small to have a sparkle

        # Gemini sparkle lives in the last 80×80 px of the bottom-right
        corner   = np.array(img.crop((w - 80,  h - 80,  w, h)),
                            dtype=np.float32).mean(axis=2)
        surround = np.array(img.crop((w - 200, h - 200, w - 80, h - 80)),
                            dtype=np.float32).mean(axis=2)

        corner_mean   = corner.mean()
        surround_mean = surround.mean()

        # Condition 1: corner noticeably brighter/darker than surrounding area
        diff = abs(corner_mean - surround_mean)

        # Condition 2: corner has local variation (sparkle has sharp edges)
        local_variance = corner.std()

        # Condition 3: sparkle is an isolated central spot —
        # centre pixels differ from corner's own edges
        center = corner[30:50, 30:50].mean()
        edge_pixels = np.concatenate([
            corner[:10, :].ravel(),
            corner[-10:, :].ravel(),
            corner[:, :10].ravel(),
            corner[:, -10:].ravel(),
        ])
        center_edge_diff = abs(center - edge_pixels.mean())

        return diff > 20 and local_variance > 15 and center_edge_diff > 25

    except Exception as e:
        print(f"[Tier 2] Sparkle check error: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# TIER 3 — SynthID via Google Vertex AI
# Catches: Gemini images even after sparkle removal, re-save, screenshot
# SynthID is embedded in the actual pixels — survives almost all edits
#
# Requires: Google Cloud project with Vertex AI API enabled
# Setup:    pip install google-cloud-aiplatform
#           gcloud auth application-default login
# ─────────────────────────────────────────────────────────────────────────────
def check_synthid(image_path: str, gcp_project_id: str,
                  location: str = "us-central1") -> bool:
    try:
        import base64
        from google.cloud import aiplatform

        client = aiplatform.gapic.PredictionServiceClient(
            client_options={"api_endpoint": f"{location}-aiplatform.googleapis.com"}
        )
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode()

        endpoint = (
            f"projects/{gcp_project_id}/locations/{location}"
            f"/publishers/google/models/synthid-text-watermark-detector"
        )
        response = client.predict(
            endpoint=endpoint,
            instances=[{"content": image_b64}]
        )
        confidence = response.predictions[0].get("confidence_level", "")
        return confidence in ("VERY_LIKELY", "LIKELY")

    except ImportError:
        print("[Tier 3] google-cloud-aiplatform not installed.")
        print("         Run: pip install google-cloud-aiplatform")
    except Exception as e:
        print(f"[Tier 3] SynthID API error: {e}")

    return False


# ─────────────────────────────────────────────────────────────────────────────
# TIER 4 — AI Texture Classifier (local, no API key needed)
# Catches: any AI image by analysing pixel-level texture patterns
# Cannot identify which AI made it — only that it IS AI-generated
# Downloads ~400 MB model on first run
# ─────────────────────────────────────────────────────────────────────────────
def check_ai_classifier(image_path: str, threshold: float = 0.75) -> bool:
    try:
        from transformers import pipeline
        detector = pipeline(
            "image-classification",
            model="haywoodsloan/ai-image-detector-deploy"
        )
        results = detector(image_path)
        top = results[0]
        return top["label"] == "ai-gen" and top["score"] >= threshold

    except ImportError:
        print("[Tier 4] transformers / torch not installed.")
        print("         Run: pip install transformers torch")
    except Exception as e:
        print(f"[Tier 4] Classifier error: {e}")

    return False


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DETECTOR
# ─────────────────────────────────────────────────────────────────────────────
def detect_ai_image(
    image_path: str,
    gcp_project_id: str = None,
    use_classifier: bool = True,
) -> dict:
    # ── Tier 1: C2PA metadata ─────────────────────────────────────────
    c2pa_result = check_c2pa(image_path)
    if c2pa_result:
        return {
            "source":     c2pa_result,
            "method":     "c2pa_metadata",
            "confidence": "high",
        }

    # ── Tier 2: Visible sparkle ───────────────────────────────────────
    if check_gemini_sparkle(image_path):
        return {
            "source":     "gemini",
            "method":     "visible_sparkle_watermark",
            "confidence": "medium",
        }

    # ── Tier 3: SynthID pixel watermark ──────────────────────────────
    if gcp_project_id:
        if check_synthid(image_path, gcp_project_id):
            return {
                "source":     "gemini",
                "method":     "synthid_pixel_watermark",
                "confidence": "high",
            }

    # ── Tier 4: AI texture classifier ────────────────────────────────
    if use_classifier:
        if check_ai_classifier(image_path):
            return {
                "source":     "ai_generated",
                "method":     "texture_classifier",
                "confidence": "medium",
            }

    return {
        "source":     "not_detected",
        "method":     None,
        "confidence": "low",
    }


if __name__ == "__main__":
    print("Testing DeepfakeScanner Initialization...")
    s = get_deepfake_scanner()
    if s.ai_detector is not None:
        # Create a dummy image
        img = Image.new('RGB', (224, 224), color = 'red')
        res = s.analyze_image(img)
        print(f"Dummy image result: {res}")

