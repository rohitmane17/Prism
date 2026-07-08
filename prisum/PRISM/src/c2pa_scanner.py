import json
from pathlib import Path

def scan_c2pa(image_path: str) -> dict:
    """
    Scans an image for C2PA provenance metadata.
    Returns a structured dict to feed into your PRISM verdict system.
    """
    result = {
        "c2pa_found": False,
        "claim_generator": None,
        "issuer": None,
        "signing_time": None,
        "is_ai_generated": False,
        "assertions": [],
        "risk_signal": "No C2PA metadata — provenance unverifiable"
    }

    try:
        from c2pa import Reader, Context

        ctx = Context()
        reader = Reader(image_path, context=ctx)
        manifest_data = json.loads(reader.json())

        active_id = manifest_data.get("active_manifest")
        if not active_id:
            return result  # No C2PA found

        manifest = manifest_data["manifests"][active_id]
        result["c2pa_found"] = True

        # Who generated the claim
        result["claim_generator"] = manifest.get("claim_generator", "Unknown")

        # Signature / certificate info
        sig = manifest.get("signature_info", {})
        result["issuer"] = sig.get("issuer")
        result["signing_time"] = sig.get("time")

        # Check assertions for AI generation labels
        assertions = manifest.get("assertions", [])
        result["assertions"] = [a.get("label", "") for a in assertions]

        ai_labels = [
            "c2pa.ai.generatedWith", "c2pa.training-mining", "adobestock.ai", 
            "ai.generatedWith", "ai_generated", "generative", "synthetic"
        ]
        has_ai_assertion = any(
            any(ai in label.lower() for ai in ai_labels)
            for label in result["assertions"]
        )
        
        # Comprehensive list of AI vendors, models, and concepts
        ai_vendors = [
            "google", "gemini", "synthid", "openai", "dall-e", "midjourney", 
            "stability", "stable diffusion", "firefly", "imagen", "bing image", 
            "copilot", "flux", "synth", "ai generated", "ai-generated", 
            "generative", "synthetic", "leonardo", "canva", "freepik", 
            "runway", "sora", "pika"
        ]
        
        # Check issuer (e.g. OpenAI OpCo, LLC)
        issuer_lower = (result["issuer"] or "").lower()
        has_ai_issuer = any(vendor in issuer_lower for vendor in ai_vendors)

        # Check claim generator
        generator_lower = (result["claim_generator"] or "").lower()
        has_ai_generator = any(vendor in generator_lower for vendor in ai_vendors)

        result["is_ai_generated"] = has_ai_assertion or has_ai_issuer or has_ai_generator

        result["risk_signal"] = (
            "C2PA confirms AI-generated content"
            if result["is_ai_generated"]
            else "C2PA metadata present — origin verified"
        )

    except ImportError:
        result["risk_signal"] = "c2pa-python not installed"
    except Exception as e:
        result["risk_signal"] = f"C2PA read error: {str(e)}"

    return result

def scan_c2pa_bytes(file_data: bytes) -> dict:
    """
    Saves image bytes to a temp file, scans it for C2PA, and deletes it.
    """
    import tempfile
    import os
    import io
    from PIL import Image
    
    ext = '.png'
    try:
        fmt = Image.open(io.BytesIO(file_data)).format
        if fmt:
            ext = '.' + fmt.lower()
            if ext == '.jpeg': ext = '.jpg'
    except Exception:
        pass

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
            temp_file.write(file_data)
            temp_path = temp_file.name
        try:
            return scan_c2pa(temp_path)
        finally:
            try:
                os.remove(temp_path)
            except Exception:
                pass
    except Exception as e:
        return {
            "c2pa_found": False,
            "claim_generator": None,
            "issuer": None,
            "signing_time": None,
            "is_ai_generated": False,
            "assertions": [],
            "risk_signal": f"C2PA processing error: {str(e)}"
        }

def get_prism_verdict(model_label: str, confidence_score: float, image_path: str) -> dict:
    """
    Merges existing model output and C2PA scanning results into a final verdict.
    """
    # ── Step 1: Run your existing model output ──
    local_result = {
        "label": model_label,          # e.g. "FAKE" / "REAL"
        "confidence": confidence_score  # e.g. 0.91
    }

    # ── Step 2: Run C2PA scan on the same image ──
    c2pa_result = scan_c2pa(image_path)

    # ── Step 3: Merge signals for final verdict ──
    flags = []
    
    is_ai_override = False
    is_ai_confirmed = c2pa_result["is_ai_generated"]
    
    if not c2pa_result["c2pa_found"]:
        flags.append("No C2PA provenance metadata found")
    elif is_ai_confirmed:
        flags.append(f"C2PA confirms AI origin: {c2pa_result['claim_generator'] or c2pa_result['issuer'] or 'AI'}")
        if model_label != "FAKE":
            is_ai_override = True
            flags.append("C2PA overrides model: Content is confirmed AI-generated")
        else:
            flags.append("C2PA confirms model prediction of AI content")

    if confidence_score >= 0.85:
        flags.append(f"Model confidence very high ({int(confidence_score*100)}%)")

    verdict = {
        # Your existing fields
        "verdict": "AI-Generated" if (model_label == "FAKE" or is_ai_confirmed) else "Real",
        "confidence_percent": 100 if is_ai_confirmed else int(confidence_score * 100),
        "risk_level": "High" if (confidence_score >= 0.75 or is_ai_confirmed) else "Medium",
        "flags": flags,


        # NEW: C2PA block for your results card
        "c2pa": {
            "found": c2pa_result["c2pa_found"],
            "issuer": c2pa_result["issuer"],
            "signing_time": c2pa_result["signing_time"],
            "is_ai_confirmed": c2pa_result["is_ai_generated"],
            "signal": c2pa_result["risk_signal"]
        }
    }

    return verdict

def get_prism_verdict_bytes(model_label: str, confidence_score: float, file_data: bytes) -> dict:
    """
    Saves image bytes to a temp file, computes the prism verdict, and cleans up.
    """
    import tempfile
    import os
    import io
    from PIL import Image
    
    ext = '.png'
    try:
        fmt = Image.open(io.BytesIO(file_data)).format
        if fmt:
            ext = '.' + fmt.lower()
            if ext == '.jpeg': ext = '.jpg'
    except Exception:
        pass

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
            temp_file.write(file_data)
            temp_path = temp_file.name
        try:
            return get_prism_verdict(model_label, confidence_score, temp_path)
        finally:
            try:
                os.remove(temp_path)
            except Exception:
                pass
    except Exception as e:
        c2pa_result = {
            "c2pa_found": False,
            "claim_generator": None,
            "issuer": None,
            "signing_time": None,
            "is_ai_generated": False,
            "assertions": [],
            "risk_signal": f"C2PA processing error: {str(e)}"
        }
        flags = ["No C2PA provenance metadata found"]
        if confidence_score >= 0.85:
            flags.append(f"Model confidence very high ({int(confidence_score*100)}%)")
        return {
            "verdict": "AI-Generated" if model_label == "FAKE" else "Real",
            "confidence_percent": int(confidence_score * 100),
            "risk_level": "High" if confidence_score >= 0.75 else "Medium",
            "flags": flags,
            "c2pa": {
                "found": False,
                "issuer": None,
                "signing_time": None,
                "is_ai_confirmed": False,
                "signal": c2pa_result["risk_signal"]
            }
        }


