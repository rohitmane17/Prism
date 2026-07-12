"""
PRISM - Enhanced Flask Web Application
Advanced scam detection with OCR, URL scanning, and real-time dashboard
"""

from flask import Flask, render_template, request, jsonify
import sys
import os
import requests

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.inference import PrismInference
from src.ocr_scanner import extract_text_from_image, is_valid_image, get_image_info
from src.url_scanner import analyze_url
from src.c2pa_scanner import scan_c2pa_bytes, get_prism_verdict_bytes
from src.database import add_scam_report, add_url_report, get_statistics, get_recent_reports, \
    get_language_distribution, get_risk_level_distribution, get_trending_patterns, get_daily_distribution

from src.video_detection.routes import video_bp

try:
    from src.deepfake_scanner import get_deepfake_scanner
except ImportError:
    get_deepfake_scanner = None

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0  # No caching during dev

# ── Video detection configuration ───────────────────────────────────────────────
app.config['VIDEO_UPLOAD_FOLDER'] = 'uploads/videos'
app.config['VIDEO_PROCESSED_FOLDER'] = 'processed/videos'
app.config['VIDEO_FRAME_FOLDER'] = 'temp/frames'
app.config['VIDEO_FACE_FOLDER'] = 'temp/faces'
app.config['MAX_VIDEO_SIZE'] = 500  # MB
app.config['SUPPORTED_VIDEO_FORMATS'] = ['.mp4', '.avi', '.mov', '.webm', '.mkv', '.flv', '.wmv', '.m4v']
app.config['FRAME_EXTRACTION_INTERVAL'] = 15  # Number of frames to sample
app.config['TEMP_CLEANUP_ENABLED'] = True

# Ensure video directories exist on startup
for _dir in [app.config['VIDEO_UPLOAD_FOLDER'], app.config['VIDEO_PROCESSED_FOLDER'],
             app.config['VIDEO_FRAME_FOLDER'], app.config['VIDEO_FACE_FOLDER']]:
    os.makedirs(_dir, exist_ok=True)

@app.after_request
def add_header(response):
    """Add caching headers for static files for optimization"""
    if 'Cache-Control' not in response.headers:
        if request.path.startswith('/static/'):
            response.headers['Cache-Control'] = 'public, max-age=31536000'
        else:
            response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    return response

# Load model once at startup
print("Loading PRISM model...")
try:
    model = PrismInference()
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Load deepfake model
print("Loading Deepfake model...")
if get_deepfake_scanner:
    try:
        deepfake_scanner = get_deepfake_scanner()
    except Exception as e:
        print(f"Error loading Deepfake model: {e}")
        deepfake_scanner = None
else:
    deepfake_scanner = None


@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')


@app.route('/dashboard')
def dashboard():
    """Serve the dashboard page"""
    return render_template('dashboard.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze message endpoint"""
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Please train the model first.',
            'instructions': 'Run: python src/prepare_dataset.py && python train_simple.py'
        }), 500
    
    try:
        data = request.get_json()
        message = data.get('message', '').strip()
        
        if not message:
            return jsonify({'error': 'Please provide a message to analyze'}), 400
        
        # Get prediction
        result = model.predict(message)
        explanation = model.get_explanation(result)
        
        # Add explanation to result
        result['explanation'] = explanation
        result['source'] = 'text'
        
        # Calculate statistics
        result['stats'] = {
            'characters': len(message),
            'words': len(message.split()),
            'urls': len(result['urls_found']),
            'phones': len(result['phone_numbers_found'])
        }
        
        # Scan URLs if present
        if result['urls_found']:
            url_scans = []
            for url in result['urls_found'][:3]:  # Limit to first 3 URLs
                try:
                    url_analysis = analyze_url(url)
                    url_scans.append(url_analysis)
                    # Store URL report in database
                    add_url_report(url, url_analysis)
                except Exception as e:
                    print(f"Error scanning URL {url}: {e}")
            
            result['url_scans'] = url_scans
        
        # Store report in database
        add_scam_report(result)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


@app.route('/analyze-image', methods=['POST'])
def analyze_image():
    """Analyze image/screenshot endpoint"""
    if model is None:
        return jsonify({
            'error': 'Model not loaded. Please train the model first.'
        }), 500
    
    try:
        # Check if file was uploaded
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read file data
        file_data = file.read()
        
        # Validate image
        if not is_valid_image(file_data):
            return jsonify({'error': 'Invalid image file'}), 400
        
        # Scan image for C2PA provenance metadata
        c2pa_result = scan_c2pa_bytes(file_data)
        
        # Get image info
        image_info = get_image_info(file_data)
        
        # Extract text using OCR
        ocr_result = extract_text_from_image(file_data)
        
        if not ocr_result['success']:
            return jsonify({
                'error': ocr_result.get('error', 'OCR failed'),
                'installation_guide': ocr_result.get('installation_guide')
            }), 500
        
        extracted_text = ocr_result['text']
        
        if not extracted_text or len(extracted_text.strip()) < 5:
            return jsonify({
                'error': 'No text detected in image. Please ensure the image contains readable text.',
                'ocr_metadata': ocr_result.get('metadata')
            }), 400
        
        # Analyze the extracted text
        result = model.predict(extracted_text)
        explanation = model.get_explanation(result)
        
        # Add OCR-specific data
        result['explanation'] = explanation
        result['source'] = 'image'
        result['ocr_metadata'] = ocr_result.get('metadata')
        result['image_info'] = image_info
        result['extracted_text'] = extracted_text
        result['c2pa_result'] = c2pa_result
        
        # Compute integrated PRISM verdict
        model_label = "FAKE" if result.get('prediction') in ['Scam', 'Suspicious'] else "REAL"
        confidence_score = result.get('confidence', {}).get('scam', 0.0) / 100.0
        verdict = get_prism_verdict_bytes(model_label, confidence_score, file_data)
        result['verdict'] = verdict

        # Check if C2PA confirms AI content
        is_c2pa_ai = verdict.get('c2pa', {}).get('is_ai_confirmed', False)
        if is_c2pa_ai:
            # Override prediction, risk score, and confidence to ensure dashboard stats and UI cards update correctly
            result['prediction'] = 'Scam'
            result['risk_score'] = 100
            result['confidence'] = {
                'scam': 100.0,
                'safe': 0.0
            }
            result['explanation'] = "Image was confirmed as AI-generated by cryptographic C2PA provenance metadata. " + result.get('explanation', '')

            # Save feedback and trigger training if the visual model failed to detect it
            if deepfake_scanner is not None:
                try:
                    visual_result = deepfake_scanner.analyze_image(file_data)
                    was_visual_model_real = not visual_result.get('is_deepfake')
                    if was_visual_model_real and not app.config.get('TESTING', False):
                        import uuid
                        feedback_dir = os.path.join(os.path.dirname(__file__), 'data', 'user_feedback', 'ai')
                        os.makedirs(feedback_dir, exist_ok=True)
                        feedback_filename = f"c2pa_auto_{uuid.uuid4().hex}.png"
                        feedback_path = os.path.join(feedback_dir, feedback_filename)
                        with open(feedback_path, 'wb') as f:
                            f.write(file_data)
                        
                        # Trigger active learning training thread
                        import threading
                        import subprocess
                        import sys
                        
                        def run_active_learning():
                            try:
                                print("[ACTIVE LEARNING] Starting background model update training...")
                                subprocess.run(
                                    [sys.executable, 'train_feedback_ai.py'],
                                    cwd=os.path.dirname(__file__),
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL
                                )
                                # Reload deepfake scanner model weights
                                global deepfake_scanner
                                try:
                                    import src.deepfake_scanner
                                    src.deepfake_scanner.scanner = None
                                    deepfake_scanner = src.deepfake_scanner.get_deepfake_scanner()
                                    print("[ACTIVE LEARNING] Model successfully updated and reloaded!")
                                except Exception as reload_err:
                                    print(f"[ACTIVE LEARNING] Model reload warning: {reload_err}")
                            except Exception as e:
                                print(f"[ACTIVE LEARNING] Training failed: {e}")
                                
                        threading.Thread(target=run_active_learning, daemon=True).start()
                except Exception as visual_err:
                    print(f"Error checking visual model in analyze-image: {visual_err}")


        
        # Calculate statistics
        result['stats'] = {
            'characters': len(extracted_text),
            'words': len(extracted_text.split()),
            'urls': len(result['urls_found']),
            'phones': len(result['phone_numbers_found'])
        }
        
        # Scan URLs if present
        if result['urls_found']:
            url_scans = []
            for url in result['urls_found'][:3]:
                try:
                    url_analysis = analyze_url(url)
                    url_scans.append(url_analysis)
                    add_url_report(url, url_analysis)
                except Exception as e:
                    print(f"Error scanning URL {url}: {e}")
            
            result['url_scans'] = url_scans
        
        # Store report in database
        add_scam_report(result)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': f'Image analysis failed: {str(e)}'}), 500


@app.route('/scan-url', methods=['POST'])
def scan_url():
    """Scan URL endpoint"""
    try:
        data = request.get_json()
        url = data.get('url', '').strip()
        
        if not url:
            return jsonify({'error': 'Please provide a URL to scan'}), 400
        
        # Analyze URL
        result = analyze_url(url)
        
        # Store URL report
        add_url_report(url, result)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': f'URL scan failed: {str(e)}'}), 500


@app.route('/analyze-deepfake', methods=['POST'])
def analyze_deepfake():
    """Analyze image/video for deepfakes endpoint"""
    if deepfake_scanner is None:
        return jsonify({'error': 'Deepfake model not loaded (or installing). Please try again later.'}), 500
    
    try:
        if 'media' not in request.files:
            return jsonify({'error': 'No media file provided'}), 400
            
        file = request.files['media']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
            
        filename = file.filename.lower()
        is_video = filename.endswith(('.mp4', '.avi', '.mov', '.webm', '.mkv'))
        
        if is_video:
            # Save temporary file for video analysis
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as temp_file:
                file.save(temp_file.name)
                temp_path = temp_file.name
                
            result = deepfake_scanner.analyze_video(temp_path)
            
            # Clean up
            try:
                os.remove(temp_path)
            except:
                pass
                
        else:
            # Image analysis
            file_data = file.read()
            result = deepfake_scanner.analyze_image(file_data)
            
            # Scan for C2PA metadata
            c2pa_result = scan_c2pa_bytes(file_data)
            result['c2pa_result'] = c2pa_result
            
            # Compute integrated PRISM verdict
            model_label = "FAKE" if result.get('is_deepfake') else "REAL"
            confidence_score = result.get('confidence', {}).get('score', 0.0) / 100.0
            verdict = get_prism_verdict_bytes(model_label, confidence_score, file_data)
            result['verdict'] = verdict

            # Check if C2PA confirms AI content
            is_c2pa_ai = verdict.get('c2pa', {}).get('is_ai_confirmed', False)
            was_model_real = not result.get('is_deepfake')

            if is_c2pa_ai:
                # Override the result to mark it as AI-generated
                result['is_deepfake'] = True
                result['label'] = "AI-Generated Content (C2PA Override)"
                result['auth_type'] = "ai_generated"
                result['confidence'] = {
                    'score': 100.0,
                    'ai_score': 100.0,
                    'face_score': 0.0
                }
                result['explanation'] = "Image was confirmed as AI-generated by cryptographic C2PA provenance metadata. " + result.get('explanation', '')

                # Train yourself over time (Active Learning):
                # If C2PA confirms it is AI, but our model predicted it was original/safe, save feedback and trigger training!
                if was_model_real and not app.config.get('TESTING', False):
                    try:
                        import uuid
                        feedback_dir = os.path.join(os.path.dirname(__file__), 'data', 'user_feedback', 'ai')
                        os.makedirs(feedback_dir, exist_ok=True)
                        feedback_filename = f"c2pa_auto_{uuid.uuid4().hex}.png"
                        feedback_path = os.path.join(feedback_dir, feedback_filename)
                        with open(feedback_path, 'wb') as f:
                            f.write(file_data)
                        
                        # Trigger active learning training thread
                        import threading
                        import subprocess
                        import sys
                        
                        def run_active_learning():
                            try:
                                print("[ACTIVE LEARNING] Starting background model update training...")
                                subprocess.run(
                                    [sys.executable, 'train_feedback_ai.py'],
                                    cwd=os.path.dirname(__file__),
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL
                                )
                                # Reload deepfake scanner model weights
                                global deepfake_scanner
                                try:
                                    import src.deepfake_scanner
                                    src.deepfake_scanner.scanner = None
                                    deepfake_scanner = src.deepfake_scanner.get_deepfake_scanner()
                                    print("[ACTIVE LEARNING] Model successfully updated and reloaded!")
                                except Exception as reload_err:
                                    print(f"[ACTIVE LEARNING] Model reload warning: {reload_err}")
                            except Exception as e:
                                print(f"[ACTIVE LEARNING] Training failed: {e}")
                                
                        threading.Thread(target=run_active_learning, daemon=True).start()
                    except Exception as train_err:
                        print(f"Error starting active learning: {train_err}")

            # Save deepfake scan results to database for dashboard visualizations updates
            try:
                db_report = {
                    'prediction': 'Scam' if result.get('is_deepfake') else 'Safe',
                    'risk_score': int(result.get('confidence', {}).get('score', 0)),
                    'language': 'Visual Analysis',
                    'language_code': 'unknown',
                    'text': result.get('explanation', 'Deepfake scan'),
                    'suspicious_keywords': [],
                    'indicators': {
                        'contains_urls': False,
                        'contains_phone': False,
                        'has_urgency': False,
                        'has_financial_terms': False,
                        'has_threats': False
                    },
                    'source': 'deepfake'
                }
                add_scam_report(db_report)
            except Exception as db_err:
                print(f"Error adding deepfake report to database: {db_err}")
            
        if not result.get('success'):
            return jsonify({'error': result.get('error', 'Analysis failed')}), 500
            
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Deepfake analysis failed: {str(e)}'}), 500


@app.route('/train-deepfake-feedback', methods=['POST'])
def train_deepfake_feedback():
    """Handle user feedback for deepfake training"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
            
        label = request.form.get('label')
        if label not in ['real', 'ai', 'deepfake']:
            return jsonify({'error': 'Invalid label'}), 400
            
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
            
        train_dir = os.path.join(os.path.dirname(__file__), 'data', 'user_feedback', label)
        os.makedirs(train_dir, exist_ok=True)
        
        import uuid
        filename = f"{uuid.uuid4().hex}_{file.filename}"
        filepath = os.path.join(train_dir, filename)
        file.save(filepath)
        
        return jsonify({'success': True, 'message': 'Feedback received and saved for training'})
    except Exception as e:
        return jsonify({'error': f'Failed to process feedback: {str(e)}'}), 500


@app.route('/api/train-now', methods=['POST'])
def train_now():
    """Trigger the actual model training/fine-tuning"""
    global deepfake_scanner
    try:
        import subprocess
        import sys
        
        # Run the training script synchronously so we can report completion
        result = subprocess.run(
            [sys.executable, 'train_feedback_ai.py'],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(__file__)
        )
        
        if result.returncode == 0:
            # Reload the model in the scanner
            try:
                import src.deepfake_scanner
                src.deepfake_scanner.scanner = None
                deepfake_scanner = src.deepfake_scanner.get_deepfake_scanner()
            except Exception as reload_err:
                print(f"Model reload warning: {reload_err}")
                
            return jsonify({
                'success': True, 
                'message': 'Model training complete! The detector is now updated.',
                'output': result.stdout
            })
        else:
            return jsonify({
                'success': False, 
                'error': 'Training failed', 
                'details': result.stderr
            }), 500
            
    except Exception as e:
        return jsonify({'error': f'Training job failed: {str(e)}'}), 500


@app.route('/api/statistics')
def api_statistics():
    """Get overall statistics"""
    try:
        stats = get_statistics()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/recent-reports')
def api_recent_reports():
    """Get recent reports"""
    try:
        limit = request.args.get('limit', 50, type=int)
        reports = get_recent_reports(limit)
        return jsonify(reports)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/language-distribution')
def api_language_distribution():
    """Get language distribution"""
    try:
        distribution = get_language_distribution()
        return jsonify(distribution)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/risk-distribution')
def api_risk_distribution():
    """Get risk level distribution"""
    try:
        distribution = get_risk_level_distribution()
        return jsonify(distribution)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/trending-patterns')
def api_trending_patterns():
    """Get trending scam patterns"""
    try:
        patterns = get_trending_patterns()
        return jsonify(patterns if patterns else {})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/daily-distribution')
def api_daily_distribution():
    """Get daily scam reports distribution"""
    try:
        days = request.args.get('days', 7, type=int)
        distribution = get_daily_distribution(days)
        return jsonify(distribution)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/global-risk')
def api_global_risk():
    """Get real global cyber risk status from an external authority (SANS ISC)"""
    try:
        # Fetch SANS ISC InfoCon status (green, yellow, orange, red)
        resp = requests.get('https://isc.sans.edu/api/infocon?json', timeout=3)
        if resp.ok:
            data = resp.json()
            status = data.get('status', 'green').lower()
            
            # Map status to a 0-100 scale:
            if status == 'red':
                risk_score = 95
                threat_level = 'SEVERE'
            elif status == 'orange':
                risk_score = 75
                threat_level = 'HIGH'
            elif status == 'yellow':
                risk_score = 45
                threat_level = 'MODERATE'
            else: # green
                risk_score = 15
                threat_level = 'LOW'
                
            return jsonify({
                'source': 'SANS Internet Storm Center',
                'infocon': status,
                'risk_score': risk_score,
                'threat_level': threat_level
            })
    except Exception as e:
        print(f"Global risk API error: {e}")
        
    # Fallback if API fails
    return jsonify({
        'source': 'Fallback',
        'infocon': 'green',
        'risk_score': 20, 
        'threat_level': 'LOW'
    })


@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'features': {
            'text_analysis': True,
            'image_ocr': True,
            'url_scanning': True,
            'dashboard': True,
            'video_detection': True
        }
    })


# ── Register Blueprints ───────────────────────────────────────────────────────
app.register_blueprint(video_bp)


if __name__ == '__main__':
    print("\n" + "="*80)
    print(" PRISM - Advanced Scam Detection System")
    print("="*80)
    print("\n Features Enabled:")
    print("   [Text] Message Analysis")
    print("   [OCR] Screenshot OCR Analysis")
    print("   [URL] URL Deep Scanning")
    print("   [DATA] Real-Time Dashboard")
    print("   [VIDEO] Video Deepfake Detection (scaffolding)")
    print("\n Starting server...")
    print(" Main App: http://localhost:5000")
    print(" Dashboard: http://localhost:5000/dashboard")
    print(" Video APIs: http://localhost:5000/video")
    print("\n Press Ctrl+C to stop the server\n")
    
    app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000)
