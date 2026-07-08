import os
import requests

SERVER_URL = "http://127.0.0.1:5000/analyze-deepfake"
REAL_DIR = "data/user_feedback/real"
AI_DIR = "data/user_feedback/ai"

def test_image(image_path):
    print(f"Testing: {image_path}")
    with open(image_path, "rb") as f:
        files = {"media": (os.path.basename(image_path), f, "image/jpeg")}
        try:
            r = requests.post(SERVER_URL, files=files)
            if r.status_code == 200:
                res = r.json()
                print(f"  Result      : {res.get('label')}")
                print(f"  Auth Type   : {res.get('auth_type')}")
                print(f"  Confidence  : {res.get('confidence')}")
                print(f"  Explanation : {res.get('explanation')}")
            else:
                print(f"  Error: {r.status_code} - {r.text}")
        except Exception as e:
            print(f"  Request failed: {e}")

def main():
    print("=== TESTING REAL IMAGES ===")
    real_files = [os.path.join(REAL_DIR, f) for f in os.listdir(REAL_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
    for f in real_files[:3]:
        test_image(f)
        print("-" * 50)

    print("\n=== TESTING AI IMAGES ===")
    ai_files = [os.path.join(AI_DIR, f) for f in os.listdir(AI_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]
    for f in ai_files[:3]:
        test_image(f)
        print("-" * 50)

if __name__ == "__main__":
    main()
