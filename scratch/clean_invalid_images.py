import os
from PIL import Image

FEEDBACK_DIR = "data/user_feedback"

def clean_feedback_dirs():
    print(f"Cleaning feedback directory: {FEEDBACK_DIR}...")
    removed_count = 0
    for root, dirs, files in os.walk(FEEDBACK_DIR):
        for f in files:
            file_path = os.path.join(root, f)
            try:
                # Try to open and verify the image
                with Image.open(file_path) as img:
                    img.verify()
                # Re-open to be absolutely sure it can be loaded
                with Image.open(file_path) as img:
                    img.convert("RGB")
            except Exception as e:
                print(f"Removing invalid/corrupted image: {file_path} (Reason: {e})")
                try:
                    os.remove(file_path)
                    removed_count += 1
                except Exception as err:
                    print(f"Failed to remove {file_path}: {err}")
    
    print(f"Cleanup complete. Removed {removed_count} invalid files.")

if __name__ == "__main__":
    clean_feedback_dirs()
