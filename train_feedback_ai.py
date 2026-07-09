import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import numpy as np

# Configuration
MODEL_DIR = "models/prism-ai-detector"
FEEDBACK_DIR = "data/user_feedback"
BATCH_SIZE = 4
EPOCHS = 5
LR = 5e-5

class FeedbackDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.samples = []
        
        # Labels: REAL=0, AI=1
        label_map = {"real": 0, "ai": 1}
        
        for label_name, label_id in label_map.items():
            folder = os.path.join(root_dir, label_name)
            if not os.path.exists(folder):
                continue
            
            for f in os.listdir(folder):
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    self.samples.append((os.path.join(folder, f), label_id))
        
        print(f"Total feedback samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Parse config to see if model is trained only on real images
    is_real_only = False
    platt_A = 1.0
    platt_B = 0.0
    decision_threshold = 0.5

    config_pt = os.path.join(MODEL_DIR, "config.txt")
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
                        elif k == "decision_threshold":
                            decision_threshold = float(v)
            print(f"Loaded config: is_real_only={is_real_only}, platt_A={platt_A:.4f}, platt_B={platt_B:.4f}, threshold={decision_threshold:.4f}")
        except Exception as e:
            print(f"Failed to parse config: {e}")

    model_path = os.path.join(MODEL_DIR, "model.pt")
    if not os.path.exists(model_path):
        print("Error: Base model not found at", model_path)
        return

    # 2. Prepare data
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    full_dataset = FeedbackDataset(FEEDBACK_DIR, transform=transform)
    if len(full_dataset) == 0:
        print("No feedback images found to train on.")
        return

    if is_real_only:
        # Import anomaly detection model
        import sys
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from src.deepfake_scanner import RealOnlyAnomalyDetector
        
        print("Loading existing real-only anomaly detector model...")
        model = RealOnlyAnomalyDetector(latent_dim=256)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)

        # Filter to only real images for autoencoder reconstruction fine-tuning
        real_samples = [(path, label) for path, label in full_dataset.samples if label == 0]
        print(f"Real feedback samples for Autoencoder training: {len(real_samples)}")

        if len(real_samples) > 0:
            # Fine-tune autoencoder (backbone is frozen)
            model.backbone.eval()
            for param in model.backbone.parameters():
                param.requires_grad = False
            
            class SingleClassDataset(Dataset):
                def __init__(self, samples, transform=None):
                    self.samples = samples
                    self.transform = transform
                def __len__(self):
                    return len(self.samples)
                def __getitem__(self, idx):
                    img_path, label = self.samples[idx]
                    image = Image.open(img_path).convert("RGB")
                    if self.transform:
                        image = self.transform(image)
                    return image, label
            
            real_dataset = SingleClassDataset(real_samples, transform=transform)
            loader = DataLoader(real_dataset, batch_size=min(BATCH_SIZE, len(real_dataset)), shuffle=True)
            
            autoencoder = model.autoencoder
            autoencoder.train()
            optimizer = torch.optim.AdamW(autoencoder.parameters(), lr=LR)
            criterion = nn.MSELoss()
            
            print(f"Starting fine-tuning autoencoder for {EPOCHS} epochs...")
            for epoch in range(EPOCHS):
                total_loss = 0
                for images, _ in loader:
                    images = images.to(device)
                    optimizer.zero_grad()
                    
                    with torch.no_grad():
                        features = model.backbone.features(images)
                        features = model.backbone.avgpool(features)
                        features = torch.flatten(features, 1)
                        
                    recon = autoencoder(features)
                    loss = criterion(recon, features)
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
                print(f"Epoch {epoch+1}/{EPOCHS} | Autoencoder Reconstruction Loss: {total_loss/len(loader):.6f}")

        # Calibrate threshold & Platt scaling on all feedback images
        print("Calibrating threshold & probability mapping (Platt Scaling) using all feedback images...")
        model.eval()
        mses = []
        labels = []
        for path, label in full_dataset.samples:
            try:
                img = Image.open(path).convert("RGB")
                val_transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
                tensor = val_transform(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    mse = model(tensor).item()
                mses.append(mse)
                labels.append(label)
            except Exception as e:
                print(f"Error processing image for calibration: {e}")

        # Fit Logistic Regression if we have both classes
        use_default_calibration = True
        if len(set(labels)) > 1:
            from sklearn.linear_model import LogisticRegression
            lr_model = LogisticRegression()
            lr_model.fit(np.array(mses).reshape(-1, 1), np.array(labels))
            fitted_A = lr_model.coef_[0][0]
            fitted_B = lr_model.intercept_[0]
            
            # Check if fitted slope is positive and not extremely flat
            if fitted_A > 0.5:
                temp_threshold = -fitted_B / fitted_A
                # Check if the threshold is within a reasonable range for feature reconstruction MSE
                if 0.01 <= temp_threshold <= 0.25:
                    platt_A = fitted_A
                    platt_B = fitted_B
                    decision_threshold = temp_threshold
                    use_default_calibration = False
                    print(f"Calibrated new Platt parameters: A={platt_A:.6f}, B={platt_B:.6f}, Threshold={decision_threshold:.6f}")
                else:
                    print(f"Warning: Calibrated threshold {temp_threshold:.6f} is out of realistic bounds [0.01, 0.25]. Using robust fallback threshold.")
            else:
                print(f"Warning: Calibrated slope {fitted_A:.6f} is too flat or negative. Using robust fallback threshold.")

        if use_default_calibration:
            # If fitting failed or was unrealistic, keep the existing platt_A and search for best threshold in [0.01, 0.25]
            best_thresh = decision_threshold
            best_gmean = -1.0
            
            # Search over a grid of reasonable MSE thresholds
            for t in np.arange(0.01, 0.25, 0.001):
                preds = (np.array(mses) >= t).astype(int)
                real_rec = (preds[np.array(labels) == 0] == 0).mean() if any(np.array(labels) == 0) else 1.0
                fake_rec = (preds[np.array(labels) == 1] == 1).mean() if any(np.array(labels) == 1) else 1.0
                gmean = np.sqrt(real_rec * fake_rec)
                if gmean > best_gmean:
                    best_gmean = gmean
                    best_thresh = t
            
            decision_threshold = best_thresh
            platt_B = -platt_A * decision_threshold
            print(f"Robust calibration fallback: Threshold={decision_threshold:.6f}, A={platt_A:.6f}, B={platt_B:.6f} (G-mean on feedback: {best_gmean:.4f})")

        # Save model and parameters
        print("Saving updated model...")
        torch.save(model.state_dict(), model_path)
        
        with open(os.path.join(MODEL_DIR, "threshold.txt"), "w") as f:
            f.write(f"{decision_threshold:.6f}\n")
            
        with open(os.path.join(MODEL_DIR, "config.txt"), "w") as f:
            f.write("architecture: feature_autoencoder\n")
            f.write("num_classes: 2\n")
            f.write("input_size: 224\n")
            f.write("trained_on: real-only\n")
            f.write(f"decision_threshold: {decision_threshold:.6f}\n")
            f.write(f"platt_A: {platt_A:.6f}\n")
            f.write(f"platt_B: {platt_B:.6f}\n")
        print("Model and config updated successfully!")

    else:
        # Standard classifier loading & fine-tuning
        print("Loading existing classifier model...")
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, 2)
        )
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)

        loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

        model.train()
        print(f"Starting fine-tuning classifier for {EPOCHS} epochs...")
        for epoch in range(EPOCHS):
            total_loss = 0
            correct = 0
            total = 0
            
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(loader):.4f} | Acc: {100*correct/total:.1f}%")

        print("Saving updated model...")
        torch.save(model.state_dict(), model_path)
        
        with open(os.path.join(MODEL_DIR, "threshold.txt"), "w") as f:
            f.write(f"{decision_threshold:.6f}\n")
            
        with open(os.path.join(MODEL_DIR, "config.txt"), "w") as f:
            f.write("architecture: efficientnet_b0\n")
            f.write("num_classes: 2\n")
            f.write("input_size: 224\n")
            f.write("trained_on: real-balanced\n")
            f.write(f"decision_threshold: {decision_threshold:.6f}\n")
        print("Model and config updated successfully!")

if __name__ == "__main__":
    main()
