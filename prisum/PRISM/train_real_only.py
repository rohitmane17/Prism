"""
PRISM - Real-Only AI Image Anomaly Detector Training
===================================================
Trains a Feature Autoencoder on ONLY REAL images to detect anomalies (AI/fakes).
Uses Platt scaling on a validation set (real & AI) to map reconstruction error to probabilities.

Run:
    ..\.venv\Scripts\python.exe train_real_only.py
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import numpy as np
from PIL import Image
import random
from sklearn.linear_model import LogisticRegression

# ─── Configuration ──────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
SAMPLES_PER_CLASS = 3000     # 3000 real images for training
VAL_PER_CLASS   = 600      # 600 real + 600 AI for threshold calibration
BATCH_SIZE      = 32
EPOCHS          = 25
LR              = 1e-3
LATENT_DIM      = 256
MODEL_SAVE_DIR  = os.path.join(BASE_DIR, "models", "prism-ai-detector")
# ─────────────────────────────────────────────────────────────────────────────────


def log(msg):
    print(f"[REAL-ONLY] {msg}", flush=True)


# ── Model Architectures ──────────────────────────────────────────────────────────
class FeatureAutoencoder(nn.Module):
    """
    Autoencoder to reconstruct 1280-dimensional EfficientNet-B0 features.
    Learns the feature space of original/real photos.
    """
    def __init__(self, input_dim=1280, latent_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim)
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed


class RealOnlyAnomalyDetector(nn.Module):
    """
    Combined PyTorch model wrapping frozen EfficientNet-B0 backbone + Feature Autoencoder.
    """
    def __init__(self, latent_dim=256):
        super().__init__()
        # Load backbone without pre-defined head (we will initialize weights dynamically later if loading)
        self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        # Freeze backbone parameters
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
        
        self.autoencoder = FeatureAutoencoder(input_dim=1280, latent_dim=latent_dim)

    def forward(self, x):
        # Extract features from the frozen backbone
        features = self.backbone.features(x)
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1) # Shape: (batch_size, 1280)
        
        # Reconstruct features
        reconstructed = self.autoencoder(features)
        
        # Compute MSE loss per sample in the batch
        mse = torch.mean((features - reconstructed) ** 2, dim=1)
        return mse


# ── Transforms ───────────────────────────────────────────────────────────────────
def get_transforms():
    # Subtle augmentations on real images to help generalization
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


# ── Dataset ───────────────────────────────────────────────────────────────────────
class BalancedImageDataset(Dataset):
    """Generic dataset that loads (PIL Image, label) pairs."""
    def __init__(self, samples, transform=None):
        self.samples   = samples   # list of (PIL Image or np.array, label)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image, label = self.samples[idx]
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        elif not isinstance(image, Image.Image):
            image = Image.fromarray(np.array(image))
        image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def load_aiornot_dataset(split, max_per_class):
    """
    Try to load 'competitions/aiornot' dataset.
    Labels: 0=real (human-taken), 1=ai (AI-generated).
    Falls back to CIFAKE if unavailable.
    """
    from datasets import load_dataset

    primary_datasets = [
        ("competitions/aiornot", None),
    ]

    for ds_name, cfg in primary_datasets:
        try:
            log(f"Trying dataset: {ds_name} ...")
            if cfg:
                ds = load_dataset(ds_name, cfg, split=split)
            else:
                ds = load_dataset(ds_name, split=split)

            label_col = None
            for col in ["label", "ai", "is_ai", "fake", "class"]:
                if col in ds.column_names:
                    label_col = col
                    break

            if label_col is None:
                continue

            img_col = None
            for col in ["image", "img", "photo"]:
                if col in ds.column_names:
                    img_col = col
                    break

            if img_col is None:
                continue

            real_samples, ai_samples = [], []
            for item in ds:
                lbl = item[label_col]
                img = item[img_col]
                if isinstance(lbl, str):
                    lbl = 1 if lbl.lower() in ("ai", "fake", "artificial", "1") else 0
                else:
                    lbl = int(lbl)

                if lbl == 0 and len(real_samples) < max_per_class:
                    real_samples.append((img, 0))
                elif lbl == 1 and len(ai_samples) < max_per_class:
                    ai_samples.append((img, 1))

                if len(real_samples) >= max_per_class and len(ai_samples) >= max_per_class:
                    break

            if len(real_samples) >= 100:
                log(f"  Loaded {len(real_samples)} real + {len(ai_samples)} AI from {ds_name}")
                return real_samples, ai_samples

        except Exception as e:
            log(f"  Dataset {ds_name} failed: {e}")
            continue

    # Fallback: CIFAKE
    log("Using CIFAKE fallback dataset.")
    ds_train = load_dataset("dragonintelligence/CIFAKE-image-dataset", split=split)

    real_samples, ai_samples = [], []
    for item in ds_train:
        lbl = item["label"]  # 0=REAL, 1=FAKE
        img = item["image"]
        if lbl == 0 and len(real_samples) < max_per_class:
            real_samples.append((img, 0))
        elif lbl == 1 and len(ai_samples) < max_per_class:
            ai_samples.append((img, 1))
        if len(real_samples) >= max_per_class and len(ai_samples) >= max_per_class:
            break

    log(f"  CIFAKE: {len(real_samples)} real + {len(ai_samples)} AI loaded")
    return real_samples, ai_samples


# ── Training Helpers ──────────────────────────────────────────────────────────────
def extract_features(model, loader, device):
    """
    Extracts EfficientNet-B0 pooled feature vectors.
    """
    model.eval()
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            # Extract backbone pooled features
            feats = model.backbone.features(images)
            feats = model.backbone.avgpool(feats)
            feats = torch.flatten(feats, 1)
            
            all_features.append(feats.cpu())
            all_labels.append(labels)
            
    return torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0)


# ── Main Training script ──────────────────────────────────────────────────────────
def main():
    log("=" * 62)
    log("PRISM  —  Real-Only Anomaly Detector Training")
    log("=" * 62)
    log(f"Training samples: {SAMPLES_PER_CLASS} real images")
    log(f"Val samples     : {VAL_PER_CLASS} real + {VAL_PER_CLASS} AI images")
    log("")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    # 1. Load Datasets
    log("\nLoading datasets ...")
    try:
        train_real_raw, _ = load_aiornot_dataset("train", SAMPLES_PER_CLASS)
        val_real_raw, val_ai_raw = load_aiornot_dataset("test", VAL_PER_CLASS)
    except Exception as e:
        log(f"FATAL: Could not load dataset: {e}")
        sys.exit(1)

    train_tf, val_tf = get_transforms()

    # Train dataset is STRICTLY only real images!
    train_ds = BalancedImageDataset(train_real_raw, transform=train_tf)
    
    # Val dataset has both real and AI for Platt scaling calibration
    val_samples = val_real_raw + val_ai_raw
    val_ds = BalancedImageDataset(val_samples, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    log(f"Train Dataset Size: {len(train_ds)} (100% Real)")
    log(f"Val Dataset Size  : {len(val_ds)} ({len(val_real_raw)} Real + {len(val_ai_raw)} AI)")

    # 2. Build model and freeze backbone
    model = RealOnlyAnomalyDetector(latent_dim=LATENT_DIM).to(device)

    # 3. Step 1: Extract feature embeddings to speed up Autoencoder training
    log("\nExtracting feature embeddings from frozen backbone (this avoids backprop on CNN)...")
    train_features, _ = extract_features(model, train_loader, device)
    val_features, val_labels_tensor = extract_features(model, val_loader, device)
    
    log(f"Extracted train features tensor shape: {train_features.shape}")
    log(f"Extracted val features tensor shape: {val_features.shape}")

    # 4. Step 2: Train the Feature Autoencoder on only real image features
    log("\nTraining Feature Autoencoder on real features...")
    autoencoder = model.autoencoder.to(device)
    optimizer = torch.optim.AdamW(autoencoder.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.MSELoss()

    # Create a DataLoader for the feature tensors directly
    feat_dataset = torch.utils.data.TensorDataset(train_features)
    feat_loader = DataLoader(feat_dataset, batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(1, EPOCHS + 1):
        autoencoder.train()
        total_loss = 0.0
        for (feats,) in feat_loader:
            feats = feats.to(device)
            optimizer.zero_grad()
            recon = autoencoder(feats)
            loss = criterion(recon, feats)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if epoch % 5 == 0 or epoch == 1:
            log(f"  Epoch {epoch:02d}/{EPOCHS:02d} | Feature Reconstruction MSE Loss: {total_loss / len(feat_loader):.6f}")

    # 5. Step 3: Evaluate and Calibrate threshold with Platt Scaling
    log("\nCalibrating threshold & probability mapping (Platt Scaling) using validation set...")
    autoencoder.eval()
    val_features = val_features.to(device)
    val_labels = val_labels_tensor.numpy()

    with torch.no_grad():
        val_recon = autoencoder(val_features)
        # Compute MSE per sample
        val_mses = torch.mean((val_features - val_recon) ** 2, dim=1).cpu().numpy()

    # Fit Logistic Regression on MSE to map it to probability of being AI/Anomaly
    # Label 0: Real, Label 1: AI (anomaly)
    lr_model = LogisticRegression()
    lr_model.fit(val_mses.reshape(-1, 1), val_labels)

    A = lr_model.coef_[0][0]
    B = lr_model.intercept_[0]

    # Calculate optimal decision threshold (where predicted probability = 0.5)
    # p = 1 / (1 + exp(-(A*e + B))) = 0.5 => -(A*e + B) = 0 => e = -B / A
    decision_threshold = -B / A

    # Evaluate validation metrics with this threshold
    preds = (val_mses >= decision_threshold).astype(int)
    val_acc = (preds == val_labels).mean() * 100
    real_recall = (preds[val_labels == 0] == 0).mean() * 100
    fake_recall = (preds[val_labels == 1] == 1).mean() * 100

    log("\n" + "=" * 62)
    log("--- Calibration Results ---")
    log(f"  Platt A coefficient : {A:.6f}")
    log(f"  Platt B coefficient : {B:.6f}")
    log(f"  Decision Threshold  : {decision_threshold:.6f}")
    log(f"  Validation Accuracy : {val_acc:.2f}%")
    log(f"  Real Recall (Normal): {real_recall:.2f}%")
    log(f"  AI/Fake Recall (Anon): {fake_recall:.2f}%")
    log("=" * 62)

    # 6. Save the model
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    
    # Save model state dict (efficientnet backbone + autoencoder)
    model.autoencoder = autoencoder.cpu()
    model.backbone = model.backbone.cpu()
    torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, "model.pt"))

    with open(os.path.join(MODEL_SAVE_DIR, "labels.txt"), "w") as f:
        f.write("0:REAL\n1:FAKE\n")

    with open(os.path.join(MODEL_SAVE_DIR, "threshold.txt"), "w") as f:
        f.write(f"{decision_threshold:.6f}\n")

    with open(os.path.join(MODEL_SAVE_DIR, "config.txt"), "w") as f:
        f.write("architecture: feature_autoencoder\n")
        f.write("num_classes: 2\n")
        f.write("input_size: 224\n")
        f.write("trained_on: real-only\n")
        f.write(f"best_acc: {val_acc:.2f}\n")
        f.write(f"real_recall: {real_recall:.2f}\n")
        f.write(f"fake_recall: {fake_recall:.2f}\n")
        f.write(f"decision_threshold: {decision_threshold:.6f}\n")
        f.write(f"platt_A: {A:.6f}\n")
        f.write(f"platt_B: {B:.6f}\n")

    log(f"\nModel and configs successfully saved to: {MODEL_SAVE_DIR}/")
    log("\n" + "=" * 62)
    log("TRAINING COMPLETE!")
    log("=" * 62)


if __name__ == "__main__":
    main()
