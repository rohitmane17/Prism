"""
PRISM - 3-Class Image Detector Training (Large Scale)
Trains a model to differentiate between Real, AI-Generated, and Deepfake.
Uses HuggingFace's CIFAKE dataset for Real and AI, and dynamically simulates
Deepfakes for the third class, scaling up to 30,000+ images.
"""

import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from torchvision import transforms, models
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import random

# ─── Configuration ───────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
BATCH_SIZE      = 32
EPOCHS          = 1
LR              = 2e-4
SAMPLES_PER_CLS = 10000  # 10k Real + 10k AI + 10k Deepfake = 30,000 total
MODEL_SAVE_DIR  = os.path.join(BASE_DIR, "models", "prism-3class-detector")
# ─────────────────────────────────────────────────────────────────────────────

def log(msg):
    print(f"[PRISM-3CLASS-TRAIN] {msg}", flush=True)

class CIFAKEDataset(Dataset):
    def __init__(self, hf_dataset, target_label, mapped_label, num_samples, transform=None):
        self.transform = transform
        self.samples = []
        
        count = 0
        for item in hf_dataset:
            if item["label"] == target_label:
                self.samples.append((item["image"], mapped_label))
                count += 1
                if count >= num_samples:
                    break
        log(f"Loaded {len(self.samples)} images for class {mapped_label}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image, label = self.samples[idx]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

class SimulatedDeepfakeDataset(Dataset):
    """Takes real images and applies an on-the-fly deepfake simulation."""
    def __init__(self, hf_dataset, num_samples, transform=None):
        self.transform = transform
        self.samples = []
        self.mapped_label = 2  # Deepfake is class 2
        
        # We start looking AFTER the first 10k real images to avoid exact overlap
        count = 0
        skip = 0 if num_samples < SAMPLES_PER_CLS else SAMPLES_PER_CLS
        skipped = 0
        
        for item in hf_dataset:
            if item["label"] == 0:  # Real
                if skipped < skip:
                    skipped += 1
                    continue
                
                self.samples.append(item["image"])
                count += 1
                if count >= num_samples:
                    break
        log(f"Loaded {len(self.samples)} real images to simulate Deepfakes (class 2)")

    def _simulate_deepfake(self, img):
        try:
            w, h = img.size
            # Random crop area for the "face"
            cw = int(w * random.uniform(0.4, 0.6))
            ch = int(h * random.uniform(0.4, 0.6))
            cx = int((w - cw) / 2) + random.randint(-10, 10)
            cy = int((h - ch) / 2) + random.randint(-10, 10)
            
            face = img.crop((cx, cy, cx+cw, cy+ch))
            
            # Apply manipulation
            face = face.filter(ImageFilter.GaussianBlur(radius=random.uniform(1.0, 2.5)))
            enhancer = ImageEnhance.Color(face)
            face = enhancer.enhance(random.uniform(1.2, 1.8))
            
            # Paste back with slight misalignment
            img.paste(face, (cx + random.randint(-5, 5), cy + random.randint(-5, 5)))
            return img
        except:
            return img

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image = self.samples[idx]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")
        
        # Simulate deepfake
        image = self._simulate_deepfake(image)
        
        if self.transform:
            image = self.transform(image)
        return image, self.mapped_label

def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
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

def build_model(num_classes=3):
    log("Loading EfficientNet-B0 backbone ...")
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes)
    )
    return model

def train_epoch(model, loader, criterion, optimizer, device, total_steps, current_step_dict):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for i, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        # Print progress every 10%
        current_step_dict['step'] += 1
        ten_percent_interval = max(1, total_steps // 10)
        
        # Also print batch level stats periodically so it doesn't look frozen
        if (i + 1) % 50 == 0:
            log(f"  Batch {i+1}/{len(loader)} | Loss: {total_loss/(i+1):.4f} | Acc: {100*correct/total:.1f}%")

        if current_step_dict['step'] % ten_percent_interval == 0:
            progress = (current_step_dict['step'] / total_steps) * 100
            log(f"*** TRAINING PROGRESS: {progress:.0f}% COMPLETE ***")

    return total_loss / len(loader), 100.0 * correct / total

def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    acc = 100.0 * correct / total
    return total_loss / len(loader), acc

def save_model(model, save_dir, class_names, best_acc=0.0):
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "model.pt"))
    with open(os.path.join(save_dir, "labels.txt"), "w") as f:
        for idx, name in enumerate(class_names):
            f.write(f"{idx}:{name}\n")
    with open(os.path.join(save_dir, "config.txt"), "w") as f:
        f.write(f"architecture: efficientnet_b0\n")
        f.write(f"num_classes: 3\n")
        f.write(f"input_size: 224\n")
        f.write(f"best_acc: {best_acc}\n")
    log(f"Model saved to: {save_dir}/ (Acc: {best_acc:.1f}%)")

def main():
    log("=" * 60)
    log(f"PRISM 3-Class Detector Training ({SAMPLES_PER_CLS * 3} Images)")
    log("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    try:
        from datasets import load_dataset
        log("Downloading/Loading CIFAKE dataset from HuggingFace...")
        hf_train = load_dataset("dragonintelligence/CIFAKE-image-dataset", split="train")
        hf_test = load_dataset("dragonintelligence/CIFAKE-image-dataset", split="test")
    except Exception as e:
        log(f"Failed to load HuggingFace dataset: {e}")
        log("Please run: pip install datasets")
        sys.exit(1)

    train_tf, val_tf = get_transforms()
    
    # Mappings: 0=Real, 1=AI, 2=Deepfake
    class_names = ["real", "ai", "deepfake"]
    
    # ─── BUILD TRAIN SET ───────────────────────────────────────
    log("Building Training Dataset...")
    train_real = CIFAKEDataset(hf_train, target_label=0, mapped_label=0, num_samples=SAMPLES_PER_CLS, transform=train_tf)
    train_ai   = CIFAKEDataset(hf_train, target_label=1, mapped_label=1, num_samples=SAMPLES_PER_CLS, transform=train_tf)
    train_df   = SimulatedDeepfakeDataset(hf_train, num_samples=SAMPLES_PER_CLS, transform=train_tf)
    
    train_dataset = ConcatDataset([train_real, train_ai, train_df])
    log(f"Total Train Dataset Size: {len(train_dataset)}")

    # ─── BUILD VAL SET ─────────────────────────────────────────
    log("Building Validation Dataset...")
    val_samples = SAMPLES_PER_CLS // 5  # 20% validation
    val_real = CIFAKEDataset(hf_test, target_label=0, mapped_label=0, num_samples=val_samples, transform=val_tf)
    val_ai   = CIFAKEDataset(hf_test, target_label=1, mapped_label=1, num_samples=val_samples, transform=val_tf)
    val_df   = SimulatedDeepfakeDataset(hf_test, num_samples=val_samples, transform=val_tf)
    
    val_dataset = ConcatDataset([val_real, val_ai, val_df])
    log(f"Total Val Dataset Size: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_model(num_classes=3).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    total_steps = EPOCHS * len(train_loader)
    current_step_dict = {'step': 0}

    log("\nStarting Training ...")
    for epoch in range(1, EPOCHS + 1):
        log(f"\n--- Epoch {epoch}/{EPOCHS} ---")
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, total_steps, current_step_dict)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        log(f"Train => Loss: {train_loss:.4f} | Acc: {train_acc:.1f}%")
        log(f"Val   => Loss: {val_loss:.4f} | Acc: {val_acc:.1f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            save_model(model, MODEL_SAVE_DIR, class_names, best_acc)
            log(f"New best model saved! (Val Acc: {val_acc:.1f}%)")

    log("\nTRAINING COMPLETE!")

if __name__ == "__main__":
    main()
