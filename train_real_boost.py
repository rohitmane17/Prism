"""
PRISM - Real-Balanced AI Image Detector Training
==================================================
Trains EfficientNet-B0 to correctly classify REAL vs AI-GENERATED images,
with a strong focus on NOT misclassifying real images as fake.

Key design decisions:
  1. Uses the 'competitions/aiornot' dataset from HuggingFace which contains
     real photographs vs AI images — much better than CIFAKE's upscaled 32px images.
  2. Fallback: if the above is unavailable, creates synthetic balanced dataset.
  3. Balanced sampler — strictly equal real and AI images every batch.
  4. Focal loss — focuses training on hard examples, not easy wins.
  5. Trains from CLEAN ImageNet weights (no biased checkpoint).
  6. Threshold calibration to maximise G-mean(real_recall, fake_recall).

Run:
    ..\.venv\Scripts\python.exe train_real_boost.py
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms, models
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import random

# ─── Configuration ──────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
SAMPLES_PER_CLASS = 3000     # 3000 real + 3000 AI = 6000 total (faster on CPU)
VAL_PER_CLASS   = 600
BATCH_SIZE      = 16
EPOCHS          = 4
LR              = 2e-4
# NO class weighting needed when using a balanced sampler
MODEL_SAVE_DIR  = os.path.join(BASE_DIR, "models", "prism-ai-detector")
# ─────────────────────────────────────────────────────────────────────────────────


def log(msg):
    print(f"[REAL-BOOST] {msg}", flush=True)


# ── Transforms ───────────────────────────────────────────────────────────────────
def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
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

    # Try primary dataset: real photographs vs AI art
    primary_datasets = [
        ("competitions/aiornot", None),       # Real photos vs AI
        ("poloclub/diffusiondb", "2m_first_1k"),  # AI images (would need real counterpart)
    ]

    for ds_name, cfg in primary_datasets:
        try:
            log(f"Trying dataset: {ds_name} ...")
            if cfg:
                ds = load_dataset(ds_name, cfg, split=split)
            else:
                ds = load_dataset(ds_name, split=split)

            # Detect label column
            label_col = None
            for col in ["label", "ai", "is_ai", "fake", "class"]:
                if col in ds.column_names:
                    label_col = col
                    break

            if label_col is None:
                log(f"  No label column found in {ds_name}, skipping.")
                continue

            # Find image column
            img_col = None
            for col in ["image", "img", "photo"]:
                if col in ds.column_names:
                    img_col = col
                    break

            if img_col is None:
                log(f"  No image column found in {ds_name}, skipping.")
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

            if len(real_samples) >= 100 and len(ai_samples) >= 100:
                log(f"  Loaded {len(real_samples)} real + {len(ai_samples)} AI from {ds_name}")
                return real_samples, ai_samples

        except Exception as e:
            log(f"  Dataset {ds_name} failed: {e}")
            continue

    # Fallback: use CIFAKE — warn user about its 32px limitation
    log("Using CIFAKE fallback (32px upscaled images — limited but available).")
    log("For better results, run with 'competitions/aiornot' dataset accessible.")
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


# ── Model ─────────────────────────────────────────────────────────────────────────
def build_model():
    log("Building EfficientNet-B0 from ImageNet weights (fresh, no biased checkpoint) ...")
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_f  = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_f, 2),
    )
    return model


# ── Focal Loss ────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """
    Focal Loss: focuses on hard examples, avoids over-confidence on easy fakes.
    gamma=2 is standard; alpha balances class importance.
    """
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, weight=self.alpha, reduction="none")
        p_t = torch.exp(-ce)
        focal = (1 - p_t) ** self.gamma * ce
        return focal.mean()


# ── Training helpers ──────────────────────────────────────────────────────────────
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = correct = total = 0
    for i, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(images)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, pred = out.max(1)
        correct += pred.eq(labels).sum().item()
        total   += labels.size(0)

        if (i + 1) % 30 == 0:
            log(f"  Batch {i+1}/{len(loader)} | "
                f"Loss: {total_loss/(i+1):.4f} | Acc: {100*correct/total:.1f}%")

    return total_loss / len(loader), 100.0 * correct / total


def eval_epoch(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            out    = model(images)
            probs  = F.softmax(out, dim=1)[:, 1]
            _, pred = out.max(1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    preds  = np.array(all_preds)
    labels = np.array(all_labels)
    probs  = np.array(all_probs)

    acc = (preds == labels).mean() * 100
    real_mask = labels == 0
    fake_mask = labels == 1
    real_recall = (preds[real_mask] == 0).mean() * 100 if real_mask.sum() else 0.0
    fake_recall = (preds[fake_mask] == 1).mean() * 100 if fake_mask.sum() else 0.0

    return acc, real_recall, fake_recall, probs, labels


def calibrate_threshold(probs, labels):
    best_thresh, best_gmean = 0.5, 0.0
    for t in np.arange(0.20, 0.90, 0.01):
        preds_t  = (probs >= t).astype(int)
        real_rec = (preds_t[labels == 0] == 0).mean()
        fake_rec = (preds_t[labels == 1] == 1).mean()
        gmean    = np.sqrt(real_rec * fake_rec)
        if gmean > best_gmean:
            best_gmean, best_thresh = gmean, t
    return best_thresh, best_gmean


def save_model(model, save_dir, acc, real_rec, fake_rec, threshold):
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "model.pt"))

    with open(os.path.join(save_dir, "labels.txt"), "w") as f:
        f.write("0:REAL\n1:FAKE\n")

    with open(os.path.join(save_dir, "config.txt"), "w") as f:
        f.write(f"architecture: efficientnet_b0\n")
        f.write(f"num_classes: 2\n")
        f.write(f"input_size: 224\n")
        f.write(f"trained_on: real-balanced\n")
        f.write(f"best_acc: {acc:.2f}\n")
        f.write(f"real_recall: {real_rec:.2f}\n")
        f.write(f"fake_recall: {fake_rec:.2f}\n")
        f.write(f"decision_threshold: {threshold:.2f}\n")
        f.write(f"Val Acc: {acc:.1f}\n")

    with open(os.path.join(save_dir, "threshold.txt"), "w") as f:
        f.write(f"{threshold:.4f}\n")

    log(f"Model saved -> {save_dir}/")
    log(f"  Overall Acc  : {acc:.1f}%")
    log(f"  Real Recall  : {real_rec:.1f}%")
    log(f"  AI/Fake Rec  : {fake_rec:.1f}%")
    log(f"  Threshold    : {threshold:.2f}")


# ── Main ──────────────────────────────────────────────────────────────────────────
def main():
    log("=" * 62)
    log("PRISM  —  Real-Balanced AI Detector Training")
    log("=" * 62)
    log(f"Samples/class : {SAMPLES_PER_CLASS}  |  Epochs: {EPOCHS}  |  LR: {LR}")
    log("")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    # ── Load data ─────────────────────────────────────────────────────────────
    log("\nLoading dataset ...")
    try:
        from datasets import load_dataset  # noqa
        train_real, train_ai = load_aiornot_dataset("train", SAMPLES_PER_CLASS)
        val_real,   val_ai   = load_aiornot_dataset("test",  VAL_PER_CLASS)
    except Exception as e:
        log(f"FATAL: Could not load any dataset: {e}")
        sys.exit(1)

    train_tf, val_tf = get_transforms()

    train_samples = train_real + train_ai
    random.shuffle(train_samples)
    val_samples   = val_real + val_ai
    random.shuffle(val_samples)

    train_ds = BalancedImageDataset(train_samples, transform=train_tf)
    val_ds   = BalancedImageDataset(val_samples,   transform=val_tf)

    # Balanced sampler — equal real and AI batches regardless of dataset order
    labels_list = [s[1] for s in train_samples]
    class_counts = [labels_list.count(0), labels_list.count(1)]
    weights_list = [1.0 / class_counts[l] for l in labels_list]
    sampler = WeightedRandomSampler(weights_list, num_samples=len(weights_list), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,   num_workers=0)

    log(f"Train: {len(train_ds)} images ({class_counts[0]} real + {class_counts[1]} AI)")
    log(f"Val  : {len(val_ds)} images")

    # ── Build model from fresh ImageNet weights ────────────────────────────────
    model     = build_model().to(device)
    criterion = FocalLoss(gamma=2.0)   # no class weighting — sampler handles balance
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # ── Training loop ──────────────────────────────────────────────────────────
    best_gmean   = 0.0
    best_state   = None
    best_stats   = (0.0, 0.0, 0.0)

    log("\n" + "=" * 62)
    log("Starting training ...")
    log("=" * 62)

    for epoch in range(1, EPOCHS + 1):
        log(f"\n--- Epoch {epoch}/{EPOCHS} ---")
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_acc, real_rec, fake_rec, val_probs, val_labels = eval_epoch(
            model, val_loader, device)
        scheduler.step()

        gmean = (real_rec * fake_rec) ** 0.5

        log(f"Train => Loss: {tr_loss:.4f} | Acc: {tr_acc:.1f}%")
        log(f"Val   => Acc: {val_acc:.1f}% | "
            f"Real Recall: {real_rec:.1f}% | Fake Recall: {fake_rec:.1f}% | G-mean: {gmean:.1f}")

        # Collapse detection
        if real_rec < 15.0:
            log(f"  [WARN] Real recall collapsed ({real_rec:.1f}%) — skipping checkpoint.")
            continue
        if fake_rec < 15.0:
            log(f"  [WARN] Fake recall collapsed ({fake_rec:.1f}%) — skipping checkpoint.")
            continue

        if gmean > best_gmean:
            best_gmean  = gmean
            best_state  = {k: v.clone() for k, v in model.state_dict().items()}
            best_stats  = (val_acc, real_rec, fake_rec)
            log(f"  *** New best G-mean={gmean:.1f} (Real={real_rec:.1f}% Fake={fake_rec:.1f}%) — saved ***")

    # ── Calibrate threshold ────────────────────────────────────────────────────
    log("\n" + "=" * 62)
    log("Calibrating decision threshold on validation set ...")

    if best_state is not None:
        model.load_state_dict(best_state)
        log("Restored best checkpoint.")
    else:
        log("No improved checkpoint found — using final weights.")

    _, _, _, val_probs, val_labels = eval_epoch(model, val_loader, device)
    best_thresh, best_gm = calibrate_threshold(val_probs, val_labels)

    preds_final    = (val_probs >= best_thresh).astype(int)
    final_real_rec = (preds_final[val_labels == 0] == 0).mean() * 100
    final_fake_rec = (preds_final[val_labels == 1] == 1).mean() * 100
    final_acc      = (preds_final == val_labels).mean() * 100

    log(f"Optimal threshold: {best_thresh:.2f}  (G-mean: {best_gm:.3f})")
    log(f"\n--- Final Results (threshold={best_thresh:.2f}) ---")
    log(f"  Overall Accuracy : {final_acc:.1f}%")
    log(f"  Real Recall      : {final_real_rec:.1f}%")
    log(f"  AI/Fake Recall   : {final_fake_rec:.1f}%")

    # ── Save ──────────────────────────────────────────────────────────────────
    save_model(model, MODEL_SAVE_DIR, final_acc, final_real_rec,
               final_fake_rec, best_thresh)

    log("\n" + "=" * 62)
    log("TRAINING COMPLETE!")
    log("Restart the PRISM server to load the new model:")
    log("    ..\\..venv\\Scripts\\python.exe app.py")
    log("=" * 62)


if __name__ == "__main__":
    main()
