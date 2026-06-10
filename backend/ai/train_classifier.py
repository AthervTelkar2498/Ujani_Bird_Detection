"""
PakshiDrishti v2.0 — PakshiBirdNet Training Script (ResNet18)
Two-phase fine-tuning: freeze backbone → unfreeze backbone.
Weighted loss for both species and behaviour heads.
GPU: RTX 4050 6GB, batch_size=32, num_workers=0.

Auto-discovers species from data/splits/dataset.yaml.
Supports any number of species without code changes.
"""

import json
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path

import torch  # type: ignore
import torch.nn as nn  # type: ignore
from torch.utils.data import Dataset, DataLoader  # type: ignore
from PIL import Image  # type: ignore
import yaml  # type: ignore

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.config import (
    SPLITS_DIR, DATASET_YAML, MODELS_DIR,
    BEHAVIOUR_CLASSES, BEHAVIOUR_TO_IDX, NUM_BEHAVIOURS,
)
from backend.ai.pakshi_birdnet import PakshiBirdNet, TRAIN_TRANSFORM, VAL_TRANSFORM

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── Behaviour label parser ──
def parse_behaviour_from_filename(filename: str) -> str:
    """Extract behaviour class from filename like Greater_Spotted_Eagle_soaring_0047.jpg"""
    stem = Path(filename).stem
    for b in BEHAVIOUR_CLASSES:
        if b in stem:
            return b
    return "perching"  # default fallback


# ── Custom Dataset (supports nested folder structure) ──
class PakshiDataset(Dataset):
    """
    Reads images from data/splits/{split}/{species_folder}/
    Parses species label from folder name.
    Parses behaviour label from filename.
    Returns (image_tensor, species_label_int, behaviour_label_int).

    Handles all image formats: .jpg, .jpeg, .png, .webp
    """

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

    def __init__(self, split_dir: Path, species_names: list[str], transform=None):
        self.transform = transform
        self.samples: list[tuple[Path, int, int]] = []

        for sp_idx, sp_name in enumerate(species_names):
            sp_dir = split_dir / sp_name
            if not sp_dir.exists():
                logger.warning("Species directory not found: %s", sp_dir)
                continue
            for img_path in sorted(sp_dir.iterdir()):
                if not img_path.is_file():
                    continue
                if img_path.suffix.lower() not in self.IMAGE_EXTS:
                    continue
                bh_name = parse_behaviour_from_filename(img_path.name)
                bh_idx = BEHAVIOUR_TO_IDX.get(bh_name, 0)
                self.samples.append((img_path, sp_idx, bh_idx))

        logger.info("PakshiDataset [%s]: %d samples found", split_dir.name, len(self.samples))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, sp_label, bh_label = self.samples[idx]
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            logger.warning("Failed to load image %s: %s — using blank", img_path, e)
            img = Image.new("RGB", (224, 224), (128, 128, 128))
        if self.transform:
            img = self.transform(img)
        return img, sp_label, bh_label


def compute_class_weights(dataset: PakshiDataset, label_type: str, n_classes: int, device: torch.device) -> torch.Tensor:
    """
    Inverse-frequency weighting.
    Rare species/behaviours get higher penalty weight.
    """
    counts = Counter()
    for _, sp_label, bh_label in dataset.samples:
        if label_type == "species":
            counts[sp_label] += 1
        else:
            counts[bh_label] += 1

    n_total = sum(counts.values())
    weights = []
    for i in range(n_classes):
        count = counts.get(i, 1)
        weights.append(n_total / (n_classes * count))

    # Normalise so mean weight = 1.0
    mean_w = sum(weights) / len(weights)
    weights = [w / mean_w for w in weights]

    return torch.tensor(weights, dtype=torch.float32).to(device)


def train():
    # ── GPU config (RTX 4050) ──
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        logger.info("GPU: %s | VRAM: %.1f GB",
                    torch.cuda.get_device_name(0),
                    torch.cuda.get_device_properties(0).total_memory / 1024**3)

    # ── Load dataset config ──
    if not DATASET_YAML.exists():
        logger.critical("dataset.yaml not found at %s", DATASET_YAML)
        logger.info("Run split_dataset.py first to create the dataset split.")
        sys.exit(1)

    with open(DATASET_YAML, "r") as f:
        ds_config = yaml.safe_load(f)

    num_species: int = ds_config["nc"]
    species_names: list[str] = list(ds_config["names"].values())
    logger.info("Dataset: %d species — %s", num_species, species_names)

    # ── Build datasets ──
    train_dir = SPLITS_DIR / "train"
    val_dir = SPLITS_DIR / "val"

    train_ds = PakshiDataset(train_dir, species_names, transform=TRAIN_TRANSFORM)
    val_ds = PakshiDataset(val_dir, species_names, transform=VAL_TRANSFORM)

    if len(train_ds) == 0:
        logger.critical("No training images found. Place images in %s", train_dir)
        sys.exit(1)

    train_loader = DataLoader(
        train_ds,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # ── Model ──
    model = PakshiBirdNet(
        num_species=num_species,
        num_behaviour=NUM_BEHAVIOURS,
    ).to(device)
    logger.info("PakshiBirdNet (ResNet18): %d total params", model.count_parameters())

    # ── Compute class weights (inverse frequency) for BOTH heads ──
    sp_weights = compute_class_weights(train_ds, "species", num_species, device)
    bh_weights = compute_class_weights(train_ds, "behaviour", NUM_BEHAVIOURS, device)

    logger.info("Species class weights: %s", [f'{w:.3f}' for w in sp_weights.tolist()])
    logger.info("Behaviour class weights: %s", [f'{w:.3f}' for w in bh_weights.tolist()])

    # ── Losses — weighted for both heads ──
    criterion_species = nn.CrossEntropyLoss(weight=sp_weights)
    criterion_behaviour = nn.CrossEntropyLoss(weight=bh_weights)

    # ── Phase 1: FREEZE backbone, train only heads ──
    logger.info("=" * 60)
    logger.info("PHASE 1: Backbone FROZEN — training heads only")
    logger.info("=" * 60)

    for param in model.backbone.parameters():
        param.requires_grad = False

    trainable_phase1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Phase 1 trainable params: %d (heads only)", trainable_phase1)

    optimizer = torch.optim.AdamW([
        {"params": model.shared_head.parameters(), "lr": 1e-3},
        {"params": model.species_head.parameters(), "lr": 1e-3},
        {"params": model.behaviour_head.parameters(), "lr": 1e-3},
    ], weight_decay=1e-4)

    # ── Training config ──
    max_epochs: int = 60
    freeze_epochs: int = 10  # Phase 1 duration
    patience: int = 15
    best_val_acc: float = 0.0
    patience_counter: int = 0
    history: list[dict] = []

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-6
    )

    # ── Checkpoint logic ──
    checkpoint_path = MODELS_DIR / "pakshi_birdnet_checkpoint.pt"
    start_epoch = 1
    
    if checkpoint_path.exists():
        logger.info("Loading checkpoint from %s", checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        
        # If backbone was unfrozen in the checkpoint, ensure we setup the optimizer correctly
        if checkpoint["epoch"] > freeze_epochs:
            for param in model.backbone.parameters():
                param.requires_grad = True
            
            optimizer = torch.optim.AdamW([
                {"params": model.backbone.parameters(), "lr": 1e-4},
                {"params": model.shared_head.parameters(), "lr": 1e-3},
                {"params": model.species_head.parameters(), "lr": 1e-3},
                {"params": model.behaviour_head.parameters(), "lr": 1e-3},
            ], weight_decay=1e-4)
            
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max_epochs - freeze_epochs, eta_min=1e-6
            )
            
            # Fast forward the scheduler
            for _ in range(checkpoint["epoch"] - freeze_epochs - 1):
                scheduler.step()
        else:
            # Fast forward phase 1 scheduler
            for _ in range(checkpoint["epoch"] - 1):
                scheduler.step()
                
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        start_epoch = checkpoint["epoch"]
        best_val_acc = checkpoint.get("best_val_acc", 0.0)
        patience_counter = checkpoint.get("patience_counter", 0)
        history = checkpoint.get("history", [])
        
        logger.info("Resuming from epoch %d (best_val_acc=%.3f)", start_epoch, best_val_acc)

    for epoch in range(start_epoch, max_epochs + 1):
        t0 = time.time()

        # ── Phase 2 transition: UNFREEZE backbone at epoch 11 ──
        if epoch == freeze_epochs + 1:
            logger.info("=" * 60)
            logger.info("PHASE 2: Backbone UNFROZEN — full fine-tuning")
            logger.info("=" * 60)

            for param in model.backbone.parameters():
                param.requires_grad = True

            # Recreate optimizer with differential learning rates
            optimizer = torch.optim.AdamW([
                {"params": model.backbone.parameters(), "lr": 1e-4},     # 10x lower for backbone
                {"params": model.shared_head.parameters(), "lr": 1e-3},
                {"params": model.species_head.parameters(), "lr": 1e-3},
                {"params": model.behaviour_head.parameters(), "lr": 1e-3},
            ], weight_decay=1e-4)

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max_epochs - freeze_epochs, eta_min=1e-6
            )

            trainable_phase2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info("Phase 2 trainable params: %d (full model)", trainable_phase2)

        # ── Train ──
        model.train()
        train_loss: float = 0.0
        train_sp_correct: int = 0
        train_bh_correct: int = 0
        train_total: int = 0

        for imgs, sp_labels, bh_labels in train_loader:
            imgs = imgs.to(device)
            sp_labels = sp_labels.to(device)
            bh_labels = bh_labels.to(device)

            sp_logits, bh_logits = model(imgs)
            sp_loss = criterion_species(sp_logits, sp_labels)
            bh_loss = criterion_behaviour(bh_logits, bh_labels)
            loss = sp_loss + 0.8 * bh_loss  # species is primary goal

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            _, sp_pred = sp_logits.max(dim=1)
            _, bh_pred = bh_logits.max(dim=1)
            train_sp_correct += sp_pred.eq(sp_labels).sum().item()
            train_bh_correct += bh_pred.eq(bh_labels).sum().item()
            train_total += imgs.size(0)

        train_loss /= max(train_total, 1)
        train_sp_acc = train_sp_correct / max(train_total, 1)
        train_bh_acc = train_bh_correct / max(train_total, 1)

        # ── Validate ──
        model.eval()
        val_loss: float = 0.0
        val_sp_correct: int = 0
        val_bh_correct: int = 0
        val_total: int = 0

        with torch.no_grad():
            for imgs, sp_labels, bh_labels in val_loader:
                imgs = imgs.to(device)
                sp_labels = sp_labels.to(device)
                bh_labels = bh_labels.to(device)

                sp_logits, bh_logits = model(imgs)
                sp_loss = criterion_species(sp_logits, sp_labels)
                bh_loss = criterion_behaviour(bh_logits, bh_labels)
                loss = sp_loss + 0.8 * bh_loss

                val_loss += loss.item() * imgs.size(0)
                _, sp_pred = sp_logits.max(dim=1)
                _, bh_pred = bh_logits.max(dim=1)
                val_sp_correct += sp_pred.eq(sp_labels).sum().item()
                val_bh_correct += bh_pred.eq(bh_labels).sum().item()
                val_total += imgs.size(0)

        val_loss /= max(val_total, 1)
        val_sp_acc = val_sp_correct / max(val_total, 1)
        val_bh_acc = val_bh_correct / max(val_total, 1)

        scheduler.step()
        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        phase = "P1-FROZEN" if epoch <= freeze_epochs else "P2-FULL"

        logger.info(
            "[%s] Epoch %d/%d | loss=%.4f | sp_acc=%.3f | bh_acc=%.3f | "
            "val_loss=%.4f | val_sp=%.3f | val_bh=%.3f | lr=%.2e | %.1fs",
            phase, epoch, max_epochs, train_loss, train_sp_acc, train_bh_acc,
            val_loss, val_sp_acc, val_bh_acc, lr, elapsed,
        )

        history.append({
            "epoch": epoch,
            "phase": phase,
            "train_loss": round(train_loss, 4),
            "train_sp_acc": round(train_sp_acc, 4),
            "train_bh_acc": round(train_bh_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_sp_acc": round(val_sp_acc, 4),
            "val_bh_acc": round(val_bh_acc, 4),
            "lr": lr,
        })

        # ── Checkpointing (based on species accuracy — primary goal) ──
        if val_sp_acc > best_val_acc:
            best_val_acc = val_sp_acc
            patience_counter = 0
            save_path = MODELS_DIR / "pakshi_birdnet.pt"
            torch.save(model.state_dict(), str(save_path))
            logger.info("★ Saved best model (val_sp_acc=%.3f) → %s", val_sp_acc, save_path)
        else:
            patience_counter += 1

        # ── Save epoch checkpoint (to resume if interrupted) ──
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_acc": best_val_acc,
            "patience_counter": patience_counter,
            "history": history
        }
        torch.save(checkpoint, str(checkpoint_path))
        logger.info("Saved resume checkpoint to %s", checkpoint_path)

        # ── Early stopping ──
        if patience_counter >= patience:
            logger.info("Early stopping at epoch %d (patience=%d)", epoch, patience)
            break

    # ── Per-class evaluation ──
    logger.info("\n" + "=" * 60)
    logger.info("FINAL EVALUATION — Per-Class Accuracy")
    logger.info("=" * 60)

    # Load best model for evaluation
    best_path = MODELS_DIR / "pakshi_birdnet.pt"
    if best_path.exists():
        model.load_state_dict(torch.load(str(best_path), map_location=device))
        logger.info("Loaded best model for evaluation")

    model.eval()

    sp_correct_per = Counter()
    sp_total_per = Counter()
    bh_correct_per = Counter()
    bh_total_per = Counter()

    with torch.no_grad():
        for imgs, sp_labels, bh_labels in val_loader:
            imgs = imgs.to(device)
            sp_labels = sp_labels.to(device)
            bh_labels = bh_labels.to(device)

            sp_logits, bh_logits = model(imgs)

            _, sp_pred = sp_logits.max(dim=1)
            _, bh_pred = bh_logits.max(dim=1)

            for i in range(imgs.size(0)):
                true_sp = sp_labels[i].item()
                true_bh = bh_labels[i].item()

                sp_total_per[true_sp] += 1
                bh_total_per[true_bh] += 1

                if sp_pred[i].item() == true_sp:
                    sp_correct_per[true_sp] += 1
                if bh_pred[i].item() == true_bh:
                    bh_correct_per[true_bh] += 1

    # Species accuracy
    logger.info("\nSpecies Accuracy (per-class):")
    logger.info("  %-30s %6s %6s %8s", "CLASS", "CORRECT", "TOTAL", "ACC(%)")
    logger.info("  " + "-" * 54)
    overall_sp_correct = 0
    overall_sp_total = 0
    for idx, sp_name in enumerate(species_names):
        correct = sp_correct_per.get(idx, 0)
        total = sp_total_per.get(idx, 0)
        acc = 100 * correct / max(total, 1)
        overall_sp_correct += correct
        overall_sp_total += total
        logger.info("  %-30s %6d %6d %7.1f%%", sp_name, correct, total, acc)
    overall_sp_acc = 100 * overall_sp_correct / max(overall_sp_total, 1)
    logger.info("  " + "-" * 54)
    logger.info("  %-30s %6d %6d %7.1f%%", "OVERALL", overall_sp_correct, overall_sp_total, overall_sp_acc)

    # Behaviour accuracy
    logger.info("\nBehaviour Accuracy (per-class):")
    logger.info("  %-30s %6s %6s %8s", "CLASS", "CORRECT", "TOTAL", "ACC(%)")
    logger.info("  " + "-" * 54)
    overall_bh_correct = 0
    overall_bh_total = 0
    for idx, bh_name in enumerate(BEHAVIOUR_CLASSES):
        correct = bh_correct_per.get(idx, 0)
        total = bh_total_per.get(idx, 0)
        acc = 100 * correct / max(total, 1)
        overall_bh_correct += correct
        overall_bh_total += total
        logger.info("  %-30s %6d %6d %7.1f%%", bh_name, correct, total, acc)
    overall_bh_acc = 100 * overall_bh_correct / max(overall_bh_total, 1)
    logger.info("  " + "-" * 54)
    logger.info("  %-30s %6d %6d %7.1f%%", "OVERALL", overall_bh_correct, overall_bh_total, overall_bh_acc)

    # ── Save history ──
    history_path = MODELS_DIR / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info("\nTraining history saved → %s", history_path)
    logger.info("Best val_sp_acc: %.3f", best_val_acc)


if __name__ == "__main__":
    train()
