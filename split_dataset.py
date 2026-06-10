"""
PakshiDrishti — Dataset Split Script
Scans the Ujani Birds images folder (handles nested Anatidae Family structure),
splits 80/10/10 stratified per species, copies into data/splits/, writes dataset.yaml.

Usage:
    python split_dataset.py
"""

import os
import random
import shutil
import sys
import yaml
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ──
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path(r"E:\Birds Behaviour\Birds Images Download Script\Ujani Birds images\Ujani Birds images")
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def discover_species(root: Path) -> list[str]:
    """
    Recursively find all leaf folders that contain images.
    Each leaf folder name = one species.
    Handles nested structure:
      Ujani Birds images/
        Anatidae (Family)/
          Common Pochard/      ← species
          Bar-headed Goose/    ← species
        Brahminy Kite/         ← species (already leaf)
        Greater Spotted Eagle/ ← species (already leaf)
    Returns sorted list of species names.
    """
    species = []
    for folder in root.rglob("*"):
        if not folder.is_dir():
            continue
        has_images = any(
            f.suffix.lower() in IMAGE_EXTS
            for f in folder.iterdir()
            if f.is_file()
        )
        if has_images:
            species.append(folder.name)
    return sorted(list(set(species)))


def get_images_for_species(root: Path, species_name: str) -> list[Path]:
    """Find the folder matching species_name and return all image paths."""
    for folder in root.rglob("*"):
        if not folder.is_dir():
            continue
        if folder.name == species_name:
            imgs = [
                f for f in sorted(folder.iterdir())
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS
            ]
            if imgs:
                return imgs
    return []


def split_dataset():
    if not DATASET_ROOT.exists():
        logger.critical("Dataset root not found: %s", DATASET_ROOT)
        sys.exit(1)

    # Discover species
    species_list = discover_species(DATASET_ROOT)
    num_species = len(species_list)
    logger.info("Found %d species:", num_species)
    for i, s in enumerate(species_list):
        logger.info("  %2d: %s", i, s)

    if num_species == 0:
        logger.critical("No species folders with images found!")
        sys.exit(1)

    # Clean existing splits
    for split in ["train", "val", "test"]:
        split_dir = SPLITS_DIR / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

    # Split and copy
    random.seed(SEED)
    total_train = 0
    total_val = 0
    total_test = 0

    for sp_name in species_list:
        images = get_images_for_species(DATASET_ROOT, sp_name)
        if not images:
            logger.warning("No images found for species: %s — SKIPPING", sp_name)
            continue

        random.shuffle(images)
        n = len(images)
        n_train = int(n * 0.80)
        n_val = int(n * 0.10)
        # test gets the remainder

        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]

        for split_name, split_imgs in [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]:
            dest_dir = SPLITS_DIR / split_name / sp_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for img_path in split_imgs:
                shutil.copy2(str(img_path), str(dest_dir / img_path.name))

        total_train += len(train_imgs)
        total_val += len(val_imgs)
        total_test += len(test_imgs)

        logger.info(
            "  %-30s: %4d total → %4d train / %3d val / %3d test",
            sp_name, n, len(train_imgs), len(val_imgs), len(test_imgs),
        )

    # Write dataset.yaml
    names_dict = {i: sp_name for i, sp_name in enumerate(species_list)}
    yaml_data = {
        "path": str(SPLITS_DIR),
        "train": "train",
        "val": "val",
        "test": "test",
        "nc": num_species,
        "names": names_dict,
    }

    yaml_path = SPLITS_DIR / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(yaml_data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    logger.info("")
    logger.info("=" * 60)
    logger.info("DATASET SPLIT COMPLETE")
    logger.info("=" * 60)
    logger.info("  Species:  %d", num_species)
    logger.info("  Train:    %d images", total_train)
    logger.info("  Val:      %d images", total_val)
    logger.info("  Test:     %d images", total_test)
    logger.info("  Total:    %d images", total_train + total_val + total_test)
    logger.info("  YAML:     %s", yaml_path)
    logger.info("  Splits:   %s", SPLITS_DIR)
    logger.info("=" * 60)


if __name__ == "__main__":
    split_dataset()
