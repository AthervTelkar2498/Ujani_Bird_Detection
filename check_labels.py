"""CHECK 1 & CHECK 2: Verify behaviour label parsing and class distribution."""
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, ".")
from backend.config import BEHAVIOUR_CLASSES, BEHAVIOUR_TO_IDX, SPLITS_DIR
from backend.ai.train_classifier import parse_behaviour_from_filename

print("=" * 60)
print("CHECK 1: First 10 (image_path, species_label, behaviour_label)")
print("=" * 60)

train_dir = SPLITS_DIR / "train"
species_dirs = sorted([d for d in train_dir.iterdir() if d.is_dir()])
count = 0
for sp_dir in species_dirs:
    for img in sorted(sp_dir.glob("*.jpg")):
        bh = parse_behaviour_from_filename(img.name)
        bh_idx = BEHAVIOUR_TO_IDX.get(bh, 0)
        print(f"  {img.name:50s}  species={sp_dir.name:25s}  behaviour={bh} (idx={bh_idx})")
        count += 1
        if count >= 10:
            break
    if count >= 10:
        break

print()
print("=" * 60)
print("CHECK 2: Class distribution (behaviour) in training data")
print("=" * 60)

# Count in data/splits/train
train_counter = Counter()
for sp_dir in species_dirs:
    for img in sp_dir.glob("*.jpg"):
        bh = parse_behaviour_from_filename(img.name)
        train_counter[bh] += 1

print("\n--- data/splits/train/ ---")
total_train = sum(train_counter.values())
for bh in BEHAVIOUR_CLASSES:
    c = train_counter.get(bh, 0)
    pct = 100 * c / total_train if total_train > 0 else 0
    bar = "#" * int(pct)
    print(f"  {bh:24s} {c:5d}  ({pct:5.1f}%)  {bar}")
print(f"  {'TOTAL':24s} {total_train:5d}")

# Count in dataset_birds/
print("\n--- dataset_birds/ ---")
dataset_birds = Path(r"E:\Birds Behaviour\Birds Images Download Script\dataset_birds")
db_counter = Counter()
if dataset_birds.exists():
    for bird_dir in dataset_birds.iterdir():
        if bird_dir.is_dir():
            for img in bird_dir.glob("*.jpg"):
                bh = parse_behaviour_from_filename(img.name)
                db_counter[bh] += 1

total_db = sum(db_counter.values())
for bh in BEHAVIOUR_CLASSES:
    c = db_counter.get(bh, 0)
    pct = 100 * c / total_db if total_db > 0 else 0
    bar = "#" * int(pct)
    print(f"  {bh:24s} {c:5d}  ({pct:5.1f}%)  {bar}")
print(f"  {'TOTAL':24s} {total_db:5d}")

# Overall imbalance check
print()
if train_counter:
    max_class = max(train_counter.values())
    min_class = min(train_counter[b] for b in BEHAVIOUR_CLASSES)
    ratio = max_class / max(min_class, 1)
    print(f"Imbalance ratio (max/min): {ratio:.1f}x")
    if ratio >= 3:
        print("WARNING: Class imbalance >= 3x detected! Weighted loss needed.")
    else:
        print("OK: Class distribution is reasonably balanced.")

    # Also check for classes that don't parse (end up as 'perching' fallback)
    print()
    non_bh_count = 0
    for sp_dir in species_dirs:
        for img in sp_dir.glob("*.jpg"):
            has_behaviour = False
            stem = img.stem
            for b in BEHAVIOUR_CLASSES:
                if b in stem:
                    has_behaviour = True
                    break
            if not has_behaviour:
                non_bh_count += 1
                if non_bh_count <= 5:
                    print(f"  FALLBACK to perching: {img.name}")
    if non_bh_count > 0:
        print(f"\n  Total images defaulting to 'perching' (no behaviour in filename): {non_bh_count}")
