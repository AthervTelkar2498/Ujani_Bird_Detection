"""Merge downloaded behaviour images into training splits."""
import shutil
import random
from pathlib import Path

random.seed(42)

src_base = Path(r"E:\Birds Behaviour\Birds Images Download Script\dataset_birds")
dst_base = Path(r"E:\Birds Behaviour\pakshidrishti\data\splits")

species_map = {
    "Greater Spotted Eagle": "Greater_Spotted_Eagle",
    "Brahminy Kite": "Brahming Kite",
}

for src_name, dst_name in species_map.items():
    src_dir = src_base / src_name
    if not src_dir.exists():
        print(f"SKIP: {src_dir} not found")
        continue

    imgs = sorted(src_dir.glob("*.jpg"))
    random.shuffle(imgs)
    total = len(imgs)
    val_n = int(total * 0.1)
    test_n = int(total * 0.1)
    train_n = total - val_n - test_n

    train_imgs = imgs[:train_n]
    val_imgs = imgs[train_n : train_n + val_n]
    test_imgs = imgs[train_n + val_n :]

    for split, split_imgs in [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]:
        dest = dst_base / split / dst_name
        dest.mkdir(parents=True, exist_ok=True)
        copied = 0
        for img in split_imgs:
            dst_path = dest / img.name
            if not dst_path.exists():
                shutil.copy2(str(img), str(dst_path))
                copied += 1
        existing = len(list(dest.glob("*.jpg")))
        print(f"{src_name} -> {split}: copied {copied} new images (total now: {existing})")

print()
print("Final counts:")
for split in ["train", "val", "test"]:
    for dst_name in species_map.values():
        d = dst_base / split / dst_name
        if d.exists():
            c = len(list(d.glob("*.jpg")))
            print(f"  {split}/{dst_name}: {c}")
