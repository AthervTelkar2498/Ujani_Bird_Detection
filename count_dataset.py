from pathlib import Path

base = Path(r"E:\Birds Behaviour\Birds Images Download Script\dataset_birds\Ujani Birds images")
total = 0
for d in sorted(base.iterdir()):
    if d.is_dir():
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        imgs = [f for f in d.iterdir() if f.suffix.lower() in exts]
        count = len(imgs)
        total += count
        # Check for subdirectories (nested structure)
        subdirs = [s for s in d.iterdir() if s.is_dir()]
        if subdirs:
            print(f"{d.name}: {count} direct images + {len(subdirs)} subdirectories")
            for sd in sorted(subdirs):
                sd_imgs = [f for f in sd.rglob("*") if f.suffix.lower() in exts]
                print(f"  -> {sd.name}: {len(sd_imgs)} images")
                total += len(sd_imgs)
        else:
            print(f"{d.name}: {count} images")

print(f"\nTotal images: {total}")
