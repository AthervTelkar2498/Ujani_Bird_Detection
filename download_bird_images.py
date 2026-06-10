"""
PakshiDrishti v1.3 — Bird Image Dataset Downloader
Downloads 500 clean images of Greater Spotted Eagle.
Sources: iNaturalist + Wikimedia + Flickr CC + Bing.
Images saved with behaviour label in filename per FIX 2.

Usage:
    python download_bird_images.py
    python download_bird_images.py --bird "Western Marsh Harrier" --count 500
"""

import os
import sys
import time
import shutil
import hashlib
import random
import argparse
import requests  # type: ignore
from pathlib import Path
from PIL import Image  # type: ignore
from io import BytesIO
from tqdm import tqdm  # type: ignore

# ── CONFIG ──
BIRD_NAME = "Greater Spotted Eagle"
SCIENTIFIC_NAME = "Clanga clanga"
TARGET_COUNT: int = 500
MIN_WIDTH: int = 300
MIN_HEIGHT: int = 300
OUTPUT_BASE_DIR = "dataset_birds"
DELAY_SECONDS: float = 0.3

BEHAVIOUR_CLASSES = [
    "perching", "soaring", "ground_foraging",
    "diving_stooping", "scavenging", "kleptoparasitism",
]

SEARCH_QUERIES = [
    "Greater Spotted Eagle Clanga clanga",
    "Greater Spotted Eagle flying",
    "Greater Spotted Eagle perching",
    "Greater Spotted Eagle India",
    "Greater Spotted Eagle soaring",
    "Greater Spotted Eagle wetland",
    "Clanga clanga bird photo",
    "Greater Spotted Eagle Pune Maharashtra",
    "Greater Spotted Eagle juvenile",
    "Greater Spotted Eagle adult plumage",
]


def setup_folder(bird_name: str) -> Path:
    folder_name = bird_name.replace(" ", "_")
    folder_path = Path(OUTPUT_BASE_DIR) / folder_name
    folder_path.mkdir(parents=True, exist_ok=True)
    print(f"\n[FOLDER] Saving images to: {folder_path.resolve()}\n")
    return folder_path


def is_valid_image(img_bytes: bytes):
    try:
        img = Image.open(BytesIO(img_bytes))
        img.verify()
        img = Image.open(BytesIO(img_bytes))
        w, h = img.size
        if w < MIN_WIDTH or h < MIN_HEIGHT:
            return False, None
        if img.mode not in ("RGB", "RGBA", "L"):
            return False, None
        return True, img
    except Exception:
        return False, None


def get_image_hash(img_bytes: bytes) -> str:
    return hashlib.md5(img_bytes).hexdigest()


def guess_behaviour_from_query(query: str) -> str:
    """Assign behaviour label based on search query for filename encoding."""
    q = query.lower()
    if "flying" in q or "soaring" in q or "flight" in q:
        return "soaring"
    if "perching" in q or "sitting" in q or "resting" in q:
        return "perching"
    if "foraging" in q or "feeding" in q or "hunting" in q:
        return "ground_foraging"
    if "diving" in q or "stooping" in q:
        return "diving_stooping"
    if "scavenging" in q:
        return "scavenging"
    # Default: random distribution weighted toward common behaviours
    return random.choice(["perching", "perching", "soaring", "ground_foraging", "perching", "soaring"])


# ── iNaturalist ──
def download_from_inaturalist(folder: Path, bird_name: str, count: int,
                               seen_hashes: set) -> int:
    print(f"\n[iNaturalist] Fetching up to {count} images...")
    base_url = "https://api.inaturalist.org/v1/observations"
    saved: int = 0
    page: int = 1
    per_page: int = 50
    species_query = bird_name.replace(" ", "+")
    bird_prefix = bird_name.replace(" ", "_")

    while saved < count:
        try:
            params = {
                "q": species_query, "photos": "true",
                "quality_grade": "research", "per_page": per_page,
                "page": page, "order_by": "votes",
            }
            resp = requests.get(base_url, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            observations = data.get("results", [])
            if not observations:
                break

            for obs in observations:
                if saved >= count:
                    break
                for photo in obs.get("photos", []):
                    if saved >= count:
                        break
                    url = photo.get("url", "").replace("square", "large")
                    if not url:
                        continue
                    try:
                        img_resp = requests.get(url, timeout=10)
                        if img_resp.status_code != 200:
                            continue
                        img_bytes = img_resp.content
                        h = get_image_hash(img_bytes)
                        if h in seen_hashes:
                            continue
                        valid, img = is_valid_image(img_bytes)
                        if not valid:
                            continue
                        seen_hashes.add(h)
                        bh = guess_behaviour_from_query("perching")
                        fname = folder / f"{bird_prefix}_{bh}_{saved+1:04d}.jpg"  # type: ignore
                        if img.mode != "RGB":
                            img = img.convert("RGB")
                        img.save(str(fname), "JPEG", quality=92)
                        saved += 1  # type: ignore
                        time.sleep(DELAY_SECONDS)
                    except Exception:
                        continue
            page += 1  # type: ignore
            time.sleep(0.5)
        except Exception as e:
            print(f"[iNaturalist] Error on page {page}: {e}")
            break

    print(f"[iNaturalist] Saved {saved} images.")
    return saved


# ── Wikimedia ──
def download_from_wikimedia(folder: Path, bird_name: str, count: int,
                             seen_hashes: set) -> int:
    print(f"\n[Wikimedia] Fetching up to {count} images...")
    base_url = "https://commons.wikimedia.org/w/api.php"
    saved: int = 0
    bird_prefix = bird_name.replace(" ", "_")

    queries = [bird_name, SCIENTIFIC_NAME, f"{bird_name} bird", "Clanga clanga"]

    for query in queries:
        if saved >= count:
            break
        try:
            params = {
                "action": "query", "list": "search",
                "srsearch": f"File:{query}", "srnamespace": "6",
                "srlimit": "50", "format": "json",
            }
            resp = requests.get(base_url, params=params, timeout=15)
            data = resp.json()
            results = data.get("query", {}).get("search", [])

            for result in results:
                if saved >= count:
                    break
                title = result.get("title", "")
                if not title.startswith("File:"):
                    continue
                info_params = {
                    "action": "query", "titles": title,
                    "prop": "imageinfo", "iiprop": "url", "format": "json",
                }
                info_resp = requests.get(base_url, params=info_params, timeout=10)
                info_data = info_resp.json()
                pages = info_data.get("query", {}).get("pages", {})
                for page_data in pages.values():
                    imageinfo = page_data.get("imageinfo", [])
                    if not imageinfo:
                        continue
                    url = imageinfo[0].get("url", "")
                    if not url or not any(url.lower().endswith(ext)
                                          for ext in [".jpg", ".jpeg", ".png"]):
                        continue
                    try:
                        img_resp = requests.get(url, timeout=15)
                        if img_resp.status_code != 200:
                            continue
                        img_bytes = img_resp.content
                        h = get_image_hash(img_bytes)
                        if h in seen_hashes:
                            continue
                        valid, img = is_valid_image(img_bytes)
                        if not valid:
                            continue
                        seen_hashes.add(h)
                        bh = guess_behaviour_from_query(query)
                        fname = folder / f"{bird_prefix}_{bh}_{saved+1:04d}.jpg"  # type: ignore
                        if img.mode != "RGB":
                            img = img.convert("RGB")
                        img.save(str(fname), "JPEG", quality=92)
                        saved += 1  # type: ignore
                        time.sleep(DELAY_SECONDS)
                    except Exception:
                        continue
        except Exception as e:
            print(f"[Wikimedia] Error: {e}")
            continue

    print(f"[Wikimedia] Saved {saved} images.")
    return saved


# ── Flickr CC ──
def download_from_flickr(folder: Path, bird_name: str, count: int,
                          seen_hashes: set) -> int:
    print(f"\n[Flickr] Fetching up to {count} images...")
    saved: int = 0
    page: int = 1
    per_page: int = 50
    bird_prefix = bird_name.replace(" ", "_")
    cc_licenses = "1,2,4,5,9,10"

    while saved < count:
        try:
            flickr_url = (
                "https://api.flickr.com/services/rest/"
                f"?method=flickr.photos.search"
                f"&text={bird_name.replace(' ', '+')}"
                f"&sort=relevance&content_type=1&media=photos"
                f"&license={cc_licenses}"
                f"&per_page={per_page}&page={page}"
                f"&format=json&nojsoncallback=1"
                f"&extras=url_l,url_c"
            )
            resp = requests.get(flickr_url, timeout=15)
            if resp.status_code != 200:
                break
            data = resp.json()
            photos = data.get("photos", {}).get("photo", [])
            if not photos:
                break

            for photo in photos:
                if saved >= count:
                    break
                url = photo.get("url_l") or photo.get("url_c")
                if not url:
                    continue
                try:
                    img_resp = requests.get(url, timeout=10)
                    if img_resp.status_code != 200:
                        continue
                    img_bytes = img_resp.content
                    h = get_image_hash(img_bytes)
                    if h in seen_hashes:
                        continue
                    valid, img = is_valid_image(img_bytes)
                    if not valid:
                        continue
                    seen_hashes.add(h)
                    bh = guess_behaviour_from_query("perching")
                    fname = folder / f"{bird_prefix}_{bh}_{saved+1:04d}.jpg"  # type: ignore
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    img.save(str(fname), "JPEG", quality=92)
                    saved += 1  # type: ignore
                    time.sleep(DELAY_SECONDS)
                except Exception:
                    continue
            page += 1  # type: ignore
            time.sleep(0.5)
        except Exception as e:
            print(f"[Flickr] Error on page {page}: {e}")
            break

    print(f"[Flickr] Saved {saved} images.")
    return saved


# ── Bing (multiple queries) ──
def download_from_bing_multi(folder: Path, queries: list, total_needed: int,
                              seen_hashes: set, bird_name: str) -> int:
    try:
        from icrawler.builtin import BingImageCrawler  # type: ignore
    except ImportError:
        print("[WARN] icrawler not installed. Run: pip install icrawler")
        return 0

    per_query: int = max(30, total_needed // len(queries))
    saved: int = 0
    bird_prefix = bird_name.replace(" ", "_")

    for i, query in enumerate(queries):
        if saved >= total_needed:
            break
        print(f"\n[Bing] Query {i+1}/{len(queries)}: '{query}'")

        temp_dir = folder / f"_bing_temp_{i}"
        temp_dir.mkdir(exist_ok=True)

        try:
            crawler = BingImageCrawler(
                feeder_threads=1, parser_threads=1, downloader_threads=3,
                storage={"root_dir": str(temp_dir)},
            )
            crawler.crawl(keyword=query, max_num=per_query,
                         min_size=(MIN_WIDTH, MIN_HEIGHT), overwrite=True)
        except Exception as e:
            print(f"[Bing] Crawler error: {e}")

        for f in temp_dir.iterdir():
            if f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            try:
                img_bytes = f.read_bytes()
                h = get_image_hash(img_bytes)
                if h in seen_hashes:
                    continue
                valid, img = is_valid_image(img_bytes)
                if not valid:
                    continue
                seen_hashes.add(h)
                bh = guess_behaviour_from_query(query)
                dest = folder / f"{bird_prefix}_{bh}_{saved+1:04d}.jpg"  # type: ignore
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img.save(str(dest), "JPEG", quality=92)
                saved += 1  # type: ignore
            except Exception:
                continue

        shutil.rmtree(temp_dir, ignore_errors=True)
        time.sleep(1)

    print(f"[Bing] Total saved: {saved}")
    return saved


def print_summary(folder: Path, bird_name: str, target: int):
    images = list(folder.glob("*.jpg"))
    total = len(images)
    sizes = []
    for img_path in images[:20]:  # type: ignore
        try:
            img = Image.open(img_path)
            sizes.append(img.size)
        except Exception:
            pass

    avg_w = int(sum(s[0] for s in sizes) / len(sizes)) if sizes else 0
    avg_h = int(sum(s[1] for s in sizes) / len(sizes)) if sizes else 0

    print(f"\n{'='*55}")
    print("  PAKSHIDRISHTI — DATASET DOWNLOAD COMPLETE")
    print(f"{'='*55}")
    print(f"  Bird          : {bird_name}")
    print(f"  Target        : {target} images")
    print(f"  Downloaded    : {total} images")
    print(f"  Avg resolution: {avg_w} x {avg_h} px")
    print(f"  Saved to      : {folder.resolve()}")
    print(f"  Filename fmt  : {{Species}}_{{behaviour}}_{{0001}}.jpg")
    print(f"{'='*55}\n")


def main():
    parser = argparse.ArgumentParser(description="PakshiDrishti Bird Image Downloader")
    parser.add_argument("--bird", type=str, default=BIRD_NAME)
    parser.add_argument("--count", type=int, default=TARGET_COUNT)
    args = parser.parse_args()

    bird_name = args.bird
    target: int = args.count

    print(f"{'='*55}")
    print("  PAKSHIDRISHTI — BIRD IMAGE DATASET BUILDER")
    print(f"{'='*55}")
    print(f"  Bird   : {bird_name}")
    print(f"  Target : {target} images")
    print(f"  Sources: iNaturalist + Wikimedia + Flickr CC + Bing")
    print(f"{'='*55}")

    folder = setup_folder(bird_name)
    seen_hashes: set = set()
    total: int = 0

    needed: int = max(0, target - total)
    if needed > 0:
        n = download_from_inaturalist(folder, bird_name, min(needed, 200), seen_hashes)
        total += n  # type: ignore

    needed = max(0, target - total)
    if needed > 0:
        n = download_from_wikimedia(folder, bird_name, min(needed, 100), seen_hashes)
        total += n  # type: ignore

    needed = max(0, target - total)
    if needed > 0:
        n = download_from_flickr(folder, bird_name, min(needed, 150), seen_hashes)
        total += n  # type: ignore

    needed = max(0, target - total)
    if needed > 0:
        n = download_from_bing_multi(folder, SEARCH_QUERIES, needed, seen_hashes, bird_name)
        total += n  # type: ignore

    print_summary(folder, bird_name, target)


if __name__ == "__main__":
    main()
