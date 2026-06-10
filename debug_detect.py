"""
FINAL TEST: Run actual updated detector pipeline on image-2.jpg
"""
import cv2
import importlib
import backend.ai.detector as det_mod
importlib.reload(det_mod)
from backend.ai.detector import BirdDetector, SPECIES_COLOURS_BGR

IMG = r"e:\Birds Behaviour\image-2.jpg"
OUT = r"e:\Birds Behaviour\final_detection.jpg"

frame = cv2.imread(IMG)
h, w = frame.shape[:2]
print(f"Image: {w}x{h}")

det = BirdDetector()
print("\nRunning detect_frame (tiled inference)...")
detections = det.detect_frame(frame, frame_number=0, session_id="test", source_file="image-2.jpg")

print(f"\n{'='*65}")
print(f"  TOTAL DETECTIONS: {len(detections)}")
print(f"{'='*65}")

# Species breakdown
species_counts = {}
for d in detections:
    sp = d.get("species_name", "Unknown_Bird")
    species_counts[sp] = species_counts.get(sp, 0) + 1

colour_names = {
    "Ferruginous Duck": "PURPLE/PINK", "Garganey": "CYAN", "Graylag Goose": "VIOLET",
    "Unknown_Bird": "GRAY", "Lesser Whistling-Duck": "LIME", "Common Shelduck": "ORANGE",
    "Cotton Pygmy-Goose": "BRIGHT GREEN", "Greater White-fronted Goose": "GREEN",
    "Gadwall": "YELLOW-GREEN", "Northern Pintail": "CORAL", "Western Marsh Harrier": "MINT",
    "Greater Spotted Eagle": "GOLD", "Mallard": "INDIGO",
}
print(f"\nSpecies breakdown:")
for sp, count in sorted(species_counts.items(), key=lambda x: -x[1]):
    cn = colour_names.get(sp, "?")
    print(f"  {sp:35s} {count:3d}  → Box colour: {cn}")

# Double-box check
print(f"\n{'─'*65}")
print(f"DOUBLE-BOX CHECK:")
centres = []
for d in detections:
    bbox = d["bbox"]
    cx = (bbox[0] + bbox[2]) / 2
    cy = (bbox[1] + bbox[3]) / 2
    centres.append((cx, cy))

double_count = 0
for i in range(len(centres)):
    for j in range(i+1, len(centres)):
        dist = ((centres[i][0]-centres[j][0])**2 + (centres[i][1]-centres[j][1])**2)**0.5
        if dist < 5:
            double_count += 1
            d1, d2 = detections[i], detections[j]
            if double_count <= 5:
                print(f"  DUPLICATE: [{i}] {d1['species_name']} & [{j}] {d2['species_name']} "
                      f"centres {dist:.1f}px apart")

if double_count == 0:
    print(f"  ✅ NO DOUBLE BOXES — every bird has exactly 1 box")
else:
    print(f"  ⚠️  {double_count} potential doubles (centres <5px apart)")

# Sample detections
print(f"\n{'─'*65}")
print(f"SAMPLE DETECTIONS (first 10):")
for i, d in enumerate(detections[:10]):
    bbox = d["bbox"]
    bw, bh = bbox[2]-bbox[0], bbox[3]-bbox[1]
    print(f"  [{i}] {d['species_name']:25s} sp_conf={d['species_confidence']:.3f} "
          f"yolo_conf={d['yolo_confidence']:.3f} box={bbox} {bw}x{bh}px "
          f"behaviour={d['behaviour']}")

# Draw annotated image
annotated = frame.copy()
for d in detections:
    bbox = d["bbox"]
    x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
    sp = d.get("species_name", "Unknown_Bird")
    colour = tuple(int(c) for c in SPECIES_COLOURS_BGR.get(sp, (128, 128, 128)))
    cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 2)
    cv2.circle(annotated, ((x1+x2)//2, (y1+y2)//2), 3, colour, -1)

cv2.imwrite(OUT, annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(f"\n{'='*65}")
print(f"  Annotated image saved → {OUT}")
print(f"{'='*65}")
