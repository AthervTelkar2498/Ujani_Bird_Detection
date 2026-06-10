"""
Direct approach: Extract the region where birds are visible but unboxed.
From the screenshots, the dense white cluster is at approximately:
  - 30-45% from left edge (x: 770-1150)
  - 25-35% from top edge (y: 360-504)
This is the area with tightly packed white birds on water.
"""
import cv2
import numpy as np
from backend.ai.detector import BirdDetector, SPECIES_COLOURS_BGR

frame = cv2.imread(r"e:\Birds Behaviour\image-2.jpg")
h, w = frame.shape[:2]
det = BirdDetector()

# Extract the suspected dense cluster region
# Based on careful examination of the detection images:
# The unboxed white birds appear in the center-left of the flock
regions_to_check = [
    (700, 300, 1100, 550, "cluster_A"),   # main cluster area
    (550, 250, 950, 500, "cluster_B"),     # shifted left
    (800, 350, 1200, 600, "cluster_C"),    # shifted right
]

for rx1, ry1, rx2, ry2, name in regions_to_check:
    crop = frame[ry1:ry2, rx1:rx2]
    cv2.imwrite(f"e:\\Birds Behaviour\\debug_{name}.jpg", crop)

# Run YOLO on 640x640 tiles covering each region
for rx1, ry1, rx2, ry2, name in regions_to_check:
    cx = (rx1 + rx2) // 2
    cy = (ry1 + ry2) // 2
    tx1 = max(0, min(cx - 320, w - 640))
    ty1 = max(0, min(cy - 320, h - 640))
    tile = frame[ty1:ty1+640, tx1:tx1+640]
    
    results = det.yolo(tile, conf=0.001, iou=0.95, verbose=False)
    n = len(results[0].boxes) if results and results[0].boxes is not None else 0
    
    # Count bird-sized detections
    bird_n = 0
    tile_ann = tile.copy()
    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            bx1, by1, bx2, by2 = map(int, box.xyxy[0].cpu())
            bw, bh = bx2-bx1, by2-by1
            if max(bw, bh) > 80 or bw*bh < 8: continue
            conf = float(box.conf[0].cpu())
            bird_n += 1
            color = (0,255,0) if conf >= 0.01 else (0,165,255)
            cv2.rectangle(tile_ann, (bx1, by1), (bx2, by2), color, 1)
    
    # Draw the check region on tile
    clx1 = max(0, rx1 - tx1)
    cly1 = max(0, ry1 - ty1)
    clx2 = min(640, rx2 - tx1)
    cly2 = min(640, ry2 - ty1)
    cv2.rectangle(tile_ann, (clx1, cly1), (clx2, cly2), (255, 0, 0), 2)
    
    cv2.imwrite(f"e:\\Birds Behaviour\\debug_{name}_tile.jpg", tile_ann)
    print(f"{name}: tile ({tx1},{ty1}), total={n}, bird-sized={bird_n}")

# Also: let's just draw ALL raw YOLO detections on the full image to see coverage
print("\n\nRunning full tiled detection with conf=0.005...")
all_boxes = []
tile_size = 640
overlap = 0.40
step = int(tile_size * (1.0 - overlap))
y_starts = sorted(set([max(0, min(y, h-tile_size)) for y in range(0, h, step)]))
x_starts = sorted(set([max(0, min(x, w-tile_size)) for x in range(0, w, step)]))

for y0 in y_starts:
    for x0 in x_starts:
        x1t, y1t = x0, y0
        x2t, y2t = min(x0+tile_size, w), min(y0+tile_size, h)
        if x2t-x1t < tile_size and x1t > 0: x1t = max(0, x2t-tile_size)
        if y2t-y1t < tile_size and y1t > 0: y1t = max(0, y2t-tile_size)
        tile = frame[y1t:y2t, x1t:x2t]
        results = det.yolo(tile, conf=0.005, iou=0.70, verbose=False)
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                bx1, by1, bx2, by2 = map(int, box.xyxy[0].cpu())
                bw, bh = bx2-bx1, by2-by1
                if max(bw, bh) > 80 or bw*bh < 8: continue
                gx1 = max(0, min(x1t+bx1, w-1))
                gy1 = max(0, min(y1t+by1, h-1))
                gx2 = max(0, min(x1t+bx2, w-1))
                gy2 = max(0, min(y1t+by2, h-1))
                conf = float(box.conf[0].cpu())
                all_boxes.append((gx1, gy1, gx2, gy2, conf))

# Draw ALL bird-sized raw boxes
raw_ann = frame.copy()
for gx1, gy1, gx2, gy2, conf in all_boxes:
    color = (0,255,0) if conf >= 0.01 else (0,165,255)
    cv2.rectangle(raw_ann, (gx1, gy1), (gx2, gy2), color, 1)

cv2.imwrite(r"e:\Birds Behaviour\debug_all_raw_birdsize.jpg", raw_ann)
print(f"Total bird-sized raw detections: {len(all_boxes)}")
print(f"  conf >= 0.01: {sum(1 for b in all_boxes if b[4] >= 0.01)}")
print(f"  conf < 0.01:  {sum(1 for b in all_boxes if b[4] < 0.01)}")
print(f"Saved debug_all_raw_birdsize.jpg (green=conf>=0.01, orange=conf<0.01)")
