"""Draft auto-labeling of frames with a single YOLO 26 model (vehicle class).

Reads dataset/annotation/{train,val}/*.jpg, writes labels/draft.json:
  {frame path: {"vehicle": [[x1, y1, x2, y2, conf]], "ignore": []}}
Each frame goes through the model whole and as overlapping tiles, which finds small vehicles.
COCO car / bus / truck -> vehicle; motorcycles and bicycles are not taken (docs/vehicle-annotation.md).

Run:  .venv/bin/python scripts/autolabel.py             (--selftest, --force)
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGES, OUT = ROOT / "dataset/annotation", ROOT / "labels/draft.json"
REVIEWED = ROOT / "labels/reviewed.json"
WEIGHTS = ROOT / "weights/yolo26x.pt"  # downloaded by ultralytics on first run
VEHICLES = {2, 5, 7}  # COCO: car, bus, truck
TWO_WHEELERS = [1, 3]  # bicycle, motorcycle: only to filter them out when the model hesitates with car
CONF = 0.15  # low threshold: deleting an extra box is faster than drawing a missed one
NMS_IOU = 0.5
IMGSZ_FULL, IMGSZ_TILE = 1920, 1280
# ponytail: two tile sizes tuned on our clips; re-check for a new scene
TILE_SMALL, TILE_LARGE = 400, 1280  # clip A crops (long side < 1000) / frames from 4K
EDGE = 2  # px: a box cut by an inner tile edge is dropped


def starts(size, tile):
    """Tile starts along an axis with at least 25% overlap."""
    if size <= tile:
        return [0]
    return [*range(0, size - tile, tile * 3 // 4), size - tile]


def cut(box, x, y, tw, th, w, h):
    """True if the box (tile coordinates) was cut by an edge that is not a frame edge."""
    x1, y1, x2, y2 = box
    return bool(
        (x > 0 and x1 < EDGE)
        or (y > 0 and y1 < EDGE)
        or (x + tw < w and x2 > tw - EDGE)
        or (y + th < h and y2 > th - EDGE)
    )


def keep_vehicles(found):
    """[x1, y1, x2, y2, conf, cls] -> vehicle only, without cls."""
    return [b[:5] for b in found if b[5] in VEHICLES]


def detect(model, img, device):
    import cv2
    import torch
    from torchvision.ops import nms

    h, w = img.shape[:2]
    tile = TILE_SMALL if max(h, w) < 1000 else TILE_LARGE
    jobs = [(0, 0, w, h, IMGSZ_FULL)] + [
        (x, y, min(tile, w - x), min(tile, h - y), IMGSZ_TILE)
        for y in starts(h, tile)
        for x in starts(w, tile)
    ]
    found = []
    for x, y, tw, th, imgsz in jobs:
        part = img[y : y + th, x : x + tw]
        if imgsz == IMGSZ_TILE:  # pad narrow crops with gray to keep the same scale
            part = cv2.copyMakeBorder(part, 0, tile - th, 0, tile - tw,
                                      cv2.BORDER_CONSTANT, value=(114, 114, 114))
        r = model.predict(part, imgsz=imgsz, conf=CONF, classes=[*VEHICLES, *TWO_WHEELERS],
                          device=device, max_det=1000, verbose=False)[0]
        for (x1, y1, x2, y2), conf, cls in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(),
                                               r.boxes.cls.tolist()):
            if cut((x1, y1, x2, y2), x, y, tw, th, w, h):
                continue
            x1, y1 = max(0, round(x1 + x)), max(0, round(y1 + y))
            x2, y2 = min(w, round(x2 + x)), min(h, round(y2 + y))
            if x2 > x1 and y2 > y1:
                found.append([x1, y1, x2, y2, round(conf, 3), int(cls)])
    if not found:
        return []
    t = torch.tensor(found, dtype=torch.float32)
    # class-agnostic NMS: if the two-wheeler hypothesis wins on an object, there is no box
    return keep_vehicles([found[i] for i in nms(t[:, :4], t[:, 4], NMS_IOU).tolist()])


def selftest():
    for size, tile in [(3840, 1280), (2160, 1280), (800, 400), (144, 400), (1281, 1280)]:
        s = starts(size, tile)
        assert s[0] == 0 and s[-1] + tile >= size, (size, tile, s)
        assert all(0 < b - a <= tile * 3 // 4 for a, b in zip(s, s[1:])), (size, tile, s)
    assert cut((0, 5, 9, 9), 100, 0, 400, 400, 800, 400)  # left edge inside the frame
    assert not cut((0, 5, 9, 9), 0, 0, 400, 400, 800, 400)  # edge of the frame itself
    assert cut((380, 5, 399, 9), 0, 0, 400, 400, 800, 400)
    assert keep_vehicles([[0, 0, 1, 1, 0.5, 2], [0, 0, 1, 1, 0.9, 3]]) == [[0, 0, 1, 1, 0.5]]
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="overwrite the draft even if reviewed labels exist")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if REVIEWED.exists() and not args.force:
        sys.exit(f"Reviewed labels exist at {REVIEWED}: a new draft would break the edit statistics (--force)")
    paths = sorted(IMAGES.glob("*/*.jpg"))
    if not paths:
        sys.exit(f"No frames in {IMAGES} (see docs/train-validation-split.md)")

    import cv2
    import torch
    from ultralytics import YOLO

    device = "mps" if torch.backends.mps.is_available() else 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(WEIGHTS)
    out = {}
    for n, path in enumerate(paths, 1):
        img = cv2.imread(str(path))
        if img is None:
            sys.exit(f"Cannot open {path}")
        key = path.relative_to(ROOT).as_posix()
        out[key] = {"vehicle": detect(model, img, device), "ignore": []}
        print(f"[{n}/{len(paths)}] {key}: {len(out[key]['vehicle'])}", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(OUT)
    print(f"Total: {sum(len(v['vehicle']) for v in out.values())} boxes on {len(out)} frames -> {OUT}")


if __name__ == "__main__":
    main()
