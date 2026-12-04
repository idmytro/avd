"""Box editor for manual review of auto-labels (OpenCV).

Reads labels/draft.json (read-only), writes confirmed frames to labels/reviewed.json.
A frame present in the output file = a person confirmed it (even with empty lists).
Rules: docs/vehicle-annotation.md.

Mouse:  left button drag = new vehicle box | Shift + drag = new ignore region
        left click on a box = delete (the smallest under the cursor)
        right click on a box = vehicle <-> ignore
        An ignore region deletes vehicle boxes whose center falls inside it.
Zoom:   two-finger scroll (trackpad) / wheel or + / - around the cursor (up to x16)
Keys:   Space / D = confirm, save, next | A = back | Q = quit | Z = undo edit
        1 = exact 1:1 scale around the cursor | C = crosshair
        V = copy ignore from the previous frame of the same crop | U = restore the draft
Colors: green = vehicle | orange = vehicle with conf < 0.4 | yellow = ignore | red = duplicate
Cursor coordinates in frame pixels: X=…, Y=… in the window title.
Run:    .venv/bin/python scripts/review.py [a|b|c|d]     (--stats, --export, --selftest)
        eval | eval1 | eval2: draft dataset/eval/labels/draft.json -> labels/eval_reviewed.json
        --export writes confirmed frames to labels/yolo/{train,val}/*.txt (0 = vehicle, 1 = ignore)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "labels/draft.json", ROOT / "labels/reviewed.json"
EVAL_SRC, EVAL_OUT = ROOT / "dataset/eval/labels/draft.json", ROOT / "labels/eval_reviewed.json"
YOLO_DIR = ROOT / "labels/yolo"
LOW_CONF, LOW_COLOR = 0.4, (0, 140, 255)
WIN = "review"
SCREEN_W, SCREEN_H = 2600, 1600  # changed with the --screen option
MAX_ZOOM = 16  # maximum zoom; scrolling (trackpad / wheel) changes it 1.1x per event, +/- 1.25x
DUP_IOU = 0.4  # boxes with IoU >= 0.4 are drawn red: almost certainly a duplicate
DUP_COLOR = (0, 0, 255)
PAD = 20  # gray margin around the frame: the cursor does not touch the window edge
VEHICLE, IGNORE = 0, 1
COLORS = {VEHICLE: (0, 230, 0), IGNORE: (0, 220, 255)}  # BGR: green / yellow
NAMES = ("vehicle", "ignore")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def save_json(path, data):
    """Atomic write: temporary file + replace."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def to_boxes(entry):
    """-> [[cls, x1, y1, x2, y2, conf]]; without conf (reviewed labels) = 1.0."""
    return [
        [c, *map(round, b[:4]), b[4] if len(b) > 4 else 1.0]
        for c, name in enumerate(NAMES)
        for b in entry[name]
    ]


def from_boxes(boxes):
    return {name: [b[1:5] for b in boxes if b[0] == c] for c, name in enumerate(NAMES)}


def apply_ignore(boxes):
    """Drop vehicle boxes whose center lies inside an ignore region."""
    zones = [z for z in boxes if z[0] == IGNORE]
    return [
        b
        for b in boxes
        if b[0] == IGNORE
        or not any(
            z[1] <= (b[1] + b[3]) / 2 <= z[3] and z[2] <= (b[2] + b[4]) / 2 <= z[4]
            for z in zones
        )
    ]


def region(key):
    """Frames of one crop: (folder, clip, crop name)."""
    parts = Path(key).stem.split("_")
    return (str(Path(key).parent), parts[0], *parts[2:])


def yolo_lines(entry, w, h):
    return "".join(
        f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
        f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"
        for c, x1, y1, x2, y2, _ in to_boxes(entry)
    )


def export():
    import cv2

    out = load_json(OUT)
    if not out:
        sys.exit(f"no confirmed frames: {OUT}")
    for key, entry in out.items():
        img = cv2.imread(str(ROOT / key))
        if img is None:
            sys.exit(f"cannot open {key}")
        path = YOLO_DIR / Path(key).parent.name / f"{Path(key).stem}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        # ponytail: ignore = class 1; mask or filter them out before single-class training
        path.write_text(yolo_lines(entry, img.shape[1], img.shape[0]))
    print(f"exported {len(out)} frames -> {YOLO_DIR}")


def selftest():
    zone, inside, outside = (
        [1, 0, 0, 10, 10, 1.0],
        [0, 2, 2, 4, 4, 0.5],
        [0, 8, 8, 20, 20, 0.5],
    )
    assert apply_ignore([inside, zone, outside]) == [zone, outside]
    orig = [[0, 0, 0, 10, 10, 0.9], [0, 20, 20, 30, 30, 0.5], [0, 50, 50, 60, 60, 0.2]]
    human = [[0, 0, 0, 10, 10, 1.0], [0, 22, 20, 32, 30, 1.0], [0, 80, 80, 90, 90, 1.0]]
    assert diff(orig, human) == (1, 1, 1), diff(orig, human)
    entry = {"vehicle": [[0, 0, 10, 20, 0.3]], "ignore": []}
    assert from_boxes(to_boxes(entry)) == {"vehicle": [[0, 0, 10, 20]], "ignore": []}
    assert yolo_lines(entry, 100, 100) == "0 0.050000 0.100000 0.100000 0.200000\n"
    assert (
        region("t/a_00000_left.jpg")
        == region("t/a_00030_left.jpg")
        != region("t/a_00030_right.jpg")
    )
    drawn = {
        "vehicle": [],
        "ignore": [[0, 0, 50, 50]],
    }  # the zone dropped the box: 1 removed, 0 added
    assert vehicle_diff(entry, drawn) == (0, 1, 0), vehicle_diff(entry, drawn)
    print("selftest ok")


def iou(a, b):
    ix = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    iy = max(0, min(a[4], b[4]) - max(a[2], b[2]))
    inter = ix * iy
    union = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter
    return inter / union if union > 0 else 0.0


def diff(orig, human):
    """-> (added, removed, changed) for one frame.

    Matching: all box pairs (any class) with IoU >= 0.5 are taken greedily by descending IoU,
    each box in one pair. A pair with the same class and IoU >= 0.9 = unchanged; otherwise
    "adjusted" (edges or class). An unpaired human box = added; an unpaired draft box = removed.
    """
    pairs = sorted(
        ((iou(o, h), i, j) for i, o in enumerate(orig) for j, h in enumerate(human)),
        reverse=True,
    )
    used_o, used_h, changed = set(), set(), 0
    for s, i, j in pairs:
        if s < 0.5:
            break
        if i in used_o or j in used_h:
            continue
        used_o.add(i)
        used_h.add(j)
        changed += not (s >= 0.9 and orig[i][0] == human[j][0])
    return len(human) - len(used_h), len(orig) - len(used_o), changed


def vehicle_diff(orig, human):
    """diff over vehicle boxes only (rule 2 report): ignore zones are not counted."""
    return diff(*([b for b in to_boxes(e) if b[0] == VEHICLE] for e in (orig, human)))


def stats():
    src, out = load_json(SRC), load_json(OUT)
    rows = {}
    for key in src:
        r = rows.setdefault(Path(key).name.split("_")[0], [0, 0, 0, 0, 0])
        r[0] += 1
        if key in out:
            r[1] += 1
            for k, v in enumerate(vehicle_diff(src[key], out[key])):
                r[2 + k] += v
    print(f"{'clip':<10}{'confirmed':>10}{'added':>8}{'removed':>10}{'adjusted':>12}")
    for name, r in [
        *sorted(rows.items()),
        ("total", [sum(c) for c in zip(*rows.values())]),
    ]:
        print(f"{name:<10}{f'{r[1]}/{r[0]}':>10}{r[2]:>8}{r[3]:>10}{r[4]:>12}")


def review(clip=None):
    import cv2
    import numpy as np

    src, out = load_json(SRC), load_json(OUT)
    keys = [k for k in src if clip is None or Path(k).name.startswith(f"{clip}_")]
    if not keys:
        sys.exit(
            f"draft labels are empty or missing: {SRC} (run scripts/autolabel.py first)"
        )
    first = next((i for i, k in enumerate(keys) if k not in out), len(keys) - 1)
    st = {
        "i": first,
        "cur": (0, 0),
        "s": None,
        "o": (0, 0),
        "drag": None,
        "cross": False,
        "boxes": [],
        "undo": [],
        "base": [],
    }

    def open_window():
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, on_mouse)

    def load():
        key = keys[st["i"]]
        st["img"] = cv2.imread(str(ROOT / key))
        if st["img"] is None:
            sys.exit(f"cannot open {key}")
        st["boxes"] = to_boxes(out.get(key, src[key]))
        st["base"] = [b[:] for b in st["boxes"]]
        st["undo"], st["drag"] = [], None

    def dirty():
        return st["boxes"] != st["base"]

    def confirm():
        out[keys[st["i"]]] = from_boxes(st["boxes"])
        save_json(OUT, out)
        st["base"] = [b[:] for b in st["boxes"]]

    def view():
        h, w = st["img"].shape[:2]
        if st["s"] is None:  # fit view
            s = min(SCREEN_W / w, SCREEN_H / h)
            return 0, 0, s, int(w * s), int(h * s)
        s = st["s"]
        vw, vh = min(SCREEN_W, int(w * s)), min(SCREEN_H, int(h * s))
        return (
            min(max(st["o"][0], 0), max(w - vw / s, 0)),
            min(max(st["o"][1], 0), max(h - vh / s, 0)),
            s,
            vw,
            vh,
        )

    def zoom_at(new_s, exact=False):
        """Zoom to new_s keeping the point under the cursor; <= fit scale = fit view."""
        h, w = st["img"].shape[:2]
        px, py = to_img(*st["cur"])
        if (
            not exact and new_s <= min(SCREEN_W / w, SCREEN_H / h) * 1.01
        ):  # exact: 1:1 for small crops too
            st["s"] = None
            return
        new_s = min(new_s, MAX_ZOOM)
        st["s"], st["o"] = (
            new_s,
            (px - (st["cur"][0] - PAD) / new_s, py - (st["cur"][1] - PAD) / new_s),
        )

    def to_img(mx, my):
        ox, oy, s, _, _ = view()
        return ox + (mx - PAD) / s, oy + (my - PAD) / s

    def clamp(x, y):
        h, w = st["img"].shape[:2]
        return min(max(x, 0), w), min(max(y, 0), h)

    def hit(x, y):
        m = (
            5 / view()[2]
        )  # 5 screen pixels of tolerance: tiny boxes are only a few pixels
        inside = [
            b
            for b in st["boxes"]
            if b[1] - m <= x <= b[3] + m and b[2] - m <= y <= b[4] + m
        ]
        return (
            min(inside, key=lambda b: (b[3] - b[1]) * (b[4] - b[2])) if inside else None
        )

    def overlaps():
        """Indices of boxes that nearly coincide with another (IoU >= 0.4): likely duplicates."""
        bx = st["boxes"]
        return {
            k
            for i, a in enumerate(bx)
            for j, b in enumerate(bx[i + 1 :], i + 1)
            if a[0] == b[0] and iou(a, b) >= DUP_IOU
            for k in (i, j)
        }

    def title(extra=""):
        key, nv = keys[st["i"]], sum(b[0] == VEHICLE for b in st["boxes"])
        status = "CONFIRMED" if key in out else "initial labels"
        if dirty():
            status += ", unsaved edits"
        dup = f"  OVERLAP={len(overlaps())}" if overlaps() else ""
        done = "  REVIEW COMPLETE" if all(k in out for k in keys) else ""
        cx, cy = clamp(*to_img(*st["cur"]))
        return (
            f"{key}  [{st['i'] + 1}/{len(keys)}]  {status}  vehicle={nv} ignore={len(st['boxes']) - nv}  X={cx:.0f} Y={cy:.0f}"
            f"{f'  zoom={view()[2]:.1f}' if st['s'] else ''}{dup}{done}{extra}"
        )

    def draw(extra=""):
        ox, oy, s, vw, vh = view()
        if st["s"] is None:
            img = cv2.resize(
                st["img"],
                (vw, vh),
                interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST,
            )
        else:  # NEAREST from x2: real pixels are visible
            img = cv2.warpAffine(
                st["img"],
                np.array([[s, 0, -ox * s], [0, s, -oy * s]], dtype=np.float32),
                (vw, vh),
                flags=cv2.INTER_NEAREST if s >= 2 or s == 1 else cv2.INTER_LINEAR,
            )

        def rect(x1, y1, x2, y2, col, t):
            cv2.rectangle(
                img,
                (int((x1 - ox) * s), int((y1 - oy) * s)),
                (int((x2 - ox) * s), int((y2 - oy) * s)),
                col,
                t,
            )

        dup = overlaps()
        for i, (c, x1, y1, x2, y2, conf) in enumerate(st["boxes"]):
            col = LOW_COLOR if c == VEHICLE and conf < LOW_CONF else COLORS[c]
            rect(x1, y1, x2, y2, DUP_COLOR if i in dup else col, 1 if s < 1 else 2)
        if st["drag"]:
            (x0, y0), (x1, y1) = st["drag"], clamp(*to_img(*st["cur"]))
            rect(x0, y0, x1, y1, COLORS[st["kind"]], 1)
        if st["cross"]:  # crosshair with a gap at the center so the target stays visible
            px, py, g = st["cur"][0] - PAD, st["cur"][1] - PAD, 8
            if 0 <= px < vw and 0 <= py < vh:
                for a, b in [
                    ((0, py), (px - g, py)),
                    ((px + g, py), (vw, py)),
                    ((px, 0), (px, py - g)),
                    ((px, py + g), (px, vh)),
                ]:
                    cv2.line(img, a, b, (255, 0, 255), 1)
        cv2.imshow(
            WIN,
            cv2.copyMakeBorder(
                img, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=(90, 90, 90)
            ),
        )
        cv2.setWindowTitle(WIN, title(extra))

    def on_mouse(ev, mx, my, flags, _):
        st["cur"] = (mx, my)
        rx, ry = to_img(mx, my)
        if ev == cv2.EVENT_LBUTTONDOWN:
            st["drag"], st["down"] = clamp(rx, ry), (mx, my)
            st["kind"] = IGNORE if flags & cv2.EVENT_FLAG_SHIFTKEY else VEHICLE
        elif ev == cv2.EVENT_LBUTTONUP and st["drag"]:
            (x0, y0), st["drag"] = st["drag"], None
            if (
                abs(mx - st["down"][0]) < 5 and abs(my - st["down"][1]) < 5
            ):  # click = delete
                b = hit(rx, ry)
                if b:
                    st["undo"].append([bb[:] for bb in st["boxes"]])
                    st["boxes"].remove(b)
            else:
                x1, y1 = clamp(rx, ry)
                box = [
                    st["kind"],
                    round(min(x0, x1)),
                    round(min(y0, y1)),
                    round(max(x0, x1)),
                    round(max(y0, y1)),
                    1.0,
                ]
                if box[3] > box[1] and box[4] > box[2]:
                    st["undo"].append([bb[:] for bb in st["boxes"]])
                    st["boxes"] = apply_ignore(st["boxes"] + [box])
        elif ev == cv2.EVENT_MOUSEWHEEL:
            zoom_at(view()[2] * (1.1 if wheel_delta(flags) > 0 else 1 / 1.1))
        elif ev == cv2.EVENT_RBUTTONDOWN:
            b = hit(rx, ry)
            if b:
                st["undo"].append([bb[:] for bb in st["boxes"]])
                b[0], b[5] = 1 - b[0], 1.0
                st["boxes"] = apply_ignore(st["boxes"])
        draw()

    def wheel_delta(flags):
        """Scroll sign: OpenCV 5 has no getMouseWheelDelta, the delta is in the upper 16 bits of flags."""
        d = (flags >> 16) & 0xFFFF
        return d - 0x10000 if d >= 0x8000 else d

    def closed():
        return cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1

    def ask():
        """There are unsaved edits: 'save' | 'discard' | 'cancel'."""
        draw("  | UNSAVED EDITS: Space = confirm, X = discard, Esc = keep editing")
        while True:
            k = cv2.waitKeyEx(50)
            if closed():
                open_window()
                return "cancel"
            if k in (32, ord("d")):
                return "save"
            if k in (ord("x"), 8, 127):
                return "discard"
            if k == 27:
                return "cancel"

    def leave():
        """Resolve edits before leaving the frame. True = OK to leave."""
        if not dirty():
            return True
        r = ask()
        if r == "save":
            confirm()
        return r != "cancel"

    open_window()
    load()
    draw()
    while True:
        k = cv2.waitKeyEx(50)
        if closed():
            k = ord("q")
        if k == -1:
            continue
        k = ord(chr(k).lower()) if 0 <= k < 128 else k  # Caps Lock / Shift
        if k in (32, ord("d")):
            confirm()
            if st["i"] + 1 < len(keys):
                st["i"] += 1
                load()
            elif all(x in out for x in keys):
                print(
                    f"Review complete: {len(keys)}/{len(keys)} frames confirmed, {OUT}"
                )
        elif k == ord("a") and st["i"] > 0:
            if leave():
                st["i"] -= 1
                load()
        elif k == ord("q"):
            if leave():
                break
            if closed():
                open_window()
        elif k == ord("c"):
            st["cross"] = not st["cross"]
        elif k == ord("z") and st["undo"]:
            st["boxes"] = st["undo"].pop()
        elif k == ord("u"):
            st["undo"].append([b[:] for b in st["boxes"]])
            st["boxes"] = to_boxes(src[keys[st["i"]]])
        elif k == ord("v"):
            key = keys[st["i"]]
            prev = next(
                (
                    p
                    for p in reversed(keys[: st["i"]])
                    if p in out and region(p) == region(key)
                ),
                None,
            )
            zones = [z for z in to_boxes(out[prev]) if z[0] == IGNORE] if prev else []
            new = [z for z in zones if z not in st["boxes"]]
            if new:
                st["undo"].append([b[:] for b in st["boxes"]])
                st["boxes"] = apply_ignore(st["boxes"] + new)
        elif k == ord("1"):
            zoom_at(1.0, exact=True)
        elif k in (ord("="), ord("+"), ord("-")):
            zoom_at(view()[2] * (0.8 if k == ord("-") else 1.25))
        draw()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--stats",
        action="store_true",
        help="confirmed frames and added/removed/adjusted boxes",
    )
    mode.add_argument(
        "--export", action="store_true", help="confirmed frames in YOLO format"
    )
    mode.add_argument("--selftest", action="store_true")
    ap.add_argument("clip", nargs="?", choices=["a", "b", "c", "d", "eval", "eval1", "eval2"],
                    help="frames of one clip only; eval* = final evaluation clips")
    ap.add_argument(
        "--screen",
        default=f"{SCREEN_W}x{SCREEN_H}",
        help="maximum frame size in the window",
    )
    args = ap.parse_args()
    SCREEN_W, SCREEN_H = map(int, args.screen.split("x"))
    if args.clip and args.clip.startswith("eval"):
        SRC, OUT = EVAL_SRC, EVAL_OUT
        if args.clip == "eval":  # both clips
            args.clip = None
    if args.selftest:
        selftest()
    elif args.stats:
        stats()
    elif args.export:
        export()
    else:
        review(args.clip)
