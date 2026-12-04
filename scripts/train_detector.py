#!/usr/bin/env python3
"""Train or inspect the two YOLO-FastestV2 initializations on A–D."""
import argparse
import hashlib
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_iou, nms

import fastestv2
from prepare_training import DEFAULT_OUTPUT, ROOT

DEFAULT_UPSTREAM = ROOT / "weights" / f"Yolo-FastestV2-{fastestv2.UPSTREAM_REVISION}"


class TileDataset(Dataset):
    def __init__(self, path, rows, side):
        self.path, self.rows, self.side = path, rows, side

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.path / row["file"]
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (self.side, self.side):
            raise ValueError(f"{path}: expected a {self.side} × {self.side} image")
        # Upstream trained with images read by OpenCV in BGR order.
        return torch.from_numpy(image).permute(2, 0, 1), row


def collate(batch):
    images, tiles = zip(*batch)
    return torch.stack(images), tiles


def batch_targets(tiles, side, device):
    targets = [
        (i, 0, (x1 + x2) / (2 * side), (y1 + y2) / (2 * side),
         (x2 - x1) / side, (y2 - y1) / side)
        for i, tile in enumerate(tiles)
        for x1, y1, x2, y2 in tile["boxes"]
    ]
    return torch.tensor(targets, dtype=torch.float32, device=device).reshape(-1, 6)


def remap(boxes, scores, tile, frame):
    x, y, scale = (tile[key] for key in ("x", "y", "scale"))
    width, height = tile["width"], tile["height"]
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    valid = ((scores >= 0.01) & (centers[:, 0] >= 0) & (centers[:, 0] < width)
             & (centers[:, 1] >= 0) & (centers[:, 1] < height))
    # A neighboring tile can supply a complete box at an internal edge.
    if x > 0:
        valid &= boxes[:, 0] > 2
    if y > 0:
        valid &= boxes[:, 1] > 2
    if x + width / scale < frame["width"]:
        valid &= boxes[:, 2] < width - 2
    if y + height / scale < frame["height"]:
        valid &= boxes[:, 3] < height - 2
    boxes, scores = boxes[valid], scores[valid]
    keep = scores.argsort(descending=True)[:300]
    boxes, scores = boxes[keep].clone(), scores[keep]
    boxes[:, 0::2] = (boxes[:, 0::2].clamp(0, width) / scale + x).clamp(0, frame["width"])
    boxes[:, 1::2] = (boxes[:, 1::2].clamp(0, height) / scale + y).clamp(0, frame["height"])
    return boxes, scores


@torch.no_grad()
def predict_validation(model, loader, manifest, device):
    model.eval()
    predictions = defaultdict(list)
    anchors = torch.tensor(manifest["anchors"], dtype=torch.float32, device=device).reshape(2, 3, 2)
    for images, tiles in loader:
        raw = model(images.to(device, dtype=torch.float32).div_(255))
        boxes, scores = fastestv2.decode(raw, anchors, manifest["size"])
        for tile, tile_boxes, tile_scores in zip(tiles, boxes.cpu(), scores.cpu()):
            key = tile["frame"]
            predictions[key].append(remap(tile_boxes, tile_scores, tile, manifest["frames"][key]))
    merged = {}
    for key, parts in predictions.items():
        boxes = torch.cat([part[0] for part in parts])
        scores = torch.cat([part[1] for part in parts])
        keep = nms(boxes, scores, 0.5)[:300]
        merged[key] = (boxes[keep], scores[keep])
    return merged


def match_frame(boxes, scores, frame):
    labels = torch.tensor(frame["boxes"], dtype=torch.float32).reshape(-1, 4)
    overlap = box_iou(boxes, labels).numpy()
    matched = np.zeros(len(labels), dtype=bool)
    for i in scores.argsort(descending=True).tolist():
        available = np.flatnonzero(~matched & (overlap[i] >= 0.5))
        if available.size:
            target = int(available[overlap[i, available].argmax()])
            matched[target] = True
            yield i, target
            continue
        x1, y1, x2, y2 = boxes[i].tolist()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if not any(a <= cx <= c and b <= cy <= d for a, b, c, d in frame["ignore"]):
            yield i, None


def match_predictions(predictions, frames):
    scored = []
    ground_truth = 0
    for key, (boxes, scores) in predictions.items():
        frame = frames[key]
        ground_truth += len(frame["boxes"])
        scored.extend((float(scores[i]), int(target is not None))
                      for i, target in match_frame(boxes, scores, frame))
    return scored, ground_truth


def metrics(scored, ground_truth, threshold=None):
    if not scored:
        return dict(ap50=0.0, precision=0.0, recall=0.0, threshold=threshold or 1.0,
                    ground_truth=ground_truth)
    ranked = np.asarray(sorted(scored, key=lambda detection: detection[0], reverse=True))
    # A confidence threshold accepts all detections tied at that score.
    last_at_score = np.r_[ranked[:-1, 0] != ranked[1:, 0], True]
    ends = np.flatnonzero(last_at_score)
    precision = ranked[:, 1].cumsum()[ends] / (ends + 1)
    recall = ranked[:, 1].cumsum()[ends] / max(ground_truth, 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = np.sum(np.diff(np.r_[0, recall]) * envelope)
    levels = ranked[ends, 0]
    if threshold is None:
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        index = int(np.argmax(f1))
        threshold = float(levels[index]) if f1[index] > 0 else 1.0
    eligible = np.flatnonzero(levels >= threshold)
    p, r = (precision[eligible[-1]], recall[eligible[-1]]) if eligible.size else (0.0, 0.0)
    return dict(ap50=float(ap), precision=float(p), recall=float(r), threshold=threshold,
                ground_truth=ground_truth)


def validate(model, loader, manifest, device):
    predictions = predict_validation(model, loader, manifest, device)
    frames = manifest["frames"]
    result = metrics(*match_predictions(predictions, frames))
    result["by_video"] = {
        clip: metrics(*match_predictions(
            {key: value for key, value in predictions.items() if frames[key]["video"] == clip}, frames
        ), threshold=result["threshold"])
        for clip in sorted({frames[key]["video"] for key in predictions})
    }
    return result


@torch.no_grad()
def check(model, datasets, manifest, config, build_targets, device):
    model.eval()
    for split, dataset in datasets.items():
        image, tile = next(dataset[i] for i, row in enumerate(dataset.rows) if row["boxes"])
        raw = model(image[None].to(device, dtype=torch.float32).div_(255))
        targets = batch_targets([tile], manifest["size"], device)
        value = fastestv2.loss(raw, targets, [tile], config, build_targets)
        if not torch.isfinite(value):
            raise ValueError(f"Non-finite {split} loss")
        anchors = torch.tensor(manifest["anchors"], dtype=torch.float32, device=device).reshape(2, 3, 2)
        boxes, scores = fastestv2.decode(raw, anchors, manifest["size"])
        remap(boxes[0].cpu(), scores[0].cpu(), tile, manifest["frames"][tile["frame"]])
        print(f"{split}: {len(dataset)} tiles, forward/loss/decode OK")


def train(args, model, datasets, manifest, config, build_targets, device, manifest_path):
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data_seed = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(datasets["train"], batch_size=args.batch, shuffle=True,
                              collate_fn=collate, generator=data_seed)
    val_loader = DataLoader(datasets["val"], batch_size=args.batch, collate_fn=collate)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.949, weight_decay=0.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.1)
    torch.manual_seed(args.seed)
    history = []
    best = -1.0
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        batches = islice(train_loader, args.steps_per_epoch)
        for images, tiles in batches:
            inputs = images.to(device, dtype=torch.float32).div_(255)
            targets = batch_targets(tiles, manifest["size"], device)
            optimizer.zero_grad(set_to_none=True)
            loss = fastestv2.loss(model(inputs), targets, tiles, config, build_targets)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at epoch {epoch}, step {len(losses) + 1}")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        schedule.step()
        validation = validate(model, val_loader, manifest, device)
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val": validation}
        history.append(record)
        if validation["ap50"] > best:
            best = validation["ap50"]
            temporary_weights = output / "best.tmp"
            torch.save({
                "model": model.state_dict(), "epoch": epoch, "val": validation,
                "init": args.init, "seed": args.seed, "epochs": args.epochs,
                "batch": args.batch, "lr": args.lr, "steps_per_epoch": args.steps_per_epoch,
                "size": manifest["size"], "large_size": manifest["large_size"],
                "anchors": manifest["anchors"], "dataset_sha256": manifest_hash,
                "upstream_revision": fastestv2.UPSTREAM_REVISION,
            }, temporary_weights)
            temporary_weights.replace(output / "best.pt")
        temporary_history = output / "history.tmp"
        temporary_history.write_text(json.dumps(history, indent=2) + "\n")
        temporary_history.replace(output / "history.json")
        print(f"epoch {epoch}/{args.epochs} loss={record['train_loss']:.3f} "
              f"val AP50={validation['ap50']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", choices=("coco", "scratch"), required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps-per-epoch", type=int, help="limit for a smoke run")
    parser.add_argument("--check", action="store_true", help="forward and loss only, no weight updates")
    args = parser.parse_args()
    if not args.check and args.out is None:
        parser.error("--out is required for training")
    if args.epochs < 1 or args.batch < 1 or args.lr <= 0 or (
        args.steps_per_epoch is not None and args.steps_per_epoch < 1
    ):
        parser.error("epochs, batch, lr and steps per epoch must be positive")

    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if any(frame["video"] not in {"a", "b", "c", "d"} for frame in manifest["frames"].values()):
        raise ValueError("The training dataset must contain A–D only")
    datasets = {s: TileDataset(args.dataset, manifest[s], manifest["size"]) for s in ("train", "val")}
    if not all(datasets.values()):
        raise ValueError("Both training and validation need tiles")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    model = fastestv2.load_model(args.upstream.resolve(), args.init).to(device)
    build_targets = fastestv2.target_builder(args.upstream)
    count = sum(parameter.numel() for parameter in model.parameters())
    if count >= 500_000:
        raise ValueError(f"Detector exceeds the parameter limit: {count}")
    print(f"{args.init}: {count:,} parameters, device={device}")
    config = {
        "width": manifest["size"], "height": manifest["size"], "anchor_num": 3,
        "anchors": np.asarray(manifest["anchors"], dtype=np.float32).reshape(-1).tolist(),
    }
    if args.check:
        check(model, datasets, manifest, config, build_targets, device)
    else:
        train(args, model, datasets, manifest, config, build_targets, device, manifest_path)


if __name__ == "__main__":
    main()
