"""Compatibility and single-class training helpers for pinned YOLO-FastestV2."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.ops import box_convert, complete_box_iou_loss

UPSTREAM_REVISION = "ac2a5e3060bff76dd1e45f9b921dd77bfbeb194d"
COCO_WEIGHTS = "modelzoo/coco2017-0.241078ap-model.pth"


def load_model(upstream, initialization):
    if not (upstream / "model/detector.py").is_file():
        raise FileNotFoundError(f"YOLO-FastestV2 source not found in {upstream}")
    sys.path.insert(0, str(upstream))
    try:
        from model.detector import Detector
    finally:
        sys.path.pop(0)

    # Upstream's True flag skips loading its ImageNet backbone.
    model = Detector(classes=1, anchor_num=3, load_param=True)
    if initialization == "coco":
        weights = torch.load(upstream / COCO_WEIGHTS, map_location="cpu", weights_only=True)
        ours = model.state_dict()
        compatible = {k: v for k, v in weights.items() if k in ours and v.shape == ours[k].shape}
        result = model.load_state_dict(compatible, strict=False)
        expected = {"output_cls_layers.weight", "output_cls_layers.bias"}
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise ValueError(f"Unexpected COCO checkpoint layout: {result}")
        print(f"COCO tensors loaded: {len(compatible)}/{len(ours)}")
    return model


def target_builder(upstream: Path):
    path = upstream / "utils/loss.py"
    source = path.read_text()
    before = "gj.clamp_(0, gain[3] - 1), gi.clamp_(0, gain[2] - 1)"
    after = "gj.clamp_(0, h - 1), gi.clamp_(0, w - 1)"
    if source.count(before) != 1:
        raise ValueError(f"Unexpected upstream target builder in {path}")
    namespace = {}
    exec(compile(source.replace(before, after), str(path), "exec"), namespace)
    return namespace["build_target"]


def unpack(predictions):
    for level in range(2):
        regressions, objectness, _ = predictions[3 * level:3 * level + 3]
        batch, anchors, height, width = objectness.shape
        regressions = regressions.reshape(batch, anchors, 4, height, width)
        yield regressions.permute(0, 1, 3, 4, 2), objectness


def valid_cells(objectness, tiles, side):
    _, _, height, width = objectness.shape
    step_x, step_y = side / width, side / height
    x = torch.arange(width, device=objectness.device) * step_x
    y = torch.arange(height, device=objectness.device) * step_y
    masks = []
    for tile in tiles:
        visible = (x[None, :] + step_x / 2 < tile["width"]) & (y[:, None] + step_y / 2 < tile["height"])
        for x1, y1, x2, y2 in tile["ignore"]:
            columns = (x + step_x > x1) & (x < x2)
            rows = (y + step_y > y1) & (y < y2)
            ignored = columns[None, :] & rows[:, None]
            visible &= ~ignored
        masks.append(visible)
    return torch.stack(masks)[:, None].expand_as(objectness).clone()


def loss(predictions, targets, tiles, config, build_targets):
    _, boxes, matches, anchors = build_targets(predictions, targets, config, targets.device)
    box_loss = predictions[0].new_zeros(())
    object_loss = box_loss.clone()
    for level, (regressions, objectness) in enumerate(unpack(predictions)):
        batch, anchor, row, column = matches[level]
        truth = torch.zeros_like(objectness)
        valid = valid_cells(objectness, tiles, config["width"])
        if batch.numel():
            matched = regressions[batch, anchor, row, column].sigmoid()
            centers = matched[:, :2] * 2 - 0.5
            sizes = (matched[:, 2:] * 2).square() * anchors[level].to(matched)
            boxes_prediction = box_convert(torch.cat((centers, sizes), dim=1), "cxcywh", "xyxy")
            boxes_truth = box_convert(boxes[level], "cxcywh", "xyxy")
            box_loss += complete_box_iou_loss(boxes_prediction, boxes_truth, reduction="mean")
            truth[batch, anchor, row, column] = 1
            valid[batch, anchor, row, column] = True
        cell_loss = F.binary_cross_entropy_with_logits(objectness, truth, reduction="none")
        object_loss += (cell_loss * valid).sum() / valid.sum().clamp_min(1) * (1.0, 0.4)[level]
    return 3.2 * box_loss + 64 * object_loss


def decode(predictions, anchors, side):
    boxes, scores = [], []
    for level, (regressions, objectness) in enumerate(unpack(predictions)):
        batch, _, height, width = objectness.shape
        device = objectness.device
        row, column = torch.meshgrid(torch.arange(height, device=device),
                                     torch.arange(width, device=device), indexing="ij")
        grid = torch.stack((column, row), dim=-1)
        values = regressions.sigmoid()
        centers = (values[..., :2] * 2 - 0.5 + grid) * (side / width)
        wh = (values[..., 2:] * 2).square() * anchors[level, :, None, None, :]
        boxes.append(torch.cat((centers - wh / 2, centers + wh / 2), dim=-1).reshape(batch, -1, 4))
        scores.append(objectness.sigmoid().reshape(batch, -1))
    return torch.cat(boxes, dim=1), torch.cat(scores, dim=1)
