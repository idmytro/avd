# Model labeling and manual review

**Status.** The labels for the A–D frames were reviewed manually (123 of 123 frames). The labels for the 84 final evaluation frames were also reviewed manually ([summary](#eval-review-summary)).

## Second final evaluation clip

We chose Pexels 12901124. It is an oblique shot of a highway that recedes into the distance. Small vehicles are distinguishable in the source frames, so the clip is suitable for testing distant traffic. The source file `videos/eval_2_12901124_3840x2160.mp4` has a resolution of 3840 × 2160 and a duration of 10.76 s. SHA-256: `24d01736fd901dba04579bd05b89acdd282164a543330cadc14dcb15a4f36a22`. [Clip page](https://www.pexels.com/video/aerial-shot-of-a-highway-with-traffic-12901124/)

Eval2 provides examples for the 200–400 m range under the distance assumptions below.

## Final evaluation frame sampling

We take frames from both clips at 2 frames/s, starting at second zero. This gives 62 frames for `eval1` and 22 for `eval2`. Detection rate, precision, and false alarms per minute are computed on these frames. The last metric uses the duration of the evaluated video segment.

| Clip | Frame region for labeling and detection |
| --- | --- |
| `eval1` | The whole source frame, `2160 × 3840`. |
| `eval2` | The lower half, `3840 × 1080`, with the top edge at `y=1080`. |

In `eval2` the upper half is mostly sky and distant background. On the check frames, the highway, including the far bend, stays below this edge. The crop is saved at source scale, and one region is used for both labeling and detection. Camera parameters for distance estimation refer to the source frame. When converting `eval2` coordinates, we add `1080` to the vertical box coordinates.

```bash
.venv/bin/python scripts/extract_eval_frames.py
```

The script saves JPEGs to `dataset/eval/frames/eval1` and `dataset/eval/frames/eval2`. `dataset/eval/frames/manifest.csv` records the source clip, frame number, actual and planned sampling time, and crop coordinates. To extract the frames again, set a new directory with `--out`.

## Distance estimate

The camera parameters are unknown. For both source frames we assume a diagonal FOV of **80°** as an approximation of wide-angle drone footage, and **1.8 m** as the reference width of a passenger car. For reference, DJI lists an FOV of 82.1° for the Mini 4 Pro. [DJI specification](https://www.dji.com/mini-4-pro/specs)

We use a pinhole camera model with square pixels and the principal point at the center of the source frame. The focal length in pixels is `f = hypot(W, H) / (2 × tan(FOV / 2))`, where `W` and `H` are the source frame dimensions. We take the short side of the box `s` as an approximation of the visible vehicle width. The distance to the box center is `d ≈ 1.8 × hypot(f, dx, dy) / s`, where `dx` and `dy` are the pixel offsets of the box center from the source frame center. For Eval2, we add 1080 pixels to the box center coordinate before computing `dy`. [OpenCV camera model](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)

| Clip | Up to 200 m | 200–400 m inclusive | Beyond 400 m |
| --- | ---: | ---: | ---: |
| Eval1 | 175 | 0 | 0 |
| Eval2 | 134 | 176 | 105 |
| Total | 309 | 176 | 105 |

The table counts boxes per frame, so one vehicle can be counted more than once. With a 70° FOV, 145 boxes remain in the far band; with 90°, 178. The distances are approximate. The estimate is affected by the real width and viewing angle of the vehicle, boxes at the frame edge, and possible cropping of the source video. Objects beyond 400 m take part in matching, while the two required metric columns include only objects within the corresponding ranges.

## Frame metrics

The operating threshold is the value from the checkpoint selected on `val`. Predictions are matched to reviewed boxes in descending order of confidence, at IoU ≥ 0.5 and one match per box. A match takes the band of the reviewed box. After matching, we drop unmatched predictions whose centers fall in `ignore`. For the remaining false alarms, the band is estimated from their own box.

False alarms per minute are computed as `FP × 60 / duration in seconds` for the 2 frames/s sample. The source video stream durations are 30.60 s and 10.76 s. The task formula with the number of frames in the denominator assumes one frame per second. For mAP@0.5 we combine both distance bands and compute AP over all saved confidence scores, since there is one class.

Before the final check, we selected the COCO checkpoint from epoch 5 by AP50 on `val` and took its threshold `0.6563957929611206`. We use the same windows as on `val` (640 × 640, and 960 × 960 downscaled to 640 × 640) and merge predictions per frame with NMS at IoU 0.5. Windows are built from the frame size. Reviewed labels are used only to compute metrics.

```bash
.venv/bin/python scripts/evaluate_detector.py \
  --checkpoint weights/runs/full-coco/best.pt \
  --out dataset/eval/results/full-coco
```

The script saves `report.json`, with metrics for each clip and for both together, and `predictions.json`, with boxes and confidence scores. A metric with a zero denominator is written as `null`.

## Frame results

| Metric | 0–200 m | 200–400 m |
| --- | ---: | ---: |
| Reviewed boxes | 309 | 176 |
| Detection rate | 66.7% (206 of 309) | 26.7% (47 of 176) |
| Precision | 25.7% | 50.5% |
| False alarms per minute at 2 frames/s | 863.2 | 66.7 |

The combined mAP@0.5 over both bands is **0.260**. Eval1 accounts for 625 of the 641 false alarms in the counted ranges. In Eval2, 47 of 176 boxes at 200–400 m were detected. A false alarm that appears on several frames is counted on each of them.

## Time to first detection

This metric uses the source clips and the same frame regions. We sample 10 frames/s and compute latency from the actual PTS timestamps reported by `ffprobe`. The nominal measurement step is about 0.1 s.

[16 tracks](../labels/eval_latency_tracks.json) were fixed before looking at the predictions. The assistant linked reviewed boxes across neighboring frames, interpolated the intermediate boxes, and checked the key moments against the source frames. On Eval1 we chose nine passes with a visible entry into the frame. Timing starts at the first frame where the vehicle has fully entered the frame. Vehicles that are present from the start of the clip or remain cut off at the edge are excluded. On Eval2 we chose seven distinguishable passes where a vehicle moves from the zone beyond 400 m into the 200–400 m range. The transition was checked on consecutive frames. For distant vehicles, the moment of transition depends on the distance estimate.

For each track we look at up to two seconds after entry, until the band changes, or until the available observations end. Within this window we search for the first match at the fixed threshold and IoU ≥ 0.5. We publish the median over detected vehicles and the number of passes with no detection in the window. The selected passes give a latency estimate on a small sample. Boxes on intermediate frames are approximate.

Up to 200 m, the median is 0.00 s over 8 detected passes out of 9. This means detection in the first observed frame. At 200–400 m, the median is 1.50 s over 4 detected passes out of 7. In total, the detector missed 1 near and 3 far passes within the set windows. [Track report](../artifacts/latency.json)

```bash
.venv/bin/python scripts/extract_eval_frames.py --fps 10 --out dataset/eval/frames-10fps
.venv/bin/python scripts/evaluate_detector.py --frames dataset/eval/frames-10fps \
  --checkpoint artifacts/vehicle-fastestv2.pt --predictions-only \
  --out dataset/eval/results/full-coco-10fps
.venv/bin/python scripts/measure_latency.py --predictions dataset/eval/results/full-coco-10fps \
  --out dataset/eval/results/full-coco-10fps/latency.json
```

To rebuild the comparison frames and the 12-second demo, pass both prediction directories. The video requires `ffmpeg`.

```bash
.venv/bin/python scripts/render_eval_media.py --frame-results dataset/eval/results/full-coco \
  --dense-results dataset/eval/results/full-coco-10fps --out dataset/eval/media
```

## Auto-labeling

[scripts/autolabel.py](../scripts/autolabel.py) labels all frames in `dataset/annotation` with one model.

| Parameter | Value |
| --- | --- |
| Model | YOLO26x, COCO weights (`ultralytics==8.4.226`) |
| Classes | `car`, `bus`, `truck` → `vehicle`. Boxes where `bicycle` or `motorcycle` won are dropped |
| Confidence threshold | 0.15 |
| NMS, class-agnostic | IoU 0.5 |
| Full-frame pass | `imgsz=1920` |
| Tiled pass | overlap of at least 25%, `imgsz=1280`; tile side 400 px if the long side of the frame is under 1000 px, otherwise 1280 px |

The parameters were tuned on individual frames from A–D. The `eval` clip was not used (task rule 1).

## Number of auto-labels

The original draft labels are in `labels/draft.json`.

| Clip | Frames | Boxes | Of which with confidence < 0.4 |
| --- | ---: | ---: | ---: |
| A train | 40 | 411 | 130 |
| A val | 10 | 0 | 0 |
| B train | 16 | 240 | 110 |
| C train | 24 | 814 | 85 |
| C val | 3 | 18 | 0 |
| D train | 25 | 1017 | 498 |
| D val | 5 | 46 | 21 |
| **Total** | **123** | **2546** | **844** |

## Weak points of the draft

Noticed during spot checks.

- On the A val crops (144 × 280) the model found no vehicles, although vehicles are there. We draw these boxes by hand.
- D has many false boxes: on motorcycles, a roof, an umbrella, a road barrier.

## Review

All 123 frames were gone through manually in the editor. Claude Code then re-examined the clips one by one and pointed out suspicious spots (frame number and coordinates), while a person made the decisions and the edits in the editor.

Rules: [vehicle-annotation.md](vehicle-annotation.md). Editor: [scripts/review.py](../scripts/review.py); it writes confirmed frames to `labels/reviewed.json`.

```bash
.venv/bin/python scripts/review.py
```

How many boxes were added, removed, and adjusted (task rule 2):

```bash
.venv/bin/python scripts/review.py --stats
```

Only `vehicle` boxes on confirmed frames are counted. A box removed by an ignore zone or converted to ignore counts as removed. If the draft is regenerated after the review has started, these numbers lose their meaning.

## A–D review summary

| Clip | Frames | Boxes in draft | Added | Removed | Adjusted | Boxes after review | Ignore zones |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 50 | 411 | 51 | 30 | 8 | 432 | 3 |
| B | 16 | 240 | 21 | 70 | 9 | 191 | 0 |
| C | 27 | 832 | 37 | 93 | 23 | 776 | 0 |
| D | 30 | 1063 | 20 | 633 | 11 | 450 | 27 |
| **Total** | **123** | **2546** | **129** | **826** | **51** | **1849** | **30** |

"Adjusted" means the box matched a draft box with IoU of at least 0.5 but below 0.9.

## Eval review summary

The frames of both final evaluation clips were reviewed under the same rules and in the same way as A–D: a person made the edits in the editor, then Claude Code pointed out suspicious spots. The auto-label draft is `dataset/eval/labels/draft.json` (added to git, although the rest of the `dataset/` folder is ignored); the reviewed labels are in `labels/eval_reviewed.json`.

```bash
.venv/bin/python scripts/review.py eval1
```

```bash
.venv/bin/python scripts/review.py eval --stats
```

| Clip | Frames | Boxes in draft | Added | Removed | Adjusted | Boxes after review | Ignore zones |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eval1` | 62 | 115 | 64 | 4 | 0 | 175 | 0 |
| `eval2` | 22 | 441 | 8 | 34 | 3 | 415 | 6 |
| **Total** | **84** | **556** | **72** | **38** | **3** | **590** | **6** |
