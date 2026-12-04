# Aerial vehicle detection

This project trains a one-class YOLO-FastestV2 detector on four aerial clips. The final model has **237,328 parameters**, below the 500,000 limit. [Weights](artifacts/vehicle-fastestv2.pt) · [Demo video](artifacts/demo.mp4)

## Data

Use the following Pexels videos. Store the original files in `videos/` with these names.

| Clip  | File                            | Source                                                                |
| ----- | ------------------------------- | --------------------------------------------------------------------- |
| A     | `train_a_1920x1080_30fps.mp4`   | [Highway interchange](https://www.pexels.com/video/8968356/)          |
| B     | `train_b_3840x2160_24fps.mp4`   | [Rural highway](https://www.pexels.com/video/5382494/)                |
| C     | `train_c_3840x2160_24fps.mp4`   | [Highway from above](https://www.pexels.com/video/8457857/)           |
| D     | `train_d_3840x2160_30fps.mp4`   | [Urban intersection](https://www.pexels.com/video/3405804/)           |
| Eval1 | `eval_2160x3840_30fps.mp4`      | [City highway](https://www.pexels.com/video/32179597/)                |
| Eval2 | `eval_2_12901124_3840x2160.mp4` | [Highway at an oblique angle](https://www.pexels.com/video/12901124/) |

We sampled A and D at 1 frame/s, B at 0.5 frames/s, and C at 2 frames/s. The split has **105 training and 18 validation images**. [Sampling](docs/training-frame-sampling.md)

A time split in A put the same white truck in both sets. We then used side crops for training and held out the center lanes. In C, we left seven sampled frames between the splits so validation vehicles had time to exit. In D, we masked the held-out queue in training frames. B stays in training because its camera follows the same vehicles. [Split and manifests](docs/train-validation-split.md)

## Labels

YOLO26x with COCO weights supplied the initial boxes. A person reviewed every frame in the OpenCV editor. On A–D, the review added **129**, removed **826**, and adjusted **51** boxes. It left **1,849** vehicle boxes and **30** ignore regions. On the 84 eval frames, the review added **72**, removed **38**, and adjusted **3** boxes. It left **590** boxes and **6** ignore regions. [Review process and counts](docs/labeling.md)

The labeling model returned zero boxes on the ten validation crops in A. The reviewer drew the missing boxes in those crops. In D, the reviewer removed 633 boxes, including boxes on motorcycles and roadside objects. The Eval1 review added 64 boxes that the labeling model missed.

`vehicle` includes cars, vans, buses, trucks, and road trailers. We use one box for a tractor and semitrailer and separate boxes for a vehicle and its tow trailer. Motorcycles, covered motor tricycles, bicycles, and pedestrians are background. [Label rules](docs/vehicle-annotation.md)

## Training

We did not cut down a larger model. YOLO-FastestV2 is already below the limit: the 80-class COCO model has 243,095 parameters. We changed the classification output to one class (237,328 parameters) and fit six anchors on training boxes. The detector uses native 640 × 640 tiles for small objects. A second pass resizes 960 × 960 tiles to 640 × 640 for large objects. We masked ignore regions in the loss. We used the same input for both runs. Training uses no augmentation; we did not implement it.

The COCO run reached **0.649 AP50** at epoch 5 of 30 on internal validation. The random initialization reached **0.362 AP50** at epoch 46 of 60. We selected the COCO checkpoint by AP50 on internal validation. Its confidence threshold **0.656** maximizes F1 on the same set. The validation set has only 18 images, so the epoch choice is noisy. Validation already showed the main weakness: at this threshold the model found 1 of 18 vehicles in clip A, against 14 of 17 in C and 35 of 37 in D. [Training settings and comparison](docs/detector-training.md)

### Reproduce the training input

Complete the [shared setup](#shared-setup). Place clips A–D in `videos/` as listed under [Data](#data). Run these commands from the repository root.

```bash
.venv/bin/python scripts/extract_frames.py
.venv/bin/python scripts/build_annotation_frames.py
.venv/bin/python scripts/prepare_training.py
.venv/bin/python scripts/train_detector.py --init coco --epochs 30 --out weights/runs/full-coco
```

The rebuild reproduces the crop geometry and the masks. JPEG pixels can differ from the original exports, especially in clip A.

## Eval setup

Eval1 uses the full frame. It has no reviewed vehicles beyond 200 m, so we added Eval2 for the 200–400 m band (rule 4). Eval2 uses the lower half of the source frame. We chose the checkpoint, threshold, and tile settings on A–D. We fixed the two evaluation regions before running the final detector. We match predictions to reviewed boxes at IoU ≥ 0.5.

We estimate distance from the short side of the box and its position in the original frame. Camera calibration is unavailable. The calculation assumes an 80° diagonal field of view and a 1.8 m vehicle width. The two bands have 309 and 176 reviewed boxes, respectively. With a 70° field of view, 145 boxes fall in the far band. With 90°, 178 fall in that band. [Distance calculation](docs/labeling.md#distance-estimate)

### Shared setup

Install Python 3.13 and FFmpeg. Put `ffprobe` on `PATH`. Use a shell with `curl`, `tar`, and `shasum`. Run these commands from the repository root.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p weights videos
curl -fL https://codeload.github.com/dog-qiuqiu/Yolo-FastestV2/tar.gz/ac2a5e3060bff76dd1e45f9b921dd77bfbeb194d | tar -xz -C weights
```

### Run the evaluation

Download the exact 4K files. Check their SHA-256 sums.

```bash
curl -fL https://videos.pexels.com/video-files/32179597/13722965_2160_3840_30fps.mp4 \
  -o videos/eval_2160x3840_30fps.mp4
curl -fL https://videos.pexels.com/video-files/12901124/12901124-uhd_3840_2160_24fps.mp4 \
  -o videos/eval_2_12901124_3840x2160.mp4
shasum -a 256 -c <<'EOF'
c9f592942d2770e4c79fcc103b2695545097fde5117938f4da6223a594a60d32  videos/eval_2160x3840_30fps.mp4
24d01736fd901dba04579bd05b89acdd282164a543330cadc14dcb15a4f36a22  videos/eval_2_12901124_3840x2160.mp4
EOF
```

Run the frame evaluation with the checkpoint and reviewed labels in the repository. This step uses only Eval1 and Eval2.

```bash
.venv/bin/python scripts/extract_eval_frames.py
.venv/bin/python scripts/evaluate_detector.py --checkpoint artifacts/vehicle-fastestv2.pt \
  --out dataset/eval/results/full-coco
```

Compare `dataset/eval/results/full-coco/report.json` with the [published frame report](artifacts/evaluation.json). For time to first detection, see the [latency commands](docs/labeling.md#time-to-first-detection).

## Results

At 0–200 m, the detector found 93% of reviewed vehicles on Eval2 at 91% precision. On Eval1, it found 46% at 12% precision.

| Metric                                   |               0–200 m |             200–400 m |
| ---------------------------------------- | --------------------: | --------------------: |
| Detection rate                           |       66.7% (206/309) |        26.7% (47/176) |
| Precision                                |                 25.7% |                 50.5% |
| False alarms per minute (task formula)   |                 425.0 |                  32.9 |
| False alarms per minute (video duration) |                 863.2 |                  66.7 |
| Median time to first detection           | 0.00 s (8/9 detected) | 1.50 s (4/7 detected) |

The combined mAP@0.5 was **0.260**. Eval1 produced 582 false alarms at 0–200 m and 43 of the 46 at 200–400 m. This gives 625 of the 641 false alarms across both bands. The Eval1 examples show false boxes on road markings and separate boxes on parts of vehicles.

We count each false box once per sampled frame. The task formula `FP × 60 / N_frames` uses 84 sampled frames as 84 seconds. The duration-based rate uses 41.36 seconds of video sampled at 2 frames/s. [Full report](artifacts/evaluation.json)

All 176 reviewed boxes at 200–400 m came from Eval2. The two bands cover different mixes of scenes, so the comparison reflects scene differences as well as estimated distance. We assign a band to each unmatched prediction from the size and position of its own box.

We measured latency at 10 frames/s on 16 selected vehicle tracks. The near window begins when the vehicle fully enters the frame. The far window begins when the vehicle crosses the estimated 400 m boundary. The median includes only vehicles detected within a window of up to two seconds; missed vehicles are counted separately (1 near, 3 far). A value of 0.00 s means detection in the first sampled frame. [Latency report](artifacts/latency.json) · [Protocol and commands](docs/labeling.md#time-to-first-detection)

[Eval1 at 4.5 s](artifacts/eval1_00135.jpg) · [Eval1 at 12 s](artifacts/eval1_00360.jpg) · [Eval2 at 2 s](artifacts/eval2_00048.jpg) · [Eval2 at 6 s](artifacts/eval2_00144.jpg)

## What next

Prioritize diversity over frame count: collect more independent videos from the intended deployment setting, including portrait views and varied traffic scenes. Sample sparsely within each clip, adding frames only when they show a new vehicle, scale, viewpoint, or occlusion. Split by complete source videos: validation videos must not contribute frames or regions to training. The current 18-frame validation set includes held-out regions from clips that also contribute training data, so it is a limited internal check rather than an independent-video estimate.

For the next training iteration, add reviewed examples from the new training videos and compare a controlled small-object crop experiment on the fixed, video-level validation set. Report detection rate and precision by scene and object size. Measure inference speed on the target board before deployment.

**What we did not do.** No augmentation, no speed test on a target board, and no training or threshold changes after the eval results (rule 1).

**Use of AI.** Codex and Claude Code wrote the code in `scripts/`, the distance estimate and the demo render, drafted the README and `docs/`, and flagged suspicious boxes. A person reviewed every frame, made all label corrections, and made every design decision. Codex interpolated 16 latency tracks; we chose them before seeing predictions.
