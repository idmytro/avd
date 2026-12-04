# Detector training

**Decision.** We run the same compact detector twice with a single `vehicle` class. The first run starts from COCO weights, the second from random initialization. The comparison shows how pretraining affects quality on our frames. Public pretrained weights are allowed by the task rules.

**Status.** Both YOLO-FastestV2 runs are complete. The COCO checkpoint from epoch 5 was selected on internal validation. The final check on Eval1 and Eval2 is complete. [Results](../README.md#results)

## Model

We use **YOLO-FastestV2** for the comparison. The single-class model has **237,328 parameters**. We use the source code and the COCO checkpoint from a pinned revision. [Model repository](https://github.com/dog-qiuqiu/Yolo-FastestV2/tree/ac2a5e3060bff76dd1e45f9b921dd77bfbeb194d)

## Training environment

Trial training steps on CPU passed with Python 3.13.5, PyTorch 2.15.0, and TorchVision 0.29.2. Package versions are pinned in [requirements.txt](../requirements.txt).

The compatibility code uses the integer bounds `h - 1` and `w - 1` for the indices `gj` and `gi` in `clamp_`. In a preliminary check, this fix allowed the weights to update with both initializations. [Original loss function](https://github.com/dog-qiuqiu/Yolo-FastestV2/blob/ac2a5e3060bff76dd1e45f9b921dd77bfbeb194d/utils/loss.py)

## Data preparation

The 105 training and 18 validation images produced 946 `train` windows and 119 `val` windows. The main size is 640 × 640 at the scale of the source image. Source windows overlap by 25% or more at the frame edge. For large objects we use additional 960 × 960 windows downscaled to 640 × 640. For partial boxes, `ignore` zones, and padding areas, we disable negative examples in the corresponding loss cells.

Anchors are computed on the training set. At the selected scales, 97.2% of boxes have at least one matching anchor under the YOLO-FastestV2 rule.

Preparation command, run from the project root:

```bash
.venv/bin/python scripts/prepare_training.py
```

To rebuild into a new directory, set `--out` and pass that directory to the trainer with `--dataset`.

## How we train and select the model

1. **Run from COCO weights.** We replace the classification output with `vehicle`, transfer the weights of compatible layers from the COCO checkpoint, and fine-tune the whole model.
2. **Run from scratch.** We randomly initialize all layers, including the backbone, and train the same architecture.
3. Both runs use the same [train and val split](train-validation-split.md), the same handling of `ignore` zones, input size, batch, initial learning rate, and seed. We train without augmentations. The learning rate schedule is computed for the length of each run.
4. For each run we select the checkpoint by AP@0.5 on `val`. We map window predictions to source image coordinates and merge them with NMS. The confidence threshold for each checkpoint is the one that maximizes F1 on `val`. We look at the metrics for A, C, and D separately. The final `eval` clips are used after the model and threshold are fixed.
5. We count the parameters of the final model. The task limit is **under 500,000 parameters**. The README states the exact number and the architecture changes.

## Run commands

The script expects the unpacked YOLO-FastestV2 source in `weights/Yolo-FastestV2-ac2a5e3060bff76dd1e45f9b921dd77bfbeb194d`. Download the archive at the pinned revision. Use `--upstream` for a different path. [Download archive](https://codeload.github.com/dog-qiuqiu/Yolo-FastestV2/tar.gz/ac2a5e3060bff76dd1e45f9b921dd77bfbeb194d)

Check model loading, inputs, loss, and decoding without updating weights:

```bash
.venv/bin/python scripts/train_detector.py --init coco --check
.venv/bin/python scripts/train_detector.py --init scratch --check
```

The completed runs used batch 8, SGD with an initial learning rate of 0.001, and seed 7. A 30-epoch run from scratch was stopped before the first epoch finished and restarted with 60 epochs.

```bash
.venv/bin/python scripts/train_detector.py --init coco --epochs 30 --out weights/runs/full-coco
.venv/bin/python scripts/train_detector.py --init scratch --epochs 60 --out weights/runs/full-scratch-60
```

For a short run after confirmation, set `--epochs 1 --steps-per-epoch 2` and a separate `--out`. Each run writes the metric history and the best checkpoint. `val` is evaluated after every epoch.

## Preliminary results

| Initialization | Epochs | CPU time | Best epoch | Best AP50 on `val` | AP50 at last epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| COCO weights | 30 | 39 min 24 s | 5 | 0.649 | 0.600 |
| Random weights | 60 | 1 h 20 min 42 s | 46 | 0.362 | 0.326 |

- COCO is 28.7 AP50 percentage points higher on the same `val`. The comparison describes these two runs, which differ in epoch count and learning rate schedule.
- The best COCO checkpoint has 63.3% precision and 69.4% recall. Clip A is the hardest. At the shared confidence threshold, the model found 1 of 18 vehicles on A, 14 of 17 on C, and 35 of 37 on D.
- Neither run improved its AP50 maximum after the best epoch. `weights/runs/full-coco/best.pt` from epoch 5 was provisionally selected for the final check. The confidence threshold comes from this checkpoint (about `0.6564`). Each run folder also keeps `history.json`.

The COCO checkpoint from epoch 5 was evaluated on Eval1 and Eval2 with fixed settings. Upscaling small objects remains a separate experiment for internal validation. [Final evaluation protocol](labeling.md#frame-metrics)
