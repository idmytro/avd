# Splitting the videos into training and validation

**Status.** The [frame extraction script](../scripts/extract_frames.py) produced 95 source frames in `dataset/frames`: 20 for A, 16 for B, 34 for C, and 25 for D. `dataset/frames/manifest.csv` records the path of each frame, its frame number in the video, and its timestamp.

Images and lists for A, C, and D are prepared in `dataset/a_split`, `dataset/c_split`, and `dataset/d_split`.

## Auto-labeling folder

The A–D frames are collected in `dataset/annotation/train` and `dataset/annotation/val`. There are 105 images in `train` and 18 in `val`. All 16 frames of B go into `train` whole. SHA-256 of the source clip `videos/train_b_3840x2160_24fps.mp4`: `719c82a367ad8816eed8e2c0d3ba40c6fdf888426c3904f54908e07207c00a5f`.

The [combined manifest](../splits/annotation.csv) defines the auto-labeling input. To assemble this folder from prepared images, copy `prepared_file` to `file` for each row. All paths are relative to the project root.

To rebuild from source JPEGs, use `.venv/bin/python scripts/build_annotation_frames.py`. The script applies the saved crop and mask coordinates. The geometry of all 123 images has been verified. JPEG pixels may differ from the original export, especially in A, where two ImageMagick passes were used.

## Clip allocation

| Clip | Training | Validation |
| --- | --- | --- |
| A | Left and right crops from all 20 frames. The central vertical road lies entirely outside these crops. | Straight center lanes of the vertical road without ramps, only in the second half of the clip. |
| B | The whole clip. The camera follows the same pair of vehicles. | — |
| C | 24 full frames starting at 5.005 s. | Three frames from the start of the clip. Only the left side of the highway, where vehicles travel from top to bottom. |
| D | 25 frames of the intersection. The lower side of the queue is covered with a mask, with a margin. | Five crops of the lower side of the queue, on the side of the red bus. |

## Spatial split of clip A

We prepared 20 cropped copies in `dataset/a_cropped`. They keep the whole horizontal highway and the lower part of the frame. The region starts at `x=0, y=404` in the source frame and is `1920 × 676`. The manifest keeps the source frame numbers, timestamps, and crop parameters.

A time cut left the same white truck on the horizontal highway in both sets. So for train we take two side crops from all 20 frames. For val we take one crop of the straight center lanes from the last 10 frames, from 10.010 to 18.986 s.

| Set | Region | Coordinates in source frame | Size | Images |
| --- | --- | --- | --- | ---: |
| Train | Left part | `x=0, y=404` | `800 × 676` | 20 |
| Train | Right part | `x=1120, y=404` | `800 × 676` | 20 |
| Val | Center lanes | `x=864, y=800` | `144 × 280` | 10 |

We leave a margin between the center lanes and the side crops. In the selected section, the center lanes are separated from the ramps. The regions do not overlap in pixels. The split tests performance on a different traffic stream in the same scene.

Source frames, timestamps, and crop rectangles are recorded in the [A manifest](../splits/a.csv). Its paths are relative to the project root, and its coordinates refer to the source frame. SHA-256 of the source clip `videos/train_a_1920x1080_30fps.mp4`: `7a95835ac4945f0769074f4ea6d549b19e02fb778cc7975851e986b8ddc8158a`.

To rebuild, extract the source JPEGs with the [project script](../scripts/extract_frames.py) and crop off the top 404 pixels. Then, for each manifest row, cut its rectangle out of the intermediate frame, subtracting 404 from `crop_y`, and save the result to the `file` path. Both crop operations were done in ImageMagick 7.1.1-44 at JPEG quality 95.

## Split boundary in clip C

For val we take the frames at 0.000, 0.500, and 1.001 s. This segment shows a white tractor with a semitrailer and some passenger cars in close-up. On each frame we cover the oncoming side with a gray mask along the median and crop out the left part of the image.

After watching the passes, we left a gap of seven frames from 1.501 to 4.504 s. For train we took 24 whole source JPEGs from 5.005 to 16.516 s. The transition segment gives the val vehicles time to leave the frame.

Timestamps, frame assignments, and coordinates are recorded in the [C manifest](../splits/c.csv). The coordinates refer to the source frame. To rebuild val, first fill `mask_polygon` with the `mask_fill` color, then apply the `crop_*` rectangle and save the JPEG at quality 95. Copy `train` frames from `source_file` and skip `excluded` rows. SHA-256 of the source clip `videos/train_c_3840x2160_24fps.mp4`: `38a379b799050ea74b69eb7b61a0774e45dcc4c6e3046b3393f2a2225e914463`.

## Zone boundary in clip D

The validation zone runs from the pedestrian crossing to the right edge of the frame. It is bounded by the dashed lane line at the top and by the curb on the side of the red bus at the bottom. The outline was transferred from the last extracted frame to the others using stationary road landmarks.

For train we use all 25 frames with a gray mask over the queue zone and a margin around its edges. For val we take five crops at 6.006, 10.010, 16.016, 19.987, and 23.991 s. Frames at 13–15 s, where a white vehicle moves along the curb and turns out of the zone, are skipped in val. The main queue repeats at different scales, so the D metrics characterize this scene. The leakage check consists of confirming that the open regions do not intersect and visually reviewing the pass. A full accounting of tracks remains open.

Mask and crop coordinates in the source frame are recorded in the [D manifest](../splits/d.csv). To rebuild, fill `mask_polygon` in OpenCV 5.1.0 with `fillPoly`. With `mask_mode=exclude`, paint the inside with the `mask_fill` color; with `mask_mode=keep`, paint everything outside. Then apply the `crop_*` rectangle and save the JPEG at quality 95. SHA-256 of the source clip `videos/train_d_3840x2160_30fps.mp4`: `d94b940ced3ebfa3c7526e114d6a07f965bbb692832f9d5f87027894bddc3781`.

## Using the sets

The same split is used for training from COCO weights and from scratch. The checkpoint and confidence threshold are selected on validation. We look at the metrics for A, C, and D separately to see the quality on small vehicles, highway trucks, and passenger cars at the intersection.

The final metrics on `eval1` and `eval2` are computed after the model and threshold are fixed, according to the task rules.

The sampling rate and processing regions of the two final evaluation clips are described in the [labeling protocol](labeling.md#final-evaluation-frame-sampling).
