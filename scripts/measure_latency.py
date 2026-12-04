#!/usr/bin/env python3
"""Measure time to first detection on reviewed 10 fps observation windows."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch

from evaluate_detector import BANDS, band_for
from extract_eval_frames import CLIPS
from prepare_training import ROOT, validate_boxes
from train_detector import match_frame


def measure(tracks, predictions, threshold):
    observations_by_frame = defaultdict(list)
    windows = {}
    for track in tracks:
        identity, video, band = (track[key] for key in ("id", "video", "band"))
        observations = track["observations"]
        if identity in windows or not observations or band not in BANDS[:2]:
            raise ValueError(f"Invalid or duplicate observation window: {identity}")
        _, (width, source_height), crop_y = CLIPS[video]
        geometry = {"width": width, "source_height": source_height, "crop_y": crop_y}
        times = []
        for observation in observations:
            name, box = observation["file"], observation["box"]
            validate_boxes({"vehicle": [box], "ignore": []}, width, source_height - crop_y, name)
            if not name.startswith(video + "/") or band_for(box, geometry) != band:
                raise ValueError(f"{identity}: {name} has the wrong clip or distance band")
            times.append(predictions[name]["time_s"])
            observations_by_frame[name].append((identity, box))
        if any(not 0 < b - a <= .15 for a, b in zip(times, times[1:])) or times[-1] - times[0] > 2.05:
            raise ValueError(f"{identity}: expected a contiguous 10 fps window of up to two seconds")
        windows[identity] = {"video": video, "band": band, "entry_s": times[0], "last_observed_s": times[-1],
                             "samples": len(times), "first_detection_s": None}

    for name in sorted(observations_by_frame, key=lambda key: predictions[key]["time_s"]):
        observed = observations_by_frame[name]
        prediction = predictions[name]
        boxes = torch.tensor(prediction["boxes"], dtype=torch.float32).reshape(-1, 4)
        scores = torch.tensor(prediction["scores"], dtype=torch.float32)
        keep = scores >= threshold
        frame = {"boxes": [box for _, box in observed], "ignore": []}
        for _, target in match_frame(boxes[keep], scores[keep], frame):
            if target is not None:
                window = windows[observed[target][0]]
                if window["first_detection_s"] is None:
                    window["first_detection_s"] = prediction["time_s"]

    bands = {}
    for band in BANDS[:2]:
        cohort = [window for window in windows.values() if window["band"] == band]
        delays = []
        for window in cohort:
            first = window["first_detection_s"]
            window["delay_s"] = None if first is None else round(first - window["entry_s"], 6)
            if window["delay_s"] is not None:
                delays.append(window["delay_s"])
        bands[band] = {"observed": len(cohort), "detected": len(delays),
                       "missed_in_window": len(cohort) - len(delays),
                       "median_delay_s": round(median(delays), 6) if delays else None}
    return {"bands": bands, "tracks": windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path, help="directory from --predictions-only")
    parser.add_argument("--tracks", type=Path, default=ROOT / "labels/eval_latency_tracks.json")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    reference = args.tracks.read_bytes()
    tracks = json.loads(reference)["tracks"]
    predictions = json.loads((args.predictions / "predictions.json").read_text())
    run = json.loads((args.predictions / "report.json").read_text())
    if "results" in run:
        parser.error("--predictions must refer to the 10 fps predictions-only run")
    result = measure(tracks, predictions, run["confidence_threshold"])
    result["checkpoint_sha256"] = run["checkpoint_sha256"]
    result["reference_sha256"] = hashlib.sha256(reference).hexdigest()
    result["confidence_threshold"] = run["confidence_threshold"]
    result["match_iou"] = 0.5
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["bands"], indent=2))


if __name__ == "__main__":
    main()
