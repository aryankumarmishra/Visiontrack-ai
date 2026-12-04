"""Evaluate one MOTChallenge sequence using TrackEval's official HOTA and Identity metrics.

Input files use frame,id,left,top,width,height,confidence,... in source pixels.
Use this for a single, prefiltered target class. Remove distractors/ignore regions
according to the benchmark protocol before calling this helper.
"""

import argparse
import csv
import json
import numpy as np
from scipy.optimize import linear_sum_assignment


def read(path, ground_truth=False):
    frames = {}
    with open(path) as handle:
        for row in csv.reader(handle):
            if not row or row[0].startswith("#"):
                continue
            frame, identity = map(int, row[:2])
            x, y, w, h = map(float, row[2:6])
            if ground_truth and len(row) > 6 and float(row[6]) == 0:
                continue
            if frame < 1 or identity < 0 or w <= 0 or h <= 0:
                raise ValueError("Invalid MOT row")
            if identity in frames.setdefault(frame, {}):
                raise ValueError("Duplicate identity in frame")
            frames[frame][identity] = [x, y, x + w, y + h]
    return frames


def evaluate(gt_file, pred_file):
    from trackeval.metrics import HOTA, Identity

    gt, pred = read(gt_file, True), read(pred_file)

    def index(frames):
        return {
            v: i for i, v in enumerate(sorted({k for f in frames.values() for k in f}))
        }

    gi, pi = index(gt), index(pred)
    data = {
        "num_gt_ids": len(gi),
        "num_tracker_ids": len(pi),
        "num_gt_dets": sum(map(len, gt.values())),
        "num_tracker_dets": sum(map(len, pred.values())),
        "gt_ids": [],
        "tracker_ids": [],
        "similarity_scores": [],
    }
    for n in range(1, max([*gt, *pred], default=0) + 1):
        g, p = gt.get(n, {}), pred.get(n, {})
        data["gt_ids"].append(np.array([gi[k] for k in g], dtype=int))
        data["tracker_ids"].append(np.array([pi[k] for k in p], dtype=int))
        a = np.array(list(g.values())).reshape(-1, 1, 4)
        b = np.array(list(p.values())).reshape(1, -1, 4)
        area = lambda boxes: np.prod(boxes[..., 2:] - boxes[..., :2], axis=-1)
        wh = np.maximum(
            0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
        )
        inter = np.prod(wh, axis=-1)
        data["similarity_scores"].append(
            inter / np.maximum(1e-12, area(a) + area(b) - inter)
        )
    data["num_timesteps"] = len(data["gt_ids"])
    h = HOTA().eval_sequence(data)
    identity = Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}).eval_sequence(data)
    return {
        "HOTA": float(np.mean(h["HOTA"])),
        "IDF1": float(identity["IDF1"]),
        "frames": data["num_timesteps"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ground_truth")
    p.add_argument("predictions")
    a = p.parse_args()
    print(json.dumps(evaluate(a.ground_truth, a.predictions), indent=2))
