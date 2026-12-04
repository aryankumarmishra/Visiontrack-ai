"""Held-out YOLO evaluation. Do not evaluate general COCO classes against defect labels."""

import argparse
import json
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("weights")
p.add_argument("yaml")
p.add_argument("--size", type=int, default=640)
a = p.parse_args()
result = YOLO(a.weights, task="detect").val(
    data=a.yaml, split="test", imgsz=a.size, plots=False
)
m = result.box
precision, recall = float(m.mp), float(m.mr)
print(
    json.dumps(
        {
            "precision": precision,
            "recall": recall,
            "f1_macro": float(m.f1.mean()),
            "map50": float(m.map50),
            "map50_95": float(m.map),
        },
        indent=2,
    )
)
