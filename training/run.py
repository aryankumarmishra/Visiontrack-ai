"""Training subprocess. The parent owns its lifecycle and a run-specific output directory."""

import argparse
from pathlib import Path


def main():
    import torch
    from ultralytics import YOLO
    from inference.engine import ROOT

    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.001)
    a = p.parse_args()
    model = YOLO(ROOT / "models/yolo11n.pt")
    model.train(
        data=a.data,
        project=str(a.output.parent),
        name=a.output.name,
        exist_ok=True,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        lr0=a.lr,
        patience=8,
        device=0 if torch.cuda.is_available() else "cpu",
        workers=0,
        seed=4060,
        save_period=5,
        plots=False,
        amp=torch.cuda.is_available(),
        fliplr=0.5,
        mosaic=0.5,
    )


if __name__ == "__main__":
    main()
