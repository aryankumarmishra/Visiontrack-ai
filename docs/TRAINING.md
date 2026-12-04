# Custom detector training

1. Prepare a Python environment as described in DEPLOYMENT.md. Install PyTorch and torchvision for your hardware, then install training/requirements.txt. Run python scripts/export_base.py to fetch and verify the official pretrained checkpoint.
2. Organize a ZIP with data.yaml at its root. Supply a names list, images/train, images/val and images/test, plus matching labels/train, labels/val and labels/test. Each image needs a text file with the same stem. Empty text files represent negative examples. Each nonempty line contains class ID, center x, center y, width and height in normalized image coordinates.
3. Split by camera, production batch, time or product identity to avoid leakage between sets. Keep all frames of one scene or all views of one item in one split. The validator checks class indices, finite coordinates, bounds, paired labels, image type, image duplication and archive sizes. It reconstructs a safe dataset configuration and ignores training commands embedded in YAML.
4. Start the full backend with ADMIN_TOKEN set, connect under Documentation, then enter the token. Upload the dataset in Model training. For the included pipeline test, download the sample ZIP from that page or regenerate it with python datasets/make_sample.py.
5. Set epochs, input size, learning rate and batch size. The trainer fine-tunes YOLO11n, enables horizontal flips and mosaic, records per-epoch results and checkpoints, and uses early stopping with patience 8. Inspect the loss, precision, recall and validation behavior. Stop a job using Cancel training.
6. After training, export the best checkpoint to ONNX from the lab. Run directories have independent version IDs under DATA_DIR/runs. GET /api/models/versions lists saved best checkpoints and POST /api/models/export fetches one by version. Validate on the held-out test split before deployment.
7. Point DEFECT_MODEL at the validated exported graph and restart the full server. Upload product images on Defect inspection to obtain localization and session-scoped reports. An image with no predicted defects is reported as “no defect detected”. Check representative false positives and misses before relying on that verdict.

For a local archive and a command-line run, create the dataset directory with the validator, then train.

```sh
python -c "from pathlib import Path; from training.data import validate_archive; print(validate_archive(Path('frontend/public/surface-sample.zip').read_bytes(),Path('.visiontrack/sample')))"
python -m training.run --data .visiontrack/sample/data.yaml --output .visiontrack/runs/example --epochs 30 --imgsz 480 --batch 4 --lr 0.001
python -m benchmarks.accuracy .visiontrack/runs/example/weights/best.pt .visiontrack/sample/data.yaml --size 480
```

The sample contains 24 training images, 8 validation images and 8 test images. It supports software verification. A two-epoch CPU smoke run on this dataset reached test mAP@50 of 0.304 and mAP@50:95 of 0.213. Precision was 0.0031 and recall was 1.0 at the evaluator's selected operating point. This model has far too many false positives for production inspection. No industrial defect performance has been established.
