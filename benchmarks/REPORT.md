# Measured CPU benchmark

The test used one Midtown Manhattan reference photograph, one YOLO11n checkpoint, FP32, 640 × 640 letterboxed input, three warm-up passes, twenty timed passes and two execution threads. It ran on a shared x86-64 Linux VM with a two-CPU quota on an AMD EPYC 7763 host. This is a single-image microbenchmark. End-to-end here starts with a decoded image and ends with postprocessed boxes. Camera, disk, network, encoding and browser display costs are outside that interval.

| Engine | End-to-end FPS | Mean inference | P50 | P95 | Mean end-to-end | Process RSS | File size |
|---|---:|---:|---:|---:|---:|---:|---:|
| ONNX Runtime CPU | 14.57 | 64.81 ms | 60.77 ms | 84.66 ms | 68.62 ms | 174.1 MiB | 10.07 MiB |
| PyTorch CPU | 10.96 | 88.60 ms | 89.13 ms | 100.99 ms | 91.24 ms | 427.2 MiB | 5.35 MiB |

Process CPU was 198.9% and 197.8% respectively on the multi-core scale. RSS includes the Python process and resident libraries at sampling time. The raw ONNX model stores FP32 weights, while the training-framework checkpoint uses its own storage representation. The two file sizes alone do not measure memory required for inference.

GPU, VRAM, TensorRT and FP16 measurements require compatible hardware. The environment exposed only CPU inference. No labeled tracking sequence accompanied the project, so IDF1 and HOTA have no measured value. The reference street photograph has no ground-truth boxes. Detection accuracy metrics for it would have no valid denominator.

[Raw timings and environment fields](../frontend/public/benchmark.json) · [Synthetic defect test results](synthetic-test.json)

## Reproduce

```sh
python -m benchmarks.measure --size 640 --repeats 20 --output benchmark-run.json
python -m benchmarks.accuracy /path/to/checkpoint.pt /path/to/data.yaml --size 640
```

The PyTorch comparison requires the training dependencies and models/yolo11n.pt. The included benchmark checks each available provider on the same input. Browser tests in Performance lab use a distinct runtime and are labeled with their own settings. Repeat longer runs across representative videos and document clocks, competing workloads and thermal conditions before drawing hardware purchasing conclusions.

For annotated tracking data, install TrackEval in a separate evaluation environment, prepare a single-class MOTChallenge sequence and run the command below. Ground truth uses pixel boxes and stable IDs. Tracker output must use the same source-frame numbering and image coordinates. Exclude benchmark-specific ignore regions and distractors using that dataset's published protocol.

```sh
pip install trackeval==1.3.0
python -m benchmarks.mot gt.txt predictions.txt
```
