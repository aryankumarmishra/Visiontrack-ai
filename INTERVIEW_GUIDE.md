# VisionTrack AI interview guide

## Detection and tracking

1. **What does a detection contain?** Each prediction contains a class, confidence score and bounding box. VisionTrack stores boxes as fractions of the original image width and height so the overlay scales with the display.
2. **Why use a one-stage YOLO detector?** A single forward pass produces box and class candidates over a dense grid. The small YOLO11n model keeps memory and compute manageable on a CPU while supporting the same model family on a GPU.
3. **What does the model head return?** The general ONNX graph produces a batch of candidate centers, box sizes and 80 class scores. The application picks the highest-scoring class per candidate, filters scores and removes duplicates.
4. **Why letterbox input?** Uniform scaling preserves object proportions. The pipeline records scale and padding to invert the transformation when mapping predictions to the original image.
5. **What is IoU?** Intersection over union divides the area shared by two boxes by their combined area. It measures spatial agreement and is used for suppression, association and evaluation.
6. **How does non-maximum suppression work?** Candidates are ranked by score. A retained box suppresses lower-ranked, same-class boxes that cross the IoU threshold. Class-aware suppression lets overlapping objects of different categories survive.
7. **How does changing confidence affect results?** A higher cutoff usually reduces false positives while increasing misses. Tune it using held-out examples at the intended operating point and inspect errors by class.
8. **How do IDs differ from class labels?** A class describes an object category. A track ID represents one estimated physical object over time and exists only within the current stream.
9. **How does ByteTrack handle low-confidence detections?** It first associates strong detections and then tries weaker detections against unmatched tracks. The second pass can preserve identity through temporary occlusion.
10. **Why does browser tracking behave differently?** The lightweight browser tracker matches same-class boxes by overlap. The full backend uses ByteTrack with motion prediction and a low-score recovery stage. Rapid motion can break browser associations sooner.
11. **How can line counting double-count?** ID switches or jitter near the line can produce false crossing events. The system tracks the previous side per ID and uses a deadband. A real return crossing is a new event.
12. **When is a speed estimate meaningful?** Four measured ground-plane correspondences map image positions to metres. The backend measures bottom-center displacement over time. Perspective error, sloped roads and dropped frames can bias results.
13. **What are IDF1 and HOTA?** IDF1 summarizes identity-consistent matched detections. HOTA combines detection and association accuracy over localization thresholds. Both require ground-truth identities across frames.

## Data and training

14. **What is transfer learning here?** A custom run starts from pretrained YOLO11n weights and optimizes its head and features for the dataset's classes. Starting from pretrained visual features reduces the labeled-data burden.
15. **What belongs in a YOLO label file?** One row per object with a zero-based class ID and normalized center x, center y, width and height. A verified empty label file represents a negative image.
16. **Why split by acquisition group?** Nearby video frames or multiple views of one product share visual information. Putting them in different splits can inflate validation scores and hide deployment failures.
17. **Which training losses should you inspect?** Box regression measures geometric mismatch, classification loss measures class prediction error, and distribution focal loss refines coordinates. Inspect validation metrics alongside training loss.
18. **What does augmentation buy?** Flips and mosaic increase appearance variation and expose objects at different scales and locations. For industrial defects, check that augmentation preserves physically plausible defect cues.
19. **Why keep both best and last checkpoints?** The best checkpoint captures the strongest validation result seen during a run. The last checkpoint captures the final training state and is useful for diagnosing or resuming training.
20. **How are precision and recall calculated?** Precision is TP/(TP+FP). Recall is TP/(TP+FN). A true positive requires a correct class and sufficient overlap with a previously unmatched ground-truth box.
21. **How do F1 and mAP differ?** F1 is the harmonic mean of precision and recall at an operating point. Average precision integrates the precision–recall curve. mAP averages over classes, and mAP@50:95 also averages over overlap thresholds.
22. **What did the synthetic defect experiment establish?** The two-epoch run exercised dataset validation, fine-tuning, checkpoints and held-out scoring. Its low precision and small synthetic test set rule out a claim of production-grade defect detection.

## Hardware and optimization

23. **Why export ONNX?** Export captures the trained inference graph in a portable format. The same dynamic graph can run in ONNX Runtime on CPU or CUDA, with a browser build that can run offline after downloading its assets.
24. **What does CUDA parallelize?** GPU kernels execute many related operations concurrently, including the arithmetic in convolutions and matrix multiplies. Transfers and kernel-launch overhead can dominate the latency of small, single-frame jobs.
25. **What is an execution provider?** ONNX Runtime assigns compatible operations to the selected provider. VisionTrack checks installed providers, opens the session and reports the active provider. Hardware inventory alone cannot prove acceleration.
26. **When might FP16 help?** Hardware with efficient half-precision instructions can reduce memory traffic and increase throughput. Export a compatible half-precision graph and recheck accuracy and latency on the actual target.
27. **What does TensorRT optimize?** TensorRT can fuse layers, choose hardware-specific kernels and optimize memory use for supported shapes and precisions. Building its engine has a startup cost that belongs outside the steady-state timing interval.
28. **How would you evaluate INT8 quantization?** Use a representative calibration set, measure performance on the target device, and compare per-class AP and confidence drift. The published benchmark measures FP32 only.
29. **Why report P95 latency?** P95 shows how slow the upper tail is in a particular run. Frame drops and UI stalls can be visible even when the mean looks acceptable. Twenty samples are enough for a smoke benchmark and weak evidence for a latency SLA.
30. **What makes the benchmark comparable?** Both CPU engines use the same checkpoint lineage, source image, resolution, FP32 preprocessing and postprocessing, thread budget, three warm-ups and twenty timed passes. The CUDA path copies results back before stopping the timer.

## API and real-time engineering

31. **What is backpressure in a live camera pipeline?** When inference is slower than capture, queued frames become stale. The browser waits for a prediction before submitting the next frame. The server bounds worker concurrency and rejects overload.
32. **When is a WebSocket useful?** A live stream needs repeated bidirectional exchanges and stream-scoped tracker state. A single image or bounded video upload is simpler as an HTTP request.
33. **How do you isolate requests and streams?** Model sessions are reused, each video or WebSocket receives a separate tracker, and report queries filter by a random session identifier. Operator operations require a separate bearer token.
34. **How do you defend the upload boundary?** Check byte limits, decoded dimensions, file signatures, archive members and annotation geometry. Write temporary media to generated paths and remove it after processing.
35. **What are the first scaling constraints?** One worker serializes model execution and SQLite suits one host. To scale, introduce authenticated per-user quotas, a bounded job queue, GPU-specific worker pools and a shared report store. Measure queue delay separately from inference.
36. **What should an interviewer see in a live demo?** Run the same image in the browser, inspect classes and threshold effects, then run a measured benchmark. On the full backend, demonstrate a video with stable IDs and a real line crossing and explain the model's observed errors.
