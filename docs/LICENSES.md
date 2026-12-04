# Licenses and data provenance

| Asset | Provenance and license | Use in VisionTrack |
|---|---|---|
| Application source and build scripts | GNU Affero General Public License v3, see the root LICENSE | Source is available from the public repository and the dashboard documentation page. Retain license notices in redistributions. |
| YOLO11n base weights and exported graphs | Ultralytics YOLO11n, AGPL-3.0. Official checkpoint SHA-256 is pinned in the exporter. | A GitHub Actions job exports the FP32 graph. Model binaries are release assets. COCO category names come from the checkpoint. |
| Fixed-shape browser export on the CDN edition | Public 640 × 640 YOLO11n export with embedded Ultralytics authorship and AGPL metadata. Revision and SHA-256 are pinned in scripts/build_cdn.sh. | The browser verifies the downloaded bytes before loading them. The local Docker and standard static builds use the project's own dynamic export. |
| Times Square reference photo | Fie03, “Rush hour traffic in Manhattan, New York City at night”, CC BY-SA 3.0 | Cropped and re-encoded for the monitor. The crop and photographic content in screenshots retain CC BY-SA 3.0. Boxes are actual model predictions. |
| Synthetic scratch/crack sample | Original procedural dataset in datasets/make_sample.py. Released under CC0 1.0. | Forty generated images exercise archive validation, fine-tuning, scoring and export. No private photographs or production inspection labels are distributed. |
| Libraries and fonts | Ultralytics AGPL-3.0, Supervision and ONNX Runtime MIT, PyTorch BSD-style, OpenCV Apache-2.0. DM Sans and IBM Plex Mono use SIL Open Font License. | Keep upstream licenses with redistributed components. Review each supplied model and dataset separately before commercial use. |

[Ultralytics licensing](https://www.ultralytics.com/license) · [Official checkpoint](https://github.com/ultralytics/assets/releases/tag/v8.3.0) · [Browser graph](https://huggingface.co/aaurelions/yolo11n.onnx/tree/f46d9b72aa9a0f02bc00484446e2310b1a549bce)

[Original photograph](https://commons.wikimedia.org/wiki/File:Rush_hour_traffic_in_Manhattan,_New_York_City_at_night.jpg) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

The COCO training images are not redistributed. Their underlying image licenses vary. Obtain permission for footage, product images, annotations and third-party weights before uploading or redistributing them.
