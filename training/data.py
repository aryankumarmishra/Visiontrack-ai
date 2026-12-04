"""Validate YOLO detection archives without trusting their paths or YAML commands."""

import hashlib
import io
import math
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import yaml
from PIL import Image

SPLITS = ("train", "val", "test")


def validate_archive(raw: bytes, destination: Path):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        if len(members) > 3000 or sum(m.file_size for m in members) > 200 * 1024**2:
            raise ValueError("Dataset exceeds the expansion limit")
        if len({m.filename for m in members}) != len(members):
            raise ValueError("Duplicate archive members")
        spec = yaml.safe_load(archive.read("data.yaml"))
        names = spec.get("names")
        if isinstance(names, dict):
            names = [names[i] for i in range(len(names))]
        if (
            not isinstance(names, list)
            or not 1 <= len(names) <= 100
            or not all(isinstance(x, str) and 0 < len(x) < 64 for x in names)
        ):
            raise ValueError("Expected a list of class names")
        counts = {split: 0 for split in SPLITS}
        labels, images, digests = set(), set(), set()
        for member in members:
            if member.filename == "data.yaml":
                continue
            p = PurePosixPath(member.filename)
            if (
                len(p.parts) != 3
                or p.parts[0] not in ("images", "labels")
                or p.parts[1] not in SPLITS
                or ".." in p.parts
                or "\\" in member.filename
            ):
                raise ValueError(
                    "Use images/{train,val,test} and matching labels directories"
                )
            kind, split, name = p.parts
            content = archive.read(member)
            key = (split, p.stem)
            if kind == "images":
                if p.suffix.lower() not in (".jpg", ".jpeg", ".png") or key in images:
                    raise ValueError("Invalid or duplicate image name")
                with Image.open(io.BytesIO(content)) as im:
                    if (
                        im.format not in ("JPEG", "PNG")
                        or im.width * im.height > 12_000_000
                    ):
                        raise ValueError("Invalid image format or dimensions")
                    im.verify()
                digest = hashlib.sha256(content).digest()
                if digest in digests:
                    raise ValueError("Duplicate image bytes across the dataset")
                digests.add(digest)
                counts[split] += 1
                images.add(key)
            else:
                if p.suffix != ".txt":
                    raise ValueError("Expected .txt annotations")
                labels.add(key)
                for row in content.decode().splitlines():
                    parts = row.split()
                    if len(parts) != 5 or not (0 <= int(parts[0]) < len(names)):
                        raise ValueError("Invalid YOLO class or row")
                    x, y, w, h = map(float, parts[1:])
                    if (
                        not all(math.isfinite(v) for v in (x, y, w, h))
                        or min(w, h) <= 0
                        or min(x - w / 2, y - h / 2) < -1e-5
                        or max(x + w / 2, y + h / 2) > 1.00001
                    ):
                        raise ValueError(
                            "Box lies outside normalized image coordinates"
                        )
            target = destination.joinpath(*p.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        if images != labels or not all(counts.values()):
            raise ValueError(
                "Each split needs images and corresponding labels, including empty negative labels"
            )
        spec = {
            "path": str(destination.resolve()),
            **{s: "images/" + s for s in SPLITS},
            "names": names,
        }
        (destination / "data.yaml").write_text(yaml.safe_dump(spec))
        return counts
