"""Seeded synthetic surface defects for pipeline testing. Each split uses separate samples."""

import io
import random
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
rng = random.Random(4060)
out = root / "frontend/public/surface-sample.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
    archive.writestr("data.yaml", "names: [scratch, crack]\n")
    for split, count in (("train", 24), ("val", 8), ("test", 8)):
        for i in range(count):
            im = Image.new("RGB", (256, 256))
            pen = ImageDraw.Draw(im)
            for y in range(256):
                v = rng.randint(92, 145)
                pen.line((0, y, 255, y), fill=(v, v + 4, v + 8))
            label = ""
            if i % 4:
                x, y = rng.randint(20, 105), rng.randint(20, 160)
                w, h = rng.randint(38, 110), rng.randint(12, 62)
                cls = i % 2
                pts = (
                    [(x, y), (x + w, y + h)]
                    if not cls
                    else [
                        (x, y),
                        (x + w // 3, y + h),
                        (x + w // 2, y + h // 4),
                        (x + w, y + h // 2),
                    ]
                )
                pen.line(pts, fill=(28, 32, 34), width=3)
                label = f"{cls} {(x + w / 2) / 256:.6f} {(y + h / 2) / 256:.6f} {(w + 4) / 256:.6f} {(h + 4) / 256:.6f}\n"
            img = io.BytesIO()
            im.save(img, format="JPEG", quality=88)
            archive.writestr(f"images/{split}/{i}.jpg", img.getvalue())
            archive.writestr(f"labels/{split}/{i}.txt", label)
print(out)
