"""ByteTrack lifecycle scoped to one stream. Counts crossings with a small deadband."""

from collections import Counter, defaultdict, deque

import numpy as np
from supervision import ByteTrack, Detections


class TrafficSession:
    def __init__(self, line=0.6, fps=15, threshold=0.35):
        self.tracker = ByteTrack(
            track_activation_threshold=threshold,
            frame_rate=max(1, round(fps)),
            minimum_matching_threshold=0.8,
        )
        self.line = line
        self.history = defaultdict(lambda: deque(maxlen=24))
        self.sides, self.seen = {}, {}
        self.crossings = Counter()
        self.frames = 0

    def update(self, detections, width, height):
        boxes = np.array([d["box"] for d in detections], np.float32).reshape(-1, 4)
        batch = Detections(
            xyxy=boxes * [width, height, width, height],
            confidence=np.array([d["score"] for d in detections], dtype=float),
            class_id=np.array([d["class_id"] for d in detections], dtype=int),
            data={"index": np.arange(len(detections))},
        )
        tracked = self.tracker.update_with_detections(batch)
        output = []
        for j, tid in enumerate(tracked.tracker_id):
            tid = int(tid)
            item = dict(detections[int(tracked.data["index"][j])])
            x1, y1, x2, y2 = item["box"]
            point = [(x1 + x2) / 2, (y1 + y2) / 2]
            self.history[tid].append(point)
            self.seen[tid] = item["label"]
            side = (
                1
                if point[1] > self.line + 0.01
                else -1
                if point[1] < self.line - 0.01
                else 0
            )
            if side:
                prev = self.sides.get(tid, side)
                if side != prev and item["label"] in (
                    "car",
                    "bus",
                    "truck",
                    "motorcycle",
                ):
                    self.crossings["down" if side > 0 else "up"] += 1
                self.sides[tid] = side
            output.append({**item, "id": tid, "trail": list(self.history[tid])})
        self.frames += 1
        return output

    def summary(self):
        return {
            "unique": len(self.seen),
            "by_class": dict(Counter(self.seen.values())),
            "crossings": dict(self.crossings),
            "frames": self.frames,
        }
