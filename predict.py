"""Detect eVTOL obstacles and optionally draw their tracks on video."""

import argparse
from collections import deque
from collections.abc import Generator
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.utils.plotting import colors


class TrailPredictor(DetectionPredictor):
    """Overlay track history while reusing Ultralytics' rendering and video writer."""

    def __init__(self, *args, trail_length, **kwargs):
        super().__init__(*args, **kwargs)
        self.trail_length = trail_length
        self.trail_sources = {}
        self.trails_by_source = {}

    def save_predicted_images(self, save_path, frame=None, i=0):
        # Keep each stream's IDs separate and reset when moving to another video.
        mode = getattr(self.dataset, "mode", None)
        results = self.results
        if mode in {"video", "stream"} and frame is not None and results is not None:
            slot = i if mode == "stream" else 0
            result = results[i]
            if self.trail_sources.get(slot) != result.path:
                self.trail_sources[slot] = result.path
                self.trails_by_source[slot] = {}
            self.draw_trails(result, self.trails_by_source[slot], frame)
        super().save_predicted_images(save_path, frame, i)

    def draw_trails(self, result, trails, frame):
        oldest_frame = frame - self.trail_length + 1
        for track_id, trail in list(trails.items()):
            while trail and trail[0][0] < oldest_frame:
                trail.popleft()
            if not trail:
                del trails[track_id]

        image = self.plotted_img
        if image is None or result.boxes is None or not result.boxes.is_track:
            return

        boxes = result.boxes.cpu().numpy()
        for track_id, (x, y), class_id in zip(boxes.id, boxes.xywh[:, :2], boxes.cls):
            track_id = int(track_id)
            point = (round(float(x)), round(float(y)))
            trail = trails.setdefault(track_id, deque())
            trail.append((frame, point))
            color = colors(int(class_id), bgr=True, custom=result.colors)
            if len(trail) > 1:
                points = np.array([point for _, point in trail], dtype=np.int32)
                cv2.polylines(image, [points], False, color, 2, cv2.LINE_AA)
            cv2.circle(image, point, 3, color, -1, cv2.LINE_AA)


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path,
                   default=root / "runs" / "train" / "evtol_yolov8n" / "weights" / "best.pt")
    p.add_argument("--source", default=str(root / "datasets" / "evtol_obstacle" / "images" / "val"),
                   help="Image, directory, video, camera index, or stream URL")
    p.add_argument("--conf", type=float, help="Confidence threshold (detection: 0.25; tracking: 0.10)")
    p.add_argument("--device", default="0")
    p.add_argument("--track", action="store_true", help="Track objects with ByteTrack on video or streams")
    p.add_argument("--trail-length", type=int, default=30, help="Track history in frames (default: 30)")
    args = p.parse_args()
    if args.trail_length < 1:
        p.error("--trail-length must be at least 1")

    model = YOLO(str(args.weights))
    options = {
        "source": args.source,
        "device": args.device,
        "stream": True,
        "save": True,
        "project": str(root / "runs" / "predict"),
        "conf": args.conf,
    }
    if args.track:
        results = model.track(
            **options,
            name="track",
            tracker="bytetrack.yaml",
            predictor=partial(TrailPredictor, trail_length=args.trail_length),
        )
    else:
        results = model.predict(**options, name="val")

    # With stream=True and no embeddings, both calls yield Results from a closable generator.
    frames = cast(Generator[Results, None, None], results)
    count, out_dir = 0, None
    with closing(frames):
        try:
            for result in frames:
                count += 1
                out_dir = result.save_dir
        except KeyboardInterrupt:
            pass  # Closing the generator flushes the output when a stream is stopped.
    print(f"{count} images/frames annotated -> {out_dir}")


if __name__ == "__main__":
    main()
