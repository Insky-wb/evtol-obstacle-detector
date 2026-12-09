"""Run inference with the trained eVTOL obstacle detector and save annotated images."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path,
                   default=root / "runs" / "train" / "evtol_yolov8n" / "weights" / "best.pt")
    p.add_argument("--source", type=Path, default=root / "datasets" / "evtol_obstacle" / "images" / "val")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--device", default="0")
    args = p.parse_args()

    model = YOLO(str(args.weights))
    results = model.predict(source=str(args.source), conf=args.conf, device=args.device,
                            save=True, project=str(root / "runs" / "predict"), name="val")
    out_dir = Path(results[0].save_dir) if results else None
    print(f"{len(results)} images annotated -> {out_dir}")


if __name__ == "__main__":
    main()
