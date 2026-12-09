"""Train YOLOv8 on the synthetic eVTOL obstacle dataset."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolov8n.pt", help="pretrained weights or yaml")
    p.add_argument("--data", type=Path, default=root / "datasets" / "evtol_obstacle" / "data.yaml")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="'0' for GPU, 'cpu' for CPU")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--name", default="evtol_yolov8n")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(root / "runs" / "train"),
        name=args.name,
        amp=True,
        patience=50,
    )
    print(f"best weights: {root / 'runs' / 'train' / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
