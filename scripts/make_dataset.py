"""Generate a synthetic top-down eVTOL landing-zone obstacle dataset in YOLO format."""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CLASSES = ["person", "vehicle", "barrier"]

COLORS = {
    "grass": [(76, 110, 54), (94, 128, 66), (60, 92, 44)],
    "dirt": [(120, 96, 66), (138, 112, 80), (104, 82, 56)],
    "concrete": [(150, 150, 148), (170, 170, 166), (128, 128, 126)],
}


def make_background(size: int, rng: random.Random) -> Image.Image:
    kind = rng.choice(["grass", "dirt", "concrete", "mixed"])
    base = np.zeros((size, size, 3), dtype=np.float32)

    if kind == "mixed":
        split = rng.randint(size // 3, 2 * size // 3)
        base[:split] = rng.choice(COLORS["grass"])
        base[split:] = rng.choice(COLORS["concrete"])
    else:
        base[:] = rng.choice(COLORS[kind])

    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 10, (size, size, 1))
    base = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(base).filter(ImageFilter.GaussianBlur(0.6))

    draw = ImageDraw.Draw(img, "RGBA")
    # mowing stripes / pavement joints
    for _ in range(rng.randint(1, 4)):
        y = rng.randint(0, size)
        w = rng.randint(1, 4)
        shade = rng.randint(-18, 18)
        draw.line([(0, y), (size, y)], fill=(120 + shade, 120 + shade, 120 + shade, 40), width=w)
    # taxiway style markings
    if rng.random() < 0.5:
        x = rng.randint(size // 4, 3 * size // 4)
        draw.line([(x, 0), (x, size)], fill=(230, 210, 90, 90), width=rng.randint(2, 5))

    # landing pad
    if rng.random() < 0.6:
        r = rng.randint(size // 8, size // 5)
        cx, cy = rng.randint(r + 20, size - r - 20), rng.randint(r + 20, size - r - 20)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(240, 240, 240, 220), width=4)
        draw.line([(cx - r // 2, cy), (cx + r // 2, cy)], fill=(240, 240, 240, 220), width=6)
    return img


def _patch(draw_fn, w: int, h: int, angle: float) -> Image.Image:
    patch = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(patch))
    return patch.rotate(angle, expand=True, resample=Image.BICUBIC)


def make_person(rng: random.Random) -> Image.Image:
    w, h = rng.randint(14, 22), rng.randint(28, 42)
    cloth = (rng.randint(20, 200), rng.randint(20, 200), rng.randint(20, 200), 255)

    def fn(d):
        d.ellipse([w * 0.2, h * 0.3, w * 0.8, h * 0.95], fill=cloth)
        r = w * 0.28
        d.ellipse([w / 2 - r, h * 0.05, w / 2 + r, h * 0.05 + 2 * r], fill=(214, 172, 140, 255))

    return _patch(fn, w, h, rng.uniform(0, 360))


def make_vehicle(rng: random.Random) -> Image.Image:
    w, h = rng.randint(34, 58), rng.randint(60, 100)
    body = (rng.randint(20, 220), rng.randint(20, 220), rng.randint(20, 220), 255)

    def fn(d):
        d.rounded_rectangle([2, 2, w - 2, h - 2], radius=6, fill=body, outline=(30, 30, 30, 255), width=2)
        d.rounded_rectangle([w * 0.15, h * 0.25, w * 0.85, h * 0.45], radius=4, fill=(140, 180, 210, 255))
        d.rounded_rectangle([w * 0.15, h * 0.58, w * 0.85, h * 0.75], radius=4, fill=(140, 180, 210, 255))

    return _patch(fn, w, h, rng.uniform(0, 360))


def make_barrier(rng: random.Random) -> Image.Image:
    w, h = rng.randint(60, 110), rng.randint(10, 16)

    def fn(d):
        d.rectangle([0, 0, w, h], fill=(235, 235, 235, 255), outline=(60, 60, 60, 255))
        for x in range(0, w, 16):
            d.polygon([(x, h), (x + 8, 0), (x + 16, 0), (x + 8, h)], fill=(238, 120, 30, 255))

    return _patch(fn, w, h, rng.uniform(-20, 20))


FACTORIES = {"person": make_person, "vehicle": make_vehicle, "barrier": make_barrier}


def place(img: Image.Image, rng: random.Random, size: int):
    cls = rng.choice(CLASSES)
    patch = FACTORIES[cls](rng)
    if rng.random() < 0.5:
        patch = patch.transpose(Image.FLIP_LEFT_RIGHT)
    pw, ph = patch.size
    x = rng.randint(0, size - pw)
    y = rng.randint(0, size - ph)

    shadow = Image.new("RGBA", patch.size, (0, 0, 0, 0))
    alpha = patch.split()[-1].point(lambda a: int(a * 0.35))
    shadow.putalpha(alpha)
    img.paste(shadow, (x + 4, y + 5), shadow)
    img.paste(patch, (x, y), patch)

    label = (
        f"{CLASSES.index(cls)} "
        f"{(x + pw / 2) / size:.6f} {(y + ph / 2) / size:.6f} "
        f"{pw / size:.6f} {ph / size:.6f}"
    )
    return label


def generate(split: str, count: int, size: int, root: Path, seed: int):
    rng = random.Random(seed)
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for i in range(count):
        img = make_background(size, rng)
        labels = [place(img, rng, size) for _ in range(rng.randint(1, 4))]
        img.convert("RGB").save(image_dir / f"{split}_{i:04d}.jpg", quality=92)
        (label_dir / f"{split}_{i:04d}.txt").write_text("\n".join(labels) + "\n")
    print(f"{split}: {count} images -> {image_dir}")


def main():
    here = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=here / "datasets" / "evtol_obstacle")
    p.add_argument("--train", type=int, default=240)
    p.add_argument("--val", type=int, default=60)
    p.add_argument("--size", type=int, default=640)
    args = p.parse_args()

    generate("train", args.train, args.size, args.root, seed=42)
    generate("val", args.val, args.size, args.root, seed=123)

    yaml_path = args.root / "data.yaml"
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    yaml_path.write_text(
        f"path: {args.root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n"
    )
    print(f"data.yaml -> {yaml_path}")


if __name__ == "__main__":
    main()
