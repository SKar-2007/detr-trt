"""Generate the tiny deterministic sample images in ``fixtures/``.

    uv run python scripts/make_fixtures.py

The images are plain shapes on gradients: small enough to commit (< 20 KB each)
and stable across runs so the demo and container tests never churn git.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _gradient(
    width: int,
    height: int,
    top: tuple[int, int, int],
    bottom: tuple[int, int, int],
) -> Image.Image:
    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        t = y / max(height - 1, 1)
        color = tuple(int(a + (b - a) * t) for a, b in zip(top, bottom, strict=True))
        draw.line([(0, y), (width, y)], fill=color)
    return img


def _urban() -> Image.Image:
    img = _gradient(640, 480, (120, 160, 210), (40, 44, 52))
    draw = ImageDraw.Draw(img)
    draw.rectangle([60, 300, 260, 400], fill=(200, 60, 50))  # "car"
    draw.rectangle([320, 180, 430, 420], fill=(220, 190, 140))  # "building"
    draw.ellipse([500, 330, 560, 420], fill=(60, 90, 200))  # "person-ish"
    return img


def _indoor() -> Image.Image:
    img = _gradient(512, 512, (235, 228, 210), (150, 140, 120))
    draw = ImageDraw.Draw(img)
    draw.rectangle([80, 260, 300, 420], fill=(110, 74, 46))  # "table"
    draw.ellipse([330, 300, 440, 400], fill=(240, 240, 240))  # "bowl"
    draw.rectangle([120, 120, 260, 250], fill=(70, 120, 180))  # "window"
    return img


def _night() -> Image.Image:
    img = _gradient(800, 600, (18, 20, 44), (6, 6, 12))
    draw = ImageDraw.Draw(img)
    draw.ellipse([600, 60, 700, 160], fill=(240, 240, 200))  # "moon"
    draw.rectangle([100, 380, 380, 520], fill=(30, 34, 60))  # "vehicle"
    draw.rectangle([420, 300, 560, 540], fill=(24, 26, 48))  # "building"
    return img


def main() -> None:
    FIXTURES.mkdir(exist_ok=True)
    for name, factory in (
        ("urban_640x480.png", _urban),
        ("indoor_512x512.png", _indoor),
        ("night_800x600.png", _night),
    ):
        path = FIXTURES / name
        factory().save(path, format="PNG", optimize=True)
        print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
