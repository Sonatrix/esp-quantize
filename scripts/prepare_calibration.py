"""Generate deterministic dummy RGB calibration images for ESP-PPQ calibration."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate representative dummy calibration images")
    parser.add_argument("--output", type=Path, default=Path("data/calibration"))
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()

    if args.count < 1:
        parser.error("--count must be at least 1")

    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("Dependencies missing. Run: uv sync --extra cpu") from exc

    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    for index in range(args.count):
        red = np.full((args.size, args.size, 1), 50 + index * 4, dtype=np.uint8)
        green = rng.integers(40, 220, (args.size, args.size, 1), dtype=np.uint8)
        blue = np.full((args.size, args.size, 1), 220 - index * 4, dtype=np.uint8)
        image = np.concatenate([red, green, blue], axis=2)

        # Add a moving square to create a small amount of spatial variation.
        offset = index * 4 % max(1, args.size - 40)
        image[offset:offset + 40, offset:offset + 40] = (220, 220, 220)

        Image.fromarray(image, mode="RGB").save(args.output / f"calibration_{index:03d}.png")

    print(f"Generated {args.count} calibration images in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
