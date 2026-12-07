"""Minimal ESP-PPQ quantization workflow for ESP32-P4."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Quantize ONNX models with ESP-PPQ")
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--target", default="esp32p4", choices=["esp32", "esp32s3", "esp32p4", "esp32s31"])
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--calib-steps", type=int, default=32)
    args = parser.parse_args()

    if not args.onnx.is_file():
        raise FileNotFoundError(args.onnx)
    if not args.calibration.is_dir():
        raise NotADirectoryError(args.calibration)

    try:
        # The ESP-PPQ PyPI distribution exposes its API under esp_ppq, not espdl.
        from esp_ppq.api import espdl_quantize_onnx
    except ImportError as exc:
        raise SystemExit(
            "Could not import ESP-PPQ. Install it into this uv environment with "
            "`uv add esp-ppq` (or run `uv sync`) and invoke this script with `uv run`. "
            "Check with: uv run python -c \"from esp_ppq.api import espdl_quantize_onnx; print('ESP-PPQ OK')\""
        ) from exc

    try:
        from PIL import Image
        import numpy as np
        import torch
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise SystemExit("Project dependencies are missing. Run: uv sync --extra cpu") from exc

    class ImageDataset(Dataset):
        extensions = {".jpg", ".jpeg", ".png", ".bmp"}

        def __init__(self) -> None:
            self.files = sorted(p for p in args.calibration.rglob("*") if p.suffix.lower() in self.extensions)

        def __len__(self) -> int:
            return len(self.files)

        def __getitem__(self, index: int):
            image = Image.open(self.files[index]).convert("RGB").resize((224, 224))
            array = np.asarray(image, dtype=np.float32) / 255.0
            array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
            return torch.from_numpy(array.transpose(2, 0, 1))

    dataset = ImageDataset()
    if len(dataset) == 0:
        raise SystemExit(f"No calibration images found in {args.calibration}")

    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_name = f"model_{args.target}.espdl"

    espdl_quantize_onnx(
        onnx_import_file=str(args.onnx),
        espdl_export_file=str(args.output_dir / export_name),
        calib_dataloader=loader,
        calib_steps=args.calib_steps,
        input_shape=[1, 3, 224, 224],
        target=args.target,
        num_of_bits=args.bits,
        export_test_values=True,
    )

    summary = {
        "onnx": str(args.onnx),
        "target": args.target,
        "bits": args.bits,
        "calibration_images": len(dataset),
        "calib_steps": args.calib_steps,
        "espdl": str(args.output_dir / export_name),
    }
    (args.output_dir / "quantization-summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
