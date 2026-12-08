# ESP-Quantize

A practical Python workflow for training, exporting, quantizing, and locally validating vision models with Espressif ESP-PPQ for ESP32-P4.
<img width="1466" height="677" alt="image" src="https://github.com/user-attachments/assets/d6fc6fe2-5a7a-4b20-ab39-fba47a36ff32" />

## Setup with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then choose one runtime.

### CPU-only

```bash
uv sync --extra cpu
```

### NVIDIA CUDA 12.4

```bash
uv sync --extra cuda
```

## Generate dummy calibration data

For a smoke test or pipeline validation, generate 32 deterministic 224×224 RGB PNG images:

```bash
uv run --extra cpu python scripts/prepare_calibration.py --output data/calibration --count 32 --size 224
```

Replace this dummy set with real, representative images for useful quantization. ESP-PPQ recommends 32–100 calibration images.

## Export and quantize

```bash
uv run --extra cpu python scripts/export_mobilenet.py --output model.onnx --pretrained

uv run --extra cpu python scripts/quantize_onnx.py \
  --onnx model.onnx \
  --calibration data/calibration \
  --output-dir artifacts/p4 \
  --target esp32p4
```

Use `--extra cuda` instead of `--extra cpu` for the CUDA environment. ESP-PPQ produces target-specific `.espdl`, `model.info`, and `model.json` outputs. Do not reuse an ESP32-S3 `.espdl` model on ESP32-P4.

See the [Assignment 7 workshop documentation](https://developer.espressif.com/workshops/edge-ai-with-esp32-s3/assignment-7/) for PTQ/QAT guidance.
