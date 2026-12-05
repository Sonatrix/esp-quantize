# ESP-Quantize

A practical Python workflow for training, exporting, quantizing, and locally validating vision models with Espressif ESP-PPQ for ESP32-P4.

## Setup with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then choose **one** PyTorch/runtime option.

### CPU-only

```bash
uv sync --extra cpu
```

### NVIDIA CUDA 12.4

```bash
uv sync --extra cuda
```

The CUDA extra installs PyTorch and TorchVision CUDA 12.4 wheels from the official PyTorch wheel index, plus `onnxruntime-gpu`. It requires a compatible NVIDIA GPU and driver. If you have a different CUDA setup, adjust the `pytorch-cu124` index URL in `pyproject.toml` to the matching PyTorch wheel index. ESP-PPQ still exports an ESP32-P4-targeted model; the CUDA option only accelerates host-side PyTorch/ONNX Runtime operations where supported.

`pyproject.toml` is the dependency source of truth. `uv sync` creates `.venv` and installs the project dependencies; `uv run` runs commands in that environment. To add a dependency, use `uv add <package>` and commit the updated `pyproject.toml` and `uv.lock`.

## Export and quantize

Export a MobileNetV2 model to ONNX (add `--pretrained` to download pretrained weights):

```bash
uv run --extra cpu python scripts/export_mobilenet.py --output model.onnx --pretrained
```

Put representative RGB calibration images (`.jpg`, `.jpeg`, `.png`, or `.bmp`) in `data/calibration/`, then quantize for ESP32-P4:

```bash
uv run --extra cpu python scripts/quantize_onnx.py \
  --onnx model.onnx \
  --calibration data/calibration \
  --output-dir artifacts/p4 \
  --target esp32p4
```

Use `--extra cuda` instead of `--extra cpu` on the `uv run` commands to select the CUDA environment. ESP-PPQ produces a target-specific `.espdl` model and typically also `model.info` and `model.json`. The `.espdl` file is the device artifact. Do not reuse an ESP32-S3 `.espdl` model on ESP32-P4; quantize separately for the target SoC.

See the [Assignment 7 workshop documentation](https://developer.espressif.com/workshops/edge-ai-with-esp32-s3/assignment-7/) for the PTQ/QAT workflow, SoC quantization differences, and ESP-Vision examples.
