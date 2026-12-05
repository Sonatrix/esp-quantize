# ESP-Quantize

A practical Python workflow for training, exporting, quantizing, and locally validating vision models with Espressif ESP-PPQ for ESP32-P4.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

# Create a tiny demo ONNX model and calibration set
python scripts/export_mobilenet.py --output model.onnx --pretrained
python scripts/prepare_calibration.py --input-dir data/calibration --output calibration.pt

# Quantize for ESP32-P4
python scripts/quantize_onnx.py \
  --onnx model.onnx \
  --calibration data/calibration \
  --output-dir artifacts/p4 \
  --target esp32p4

# Compare a local FP32 ONNX model with the generated quantization artifacts
python scripts/local_test.py \
  --onnx model.onnx \
  --artifacts artifacts/p4/model.info \
  --input data/calibration
```

`espdl_quantize_onnx` normally produces a target-specific `.espdl` model plus `model.info` and `model.json`. Do not reuse an ESP32-S3 `.espdl` artifact on ESP32-P4.

See `docs/workflow.md` for the custom-model and PTQ/QAT workflow, and `examples/esp_vision_hand_detection.py` for an ESP-Vision/P4 application example.
