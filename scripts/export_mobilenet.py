"""Export a pretrained MobileNetV2 model to ONNX for ESP-PPQ."""

import argparse
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("model.onnx"))
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--opset", type=int, default=11)
    return parser


def main():
    args = parse_args().parse_args()
    try:
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
    except ImportError as exc:
        raise SystemExit("Install training dependencies: pip install -r requirements.txt") from exc

    weights = MobileNet_V2_Weights.DEFAULT if args.pretrained else None
    model = mobilenet_v2(weights=weights)
    model.eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, args.height, args.width)
    torch.onnx.export(
        model,
        dummy,
        str(args.output),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    print(f"Exported ONNX model to {args.output}")


if __name__ == "__main__":
    main()
