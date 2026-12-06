#!/usr/bin/env python3
"""Reproducible FaceOcc SafeTensors -> ONNX export with PyTorch parity check.

Inspected upstream source: mertakinstd/FaceOcc@8d86c9a2c1a0094dbc1a1e5467413b49f8936b32
Canonical HF checkpoint revision: mertakin/FaceOcc@056d92f

The exported graph accepts ImageNet-normalized RGB float32 NCHW tensors.
The Android FaceOccPreprocessor performs the same normalization before inference.
No checkpoint is downloaded by this script; pass a separately verified file.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import segmentation_models_pytorch as smp
from safetensors.torch import load_file


def build_model() -> torch.nn.Module:
    # Must match mertakinstd/FaceOcc faceocc_runtime.py.
    return smp.Unet(
        encoder_name="resnet18",
        encoder_depth=5,
        encoder_weights=None,
        decoder_use_norm="batchnorm",
        decoder_channels=(256, 128, 64, 32, 16),
        decoder_attention_type=None,
        decoder_interpolation="nearest",
        in_channels=3,
        classes=1,
        activation=None,
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    if args.checkpoint.stat().st_size <= 0:
        raise SystemExit("Checkpoint is empty.")
    if args.opset < 17:
        raise SystemExit("Use ONNX opset 17 or newer.")
    if args.atol < 0 or args.rtol < 0:
        raise SystemExit("Tolerances must be non-negative.")

    torch.set_num_threads(1)
    model = build_model()
    state = load_file(str(args.checkpoint), device="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()

    # This input represents already ImageNet-normalized RGB data.
    generator = torch.Generator(device="cpu").manual_seed(20261206)
    sample = torch.randn((1, 3, 256, 256), generator=generator, dtype=torch.float32)

    with torch.inference_mode():
        reference = model(sample).cpu().numpy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (sample,),
        str(args.output),
        input_names=["input"],
        output_names=["logits"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )

    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)
    inputs = graph.graph.input
    outputs = graph.graph.output
    if len(inputs) != 1 or inputs[0].name != "input":
        raise RuntimeError("Exported graph does not have the expected named input.")
    if len(outputs) != 1 or outputs[0].name != "logits":
        raise RuntimeError("Exported graph does not have the expected named output.")

    session = ort.InferenceSession(
        str(args.output), providers=["CPUExecutionProvider"]
    )
    actual = session.run(["logits"], {"input": sample.numpy()})[0]
    if actual.shape != (1, 1, 256, 256):
        raise RuntimeError(f"Unexpected ONNX output shape: {actual.shape}")
    if not np.isfinite(actual).all():
        raise RuntimeError("ONNX output contains NaN or infinity.")
    np.testing.assert_allclose(actual, reference, rtol=args.rtol, atol=args.atol)

    max_abs = float(np.max(np.abs(actual - reference)))
    print(f"checkpoint_sha256={sha256(args.checkpoint)}")
    print(f"onnx_sha256={sha256(args.output)}")
    print(f"onnx_bytes={args.output.stat().st_size}")
    print("input=input [1,3,256,256] float32 ImageNet-normalized RGB")
    print(f"output= logits [1,1,256,256] float32")
    print(f"opset={args.opset}")
    print(f"pytorch_onnx_max_abs_error={max_abs:.9g}")
    print(f"parity_atol={args.atol} parity_rtol={args.rtol}")
    print("parity=PASS")


if __name__ == "__main__":
    main()
