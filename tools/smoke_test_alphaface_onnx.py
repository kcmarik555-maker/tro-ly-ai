#!/usr/bin/env python3
"""Execute one deterministic CPU inference through the pinned AlphaFace ONNX graph.

This is a graph/runtime smoke test with synthetic tensors, not a face-identity or
visual-quality test. Real image-pair validation and Android-device validation
remain separate requirements.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import onnxruntime as ort


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

    started = time.perf_counter()
    session = ort.InferenceSession(
        args.model,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    load_ms = (time.perf_counter() - started) * 1000.0

    inputs = {item.name: item for item in session.get_inputs()}
    outputs = {item.name: item for item in session.get_outputs()}
    if set(inputs) != {"target", "source"}:
        raise SystemExit(f"Unexpected AlphaFace inputs: {sorted(inputs)}")
    if set(outputs) != {"output"}:
        raise SystemExit(f"Unexpected AlphaFace outputs: {sorted(outputs)}")

    target = np.zeros((1, 3, 256, 256), dtype=np.float32)
    # Deterministic non-zero 512D feature vector. This only exercises the graph;
    # it is not a real ArcFace identity embedding.
    source = np.linspace(-0.05, 0.05, 512, dtype=np.float32).reshape(1, 512)

    started = time.perf_counter()
    result = session.run(["output"], {"target": target, "source": source})[0]
    inference_ms = (time.perf_counter() - started) * 1000.0

    if result.shape != (1, 3, 256, 256):
        raise SystemExit(f"Unexpected output shape: {result.shape}")
    if result.dtype != np.float32 or not np.isfinite(result).all():
        raise SystemExit("AlphaFace output is not finite FLOAT32 data")

    print(json.dumps({
        "test": "synthetic_cpu_graph_execution_only",
        "providers": session.get_providers(),
        "load_ms": round(load_ms, 2),
        "inference_ms": round(inference_ms, 2),
        "output_shape": list(result.shape),
        "output_min": float(result.min()),
        "output_max": float(result.max()),
        "output_mean": float(result.mean()),
        "visual_identity_quality_verified": False,
        "android_device_verified": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
