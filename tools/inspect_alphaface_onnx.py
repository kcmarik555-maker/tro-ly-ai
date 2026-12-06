#!/usr/bin/env python3
"""Inspect the real AlphaFace ONNX graph without guessing its Android tensor contract.

This tool reads graph metadata only. It does not run inference, certify licensing,
or prove that a 512x512 initializer is the identity projection unless graph
connectivity is reviewed separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _shape_from_value_info(value_info: Any) -> list[Any]:
    tensor_type = value_info.type.tensor_type
    dims: list[Any] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param"):
            dims.append(str(dim.dim_param))
        else:
            dims.append(None)
    return dims


def _tensor_info(value_info: Any) -> dict[str, Any]:
    tensor_type = value_info.type.tensor_type
    return {
        "name": value_info.name,
        "element_type": int(tensor_type.elem_type),
        "shape": _shape_from_value_info(value_info),
    }


def _initializer_consumers(initializer_names: set[str], nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return graph nodes that directly consume selected initializers."""
    return [{
        "initializer": name,
        "consumer_nodes": [
            {"op_type": node["op_type"], "name": node["name"],
             "inputs": node["inputs"], "outputs": node["outputs"]}
            for node in nodes if name in node["inputs"]
        ],
    } for name in sorted(initializer_names)]


def inspect_model(model_path: str | Path) -> dict[str, Any]:
    path = Path(model_path)
    if not path.is_file() or path.is_symlink():
        raise ValueError("Model path must be a regular, non-symlink file")
    if path.stat().st_size <= 0:
        raise ValueError("Model file is empty")

    try:
        import onnx
    except ImportError as exc:
        raise RuntimeError("Install the 'onnx' Python package to inspect this graph") from exc

    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph
    initializer_rows = []
    for item in graph.initializer:
        dims = [int(value) for value in item.dims]
        initializer_rows.append({
            "name": item.name,
            "data_type": int(item.data_type),
            "shape": dims,
            "is_512x512_candidate": dims == [512, 512],
        })

    nodes = [{
        "op_type": node.op_type,
        "name": node.name,
        "inputs": list(node.input),
        "outputs": list(node.output),
    } for node in graph.node]

    candidate_names = {
        item["name"] for item in initializer_rows if item["is_512x512_candidate"]
    }

    return {
        "model_file": path.name,
        "model_bytes": path.stat().st_size,
        "ir_version": int(model.ir_version),
        "opsets": [{"domain": item.domain, "version": int(item.version)}
                   for item in model.opset_import],
        "inputs": [_tensor_info(item) for item in graph.input],
        "outputs": [_tensor_info(item) for item in graph.output],
        "initializers": initializer_rows,
        "nodes": nodes,
        "candidate_initializer_consumers": _initializer_consumers(candidate_names, nodes),
        "projection_warning": (
            "A 512x512 initializer is only a candidate. Review node connectivity "
            "and compare reference inference before deciding whether EMAP is embedded."
        ),
    }


def validate_android_contract(report: dict[str, Any]) -> None:
    """Fail if the real graph disagrees with AlphaFace's Android tensor adapter."""
    expected_inputs = {
        "target": [3, 256, 256],
        "source": [512],
    }
    inputs = {item["name"]: item for item in report["inputs"]}
    if set(inputs) != set(expected_inputs):
        raise ValueError(
            f"AlphaFace input names mismatch: expected {sorted(expected_inputs)}, "
            f"got {sorted(inputs)}"
        )

    for name, tail_shape in expected_inputs.items():
        tensor = inputs[name]
        if tensor["element_type"] != 1:
            raise ValueError(
                f"AlphaFace input {name!r} must be FLOAT (1), "
                f"got {tensor['element_type']}"
            )
        shape = tensor["shape"]
        if len(shape) != len(tail_shape) + 1 or shape[1:] != tail_shape:
            raise ValueError(
                f"AlphaFace input {name!r} shape mismatch: "
                f"expected [batch,{','.join(map(str, tail_shape))}], got {shape}"
            )
        batch = shape[0]
        if not (
            (isinstance(batch, int) and batch > 0)
            or (isinstance(batch, str) and bool(batch))
        ):
            raise ValueError(
                f"AlphaFace input {name!r} has invalid batch dimension {batch!r}"
            )

    outputs = {item["name"]: item for item in report["outputs"]}
    if set(outputs) != {"output"}:
        raise ValueError(
            f"AlphaFace output names mismatch: expected ['output'], got {sorted(outputs)}"
        )
    output = outputs["output"]
    if output["element_type"] != 1:
        raise ValueError(
            f"AlphaFace output 'output' must be FLOAT (1), got {output['element_type']}"
        )
    shape = output["shape"]
    if len(shape) != 4 or shape[1] != 3:
        raise ValueError(
            f"AlphaFace output must be rank-4 NCHW with 3 channels, got {shape}"
        )
    batch = shape[0]
    if not (
        (isinstance(batch, int) and batch > 0)
        or (isinstance(batch, str) and bool(batch))
    ):
        raise ValueError(f"AlphaFace output has invalid batch dimension {batch!r}")
    for axis, dimension in zip(("height", "width"), shape[2:]):
        if not (
            (isinstance(dimension, int) and dimension > 0)
            or (isinstance(dimension, str) and bool(dimension))
        ):
            raise ValueError(
                f"AlphaFace output has invalid dynamic {axis} dimension {dimension!r}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to alphaface_256.onnx")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    parser.add_argument(
        "--validate-android-contract",
        action="store_true",
        help="Fail unless real graph names, FLOAT types and shapes match the Android adapter",
    )
    args = parser.parse_args()
    report = inspect_model(args.model)
    if args.validate_android_contract:
        validate_android_contract(report)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
