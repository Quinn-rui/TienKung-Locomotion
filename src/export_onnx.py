#!/usr/bin/env python3
"""Export TorchScript JIT → ONNX for TK3 V2 deploy model.

Usage (on server after training):
    python tools/export_onnx.py \\
        --jit logs/tk3v2_deploy_walk/2026-06-27_XX-XX-XX/exported/policy.pt \\
        --output models/policy.onnx

The exported ONNX matches the official deployment interface:
    Input:  [1, 840]  (84D obs × 10 history frames)
    Output: [1, 23]   (23 joint position targets in walk_amp.yaml order)
"""

import argparse
import sys

import torch
import torch.onnx


def export_jit_to_onnx(jit_path: str, onnx_path: str, opset_version: int = 17):
    """Load a TorchScript JIT model and export to ONNX."""

    print(f"[Export] Loading JIT model: {jit_path}")
    model = torch.jit.load(jit_path, map_location="cpu")
    model.eval()

    # Determine input shape from the model or assume deploy standard
    # Deploy model: 84D × 10 = 840 input
    try:
        # Try to infer input size from model's graph
        graph = model.inlined_graph
        input_node = list(graph.inputs())[0]
        input_shape = [dim.value() for dim in input_node.type().sizes()]
        if input_shape[1] is None:
            input_shape[1] = 840
        print(f"[Export] Inferred input shape from graph: {input_shape}")
    except Exception:
        input_shape = [1, 840]
        print(f"[Export] Using default input shape: {input_shape}")

    batch_size, input_dim = input_shape[0] or 1, input_shape[1]

    # Create dummy input
    dummy_input = torch.randn(batch_size, input_dim, dtype=torch.float32)

    # Run inference to verify and determine output shape
    with torch.no_grad():
        output = model(dummy_input)
    print(f"[Export] Model output shape: {list(output.shape)}")
    print(f"[Export] Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")

    # Number of actions
    num_actions = output.shape[1]
    if num_actions != 23:
        print(f"[Export] WARNING: Expected 23 actions, got {num_actions}. Check model config!")

    # Export to ONNX
    print(f"[Export] Exporting to ONNX (opset={opset_version}): {onnx_path}")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={
            "obs": {0: "batch_size"},
            "actions": {0: "batch_size"},
        },
    )

    print(f"[Export] ✅ ONNX model saved to: {onnx_path}")

    # Verify ONNX model loads
    try:
        import onnx
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print(f"[Export] ✅ ONNX model verified OK")

        # Print model info
        print(f"[Export] Input:  {[(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in onnx_model.graph.input]}")
        print(f"[Export] Output: {[(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in onnx_model.graph.output]}")
    except ImportError:
        print("[Export] ⚠️  onnx package not available, skipping verification")
    except Exception as e:
        print(f"[Export] ⚠️  ONNX verification warning: {e}")

    # Verify inference match
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        onnx_output = session.run(None, {session.get_inputs()[0].name: dummy_input.numpy()})
        diff = torch.abs(output - torch.tensor(onnx_output[0])).max().item()
        print(f"[Export] JIT vs ONNX max diff: {diff:.8f}")
        if diff > 1e-4:
            print(f"[Export] ⚠️  Large difference detected! Check export settings.")
        else:
            print(f"[Export] ✅ JIT ↔ ONNX inference match OK")
    except ImportError:
        print("[Export] ⚠️  onnxruntime not available, skipping inference check")


def main():
    parser = argparse.ArgumentParser(description="Export JIT → ONNX for TK3 deploy")
    parser.add_argument("--jit", required=True, help="Path to .pt TorchScript JIT model")
    parser.add_argument("--output", required=True, help="Output .onnx path")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    args = parser.parse_args()

    export_jit_to_onnx(args.jit, args.output, args.opset)


if __name__ == "__main__":
    main()
