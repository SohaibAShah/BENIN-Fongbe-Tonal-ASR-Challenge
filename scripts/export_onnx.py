#!/usr/bin/env python3
"""Export a w2v-BERT CTC checkpoint to ONNX (fp32) and quantize it to INT8 (dynamic, per channel).

    .venv/bin/python scripts/export_onnx.py --model_dir models/w2v_bert_v4_colab/best_model --out models/w2v_bert_v4_onnx

Writes <out>/fp32/model.onnx (+ weights) and <out>/system/{model_int8.onnx,vocab.json,features.npz,preprocessor_config.json}.
Only <out>/system counts as the shipped model.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertForCTC

from onnx_patches import patch


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_features):
        return self.model(input_features=input_features, return_dict=False)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ops", default="MatMul,Gemm", help="op types to quantize")
    ap.add_argument("--no_reduce_range", action="store_true")
    ap.add_argument("--skip_export", action="store_true")
    ap.add_argument("--no_patch", action="store_true", help="export the unmodified architecture")
    args = ap.parse_args()
    out = Path(args.out)
    fp32 = out / "fp32" / "model.onnx"
    system = out / "system"
    fp32.parent.mkdir(parents=True, exist_ok=True)
    system.mkdir(parents=True, exist_ok=True)

    if not args.skip_export:
        model = Wav2Vec2BertForCTC.from_pretrained(args.model_dir, attn_implementation="eager").eval()
        wrapper = Wrapper(model).eval()
        if not args.no_patch:
            # the rewrites must reproduce the original model before anything is exported
            checks = [torch.randn(1, n, 160) for n in (61, 62, 437, 1203)]
            with torch.no_grad():
                before = [wrapper(x) for x in checks]
                patch(model)
                for x, ref in zip(checks, before):
                    got = wrapper(x)
                    diff = float((got - ref).abs().max())
                    print(f"patched vs original, frames={x.shape[1]}: max |diff|={diff:.4g}", flush=True)
                    assert got.shape == ref.shape and diff < 1e-2, "patched model differs from the original"
        dummy = torch.randn(1, 437, 160)
        torch.onnx.export(
            wrapper, (dummy,), str(fp32), input_names=["input_features"], output_names=["logits"],
            dynamic_shapes=({1: torch.export.Dim("frames", min=8, max=5000)},), dynamo=True,
            external_data=True, opset_version=18,
        )
        # check the graph against PyTorch on lengths different from the dummy
        import onnxruntime as ort
        sess = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
        for n in (61, 437, 1203):
            x = torch.randn(1, n, 160)
            with torch.no_grad():
                ref = wrapper(x).numpy()
            got = sess.run(["logits"], {"input_features": x.numpy()})[0]
            diff = float(np.abs(ref - got).max())
            agree = float((ref.argmax(-1) == got.argmax(-1)).mean())
            print(f"frames={n}: max |diff|={diff:.4g} argmax agreement={agree:.4f}", flush=True)
            assert ref.shape == got.shape and agree > 0.999, "ONNX export does not match PyTorch"
        del sess, wrapper, model

    from onnxruntime.quantization import QuantType, quantize_dynamic
    int8 = system / "model_int8.onnx"
    raw = out / "model_int8_raw.onnx"
    quantize_dynamic(
        str(fp32), str(raw), weight_type=QuantType.QInt8, op_types_to_quantize=args.ops.split(","),
        per_channel=True, reduce_range=not args.no_reduce_range,  # 7-bit: no saturation on CPUs without VNNI
    )
    # fuse the graph once, offline: loading it with optimisations off needs less time and memory.
    # EXTENDED (not ALL) keeps the file independent of the CPU it was built on.
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    so.optimized_model_filepath = str(int8)
    ort.InferenceSession(str(raw), so, providers=["CPUExecutionProvider"])
    raw.unlink()
    shutil.copy(Path(args.model_dir) / "vocab.json", system / "vocab.json")
    fe = SeamlessM4TFeatureExtractor.from_pretrained(args.model_dir)
    fe.save_pretrained(system)
    np.savez(system / "features.npz", mel_filters=fe.mel_filters, window=fe.window)  # for the numpy front end
    total = sum(f.stat().st_size for f in system.rglob("*") if f.is_file())
    print(f"system: {total / 1e6:.1f} MB (model {int8.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
