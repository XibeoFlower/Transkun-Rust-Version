#!/usr/bin/env python3
"""Export the pretrained Transkun V2 model to ONNX, in the layout expected by the Rust crate.

The exported graph has two independent "entry points" (rten only evaluates the
part of the graph that is needed for the requested outputs):

    frames   [1, 2, T, 4096]  --->  score [90, T, T]   (interval scores: [event, end, begin])
                              \\->  ctx   [90, T, 256]  (per-frame context for every event type)

    attr     [N, 768]         --->  velocity [N, 128]   (velocity logits)
                              \\->  of       [N, 4]     (onset/offset refinement + presence logits)

`frames` is the framed, zero padded audio produced by `make_frames` in `src/model.rs`
(Python: `transkun.Data.makeFrame`). Everything else (gain normalisation, STFT, mel
filterbank, backbone, scorer, velocity / refinement heads) lives inside the graph.
The CRF / Viterbi decoding is done in Rust.

Usage:
    pip install -r scripts/requirements-export.txt
    python scripts/export_onnx.py                       # -> models/transkun_v2.onnx
    python scripts/export_onnx.py --weight my.pt --conf my.conf -o out.onnx
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent


def load_transkun(weight: str | None, conf_path: str | None, device: str = "cpu"):
    """Build the original Transkun model and load its weights."""
    import transkun
    from transkun import ModelTransformer

    pkg = Path(transkun.__file__).resolve().parent
    weight = weight or str(pkg / "pretrained" / "2.0.pt")
    conf_path = conf_path or str(pkg / "pretrained" / "2.0.conf")

    # The .conf file is plain JSON (tabs), no need for `moduleconf`.
    with open(conf_path) as f:
        conf_dict = json.load(f)["Model"]["config"]

    conf = ModelTransformer.Config()
    conf.__dict__.update(conf_dict)

    model = ModelTransformer.TransKun(conf=conf).to(device)

    checkpoint = torch.load(weight, map_location=device)
    key = "best_state_dict" if "best_state_dict" in checkpoint else "state_dict"
    model.load_state_dict(checkpoint[key], strict=False)

    model.eval()
    # Gradient checkpointing is useless for inference and breaks tracing
    model.backbone.useGradientCheckpoint = False
    for p in model.parameters():
        p.requires_grad_(False)

    return model


class TranskunOnnx(nn.Module):
    """Wraps `TransKun.processFramesBatch` / the attribute heads of `transcribeFrames`
    into a single traceable module without the Python only CRF decoding."""

    def __init__(self, model):
        super().__init__()
        self.m = model
        self.register_buffer(
            "output_indices", torch.tensor(model.targetMIDIPitch, dtype=torch.long)
        )

    def forward(self, frames, attr):
        m = self.m

        # --- processFramesBatch, up to the interval scorer -------------------
        mean = frames.mean(dim=[1, 2, 3], keepdim=True)
        std = frames.std(dim=[1, 2, 3], keepdim=True)
        frames = (frames - mean) / (std + 1e-8)

        features = m.framewiseFeatureExtractor(frames)
        # [1, 1, T, F, C] -> [1, T, F, C] (the model downmixes to mono)
        features = features.reshape(features.shape[0], *features.shape[-3:])

        # ctx: [1, P, T, D]
        ctx = m.backbone(features, outputIndices=self.output_indices)

        # scorer returns S: [T_end, T_begin, 1, P] (and a zero noise score, unused)
        S, _ = m.scorer(ctx)
        score = S[:, :, 0, :].permute(2, 0, 1).contiguous()  # [P, T_end, T_begin]
        ctx = ctx[0]  # [P, T, D]

        # --- attribute heads of transcribeFrames ----------------------------
        velocity = m.velocityPredictor(attr)  # logits, argmax is done in Rust
        of = m.refinedOFPredictor(attr)  # [N, 4]

        return score, ctx, velocity, of


def _plain_sdpa(q, k, v):
    """`F.scaled_dot_product_attention(q, k, v)` (no mask, no dropout) as plain matmul + softmax.

    The ONNX exporter only handles 4D SDPA inputs, while Transkun calls it with 5D tensors
    ([batch, track, head, seq, head_dim]). The maths are identical."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    attn = torch.softmax((q * scale) @ k.transpose(-2, -1), dim=-1)
    return attn @ v


def n_frames(conf) -> int:
    """Number of frames of a full segment, as produced by `make_frames` in Rust."""
    segment_size = math.ceil(conf.segmentSizeInSecond * conf.fs)
    return math.ceil(segment_size / conf.hopSize) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weight", help="checkpoint (.pt), default: the one shipped with the `transkun` pip package")
    ap.add_argument("--conf", help="model conf, default: the one shipped with the `transkun` pip package")
    ap.add_argument("-o", "--output", default=str(ROOT / "models" / "transkun_v2.onnx"))
    ap.add_argument("--opset", type=int, default=20, help="ONNX opset (>= 20 is needed for the DFT op)")
    ap.add_argument("--no-verify", action="store_true", help="skip the onnxruntime vs PyTorch comparison")
    args = ap.parse_args()

    model = load_transkun(args.weight, args.conf)
    conf = model.conf
    wrapper = TranskunOnnx(model).eval()

    t = n_frames(conf)
    n_attr = conf.baseSize * 3 * conf.scoringExpansionFactor

    torch.manual_seed(0)
    frames = torch.randn(1, 2, t, conf.windowSize) * 0.1
    attr = torch.randn(7, n_attr)

    with torch.no_grad():
        ref = wrapper(frames, attr)
    print("output shapes:", {k: tuple(v.shape) for k, v in zip(["score", "ctx", "velocity", "of"], ref)})

    # Sanity check: the wrapper must match the original model code
    with torch.no_grad():
        crf, ctx = model.processFramesBatch(frames)
        assert torch.allclose(ctx[0], ref[1], atol=1e-3, rtol=1e-4), "wrapper ctx != original ctx"
        print("wrapper matches TransKun.processFramesBatch")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    # Only the number of intervals `N` is dynamic, frames are always one full segment.
    N = torch.export.Dim("n_intervals", min=1, max=1_000_000)
    torch.nn.functional.scaled_dot_product_attention = _plain_sdpa
    with torch.no_grad():
        assert torch.allclose(wrapper(frames, attr)[0], ref[0], atol=1e-3, rtol=1e-3), "SDPA patch changed the output"
    torch.onnx.export(
        wrapper,
        (frames, attr),
        args.output,
        input_names=["frames", "attr"],
        output_names=["score", "ctx", "velocity", "of"],
        dynamic_shapes={"frames": None, "attr": {0: N}},
        opset_version=args.opset,
        dynamo=True,
        external_data=False,
    )
    print("wrote", args.output, f"({os.path.getsize(args.output) / 1e6:.1f} MB)")

    if args.no_verify:
        return

    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"frames": frames.numpy(), "attr": attr.numpy()})
    worst = 0.0
    for name, a, b in zip(["score", "ctx", "velocity", "of"], out, ref):
        b = b.numpy()
        # relative to the output range: `score` is scaled by the interval length (values up to ~1e5)
        err = float(np.abs(a - b).max()) / (float(np.abs(b).max()) + 1e-12)
        worst = max(worst, err)
        print(f"  {name:9s} max err / max |value| vs PyTorch: {err:.2e}")
    if worst > 1e-3:
        sys.exit("ONNX output differs from PyTorch!")
    print("OK")


if __name__ == "__main__":
    main()
