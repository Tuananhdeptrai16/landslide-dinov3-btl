#!/usr/bin/env python3
"""
Benchmark model efficiency (Params, FLOPs, Peak VRAM, Inference Latency)
for the Accuracy-Complexity Trade-off analysis.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import build_model


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark segmentation model complexity")
    p.add_argument("--model_type", type=str, required=True, choices=["unet_resnet", "dinov3"])
    p.add_argument("--backbone", type=str, required=True)
    p.add_argument("--in_channels", type=int, default=14)
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--fusion_type", type=str, default="cross_attn", choices=["none", "cross_attn", "concat"])
    p.add_argument("--freeze_backbone", action="store_true")
    p.add_argument("--unfreeze_last_k", type=int, default=0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kwargs = {
        "backbone_name": args.backbone,
        "in_channels": args.in_channels,
        "num_classes": 2,
        "pretrained": False,
    }
    if args.model_type == "dinov3":
        kwargs.update(
            {
                "img_size": args.img_size,
                "fusion_type": args.fusion_type,
                "freeze_backbone": args.freeze_backbone,
                "unfreeze_last_k": args.unfreeze_last_k,
                "allow_dinov2_fallback": True,
            }
        )

    model = build_model(args.model_type, **kwargs).to(device).eval()
    dummy = torch.randn(1, args.in_channels, 128, 128, device=device)

    total_params_m = sum(param.numel() for param in model.parameters()) / 1e6
    trainable_params_m = sum(param.numel() for param in model.parameters() if param.requires_grad) / 1e6

    gflops = None
    try:
        from thop import profile

        macs, _ = profile(model, inputs=(dummy,), verbose=False)
        gflops = round((2.0 * macs) / 1e9, 3)
    except Exception as exc:
        print(f"Warning: could not compute FLOPs via thop ({exc})")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(args.warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(args.runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / args.runs) * 1000.0
    fps = 1000.0 / max(latency_ms, 1e-6)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    result = {
        "model_type": args.model_type,
        "backbone": getattr(model, "effective_backbone", args.backbone),
        "fusion_type": args.fusion_type if args.model_type == "dinov3" else "none",
        "in_channels": args.in_channels,
        "device": str(device),
        "total_params_m": round(total_params_m, 3),
        "trainable_params_m": round(trainable_params_m, 3),
        "gflops": gflops,
        "latency_ms_per_img": round(latency_ms, 3),
        "throughput_fps": round(fps, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }

    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
