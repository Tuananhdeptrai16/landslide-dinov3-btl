#!/usr/bin/env python3
"""
Aggregate all `outputs/<run>/metrics.json` files into the exact 9-column table:
Run | Mô tả | Đầu vào | F1 | IoU | Precision | Recall | Params (train/tổng) | Thời gian train
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate R1-R7 metrics into the 9-column summary table")
    p.add_argument("--exp_root", type=str, default="outputs")
    p.add_argument("--out_csv", type=str, default="outputs/results_table.csv")
    p.add_argument("--out_md", type=str, default="outputs/results_table.md")
    args = p.parse_args()

    metric_files = sorted(glob.glob(str(Path(args.exp_root) / "*" / "metrics.json")))
    if not metric_files:
        print(f"No metrics.json files found under {args.exp_root}/*/")
        return

    rows = []
    for mf in metric_files:
        with open(mf, "r", encoding="utf-8") as f:
            m = json.load(f)
        rows.append(
            {
                "Run": m["run"],
                "Mô tả": m.get("run_desc", ""),
                "Đầu vào": m.get("input_desc", ""),
                "F1": f"{m.get('val_f1', 0.0) * 100.0:.2f}%",
                "IoU": f"{m.get('val_iou', 0.0) * 100.0:.2f}%",
                "Precision": f"{m.get('val_precision', 0.0) * 100.0:.2f}%",
                "Recall": f"{m.get('val_recall', 0.0) * 100.0:.2f}%",
                "Params (train/tổng)": f"{m.get('trainable_params_m', 0.0):.2f}M / {m.get('total_params_m', 0.0):.2f}M",
                "Thời gian train": f"{m.get('train_time_min', 0.0):.1f} phút ({m.get('gpu_name', 'GPU')})",
            }
        )

    df = pd.DataFrame(rows).sort_values(by="Run", ascending=True)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    md_lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |",
    ]
    for _, r in df.iterrows():
        md_lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    md_text = "\n".join(md_lines) + "\n"

    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(md_text)
    print(f"Saved CSV -> {args.out_csv} | Markdown -> {args.out_md}")


if __name__ == "__main__":
    main()
