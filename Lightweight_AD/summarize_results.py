#!/usr/bin/env python3
"""Summarize Lightweight_AD experiment results into CSV / Markdown tables.

Reads every experiments/<exp>/metrics.csv and optional test_metrics.json.
"""

import argparse
import csv
import json
from pathlib import Path


def read_best_val_row(metrics_path):
    best = None
    epochs_done = 0
    total_time = 0.0
    with open(metrics_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                ep = int(float(row.get("epoch", 0)))
            except Exception:
                continue
            epochs_done = max(epochs_done, ep)
            try:
                total_time += float(row.get("epoch_time_s", 0.0))
            except Exception:
                pass
            try:
                macro = float(row.get("val_macro_f1", "nan"))
            except Exception:
                continue
            if best is None or macro > best["val_macro_f1"]:
                best = {
                    "best_epoch": ep,
                    "val_loss": float(row.get("val_loss", "nan")),
                    "val_macro_f1": macro,
                    "val_overall_f1": float(row.get("val_overall_f1", "nan")),
                    "val_micro_f1": float(row.get("val_micro_f1", "nan")),
                    "val_forward_f1": float(row.get("val_forward_f1", "nan")),
                    "val_stop_f1": float(row.get("val_stop_f1", "nan")),
                    "val_left_f1": float(row.get("val_left_f1", "nan")),
                    "val_right_f1": float(row.get("val_right_f1", "nan")),
                }
    return best, epochs_done, total_time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments-dir", default="experiments")
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--out-md", default=None)
    args = parser.parse_args()

    root = Path(args.experiments_dir)
    rows = []
    for exp_dir in sorted([p for p in root.iterdir() if p.is_dir()]) if root.exists() else []:
        if exp_dir.name.startswith("_"):
            continue
        metrics_path = exp_dir / "metrics.csv"
        if not metrics_path.is_file():
            continue
        best, epochs_done, total_time = read_best_val_row(metrics_path)
        if best is None:
            continue
        model = exp_dir.name.split("_seed")[0]
        row = {
            "experiment": exp_dir.name,
            "model": model,
            "epochs_done": epochs_done,
            "best_epoch": best["best_epoch"],
            "total_time_s": total_time,
            "val_loss": best["val_loss"],
            "val_macro_f1": best["val_macro_f1"],
            "val_overall_f1": best["val_overall_f1"],
            "val_micro_f1": best["val_micro_f1"],
            "val_forward_f1": best["val_forward_f1"],
            "val_stop_f1": best["val_stop_f1"],
            "val_left_f1": best["val_left_f1"],
            "val_right_f1": best["val_right_f1"],
        }
        test_path = exp_dir / "test_metrics.json"
        if test_path.is_file():
            with open(test_path, "r", encoding="utf-8") as f:
                te = json.load(f)
            row.update(
                {
                    "test_loss": te.get("loss", ""),
                    "test_macro_f1": te.get("macro_f1", ""),
                    "test_overall_f1": te.get("overall_f1", ""),
                    "test_micro_f1": te.get("micro_f1", ""),
                    "test_forward_f1": te.get("forward_f1", ""),
                    "test_stop_f1": te.get("stop_f1", ""),
                    "test_left_f1": te.get("left_f1", ""),
                    "test_right_f1": te.get("right_f1", ""),
                }
            )
        rows.append(row)

    if not rows:
        print("No experiment results found under", root)
        return

    fields = [
        "experiment", "model", "epochs_done", "best_epoch", "total_time_s",
        "val_loss", "val_macro_f1", "val_overall_f1", "val_micro_f1",
        "val_forward_f1", "val_stop_f1", "val_left_f1", "val_right_f1",
        "test_loss", "test_macro_f1", "test_overall_f1", "test_micro_f1",
        "test_forward_f1", "test_stop_f1", "test_left_f1", "test_right_f1",
    ]
    rows.sort(key=lambda r: r["model"])
    out_csv = Path(args.out_csv) if args.out_csv else root / "summary.csv"
    out_md = Path(args.out_md) if args.out_md else root / "summary.md"

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            fmt = {}
            for k in fields:
                v = r.get(k, "")
                fmt[k] = f"{v:.4f}" if isinstance(v, float) else v
            writer.writerow(fmt)

    def fmt(v, nd=4):
        return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "-"

    lines = []
    lines.append("| Model | Epochs | Best ep | Val MacroF1 | Val OverallF1 | Val MicroF1 | Test MacroF1 | Test OverallF1 | Test MicroF1 | Train time(h) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['epochs_done']} | {r['best_epoch']} | "
            f"{fmt(r['val_macro_f1'])} | {fmt(r['val_overall_f1'])} | {fmt(r['val_micro_f1'])} | "
            f"{fmt(r.get('test_macro_f1', ''))} | {fmt(r.get('test_overall_f1', ''))} | {fmt(r.get('test_micro_f1', ''))} | "
            f"{r['total_time_s'] / 3600:.2f} |"
        )
    md = "\n".join(lines) + "\n"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print("Saved summary:", out_csv, out_md)


if __name__ == "__main__":
    main()
