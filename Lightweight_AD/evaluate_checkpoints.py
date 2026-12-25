#!/usr/bin/env python3
"""Evaluate periodic checkpoints of one experiment on the test (or val) split.

Training with `--save-epoch-period 5` stores checkpoints like:
    experiments/<exp>/epoch_checkpoints/epoch_0005.pth, epoch_0010.pth, ...

This script loads each checkpoint, runs global-dataset evaluation and outputs
per-checkpoint metrics (CSV/JSON) so you can see test performance every 5 epochs.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets import BDDOIADataset
from models import build_model
from utils.engine import evaluate_model, get_amp_config
from utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-dir", required=True)
    parser.add_argument("--checkpoint-dir", default=None, help="Default: <exp-dir>/epoch_checkpoints")
    parser.add_argument("--every", type=int, default=5, help="Only evaluate epoch numbers divisible by this value")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--include-best-last", action="store_true", help="Also evaluate best.pth and last.pth if present")
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--out-json", default=None)
    return parser.parse_args()


def collect_checkpoints(exp_dir, ckpt_dir, every, include_best_last):
    items = []
    if ckpt_dir.is_dir():
        for path in sorted(ckpt_dir.glob("*.pth")):
            m = re.search(r"(?:epoch_)?(\d+)", path.stem)
            if not m:
                continue
            epoch = int(m.group(1))
            if every > 0 and epoch % every != 0:
                continue
            items.append((epoch, path, f"epoch_{epoch}"))
    if include_best_last:
        for tag in ("best", "last"):
            path = exp_dir / f"{tag}.pth"
            if path.is_file():
                try:
                    ck = torch.load(str(path), map_location="cpu")
                    epoch = int(ck.get("epoch", 0))
                except Exception:
                    epoch = 0
                items.append((epoch, path, tag))
    seen = set()
    uniq = []
    for epoch, path, label in sorted(items, key=lambda x: (x[0], x[2])):
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        uniq.append((epoch, path, label))
    return uniq


def main():
    args = parse_args()
    exp_dir = Path(args.exp_dir)
    if not exp_dir.is_absolute():
        exp_dir = ROOT / exp_dir
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else exp_dir / "epoch_checkpoints"
    if args.checkpoint_dir and not ckpt_dir.is_absolute():
        ckpt_dir = ROOT / ckpt_dir
    cfg_path = exp_dir / "config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.yaml: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.amp is not None:
        cfg["amp"] = bool(args.amp)

    ckpts = collect_checkpoints(exp_dir, ckpt_dir, args.every, args.include_best_last)
    if not ckpts:
        print(f"No matching checkpoints found under {ckpt_dir} (every={args.every}).")
        print(
            "Note: training saves best.pth/last.pth by default. For every-5-epoch test curves, "
            "train with `--save-epoch-period 5` (or set save_epoch_period: 5 in config)."
        )
        return

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger = setup_logger(str(exp_dir / f"eval_checkpoints_{args.split}.log"))
    logger.info("Experiment: %s | split=%s | device=%s | checkpoints=%d", exp_dir, args.split, device, len(ckpts))
    for epoch, path, label in ckpts:
        logger.info("  %s (epoch=%d) -> %s", label, epoch, path.name)

    image_size = (int(cfg["image_size"][0]), int(cfg["image_size"][1]))
    ds = BDDOIADataset(
        data_root=cfg["data_root"],
        split=args.split,
        image_size=image_size,
        train=False,
        filter_confuse=bool(cfg.get("filter_confuse", True)),
        pre_resized=bool(cfg.get("pre_resized", False)),
        mean=cfg.get("normalize_mean", [0.485, 0.456, 0.406]),
        std=cfg.get("normalize_std", [0.229, 0.224, 0.225]),
    )
    batch_size = int(args.batch_size or cfg["batch_size"])
    num_workers = int(args.num_workers if args.num_workers is not None else cfg.get("num_workers", 8))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=bool(num_workers > 0),
    )
    logger.info("Evaluation split=%s samples=%d image_size=%s", args.split, len(ds), image_size)

    model = build_model(
        cfg["model"],
        num_classes=int(cfg.get("num_classes", 4)),
        image_size=image_size,
        drop_path=float(cfg.get("drop_path", 0.1)),
    ).to(device)
    criterion = nn.BCEWithLogitsLoss()
    amp_enabled, amp_dtype, _ = get_amp_config(cfg, device)

    results = []
    for epoch, path, label in ckpts:
        ckpt = torch.load(str(path), map_location="cpu")
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
        loss, metrics = evaluate_model(
            model,
            loader,
            criterion,
            device,
            cfg,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            max_batches=args.max_batches,
        )
        row = {"epoch": epoch, "label": label, "checkpoint": path.name, "split": args.split, "loss": loss, **metrics}
        results.append(row)
        logger.info(
            "epoch %4d (%s) | loss %.4f | macro_f1 %.4f | overall_f1 %.4f | micro_f1 %.4f | "
            "f1[f/s/l/r] %.4f/%.4f/%.4f/%.4f",
            epoch,
            label,
            loss,
            metrics["macro_f1"],
            metrics["overall_f1"],
            metrics["micro_f1"],
            metrics["forward_f1"],
            metrics["stop_f1"],
            metrics["left_f1"],
            metrics["right_f1"],
        )

    fields = [
        "epoch", "label", "checkpoint", "split", "loss",
        "forward_f1", "stop_f1", "left_f1", "right_f1",
        "forward_precision", "stop_precision", "left_precision", "right_precision",
        "forward_recall", "stop_recall", "left_recall", "right_recall",
        "macro_f1", "macro_precision", "macro_recall", "micro_f1", "overall_f1",
    ]
    out_csv = Path(args.out_csv) if args.out_csv else exp_dir / f"{args.split}_every{args.every}_curve.csv"
    out_json = Path(args.out_json) if args.out_json else exp_dir / f"{args.split}_every{args.every}_curve.json"
    if not out_csv.is_absolute():
        out_csv = ROOT / out_csv
    if not out_json.is_absolute():
        out_json = ROOT / out_json
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n===== {cfg['model']} {args.split} curve every {args.every} epochs =====")
    print(f"{'epoch':>5s} | {'loss':>7s} | {'macroF1':>7s} | {'overallF1':>9s} | {'microF1':>7s} | "
          f"{'f_f1':>6s} | {'s_f1':>6s} | {'l_f1':>6s} | {'r_f1':>6s}")
    print("-" * 82)
    for r in results:
        print(
            f"{r['epoch']:5d} | {r['loss']:7.4f} | {r['macro_f1']:7.4f} | {r['overall_f1']:9.4f} | "
            f"{r['micro_f1']:7.4f} | {r['forward_f1']:6.4f} | {r['stop_f1']:6.4f} | "
            f"{r['left_f1']:6.4f} | {r['right_f1']:6.4f}"
        )
    print("Saved:", out_csv, out_json)


if __name__ == "__main__":
    main()
