import argparse
import json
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
    parser = argparse.ArgumentParser(description="Evaluate a trained BDD-OIA model on val/test split (global metrics)")
    parser.add_argument("--exp-dir", required=True)
    parser.add_argument("--checkpoint", default=None, help="Default: <exp-dir>/best.pth (or last.pth)")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    exp_dir = Path(args.exp_dir)
    if not exp_dir.is_absolute():
        exp_dir = ROOT / exp_dir
    cfg_path = exp_dir / "config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.yaml not found in {exp_dir}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
    else:
        ckpt_path = exp_dir / "best.pth"
        if not ckpt_path.is_file():
            ckpt_path = exp_dir / "last.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.amp is not None:
        cfg["amp"] = bool(args.amp)
    logger = setup_logger(str(exp_dir / f"eval_{args.split}.log"))
    logger.info("Evaluating checkpoint %s on split=%s device=%s", ckpt_path, args.split, device)

    image_size = (int(cfg["image_size"][0]), int(cfg["image_size"][1]))
    pre_resized = bool(cfg.get("pre_resized", False))
    ds = BDDOIADataset(
        data_root=cfg["data_root"],
        split=args.split,
        image_size=image_size,
        train=False,
        filter_confuse=bool(cfg.get("filter_confuse", True)),
        pre_resized=pre_resized,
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
    logger.info("Split=%s samples=%d image_size=%s", args.split, len(ds), image_size)

    model = build_model(
        cfg["model"],
        num_classes=int(cfg.get("num_classes", 4)),
        image_size=image_size,
        drop_path=float(cfg.get("drop_path", 0.1)),
    ).to(device)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info("Loaded model=%s from epoch=%s", cfg["model"], ckpt.get("epoch", "?"))

    criterion = nn.BCEWithLogitsLoss()
    amp_enabled, amp_dtype, _ = get_amp_config(cfg, device)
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
    result = {"split": args.split, "num_samples": len(ds), "checkpoint": str(ckpt_path), "loss": loss, **metrics}
    logger.info("Evaluation result: %s", json.dumps(result, ensure_ascii=False, indent=2))
    out_path = Path(args.output_json) if args.output_json else exp_dir / f"{args.split}_metrics.json"
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info("Saved metrics to %s", out_path)


if __name__ == "__main__":
    main()
