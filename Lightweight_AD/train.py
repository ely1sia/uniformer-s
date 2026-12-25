import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets import BDDOIADataset, CLASS_NAMES
from models import build_model, MODEL_NAMES
from utils import seed_all
from utils.engine import (
    GradScalerProxy,
    evaluate_model,
    format_duration,
    get_amp_config,
    train_one_epoch,
)
from utils.logger import CSVLogger, setup_logger
from utils.metrics import compute_multilabel_metrics


METRIC_FIELDS = [
    "forward_f1", "stop_f1", "left_f1", "right_f1",
    "forward_precision", "stop_precision", "left_precision", "right_precision",
    "forward_recall", "stop_recall", "left_recall", "right_recall",
    "macro_f1", "macro_precision", "macro_recall", "micro_f1", "overall_f1",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Unified multi-label training framework for BDD-OIA")
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--model", choices=MODEL_NAMES, default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None, help="cuda / cpu / cuda:0 (default: auto)")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="Resume from checkpoint path, or pass --resume alone to use <exp-dir>/last.pth",
    )
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument(
        "--save-epoch-period",
        type=int,
        default=None,
        help="Save an extra checkpoint every N epochs under <exp-dir>/epoch_checkpoints/ (0 = disabled)",
    )
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Override any YAML key")
    return parser.parse_args()


def load_config(args):
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a YAML mapping")
    for key in ("model", "data_root", "epochs", "batch_size", "num_workers", "lr", "weight_decay", "seed"):
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    if args.amp is not None:
        cfg["amp"] = bool(args.amp)
    if args.save_epoch_period is not None:
        cfg["save_epoch_period"] = int(args.save_epoch_period)
    for item in args.set:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got: {item}")
        key, value = item.split("=", 1)
        cfg[key.strip()] = yaml.safe_load(value)
    return cfg


def lr_at_epoch(epoch, cfg):
    base_lr = float(cfg["lr"])
    min_lr = float(cfg["min_lr"])
    epochs = int(cfg["epochs"])
    warmup = int(cfg.get("warmup_epochs", 0))
    if warmup > 0 and epoch < warmup:
        # Linear warmup from min_lr to base_lr during the warmup epochs.
        return min_lr + (base_lr - min_lr) * float(epoch + 1) / float(warmup)
    if epochs <= warmup:
        return base_lr
    denom = max(1, epochs - warmup - 1)
    progress = min(1.0, max(0.0, float(epoch - warmup) / float(denom)))
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(path, model, optimizer, epoch_next, best_macro_f1, cfg):
    torch.save(
        {
            "epoch": int(epoch_next),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_macro_f1": float(best_macro_f1),
            "config": cfg,
        },
        str(path),
    )


def main():
    args = parse_args()
    cfg = load_config(args)
    model_name = cfg["model"]
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}; available: {MODEL_NAMES}")
    if bool(cfg.get("pretrained", False)):
        raise ValueError("This project requires random initialization; set pretrained: false")
    if cfg.get("optimizer", "adamw").lower() != "adamw":
        raise ValueError("Only AdamW is implemented")
    if cfg.get("scheduler", "cosine").lower() not in ("cosine",):
        raise ValueError("Only cosine scheduler is implemented")
    if cfg.get("loss", "bce_with_logits") != "bce_with_logits":
        raise ValueError("Only bce_with_logits loss is implemented")

    seed = int(cfg["seed"])
    seed_all(seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_root = Path(cfg.get("output_root", "experiments"))
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    if args.output_dir:
        exp_dir = Path(args.output_dir)
        if not exp_dir.is_absolute():
            exp_dir = ROOT / exp_dir
    else:
        exp_dir = output_root / f"{model_name}_seed{seed}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    resume_path = None
    if args.resume:
        if args.resume == "auto":
            resume_path = exp_dir / "last.pth"
        else:
            resume_path = Path(args.resume)
            if not resume_path.is_absolute():
                resume_path = ROOT / resume_path
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    elif (exp_dir / "metrics.csv").exists():
        raise FileExistsError(
            f"Experiment directory already has metrics.csv: {exp_dir}. "
            "Use --resume or a new --output-dir/seed."
        )

    logger = setup_logger(str(exp_dir / "train.log"))
    logger.info("Experiment dir: %s", exp_dir)
    logger.info("Device: %s | CUDA available: %s", device, torch.cuda.is_available())
    logger.info("Resolved config:\n%s", yaml.safe_dump(cfg, sort_keys=True))

    with open(exp_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    image_size = (int(cfg["image_size"][0]), int(cfg["image_size"][1]))
    data_root = cfg["data_root"]
    filter_confuse = bool(cfg.get("filter_confuse", True))
    pre_resized = bool(cfg.get("pre_resized", False))
    train_ds = BDDOIADataset(
        data_root=data_root,
        split="train",
        image_size=image_size,
        train=True,
        filter_confuse=filter_confuse,
        pre_resized=pre_resized,
        color_jitter=float(cfg.get("color_jitter", 0.2)),
        hue_jitter=float(cfg.get("hue_jitter", 0.05)),
        hflip_prob=float(cfg.get("hflip_prob", 0.5)),
        mean=cfg.get("normalize_mean", [0.485, 0.456, 0.406]),
        std=cfg.get("normalize_std", [0.229, 0.224, 0.225]),
    )
    val_ds = BDDOIADataset(
        data_root=data_root,
        split="val",
        image_size=image_size,
        train=False,
        filter_confuse=filter_confuse,
        pre_resized=pre_resized,
        mean=cfg.get("normalize_mean", [0.485, 0.456, 0.406]),
        std=cfg.get("normalize_std", [0.229, 0.224, 0.225]),
    )
    logger.info(
        "Dataset image_size (H,W)=%s | pre_resized=%s | data_root=%s | train=%d val=%d",
        image_size,
        pre_resized,
        data_root,
        len(train_ds),
        len(val_ds),
    )

    num_workers = int(cfg.get("num_workers", 8))
    batch_size = int(cfg["batch_size"])

    def worker_init_fn(worker_id):
        s = seed + worker_id
        random.seed(s)
        np.random.seed(s % (2**32))
        torch.manual_seed(s)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        generator=torch.Generator().manual_seed(seed),
        persistent_workers=bool(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=bool(num_workers > 0),
    )

    model = build_model(
        model_name,
        num_classes=int(cfg.get("num_classes", 4)),
        image_size=image_size,
        drop_path=float(cfg.get("drop_path", 0.1)),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Model: %s | params: %d (%.2fM)", model_name, n_params, n_params / 1e6)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    criterion = nn.BCEWithLogitsLoss()
    amp_enabled, amp_dtype, scaler_raw = get_amp_config(cfg, device)
    scaler = GradScalerProxy(scaler_raw)
    logger.info("AMP enabled=%s dtype=%s fp16_scaler=%s", amp_enabled, amp_dtype, scaler.enabled)

    start_epoch = 0
    best_macro_f1 = -1.0
    if resume_path is not None:
        ckpt = torch.load(str(resume_path), map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_macro_f1 = float(ckpt.get("best_macro_f1", -1.0))
        logger.info("Resumed from %s at next epoch %d, best_macro_f1=%.4f", resume_path, start_epoch + 1, best_macro_f1)

    fieldnames = ["epoch", "lr", "epoch_time_s", "elapsed_total_s", "eta_s", "train_loss", "val_loss"]
    fieldnames += ["train_" + k for k in METRIC_FIELDS]
    fieldnames += ["val_" + k for k in METRIC_FIELDS]
    csv_logger = CSVLogger(str(exp_dir / "metrics.csv"), fieldnames)
    tb_writer = SummaryWriter(log_dir=str(exp_dir / "tensorboard"))

    epochs = int(cfg["epochs"])
    threshold = float(cfg.get("threshold", 0.5))
    run_start_time = time.time()
    completed_epoch_times = []
    logger.info(
        "Training started at %s | epoch %d/%d -> %d/%d | remaining epochs: %d",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        start_epoch + 1,
        epochs,
        start_epoch + 1,
        epochs,
        max(0, epochs - start_epoch),
    )
    for epoch in range(start_epoch, epochs):
        lr = lr_at_epoch(epoch, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        epoch_start = time.perf_counter()
        logger.info("===== Epoch %d/%d | lr=%.6g =====", epoch + 1, epochs, lr)
        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            device,
            cfg,
            logger,
            epoch,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            max_batches=args.max_train_batches,
            time_info=(epoch, epochs, completed_epoch_times, run_start_time),
        )
        val_loss, val_metrics = evaluate_model(
            model,
            val_loader,
            criterion,
            device,
            cfg,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            max_batches=args.max_val_batches,
        )
        epoch_time = time.perf_counter() - epoch_start
        completed_epoch_times.append(epoch_time)
        elapsed_total = time.time() - run_start_time
        avg_epoch = sum(completed_epoch_times) / len(completed_epoch_times)
        remaining_epochs = max(0, epochs - (epoch + 1))
        eta_sec = avg_epoch * remaining_epochs
        finish_at = datetime.now() + timedelta(seconds=eta_sec)

        row = {
            "epoch": epoch + 1,
            "lr": lr,
            "epoch_time_s": epoch_time,
            "elapsed_total_s": elapsed_total,
            "eta_s": eta_sec,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
        for k in METRIC_FIELDS:
            row["train_" + k] = train_metrics[k]
            row["val_" + k] = val_metrics[k]
        csv_logger.log(row)

        for key in ("train_loss", "val_loss", "epoch_time_s", "elapsed_total_s", "eta_s"):
            tb_writer.add_scalar(key, row[key], epoch + 1)
        tb_writer.add_scalar("lr", lr, epoch + 1)
        for k in METRIC_FIELDS:
            tb_writer.add_scalar("train/" + k, train_metrics[k], epoch + 1)
            tb_writer.add_scalar("val/" + k, val_metrics[k], epoch + 1)

        is_best = val_metrics["macro_f1"] > best_macro_f1
        if is_best:
            best_macro_f1 = val_metrics["macro_f1"]
        save_checkpoint(exp_dir / "last.pth", model, optimizer, epoch + 1, best_macro_f1, cfg)
        if is_best:
            save_checkpoint(exp_dir / "best.pth", model, optimizer, epoch + 1, best_macro_f1, cfg)
        save_period = int(cfg.get("save_epoch_period", 0) or 0)
        if save_period > 0 and ((epoch + 1) % save_period == 0 or (epoch + 1) == epochs):
            periodic_dir = exp_dir / "epoch_checkpoints"
            periodic_dir.mkdir(parents=True, exist_ok=True)
            periodic_path = periodic_dir / f"epoch_{epoch + 1:04d}.pth"
            save_checkpoint(periodic_path, model, optimizer, epoch + 1, best_macro_f1, cfg)
            logger.info("Saved periodic checkpoint: %s", periodic_path)

        logger.info(
            "Epoch %d/%d done in %.1fs (avg %.1fs/epoch) | elapsed %s | ETA %s "
            "(finish ~ %s, remaining %d epochs) | train_loss %.4f train_macroF1 %.4f | "
            "val_loss %.4f val_macroF1 %.4f val_overallF1 %.4f val_microF1 %.4f%s (best %.4f)",
            epoch + 1,
            epochs,
            epoch_time,
            avg_epoch,
            format_duration(elapsed_total),
            format_duration(eta_sec),
            finish_at.strftime("%Y-%m-%d %H:%M:%S"),
            remaining_epochs,
            train_loss,
            train_metrics["macro_f1"],
            val_loss,
            val_metrics["macro_f1"],
            val_metrics["overall_f1"],
            val_metrics["micro_f1"],
            " *" if is_best else "",
            best_macro_f1,
        )

    total_elapsed = time.time() - run_start_time
    tb_writer.close()
    logger.info(
        "Training finished at %s | total elapsed %s | avg %.1fs/epoch | epochs completed this run: %d | "
        "best val macro_f1=%.4f | outputs in %s",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        format_duration(total_elapsed),
        (sum(completed_epoch_times) / len(completed_epoch_times)) if completed_epoch_times else 0.0,
        len(completed_epoch_times),
        best_macro_f1,
        exp_dir,
    )


if __name__ == "__main__":
    main()
