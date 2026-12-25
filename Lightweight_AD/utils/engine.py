from contextlib import nullcontext
import time

import torch

from .metrics import MultiLabelMeter


def format_duration(seconds):
    """Format seconds as H:MM:SS."""
    seconds = int(round(max(0.0, float(seconds))))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}"


def get_amp_dtype(name):
    name = str(name).lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(f"Unsupported amp_dtype: {name}")


def get_amp_config(cfg, device):
    enabled = bool(cfg.get("amp", True)) and device.type == "cuda"
    dtype = get_amp_dtype(cfg.get("amp_dtype", "bfloat16"))
    # GradScaler is needed for fp16 only; bf16 has the same exponent range as fp32.
    scaler = torch.cuda.amp.GradScaler(enabled=enabled and dtype == torch.float16)
    return enabled, dtype, scaler


def _amp_ctx(enabled, dtype):
    if not enabled:
        return nullcontext()
    return torch.cuda.amp.autocast(enabled=True, dtype=dtype)


class GradScalerProxy:
    """Uniform wrapper so loops work with fp16 scaler or no-op bf16/fp32."""

    def __init__(self, scaler):
        self.scaler = scaler
        self.enabled = scaler.is_enabled()

    def backward(self, loss):
        if self.enabled:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def step(self, optimizer):
        if self.enabled:
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            optimizer.step()


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    device,
    cfg,
    logger,
    epoch,
    amp_enabled=False,
    amp_dtype=torch.bfloat16,
    max_batches=None,
    time_info=None,
):
    """time_info: optional (epoch_idx, total_epochs, prior_epoch_times_sec, run_start_time)."""
    model.train()
    meter = MultiLabelMeter()
    loss_sum = 0.0
    n_samples = 0
    threshold = float(cfg.get("threshold", 0.5))
    log_interval = int(cfg.get("log_interval", 50))
    n_batches = len(loader)
    effective_n_batches = min(n_batches, max_batches) if max_batches is not None else n_batches
    epoch_start_time = time.perf_counter()
    for batch_idx, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _amp_ctx(amp_enabled, amp_dtype):
            logits = model(images)
            loss = criterion(logits, targets)
        scaler.backward(loss)
        scaler.step(optimizer)

        bs = images.size(0)
        loss_sum += float(loss.detach().item()) * bs
        n_samples += bs
        meter.update(logits, targets)

        if log_interval > 0 and ((batch_idx + 1) % log_interval == 0 or (batch_idx + 1) == effective_n_batches):
            extra = ""
            if time_info is not None:
                epoch_idx, total_epochs, prior_epoch_times, run_start_time = time_info
                done = batch_idx + 1
                elapsed_epoch = time.perf_counter() - epoch_start_time
                remaining_batches = max(0, effective_n_batches - done)
                per_batch = elapsed_epoch / max(done, 1)
                remaining_this_epoch = per_batch * remaining_batches
                if prior_epoch_times:
                    avg_epoch = sum(prior_epoch_times) / len(prior_epoch_times)
                else:
                    avg_epoch = per_batch * effective_n_batches
                remaining_epochs = max(0, total_epochs - (epoch_idx + 1))
                eta = remaining_this_epoch + avg_epoch * remaining_epochs
                extra = (
                    f" | elapsed {format_duration(time.time() - run_start_time)}"
                    f" | ETA {format_duration(eta)}"
                )
            logger.info(
                "epoch %d iter %d/%d loss %.4f lr %.6g%s",
                epoch + 1,
                batch_idx + 1,
                effective_n_batches,
                loss_sum / max(n_samples, 1),
                optimizer.param_groups[0]["lr"],
                extra,
            )
    if n_samples == 0:
        raise RuntimeError("No training batches were processed")
    return loss_sum / n_samples, meter.compute(threshold=threshold)


@torch.no_grad()
def evaluate_model(
    model,
    loader,
    criterion,
    device,
    cfg,
    amp_enabled=False,
    amp_dtype=torch.bfloat16,
    max_batches=None,
):
    model.eval()
    meter = MultiLabelMeter()
    loss_sum = 0.0
    n_samples = 0
    threshold = float(cfg.get("threshold", 0.5))
    for batch_idx, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with _amp_ctx(amp_enabled, amp_dtype):
            logits = model(images)
            loss = criterion(logits, targets)
        bs = images.size(0)
        loss_sum += float(loss.item()) * bs
        n_samples += bs
        meter.update(logits, targets)
    if n_samples == 0:
        raise RuntimeError("No evaluation batches were processed")
    return loss_sum / n_samples, meter.compute(threshold=threshold)
