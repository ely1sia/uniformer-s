import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_multilabel_metrics(targets, probs, threshold=0.5, class_names=("forward", "stop", "left", "right")):
    """Compute global multi-label metrics on the full dataset predictions.

    BDD-OIA official test.py reports:
      - Overall F1: f1_score(target, pred, average="samples")
      - Per-class F1 and their mean (Macro-F1)
      - Micro-F1
    All metrics here are always computed on the accumulated whole-dataset arrays.
    """
    targets = np.asarray(targets).astype(np.int64)
    probs = np.asarray(probs)
    preds = (probs >= float(threshold)).astype(np.int64)

    per_f1 = f1_score(targets, preds, average=None, zero_division=0)
    per_prec = precision_score(targets, preds, average=None, zero_division=0)
    per_rec = recall_score(targets, preds, average=None, zero_division=0)

    metrics = {}
    for i, name in enumerate(class_names):
        metrics[f"{name}_f1"] = float(per_f1[i])
        metrics[f"{name}_precision"] = float(per_prec[i])
        metrics[f"{name}_recall"] = float(per_rec[i])
    metrics["macro_f1"] = float(np.mean(per_f1))
    metrics["macro_precision"] = float(np.mean(per_prec))
    metrics["macro_recall"] = float(np.mean(per_rec))
    metrics["micro_f1"] = float(f1_score(targets, preds, average="micro", zero_division=0))
    metrics["overall_f1"] = float(f1_score(targets, preds, average="samples", zero_division=0))
    return metrics


class MultiLabelMeter:
    """Accumulate probabilities/targets over a whole split; metrics computed once globally."""

    def __init__(self):
        self.probs = []
        self.targets = []

    def update(self, logits, targets):
        prob = torch.sigmoid(logits.detach().float()).cpu().numpy()
        self.probs.append(prob)
        self.targets.append(targets.detach().float().cpu().numpy())

    def compute(self, threshold=0.5, class_names=("forward", "stop", "left", "right")):
        if not self.probs:
            raise RuntimeError("No predictions accumulated")
        return compute_multilabel_metrics(
            np.concatenate(self.targets, axis=0),
            np.concatenate(self.probs, axis=0),
            threshold=threshold,
            class_names=class_names,
        )
