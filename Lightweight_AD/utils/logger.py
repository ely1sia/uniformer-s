import csv
import logging
import os
import sys


def setup_logger(log_file=None, name="Lightweight_AD"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fmt = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(stream=sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class CSVLogger:
    """Append rows to metrics.csv; supports continuing an existing file on resume."""

    def __init__(self, path, fieldnames):
        self.path = path
        self.requested_fields = list(fieldnames)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.existing = os.path.exists(path) and os.path.getsize(path) > 0
        if self.existing:
            with open(path, "r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
            if header is None or not header:
                self.existing = False
                self.fieldnames = self.requested_fields
            else:
                self.fieldnames = header
        else:
            self.fieldnames = self.requested_fields
        self._initialized = self.existing

    def log(self, row):
        if not self._initialized:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
                writer.writeheader()
            self._initialized = True
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
            writer.writerow({k: row.get(k, "") for k in self.fieldnames})
